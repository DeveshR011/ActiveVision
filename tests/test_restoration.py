"""Restoration tier tests.

The consistency scorer and the gating logic are the parts the thesis actually
rests on, and both are pure functions, so both are asserted against
hand-computed numbers here. Tier 3's weights come from huggingface.co and are
not always reachable, so its behaviour is tested through a deterministic fake
satisfying the same protocol -- the plumbing is verified either way.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from activevision.calibration import Calibration
from activevision.restoration.base import (
    RestorationResult,
    Tier,
    TierUnavailable,
    validate_image,
)
from activevision.restoration.classical import ClassicalRestorer
from activevision.restoration.consistency import score_consistency
from activevision.restoration.gating import TierThresholds, select_next_tier
from activevision.seeding import new_rng


@pytest.fixture
def image() -> np.ndarray:
    rng = new_rng(0)
    base = np.zeros((96, 96, 3), dtype=np.uint8)
    base[:, :, 0] = np.linspace(20, 200, 96, dtype=np.uint8)[None, :]
    base[:, :, 1] = np.linspace(200, 20, 96, dtype=np.uint8)[:, None]
    base[30:60, 30:60] = 180
    return np.clip(
        base.astype(np.int16) + rng.integers(0, 25, base.shape), 0, 255
    ).astype(np.uint8)


# --- Tier 1: classical --------------------------------------------------------


def test_classical_preserves_the_image_contract(image: np.ndarray) -> None:
    result = ClassicalRestorer().restore(image)
    assert result.image.dtype == np.uint8
    assert result.image.shape == image.shape
    assert result.tier is Tier.CLASSICAL


def test_classical_actually_changes_the_image(image: np.ndarray) -> None:
    assert not np.array_equal(ClassicalRestorer().restore(image).image, image)


def test_classical_is_deterministic(image: np.ndarray) -> None:
    """Tier 1 being deterministic is why the consistency signal targets Tier 3 only."""
    a = ClassicalRestorer().restore(image, seed=1).image
    b = ClassicalRestorer().restore(image, seed=999).image
    assert np.array_equal(a, b)


def test_classical_does_not_mutate_its_input(image: np.ndarray) -> None:
    original = image.copy()
    ClassicalRestorer().restore(image)
    assert np.array_equal(image, original)


def test_classical_operations_are_configurable(image: np.ndarray) -> None:
    only_clahe = ClassicalRestorer(operations=("clahe",)).restore(image).image
    everything = ClassicalRestorer().restore(image).image
    assert not np.array_equal(only_clahe, everything)


def test_unknown_classical_operation_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown operations"):
        ClassicalRestorer(operations=("sharpen_a_lot",))


def test_classical_reports_a_positive_duration(image: np.ndarray) -> None:
    assert ClassicalRestorer().restore(image).seconds > 0.0


def test_classical_has_no_load_swap_cost(image: np.ndarray) -> None:
    result = ClassicalRestorer().restore(image)
    assert result.load_seconds == 0.0
    assert result.total_seconds == result.seconds


# --- image contract -----------------------------------------------------------


def test_validate_image_rejects_wrong_dtype() -> None:
    with pytest.raises(ValueError, match="uint8"):
        validate_image(np.zeros((8, 8, 3), dtype=np.float32))


def test_validate_image_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError, match="shape"):
        validate_image(np.zeros((8, 8), dtype=np.uint8))


def test_total_seconds_includes_the_load_swap() -> None:
    """Spec section 4: load-swap latency is part of the cost, not rounding error."""
    result = RestorationResult(
        image=np.zeros((4, 4, 3), np.uint8),
        tier=Tier.GENERATIVE,
        seconds=0.20,
        load_seconds=1.80,
    )
    assert result.total_seconds == pytest.approx(2.0)


# --- tier gating --------------------------------------------------------------


def test_high_confidence_stops_immediately() -> None:
    assert select_next_tier(0.99, Tier.NONE) is None


def test_low_confidence_escalates_one_rung_at_a_time() -> None:
    thresholds = TierThresholds(classical=0.90, super_resolution=0.80, generative=0.65)
    assert select_next_tier(0.50, Tier.NONE, thresholds) is Tier.CLASSICAL
    assert select_next_tier(0.50, Tier.CLASSICAL, thresholds) is Tier.SUPER_RESOLUTION
    assert select_next_tier(0.50, Tier.SUPER_RESOLUTION, thresholds) is Tier.GENERATIVE


def test_the_ladder_terminates_at_the_generative_tier() -> None:
    assert select_next_tier(0.01, Tier.GENERATIVE) is None


def test_confidence_between_thresholds_stops_at_the_right_rung() -> None:
    thresholds = TierThresholds(classical=0.90, super_resolution=0.80, generative=0.65)
    # 0.85 is below the classical threshold but above the SR one.
    assert select_next_tier(0.85, Tier.NONE, thresholds) is Tier.CLASSICAL
    assert select_next_tier(0.85, Tier.CLASSICAL, thresholds) is None


def test_threshold_boundary_is_inclusive_of_stopping() -> None:
    thresholds = TierThresholds(classical=0.90, super_resolution=0.80, generative=0.65)
    assert select_next_tier(0.90, Tier.NONE, thresholds) is None
    assert select_next_tier(0.8999, Tier.NONE, thresholds) is Tier.CLASSICAL


def test_max_tier_caps_escalation_for_the_inspection_only_ablation() -> None:
    """Spec section 5 baseline F must be reachable without touching other code."""
    assert select_next_tier(0.01, Tier.CLASSICAL, max_tier=Tier.CLASSICAL) is None
    assert (
        select_next_tier(0.01, Tier.SUPER_RESOLUTION, max_tier=Tier.SUPER_RESOLUTION)
        is None
    )


def test_increasing_thresholds_are_rejected() -> None:
    """An increasing ladder would fire the costliest tier on easy cases."""
    with pytest.raises(ValueError, match="non-increasing"):
        TierThresholds(classical=0.5, super_resolution=0.7, generative=0.9)


def test_out_of_range_threshold_is_rejected() -> None:
    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        TierThresholds(classical=1.5)


def test_out_of_range_confidence_is_rejected() -> None:
    with pytest.raises(ValueError, match="confidence"):
        select_next_tier(1.5)


# --- consistency: the reliability signal (spec section 3) ---------------------


def test_spec_worked_example_gives_three_quarters_agreement() -> None:
    """Exactly the example in spec section 3.

    Original defect(0.61); candidates defect(0.88), no-defect(0.55 -> P(defect)
    0.45), defect(0.79). Three of four votes say defect -> 0.75 agreement, and
    that is the flagging case.
    """
    result = score_consistency(0.61, [0.88, 0.45, 0.79], agreement_threshold=0.75)
    assert result.n_votes == 4
    assert result.majority_label == 1
    assert result.agreement == pytest.approx(0.75)


def test_unanimous_agreement_is_not_flagged() -> None:
    result = score_consistency(0.9, [0.88, 0.91, 0.95])
    assert result.agreement == pytest.approx(1.0)
    assert not result.flagged


def test_a_split_vote_is_flagged() -> None:
    result = score_consistency(0.9, [0.1, 0.2, 0.95], agreement_threshold=0.75)
    assert result.agreement == pytest.approx(0.5)
    assert result.flagged


def test_the_original_prediction_participates_in_the_vote() -> None:
    """Excluding it would silently change every reported agreement rate."""
    with_original = score_consistency(0.1, [0.9, 0.9, 0.9])
    assert with_original.n_votes == 4
    assert with_original.agreement == pytest.approx(0.75)


def test_agreement_threshold_controls_flagging() -> None:
    probs = [0.9, 0.9, 0.1]  # with original 0.9 -> 3 of 4 agree
    assert not score_consistency(0.9, probs, agreement_threshold=0.7).flagged
    assert score_consistency(0.9, probs, agreement_threshold=0.8).flagged


def test_std_threshold_catches_a_unanimous_but_meaningless_vote() -> None:
    """0.51/0.52/0.99 is unanimous by label and worthless as evidence."""
    result = score_consistency(0.51, [0.52, 0.99, 0.53], agreement_threshold=0.75)
    assert result.agreement == pytest.approx(1.0)
    assert not result.flagged
    strict = score_consistency(
        0.51, [0.52, 0.99, 0.53], agreement_threshold=0.75, std_threshold=0.1
    )
    assert strict.flagged


def test_prob_std_and_range_are_hand_computable() -> None:
    result = score_consistency(0.0, [1.0])
    assert result.prob_range == pytest.approx(1.0)
    assert result.prob_std == pytest.approx(0.5)


def test_ties_resolve_to_the_defect_class() -> None:
    """A missed defect costs more than a false alarm -- and a tie is flagged anyway."""
    result = score_consistency(0.9, [0.1], agreement_threshold=0.75)
    assert result.majority_label == 1
    assert result.agreement == pytest.approx(0.5)
    assert result.flagged


def test_single_candidate_is_allowed() -> None:
    result = score_consistency(0.8, [0.9])
    assert result.n_votes == 2
    assert result.agreement == pytest.approx(1.0)


def test_empty_candidates_are_rejected() -> None:
    with pytest.raises(ValueError, match="at least one"):
        score_consistency(0.8, [])


def test_out_of_range_probability_is_rejected() -> None:
    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        score_consistency(0.8, [1.5])


def test_consistency_votes_use_the_fitted_decision_rule() -> None:
    calibration = Calibration(threshold=0.7)
    result = score_consistency(0.60, [0.65, 0.75], calibration=calibration)
    assert result.labels.tolist() == [0, 0, 1]
    assert result.majority_label == 0


def test_consistency_as_dict_is_flat_and_complete() -> None:
    data = score_consistency(0.61, [0.88, 0.45, 0.79]).as_dict()
    assert set(data) == {
        "majority_label",
        "agreement",
        "prob_std",
        "prob_range",
        "unreliability",
        "flagged",
        "n_votes",
    }


# --- Tier 3 through a deterministic fake -------------------------------------


class FakeDiffusionRestorer:
    """A stand-in satisfying the Restorer protocol without any weights.

    Seed-dependent so multi-seed consistency behaviour is exercised, and it
    charges a load swap on first use so the cost accounting is exercised too.
    """

    def __init__(self, load_seconds: float = 0.01) -> None:
        self._loaded = False
        self._load_seconds = load_seconds

    @property
    def tier(self) -> Tier:
        return Tier.GENERATIVE

    def restore(self, image: np.ndarray, seed: int = 0) -> RestorationResult:
        return self.restore_multi(image, (seed,))[0]

    def restore_multi(
        self, image: np.ndarray, seeds: tuple[int, ...] = (0, 1, 2)
    ) -> list[RestorationResult]:
        validate_image(image)
        load_seconds = 0.0 if self._loaded else self._load_seconds
        if not self._loaded:
            time.sleep(self._load_seconds)
            self._loaded = True
        results = []
        for index, seed in enumerate(seeds):
            rng = new_rng(seed)
            noise = rng.integers(-12, 13, image.shape)
            candidate = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            results.append(
                RestorationResult(
                    image=candidate,
                    tier=Tier.GENERATIVE,
                    seconds=0.001,
                    load_seconds=load_seconds if index == 0 else 0.0,
                    seed=seed,
                )
            )
        return results


def test_fake_tier3_produces_one_candidate_per_seed(image: np.ndarray) -> None:
    results = FakeDiffusionRestorer().restore_multi(image, seeds=(0, 1, 2))
    assert len(results) == 3
    assert [r.seed for r in results] == [0, 1, 2]
    assert all(r.tier is Tier.GENERATIVE for r in results)


def test_fake_tier3_candidates_differ_across_seeds(image: np.ndarray) -> None:
    """Different candidates are the entire basis of the consistency signal."""
    results = FakeDiffusionRestorer().restore_multi(image, seeds=(0, 1, 2))
    assert not np.array_equal(results[0].image, results[1].image)


def test_fake_tier3_charges_the_load_swap_exactly_once(image: np.ndarray) -> None:
    """Charging it per candidate would triple the reported Tier 3 cost."""
    restorer = FakeDiffusionRestorer(load_seconds=0.02)
    results = restorer.restore_multi(image, seeds=(0, 1, 2))
    assert results[0].load_seconds > 0.0
    assert all(r.load_seconds == 0.0 for r in results[1:])
    assert sum(r.load_seconds for r in results) == results[0].load_seconds


def test_fake_tier3_does_not_recharge_load_when_resident(image: np.ndarray) -> None:
    restorer = FakeDiffusionRestorer(load_seconds=0.02)
    restorer.restore_multi(image, seeds=(0,))
    second = restorer.restore_multi(image, seeds=(1,))
    assert second[0].load_seconds == 0.0


def test_consistency_over_fake_tier3_candidates(image: np.ndarray) -> None:
    """The end-to-end shape of the section 3 pipeline, without any weights."""
    candidates = FakeDiffusionRestorer().restore_multi(image, seeds=(0, 1, 2))
    candidate_probs = [0.9, 0.2, 0.85]  # as if classified
    result = score_consistency(0.8, candidate_probs, agreement_threshold=0.75)
    assert len(candidates) == 3
    assert result.n_votes == 4
    assert result.agreement == pytest.approx(0.75)


# --- unavailable tiers fail loudly -------------------------------------------


def test_missing_tier2_weights_raise_rather_than_no_op(tmp_path) -> None:
    """A silent no-op would be charged full cost and logged as 'did not help'."""
    from activevision.restoration.superres import SuperResolutionRestorer

    with pytest.raises(TierUnavailable, match="no Tier 2 weights"):
        SuperResolutionRestorer(tmp_path / "missing.pth")


def test_diffusion_rejects_undistilled_step_counts() -> None:
    """25-50 steps means the model is not distilled, which breaks the budget."""
    from activevision.restoration.diffusion import DiffusionConfig

    with pytest.raises(ValueError, match="distilled"):
        DiffusionConfig(num_inference_steps=30)


def test_diffusion_rejects_a_resolution_the_vae_cannot_take() -> None:
    from activevision.restoration.diffusion import DiffusionConfig

    with pytest.raises(ValueError, match="multiple of 8"):
        DiffusionConfig(resolution=513)


def test_diffusion_rejects_invalid_strength() -> None:
    from activevision.restoration.diffusion import DiffusionConfig

    with pytest.raises(ValueError, match="strength"):
        DiffusionConfig(strength=0.0)


def test_default_diffusion_revision_is_pinned_without_leaking_to_other_models() -> None:
    from activevision.restoration.diffusion import (
        DEFAULT_REVISION,
        DiffusionConfig,
        DiffusionRestorer,
    )

    assert DiffusionRestorer().model_revision == DEFAULT_REVISION
    custom = DiffusionRestorer(DiffusionConfig(model_id="example/custom", device="cpu"))
    assert custom.model_revision is None
    explicit = DiffusionRestorer(
        DiffusionConfig(model_id="example/custom", revision="commit", device="cpu")
    )
    assert explicit.model_revision == "commit"


def test_unreachable_diffusion_weights_raise_tier_unavailable() -> None:
    """Network to huggingface.co is not guaranteed; the failure must be loud."""
    from activevision.restoration.diffusion import DiffusionConfig, DiffusionRestorer

    restorer = DiffusionRestorer(
        DiffusionConfig(
            model_id="activevision/definitely-not-a-real-model", device="cpu"
        )
    )
    with pytest.raises(TierUnavailable, match="could not load"):
        restorer.load()
    assert not restorer.is_loaded


# --- phase 2: baseline G must use REAL restorers ------------------------------


def test_tier3_pricings_are_ordered_and_labelled() -> None:
    """Counterfactual must be the cheapest, or it does not isolate the question."""
    from activevision.experiments.pareto_sweep import TIER3_PRICINGS

    assert set(TIER3_PRICINGS) == {"resident", "swapped", "counterfactual"}
    assert (
        TIER3_PRICINGS["counterfactual"]
        < TIER3_PRICINGS["resident"]
        < TIER3_PRICINGS["swapped"]
    )
    # The measured numbers, not guesses.
    assert TIER3_PRICINGS["resident"] == pytest.approx(326.0)
    assert TIER3_PRICINGS["swapped"] == pytest.approx(16180.0)


def test_baseline_f_gets_no_restorers_and_g_gets_all_three() -> None:
    from activevision.experiments.pareto_sweep import (
        build_standin_restorers,
        make_restorers,
    )

    ladder = build_standin_restorers()
    assert make_restorers(False, ladder) == {}
    assert set(make_restorers(True, ladder)) == {
        Tier.CLASSICAL,
        Tier.SUPER_RESOLUTION,
        Tier.GENERATIVE,
    }


def test_missing_tier2_weights_refuse_rather_than_substitute(tmp_path) -> None:
    """Silently swapping in a sharpener is what made every earlier F-vs-G
    conclusion untrustworthy, so absence must be fatal."""
    from activevision.experiments.pareto_sweep import build_real_restorers

    with pytest.raises(TierUnavailable, match="no Tier 2 weights"):
        build_real_restorers(tmp_path / "absent.pth", "cpu")


def test_standin_ladder_is_distinguishable_from_the_real_one() -> None:
    """The stand-in stays available, but must never be mistaken for the real thing."""
    from activevision.experiments.pareto_sweep import build_standin_restorers

    ladder = build_standin_restorers()
    assert type(ladder[Tier.SUPER_RESOLUTION]).__name__ == "ClassicalRestorer"
    assert type(ladder[Tier.GENERATIVE]).__name__ == "StochasticClassicalRestorer"


# --- continuous unreliability score ------------------------------------------
#
# The binary flag reported precision 0.696 at recall 0.207: flagged cases were
# 1.8x more likely to be wrong, so the signal is real, but 79% of errors were
# never flagged and the claim was recorded as NOT ESTABLISHED. A fixed
# operating point cannot be moved after the fact; a score can.


def test_unreliability_is_zero_for_total_agreement() -> None:
    from activevision.restoration.consistency import unreliability_score

    assert unreliability_score(agreement=1.0, prob_std=0.0) == 0.0


def test_unreliability_is_one_for_an_even_split_at_maximum_spread() -> None:
    from activevision.restoration.consistency import unreliability_score

    assert unreliability_score(agreement=0.5, prob_std=0.5) == 1.0


def test_unreliability_rises_with_disagreement() -> None:
    from activevision.restoration.consistency import unreliability_score

    values = [unreliability_score(a, 0.1) for a in (1.0, 0.9, 0.75, 0.6, 0.5)]
    assert values == sorted(values), f"not monotone in disagreement: {values}"


def test_unreliability_rises_with_spread() -> None:
    from activevision.restoration.consistency import unreliability_score

    values = [unreliability_score(0.8, s) for s in (0.0, 0.1, 0.25, 0.4, 0.5)]
    assert values == sorted(values), f"not monotone in spread: {values}"


def test_unreliability_catches_unanimous_but_widely_spread_votes() -> None:
    """The case agreement is blind to, and the reason a score is needed.

    Both sets vote the same way on every candidate, so agreement is 1.0 for
    each and cannot distinguish them. One is four confident votes; the other
    ranges from 0.55 to 0.99, which is restoration changing its mind about how
    defective the image is while never quite crossing the threshold.
    """
    from activevision.restoration.consistency import score_consistency

    tight = score_consistency(0.95, [0.94, 0.96, 0.95])
    spread = score_consistency(0.99, [0.55, 0.85, 0.60])

    assert tight.agreement == 1.0
    assert spread.agreement == 1.0, "fixture must be unanimous to make the point"
    assert spread.unreliability > tight.unreliability


def test_precision_recall_curve_is_ordered_and_bounded() -> None:
    from activevision.restoration.consistency import precision_recall_curve

    rng = new_rng(5)
    score = rng.random(300)
    error = (rng.random(300) < score * 0.8).astype(int)
    curve = precision_recall_curve(score, error)

    assert curve, "curve must not be empty when errors exist"
    assert [r["threshold"] for r in curve] == sorted(r["threshold"] for r in curve)
    for row in curve:
        assert 0.0 <= row["precision"] <= 1.0
        assert 0.0 <= row["recall"] <= 1.0
        assert 0.0 < row["flagged_fraction"] <= 1.0


def test_the_lowest_threshold_flags_everything_and_catches_every_error() -> None:
    from activevision.restoration.consistency import precision_recall_curve

    score = np.array([0.1, 0.4, 0.7, 0.9])
    error = np.array([0, 1, 0, 1])
    curve = precision_recall_curve(score, error)
    assert curve[0]["recall"] == 1.0
    assert curve[0]["flagged_fraction"] == 1.0


def test_a_perfect_score_reaches_recall_one_at_full_precision() -> None:
    from activevision.restoration.consistency import precision_recall_curve

    score = np.array([0.1, 0.2, 0.8, 0.9])
    error = np.array([0, 0, 1, 1])
    curve = precision_recall_curve(score, error)
    assert any(r["precision"] == 1.0 and r["recall"] == 1.0 for r in curve)


def test_no_errors_yields_an_empty_curve() -> None:
    """Precision and recall are undefined, which is not the same as zero."""
    from activevision.restoration.consistency import precision_recall_curve

    assert precision_recall_curve(np.array([0.1, 0.9]), np.array([0, 0])) == []


def test_curve_rejects_mismatched_shapes() -> None:
    from activevision.restoration.consistency import precision_recall_curve

    with pytest.raises(ValueError, match="shape mismatch"):
        precision_recall_curve(np.array([0.1, 0.2]), np.array([0, 1, 1]))
