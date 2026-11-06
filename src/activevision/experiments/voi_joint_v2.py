"""VisA joint policy v2: certification-aware selection on development sources only.

Spec: docs/superpowers/specs/2026-10-26-visa-joint-v2-design.md. This module
fits and freezes; it never reads calibration or confirmation outcomes and has
no collect/calibrate stage. Selection scores are not certification.
"""

import argparse
from dataclasses import asdict
import itertools
import json
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold, KFold

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.decision.eb_risk import eb_upper, sample_eb_upper
from activevision.decision.joint_policy_v2 import PenalisedJointPolicy, select_penalised_actions
from activevision.decision.kl_risk import kl_upper
from activevision.decision.model import TARGET_COLUMN
from activevision.decision.ranking import RankerConfig, _regressor, engineer_transfer_features, fit_utility
from activevision.decision.readiness_v5 import validate_outcomes
from activevision.experiments.voi_active_harm import policy_metrics


DESIGN_PATH = Path(__file__).resolve().parents[3] / "configs" / "voi_joint_v2.json"
FROZEN_TARGETS = {"active_harm_limit": .1, "max_policy_harm": .1, "delta_active": .025,
    "delta_policy": .025, "minimum_gain": .01, "no_refit": True, "no_threshold_search": True}


def load_design(path=DESIGN_PATH):
    design = json.loads(Path(path).read_text())
    certificate = design["certificate"]
    if (any(certificate.get(key) != value for key, value in FROZEN_TARGETS.items())
            or design["n_plan"] != 1500 or design["minimum_pass_probability"] < .8
            or design["minimum_guard_pass_probability"] < .6 or design["bootstrap_draws"] < 1000
            or design["calibration_outcomes_permitted"] is not False
            or design["confirmation_permitted"] is not False):
        raise ValueError("v2 certificate and progression targets must not be relaxed")
    if design["development_folds"] < 2 or design["guard_folds"] < 2:
        raise ValueError("grouped selection needs at least two folds")
    if design["n_plan"] not in design["projection_sizes"]:
        raise ValueError("n_plan must be one of the projection sizes")
    grid = (design["utility_margins"], design["predicted_harm_caps"], design["harm_penalties"],
            design["action_sets"])
    if not all(grid):
        raise ValueError("empty selection grid axis")
    return design


def implementation_hashes():
    from activevision.decision import eb_risk, joint_policy_v2, kl_risk, model, ranking, ranking_safety, readiness_v5
    from activevision.experiments import visa_experiment, voi_active_harm, voi_joint_lifecycle
    return {Path(module.__file__).name: sha256_file(Path(module.__file__))
            for module in (eb_risk, joint_policy_v2, kl_risk, model, ranking, ranking_safety, readiness_v5,
                           visa_experiment, voi_active_harm, voi_joint_lifecycle)} | {
                "voi_joint_v2.py": sha256_file(Path(__file__))}


def oof_predictions(development, config, folds):
    """Grouped out-of-fold utility scores and harm predictions."""
    if set(development.protocol_split) != {"development"}:
        raise ValueError("v2 selection accepts development only")
    validate_outcomes(development)
    scores, harms = np.zeros(len(development)), np.zeros(len(development))
    for fold, (train, val) in enumerate(GroupKFold(folds).split(development, groups=development.sample_id)):
        training, validation = development.iloc[train], development.iloc[val]
        if set(training.sample_id) & set(validation.sample_id):
            raise ValueError("source leakage across development folds")
        features = engineer_transfer_features(validation)
        scores[val] = fit_utility(training, config, 20260901 + fold).predict(features)
        harm = _regressor(config, 20261901 + fold).fit(
            engineer_transfer_features(training), training.harmful_probability)
        harms[val] = np.clip(harm.predict(features), 0, 1)
    return scores, harms


def source_outcomes(selected, baseline):
    """Per-source harm h, action rate a and paired gain g; sorted for reproducible draws."""
    source = selected.assign(acted=(selected.action_kind != "STOP").astype(float)).groupby("sample_id").agg(
        u=(TARGET_COLUMN, "mean"), h=("harmful_probability", "mean"), a=("acted", "mean"))
    if set(source.index) != set(baseline.index):
        raise ValueError("every source needs a paired STOP baseline")
    source["g"] = source.u - baseline.reindex(source.index)
    return source[["h", "a", "g"]].sort_index()


def certify(sources, design):
    """Certificate A applied once to a fixed policy's source outcomes."""
    c = design["certificate"]
    tau = c["active_harm_limit"]
    z = sources.h - tau * sources.a
    z_upper = sample_eb_upper(z, delta=c["delta_active"], value_range=1 + tau)
    harm_upper = sample_eb_upper(sources.h, delta=c["delta_policy"], value_range=1.)
    gain = float(sources.g.mean())
    passed = z_upper < 0 and harm_upper <= c["max_policy_harm"] and gain >= c["minimum_gain"]
    # Secondary and non-gating: Chernoff-KL on Z rescaled from [-tau, 1] to [0, 1].
    rescaled = min(1., max(0., float((z.mean() + tau) / (1 + tau))))
    z_kl_upper = kl_upper(rescaled, len(sources), delta=c["delta_active"], policy_count=1) * (1 + tau) - tau
    return {"source_count": len(sources), "excess_active_harm": float(z.mean()),
            "excess_active_harm_upper_bound": z_upper, "excess_active_harm_kl_upper_bound": z_kl_upper,
            "policy_harm_upper_bound": harm_upper,
            "gain": gain, "passed": bool(passed)}


def pass_probability(sources, n, draws, design):
    """Fraction of size-n source bootstraps on which certificate A passes."""
    c = design["certificate"]
    tau = c["active_harm_limit"]
    h, g = sources.h.to_numpy(), sources.g.to_numpy()
    z = h - tau * sources.a.to_numpy()
    passed = 0
    for chunk in np.array_split(draws, max(1, len(draws) * n // 2_000_000)):
        zb, hb, gb = z[chunk], h[chunk], g[chunk]
        z_upper = eb_upper(zb.mean(1), zb.var(1, ddof=1), n, delta=c["delta_active"], value_range=1 + tau)
        h_upper = eb_upper(hb.mean(1), hb.var(1, ddof=1), n, delta=c["delta_policy"], value_range=1.)
        passed += int(((z_upper < 0) & (h_upper <= c["max_policy_harm"])
                       & (gb.mean(1) >= c["minimum_gain"])).sum())
    return passed / len(draws)


def cells(design):
    for margin, cap, penalty, (name, kinds) in itertools.product(
            design["utility_margins"], design["predicted_harm_caps"], design["harm_penalties"],
            design["action_sets"].items()):
        yield {"margin": margin, "harm_cap": cap, "penalty": penalty, "action_set": name,
               "action_kinds": None if kinds is None else list(kinds)}


def choose(candidates, minimum_probability):
    eligible = [c for c in candidates if c["action_rate"] > 0 and c["pass_probability"] >= minimum_probability]
    return max(eligible, key=lambda c: (c["gain"], -c["active_source_weighted_harm"], c["margin"])) if eligible else None


def evaluate_cells(development, scores, harms, design):
    baseline = development[development.action_kind == "STOP"].groupby("sample_id")[TARGET_COLUMN].mean()
    rng = np.random.default_rng(design["bootstrap_seed"])
    count = baseline.size
    draws = {n: rng.integers(0, count, (design["bootstrap_draws"], n)) for n in design["projection_sizes"]}
    candidates, outcomes = [], []
    for cell in cells(design):
        selected = select_penalised_actions(development, scores, harms, cell["margin"], cell["harm_cap"],
            cell["penalty"], cell["action_kinds"])
        sources = source_outcomes(selected, baseline)
        # Common random numbers: every cell is scored on the same bootstrap indices.
        projected = {str(n): pass_probability(sources, n, draws[n], design) for n in design["projection_sizes"]}
        n80 = min((int(n) for n, p in projected.items() if p >= design["minimum_pass_probability"]), default=None)
        candidates.append({**cell, **policy_metrics(selected, baseline),
            "excess_active_harm": float((sources.h - design["certificate"]["active_harm_limit"] * sources.a).mean()),
            # Descriptive on reused development sources; never gates selection.
            "development_certificate": certify(sources, design),
            "pass_probability": projected[str(design["n_plan"])], "projected_pass_probability": projected,
            "n80": n80})
        outcomes.append(sources)
    return candidates, outcomes


def selection_guard(candidates, outcomes, design):
    """Nest the grid choice only: outer folds over sources reuse the out-of-fold scores."""
    sources = outcomes[0].index.to_numpy()
    rng = np.random.default_rng(design["bootstrap_seed"] + 1)
    n, draws, minimum = design["n_plan"], design["bootstrap_draws"], design["minimum_pass_probability"]
    folds = []
    for fold, (inner, held) in enumerate(KFold(design["guard_folds"], shuffle=True,
            random_state=design["bootstrap_seed"]).split(sources)):
        inner_draws = rng.integers(0, len(inner), (draws, n))
        held_draws = rng.integers(0, len(held), (draws, n))
        inner_candidates = []
        for candidate, outcome in zip(candidates, outcomes):
            part = outcome.iloc[inner]
            rate = float(part.a.mean())
            inner_candidates.append({**candidate, "gain": float(part.g.mean()), "action_rate": rate,
                "active_source_weighted_harm": float(part.h.mean() / rate) if rate else None,
                "pass_probability": pass_probability(part, n, inner_draws, design)})
        chosen = choose(inner_candidates, minimum)
        if chosen is None:
            folds.append({"fold": fold, "chosen": None, "held_out_pass_probability": 0.})
            continue
        index = inner_candidates.index(chosen)
        folds.append({"fold": fold, "chosen": {k: chosen[k] for k in
                ("margin", "harm_cap", "penalty", "action_set")},
            "held_out_pass_probability": pass_probability(outcomes[index].iloc[held], n, held_draws, design)})
    held_out = [f["held_out_pass_probability"] for f in folds]
    mean = float(np.mean(held_out))
    # The pre-registered rule stays on the mean; the spread is reported so it cannot hide.
    return {"folds": folds, "mean_held_out_pass_probability": mean,
            "minimum_held_out_pass_probability": float(min(held_out)),
            "folds_at_minimum_pass_probability": sum(p >= minimum for p in held_out),
            "passed": mean >= design["minimum_guard_pass_probability"],
            "interpretation": "nests grid selection over fixed out-of-fold predictions; heads are not refit"}


def screen(development, config, design):
    for kinds in design["action_sets"].values():
        if kinds is not None and not set(kinds) <= set(development.action_kind):
            raise ValueError("action set names a kind absent from development")
    scores, harms = oof_predictions(development, config, design["development_folds"])
    candidates, outcomes = evaluate_cells(development, scores, harms, design)
    guard = selection_guard(candidates, outcomes, design)
    best = choose(candidates, design["minimum_pass_probability"])
    if best is not None:
        guard["folds_choosing_final_cell"] = sum(f["chosen"] is not None
            and all(f["chosen"][key] == best[key] for key in f["chosen"]) for f in guard.get("folds", []))
    chosen = best if best is not None and guard["passed"] else None
    return {"status": "DEVELOPMENT_CANDIDATE" if chosen else "DEVELOPMENT_NO_GO", "chosen": chosen,
        "best_without_guard": best, "guard": guard, "candidates": candidates,
        "interpretation": "model-selection scores only; not independent performance or risk certification",
        "calibration_outcomes_used": 0, "confirmation_rows_used": 0, "test_rows_used": 0,
        "ppo_authorized": False, "deployment_authorized": False}


def development_ledger(plan_path):
    from activevision.experiments.voi_joint_lifecycle import verified_ledger
    return verified_ledger(plan_path, "development")


def freeze(plan_path, output, design_path=DESIGN_PATH):
    if output.exists():
        raise FileExistsError("use a new versioned output directory")
    design = load_design(design_path)
    plan, development, ledger = development_ledger(plan_path)
    if set(development.protocol_split) != {"development"}:
        raise ValueError("v2 freeze accepts development only")
    config = RankerConfig(**design["ranker"])
    output.mkdir(parents=True)
    contract = {"schema": "visa_joint_v2", "plan_path": str(Path(plan_path).resolve()),
        "plan_sha256": sha256_file(plan_path), "development_path": str(Path(ledger).resolve()),
        "development_sha256": sha256_file(ledger), "design": design,
        "design_path": str(Path(design_path).resolve()), "design_sha256": sha256_file(design_path),
        "ranker": asdict(config),
        "certificate": design["certificate"], "n_plan": design["n_plan"],
        "training_groups": sorted(development.sample_id.unique()),
        "hardware_profiles": sorted(development.hardware_profile.unique()),
        "scikit_learn_version": version("scikit-learn"),
        "implementation_hashes": implementation_hashes(), "calibration_outcomes_used": 0,
        "confirmation_rows_used": 0, "confirmation_authorized": False, "ppo_authorized": False,
        "deployment_authorized": False}
    atomic_write_json(output / "contract.json", contract)
    selection = screen(development, config, design)
    atomic_write_json(output / "selection.json", selection)
    if selection["chosen"] is None:
        atomic_write_json(output / "audit.json", {"status": "DEVELOPMENT_NO_GO", "model_exported": False,
            "calibration_outcomes_used": 0, "confirmation_rows_used": 0})
        return "DEVELOPMENT_NO_GO"
    chosen = selection["chosen"]
    estimator = PenalisedJointPolicy(config, chosen["margin"], chosen["harm_cap"], chosen["penalty"],
        chosen["action_kinds"]).fit(development)
    joblib.dump(estimator, output / "model.joblib")
    atomic_write_json(output / "audit.json", {"status": "DEVELOPMENT_POLICY_FROZEN",
        "model_sha256": sha256_file(output / "model.joblib"), "contract_sha256": sha256_file(output / "contract.json"),
        "selection_sha256": sha256_file(output / "selection.json"), "calibration_outcomes_used": 0,
        "confirmation_rows_used": 0, "deployment_authorized": False})
    return "DEVELOPMENT_POLICY_FROZEN"


def load_frozen(directory):
    audit = json.loads((directory / "audit.json").read_text())
    if audit.get("status") != "DEVELOPMENT_POLICY_FROZEN":
        raise ValueError("development policy did not pass selection")
    for name in ("model", "contract", "selection"):
        suffix = ".joblib" if name == "model" else ".json"
        if sha256_file(directory / (name + suffix)) != audit[name + "_sha256"]:
            raise ValueError("frozen bundle hash mismatch")
    contract = json.loads((directory / "contract.json").read_text())
    if (contract["scikit_learn_version"] != version("scikit-learn")
            or contract["implementation_hashes"] != implementation_hashes()):
        raise ValueError("frozen rule/implementation mismatch")
    for name in ("plan", "development", "design"):
        if sha256_file(Path(contract[name + "_path"])) != contract[name + "_sha256"]:
            raise ValueError("frozen input hash mismatch")
    if contract["certificate"] != load_design(contract["design_path"])["certificate"]:
        raise ValueError("frozen rule/implementation mismatch")
    model = joblib.load(directory / "model.joblib")
    chosen = json.loads((directory / "selection.json").read_text())["chosen"]
    kinds = None if chosen is None or chosen["action_kinds"] is None else tuple(chosen["action_kinds"])
    if (not isinstance(model, PenalisedJointPolicy) or chosen is None
            or (model.margin, model.harm_cap, model.penalty, model.action_kinds)
            != (chosen["margin"], chosen["harm_cap"], chosen["penalty"], kinds)
            or model.utility_model is None or model.harm_bound is None
            or asdict(model.config) != contract["ranker"]
            or model.harm_bound.training_groups != frozenset(contract["training_groups"])
            or model.harm_threshold is not None or model.harm_bound.correction is not None):
        raise ValueError("frozen decision rule mismatch")
    return model, contract, audit


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    f = sub.add_parser("fit-freeze")
    f.add_argument("--plan", type=Path, required=True)
    f.add_argument("--output", type=Path, required=True)
    f.add_argument("--design", type=Path, default=DESIGN_PATH)
    f.add_argument("--authorize-training", action="store_true")
    args = p.parse_args(argv)
    if not args.authorize_training:
        p.error("fitting requires --authorize-training")
    print(freeze(args.plan, args.output, args.design), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
