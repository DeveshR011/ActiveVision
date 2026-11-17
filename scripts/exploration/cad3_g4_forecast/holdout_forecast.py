"""Report-only forecast of g4's hold-out verdict from the calibration pool, which the sealed screen had already scored.
Uses the sealed policy, fold policies, cascade and review threshold as they are; refits nothing; reads no hold-out data.
Kept outside scripts/exploration/cad3_g4/ because the g4 seal hashes every script there.

Method: a predictive source bootstrap. Each draw resamples calibration sources per category and label at the size
whose variance is that of the calibration estimate plus the hold-out's own sampling (1 / n = 1 / calibration + 1 /
hold-out: 44 normal and 22 anomalous per category), then evaluates every gate check on the draw. It treats the
calibration pool as representative of the hold-out; g3's development numbers were not, so the forecast may still be
optimistic.

Run from the repository root: py -3.14 -I scripts/exploration/cad3_g4_forecast/holdout_forecast.py <out.json>
"""
import json
import sys

import numpy as np
import pandas as pd

from activevision.decision.selective import SelectiveThreshold
from activevision.experiments import cad3_g3 as g3
from activevision.experiments import cad3_g4 as g4

DRAWS, SEED = 4000, 20261109
CAL, HOLD = {0: 80, 1: 40}, {0: 100, 1: 50}  # per category, by label
EFFECTIVE = {y: int(round(1 / (1 / CAL[y] + 1 / HOLD[y]))) for y in (0, 1)}


def per_source(w, policy, cascade, folds, costs, threshold):
    applied, base = policy.apply(w, costs), cascade.apply(w, costs)
    fold = pd.concat([folds[c].apply(w[w.category == c], costs) for c in g4.CATEGORIES]).set_index("state_id") \
        .loc[w.state_id.to_numpy()].reset_index()
    stop, first = applied.stop_correct.to_numpy(int), applied.first_correct.to_numpy(int)
    restored = applied.restoration.to_numpy() != "none"
    candidate = sum(((stop == 1) & (w[f"{r}@{g3.LOOK}|correct"].to_numpy(int) == 0)).astype(int)
                    for r in g3.RESTORATIONS[1:])
    net = first - stop - g3.COST_WEIGHT * g3.price(costs, applied.restoration.to_numpy(), g3.LOOK)
    accepted = SelectiveThreshold(**threshold).accept(1 - applied.final_conf.to_numpy())
    frame = pd.DataFrame({
        "source": w.source_sha256.to_numpy(), "category": w.category.to_numpy(), "label": w.label.to_numpy(),
        "states": 1, "utility": applied.utility.to_numpy(), "cascade": base.utility.to_numpy(),
        "fold": fold.utility.to_numpy(), "harm": applied.harm.to_numpy(),
        "oracle": g3.oracle_utility(w, costs), "restored": restored.astype(int),
        "harmed": (restored & (stop == 1) & (first == 0)).astype(int),
        "helped": (restored & (stop == 0) & (first == 1)).astype(int), "net": np.where(restored, net, 0.),
        "candidate": candidate, "accepted": accepted.astype(int),
        "accepted_wrong": (accepted & (applied.final_correct.to_numpy(int) == 0)).astype(int)})
    return frame.groupby(["source", "category", "label"], as_index=False).sum()


def checks(s, rules):
    states = s.states.sum()
    by_category = s.groupby("category")
    folds = by_category.fold.sum() / by_category.states.sum()
    restored = s.restored.sum()
    baseline = s.candidate.sum() / (len(g3.RESTORATIONS[1:]) * states)
    selected = s.harmed.sum() / restored if restored else 0.
    gain, cascade = s.utility.sum() / states, s.cascade.sum() / states
    accepted = s.accepted.sum()
    risk = s.accepted_wrong.sum() / accepted if accepted else None
    return {"gain_over_stop": gain >= rules.min_gain_over_stop,
            "gain_over_cascade": gain - cascade >= rules.min_gain_over_cascade,
            "harmful_action_rate": s.harm.sum() / states <= rules.max_harmful_action_rate,
            "restoration_harm_reduction": (1 - selected / baseline if baseline > 0 else 0.)
                                          >= rules.min_restoration_harm_reduction,
            "restoration_state_coverage": restored / states >= rules.min_restoration_state_coverage,
            "restoration_states_per_category_profile": by_category.restored.sum().min()
                                                       >= rules.min_restoration_states_per_category_profile,
            "category_heldout_folds": bool((folds >= rules.min_gain_over_stop).all()),
            "sequential_oracle_headroom": (s.oracle.sum() - s.utility.sum()) / states
                                          >= rules.min_sequential_oracle_gain,
            "restoration_useful": bool(s.net.sum() > 0 and s.helped.sum() > s.harmed.sum()),
            "test_selective_risk": risk is not None and risk <= rules.max_test_selective_risk,
            "test_coverage": accepted / states >= rules.min_test_coverage}, folds, 1 - selected / baseline


def main(out):
    from activevision.decision.protocol import load_voi_protocol
    seal = g4.load_seal()
    policy, bundle, maps = g4.load_policy()
    rules = load_voi_protocol(g4.ROOT / g4.g1.PROTOCOL).go_no_go
    w = g3.recalibrated(pd.read_csv(g4.OUTPUT / "calibration_ledger.csv"), maps)
    s = per_source(w, bundle["policy"], bundle["cascade"], bundle["folds"], policy["costs"], seal["review_threshold"])
    point, point_folds, point_reduction = checks(s, rules)
    groups = {(c, y): part.index.to_numpy() for (c, y), part in s.groupby(["category", "label"])}
    rng = np.random.default_rng(SEED)
    passes, reductions, fold_draws = [], [], []
    for _ in range(DRAWS):
        index = np.concatenate([rng.choice(ix, EFFECTIVE[y]) for (c, y), ix in groups.items()])
        result, folds, reduction = checks(s.loc[index], rules)
        passes.append(result)
        reductions.append(reduction)
        fold_draws.append(folds.to_dict())
    passes = pd.DataFrame(passes)
    research = [c for c in passes if c not in ("test_selective_risk", "test_coverage")]
    folds = pd.DataFrame(fold_draws)
    record = {"pool": "calibration (840 sources, 2,520 states), report-only", "draws": DRAWS, "seed": SEED,
              "effective_sources_per_category": EFFECTIVE, "point_estimate_passes": {k: bool(v) for k, v in point.items()},
              "point_harm_reduction": float(point_reduction),
              "harm_reduction_interval_95": [float(np.quantile(reductions, .025)), float(np.quantile(reductions, .975))],
              "p_each_check": {k: float(v) for k, v in passes.mean().items()},
              "p_research_authorized": float(passes[research].all(axis=1).mean()),
              "p_research_and_deployment": float(passes.all(axis=1).mean()),
              "category_folds": {c: {"calibration": float(point_folds[c]),
                                     "interval_95": [float(folds[c].quantile(.025)), float(folds[c].quantile(.975))]}
                                 for c in g4.CATEGORIES},
              "method": __doc__.split("Method: ")[1].split("\n\nRun")[0].replace("\n", " ")}
    with open(out, "w", newline="\n") as handle:
        handle.write(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
