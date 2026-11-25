"""Exploration for a third MPDD design, report-only: is there any path past the frozen v5 gate on MPDD?

The gate needs restoration (three of its eleven checks) and a gain of at least 0.01 over STOP in every category fold.
This script bounds what any design built on MPDD g5's looks could reach, from MPDD g5's validation and development
ledgers only. Shifts are fitted on validation and all development states, so every number is optimistic:

1. STOP's 128 px look by category and capture condition, and the outcome of the same source's clean capture. A
   restorer cannot do better on average than turning a degraded capture back into its clean one, so the clean
   outcome bounds any restorer, including an MPDD-trained one.
2. A restorer that gives the clean outcome on a fraction f of the captures it touches, priced like g5's learned
   restorer (task2) or like unsharp masking, with the gate paid on every capture.
3. The same restorer on simulated hold-outs of MPDD's hold-out size per category and label, with Bernoulli
   outcomes: how often all six category folds reach 0.01.
4. Its harm reduction against g5's ungated menu.
5. The protocol's exact review threshold fitted on one half of the development sources and scored on the other, for
   STOP's look and for the best case in which every capture behaves like its clean one.
6. Every action on g5's menu by category and condition, and the most optimistic table: chosen per category and per
   true condition (category identity is not permitted by the protocol) on the same states it is scored on.

Never opens the calibration or hold-out pools; only m1's pool counts give the hold-out sizes. Writes
artifacts/exploration/mpdd_third_design_bounds.json.

Usage, with the working directory at the main checkout (where outputs/mpdd_g5 lives) and this repository's src on
the path: py -3.14 -I scripts/exploration/mpdd_third/bounds.py
"""
import json

import numpy as np

from activevision.decision.protocol import load_voi_protocol
from activevision.decision.selective_exact import evaluate_threshold, fit_exact_selective_threshold
from activevision.experiments import cad3_g3 as g3
from activevision.experiments import cad3_g5 as g5
from activevision.experiments import mpdd_g5 as m

OUT = m.ROOT / "artifacts/exploration/mpdd_third_design_bounds.json"
AXES = ("clean", "blur", "lowlight")
FRACTIONS = (1., .75, .5, .25)
DRAWS = 4000
SEED = 20261125
BAR = load_voi_protocol(m.ROOT / "configs/voi_protocol_v5.yaml").go_no_go.min_gain_over_stop  # 0.01, per fold too


def load():
    plan_path = m.OUTPUT / "plan.json"
    _, _, validation = m._ready(plan_path, "validation")
    _, _, development = m._ready(plan_path, "development")
    audit = m._audit(m.OUTPUT)
    mix, costs = float(audit["holdout_mix"]), m.prices(m.OUTPUT)
    maps, fusion = m.fit_shifts([validation, development], mix)
    holdout = {c: [int(v) for v in audit["holdout_counts"][c]] for c in m.CATEGORIES}  # (normal, anomalous)
    return g5.prepare(development, maps, fusion), costs, holdout


def clean_pairs(w):
    look = f"none@{g3.LOOK}"
    clean = w[w.axis == "clean"].set_index("source_sha256")
    return (w.source_sha256.map(clean[f"{look}|correct"]).to_numpy(int),
            w.source_sha256.map(clean[f"{look}|conf"]).to_numpy(float))


def by_category(w, stop, paired):
    out = {}
    pred = w[f"none@{g3.LOOK}|pred"].to_numpy(int)
    for c in m.CATEGORIES:
        k = (w.category == c).to_numpy()
        row = {"stop_calls_anomalous": float(pred[k].mean()), "anomalous_share": float(w.label.to_numpy()[k].mean())}
        for axis in AXES:
            a = k & (w.axis == axis).to_numpy()
            row[axis] = {"states": int(a.sum()), "stop": float(stop[a].mean()), "clean_pair": float(paired[a].mean()),
                         "fixable": int(((stop == 0) & (paired == 1))[a].sum()),
                         "breakable": int(((stop == 1) & (paired == 0))[a].sum())}
        out[c] = row
    return out


def restorer(w, stop, paired, costs, prices):
    """Expected utility of a restorer giving the clean outcome on a fraction f of the captures it touches."""
    gate, axis = costs["gate"], w.axis.to_numpy()
    out = {}
    for name, price in prices.items():
        out[name] = {"price_units": float(price)}
        for scope, touched in (("blur_and_lowlight", axis != "clean"), ("lowlight", axis == "lowlight")):
            rows = {}
            for f in FRACTIONS:
                u = np.where(touched, f * (paired - stop) - g5.COST_WEIGHT * price, 0.) - g5.COST_WEIGHT * gate
                rows[str(f)] = {"overall": float(u.mean()),
                                "by_category": {c: float(u[(w.category == c).to_numpy()].mean()) for c in m.CATEGORIES}}
            out[name][scope] = rows
    return out


def simulate(w, stop, paired, costs, holdout, f, price):
    """Simulated hold-outs: sources resampled per category and label at the hold-out's sizes; each fixable or
    breakable low-light capture takes its clean outcome with probability f."""
    rng = np.random.default_rng(SEED)
    touched = (w.axis == "lowlight").to_numpy()
    frame = w.assign(fix=((stop == 0) & (paired == 1) & touched).astype(int),
                     brk=((stop == 1) & (paired == 0) & touched).astype(int), rest=touched.astype(int), n=1)
    per = frame.groupby(["source_sha256", "category", "label"], as_index=False)[["fix", "brk", "rest", "n"]].sum()
    pools = {(c, y): per[(per.category == c) & (per.label == y)] for c in m.CATEGORIES for y in (0, 1)}
    folds = {c: np.zeros(DRAWS) for c in m.CATEGORIES}
    overall = np.zeros(DRAWS)
    for d in range(DRAWS):
        total_u = total_n = 0.
        for c in m.CATEGORIES:
            u = n = 0.
            for y, size in zip((0, 1), holdout[c]):
                pick = pools[(c, y)].iloc[rng.integers(0, len(pools[(c, y)]), size)]
                u += (rng.binomial(pick.fix.to_numpy(), f).sum() - rng.binomial(pick.brk.to_numpy(), f).sum()
                      - g5.COST_WEIGHT * (price * pick.rest.sum() + costs["gate"] * pick.n.sum()))
                n += pick.n.sum()
            folds[c][d] = u / n
            total_u, total_n = total_u + u, total_n + n
        overall[d] = total_u / total_n
    all_six = np.all(np.stack([folds[c] >= BAR for c in m.CATEGORIES]), axis=0)
    return {"f": f, "price_units": float(price), "draws": DRAWS, "seed": SEED,
            "p_all_six_folds": float(all_six.mean()), "p_overall_at_bar": float((overall >= BAR).mean()),
            "overall_mean": float(overall.mean()),
            "fold_p_at_bar": {c: float((v >= BAR).mean()) for c, v in folds.items()},
            "fold_mean": {c: float(v.mean()) for c, v in folds.items()}}


def harm_reduction(w, stop, paired):
    look = g3.LOOK
    baseline = float(np.concatenate([(stop == 1) & (w[f"{r}@{look}|correct"].to_numpy(int) == 0)
                                     for r in g5.RESTORATIONS[1:]]).mean())
    lowlight = (w.axis == "lowlight").to_numpy()
    out = {"menu_baseline_harmful_rate": baseline}
    for f in (1., .5):
        selected = float((f * ((stop == 1) & (paired == 0)))[lowlight].mean())
        out[str(f)] = {"selected_harmful_rate": selected, "harm_reduction": 1 - selected / baseline}
    return out


def deployment(w, correct, conf):
    first = w.source_sha256.map(m.g2.half).to_numpy()
    halves = []
    for fitted in (first, ~first):
        threshold, _ = fit_exact_selective_threshold(correct[fitted], 1 - conf[fitted], target_risk=m.REVIEW_TARGET,
                                                     delta=m.g1.DELTA)
        if threshold is None:
            halves.append({"supported": False, "fit_states": int(fitted.sum())})
            continue
        halves.append({"supported": True, "fit_states": int(fitted.sum()),
                       **evaluate_threshold(threshold, correct[~fitted], 1 - conf[~fitted])})
    return {"accuracy": float(correct.mean()), "halves": halves}


def menu(w, costs):
    out = {}
    for c in m.CATEGORIES:
        row, total, n = {}, 0., 0
        for axis in AXES:
            part = w[((w.category == c) & (w.axis == axis)).to_numpy()]
            accuracy = {f"{r}@{s}": float(part[f"{r}@{s}|correct"].mean()) for r in g5.RESTORATIONS for s in g3.SIZES}
            value, choice = max(((float(g5.outcomes(part, r, mode, tau, costs).utility.mean()), (r, mode, tau))
                                 for r, mode, tau in g5.candidates()), key=lambda t: t[0])
            row[axis] = {"accuracy": accuracy, "best_utility_before_gate": value, "best_choice": list(choice)}
            total, n = total + value * len(part), n + len(part)
        row["ceiling_after_gate"] = total / n - g5.COST_WEIGHT * costs["gate"]
        row["oracle_gain"] = float(g5.oracle_utility(w[(w.category == c).to_numpy()], costs).mean())
        out[c] = row
    return out


def main():
    w, costs, holdout = load()
    look = f"none@{g3.LOOK}"
    stop, conf = w[f"{look}|correct"].to_numpy(int), w[f"{look}|conf"].to_numpy(float)
    paired, paired_conf = clean_pairs(w)
    degraded = (w.axis != "clean").to_numpy()
    prices = {"task2": costs["restoration"][f"task2@{g3.LOOK}"],
              "unsharp": costs["restoration"][f"classical:unsharp@{g3.LOOK}"]}
    record = {
        "scope": "exploration on MPDD g5's validation and development ledgers; report-only, fits nothing that is kept; "
                 "shifts fitted in sample on validation and all development states",
        "states": int(len(w)), "sources": int(w.source_sha256.nunique()), "holdout_counts": holdout,
        "costs": {"gate": float(costs["gate"]), **{k: float(v) for k, v in prices.items()},
                  "second_pass": float(costs["second_pass"]), "cost_weight": g5.COST_WEIGHT},
        "stop_by_category": by_category(w, stop, paired),
        "clean_pair_restorer": restorer(w, stop, paired, costs, prices),
        "simulated_holdouts_lowlight": [simulate(w, stop, paired, costs, holdout, f, prices["task2"])
                                        for f in (1., .75, .5)]
        + [simulate(w, stop, paired, costs, holdout, 1., prices["unsharp"])],
        "harm_reduction_lowlight": harm_reduction(w, stop, paired),
        "deployment": {"stop_look": deployment(w, stop, conf),
                       "every_capture_as_its_clean_one": deployment(w, np.where(degraded, paired, stop),
                                                                    np.where(degraded, paired_conf, conf))},
        "menu_by_category": menu(w, costs),
        "oracle_gain_all": float(g5.oracle_utility(w, costs).mean()),
    }
    OUT.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: record[k] for k in ("states", "sources", "oracle_gain_all")}, indent=1))


if __name__ == "__main__":
    main()
