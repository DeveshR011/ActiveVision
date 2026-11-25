"""Exploration for an MVTec r2 draft, report-only: could any restore-first design on r1's ten MVTec categories pass the
frozen v5 gate's eleven checks on r1's 300 unread hold-out sources?

Reads r1's development ledger only (600 sources, 6,600 states, scored on 2026-11-07 by r1's frozen runner) and the
MVTec tier prices. Never opens r1's hold-out manifest, labels, record or images, and no calibration pool exists for
these categories. The ledger's sha256 must equal the one r1's development record binds.

Restoration is priced restore-first (`decision/restore_first.py`): the restored view replaces the first view, so a
classical restoration costs its tier price 0.1568 and no second pass. Each policy is reported with no gate price and
with 3CAD's measured recogniser price, 0.074, charged on every state.

Policies, all category-free:
- `gate`: r1's image-statistics gate as `restore_first.py` fits it (utility regressor and harm classifier per
  restoration), at lambda 0 to 3. Out of fold over sources, and leave-one-category-out (fitted on the other nine).
- `table`: g3's per-axis rule with the true axis (an optimistic, perfect recogniser): per axis, the action with the
  best trimmed mean of per-category mean utility. Leave-one-category-out.
- `ceiling_category`: each category's own best action per axis, in sample. Category-aware, so no policy may use it;
  it bounds every per-axis table from above.
- `oracle`: per state, the hindsight best action. Bounds every restore-first policy.

The forecast is a source bootstrap at the hold-out's composition, 22 normal and 8 anomalous sources per category,
drawn from development's 40 and 20. It treats the development estimates as the truth, so it is optimistic.

Usage: py -3.14 -I scripts/exploration/mvtec_r2/development_bounds.py <outputs root> <out.json>
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from activevision.decision import restore_first as rf  # noqa: E402
from activevision.decision.selective_exact import evaluate_threshold, fit_exact_selective_threshold  # noqa: E402

R1_LEDGER_SHA256 = "03ffd15aeb5bb3f2d86aa080a325d232eca6d69209bbb94a25bcbfcefa7054e0"
ACTIONS = ("stop", "classical:clahe", "classical:unsharp", "classical:bilateral", "classical:default", "esrgan")
MENU = ACTIONS[1:]
COST_WEIGHT = .05
GATE_PRICES = (0.0, 0.074)
HOLDOUT_NORMALS, HOLDOUT_ANOMALIES = 22, 8
MIX = HOLDOUT_ANOMALIES / (HOLDOUT_NORMALS + HOLDOUT_ANOMALIES)
FOLD_FLOOR = .01
DRAWS, SEED = 4000, 20261125
POPULATIONS = {"r1_eleven_conditions": None, "clean_blur_lowlight": ("clean", "blur", "lowlight")}
TARGET_RISK, DELTA, DEV_COVERAGE, DEV_RISK = .10, .05, .55, .09


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(outputs):
    path = outputs / "restoration_r1" / "development_ledger.csv"
    if sha256(path) != R1_LEDGER_SHA256:
        raise ValueError("not the development ledger r1's record binds")
    rows = pd.read_csv(path)
    if set(rows.protocol_split) != {"development"} or set(rows.action_key) != set(ACTIONS):
        raise ValueError("unexpected ledger contents")
    per_source = rows.drop_duplicates("source_sha256")
    counts = per_source.groupby(["category", "label"]).size().unstack()
    if len(per_source) != 600 or not ((counts[0] == 40) & (counts[1] == 20)).all():
        raise ValueError("development is 40 normal and 20 anomalous sources per category")
    tiers = json.loads((outputs / "mvtec" / "tier_costs.json").read_text())["tier_costs"]
    prices = rf.restore_first_prices(tiers, ACTIONS)
    return rf.reprice(rows, prices, COST_WEIGHT), prices


def reweighted(values, labels, share=MIX):
    values, labels = np.asarray(values, float), np.asarray(labels, int)
    return float(share * values[labels == 1].mean() + (1 - share) * values[labels == 0].mean())


def baseline_harm(rows):
    return float(rows[rows.action_key.isin(MENU)].harmful.mean())


def metrics(selected, rows, gate_price):
    """The gate's inspection and research checks, on one selected action per state."""
    u = selected.expected_utility.to_numpy(float) - COST_WEIGHT * gate_price
    restored = selected.action_key.to_numpy() != "stop"
    harmful, helpful = selected.harmful.to_numpy(int), selected.helpful.to_numpy(int)
    oracle = rows.groupby("state_id").expected_utility.max().reindex(selected.state_id).to_numpy(float)
    base = baseline_harm(rows[rows.state_id.isin(selected.state_id)])
    sel_harm = float(harmful[restored].mean()) if restored.any() else 0.0
    return {"gain_over_stop_natural": float(u.mean()), "gain_over_stop_at_holdout_mix": reweighted(u, selected.label),
            "harmful_action_rate": float(harmful.mean()),
            "harm_at_half_anomalous": reweighted(harmful, selected.label, .5),
            "restoration_rate": float(restored.mean()),
            "min_restorations_per_category": int(pd.Series(restored).groupby(selected.category.to_numpy()).sum().min()),
            "restoration_harm_reduction": float(1 - sel_harm / base) if restored.any() else None,
            "selected_fixed_rate": float(helpful[restored].mean()) if restored.any() else None,
            "selected_broke_rate": sel_harm,
            "restoration_net_utility": float(u[restored].mean()) if restored.any() else None,
            "sequential_headroom": float(oracle.mean() - u.mean()),
            "accuracy": {"stop": float(selected.before_correct.mean()), "policy": float(selected.after_correct.mean())},
            "actions": {k: int(v) for k, v in selected.action_key.value_counts().items()}}


def per_category(selected, gate_price):
    u = selected.expected_utility.to_numpy(float) - COST_WEIGHT * gate_price
    out = {}
    for category, idx in selected.groupby("category").indices.items():
        out[category] = {"gain_natural": float(u[idx].mean()),
                         "gain_at_holdout_mix": reweighted(u[idx], selected.label.to_numpy()[idx])}
    return out


# --- policies ---------------------------------------------------------------------------------------------------------

def table_fit(rows):
    """g3's per-axis rule with the true axis: best trimmed mean over categories of per-category mean utility."""
    table = {}
    for axis, part in rows.groupby("axis"):
        best = None
        for action in ACTIONS:
            means = part[part.action_key == action].groupby("category").expected_utility.mean().to_numpy()
            means = np.sort(means)
            value = float(means[:-1].mean()) if len(means) > 1 else float(means.mean())
            if best is None or value > best[0] + 1e-12:
                best = (value, action)
        table[axis] = best[1]
    return table


def table_apply(table, rows):
    stop = rows[rows.action_key == "stop"]
    pick = stop.axis.map(table).fillna("stop")
    indexed = rows.set_index(["state_id", "action_key"])
    return indexed.loc[list(zip(stop.state_id, pick))].reset_index()


def ceiling_category(rows):
    """Each category's best action per axis, in sample on the same states."""
    frames = []
    for (category, axis), part in rows.groupby(["category", "axis"]):
        means = part.groupby("action_key").expected_utility.mean().reindex(ACTIONS)
        frames.append(part[part.action_key == means.idxmax()])
    return pd.concat(frames, ignore_index=True)


def oracle(rows):
    order = rows.sort_values(["state_id", "expected_utility"], ascending=[True, False])
    return order.drop_duplicates("state_id").reset_index(drop=True)


def loco_gate(rows):
    """Leave-one-category-out selections of the restore-first gate, at every lambda."""
    picks = {penalty: [] for penalty in rf.LAMBDAS}
    for category in sorted(set(rows.category)):
        models = rf.fit_models(rows[rows.category != category], seed=0)
        for penalty in rf.LAMBDAS:
            picks[penalty].append(rf.select(models, rows[rows.category == category], penalty))
    return {penalty: pd.concat(frames, ignore_index=True) for penalty, frames in picks.items()}


def loco_table(rows):
    frames, tables = [], {}
    for category in sorted(set(rows.category)):
        table = table_fit(rows[rows.category != category])
        tables[category] = table
        frames.append(table_apply(table, rows[rows.category == category]))
    return pd.concat(frames, ignore_index=True), tables


# --- forecast ---------------------------------------------------------------------------------------------------------

def source_sums(selected, rows, gate_price):
    """Per source: summed utility, states, restorations, harmful restorations, and the ungated baseline's harm."""
    s = selected.assign(u=selected.expected_utility - COST_WEIGHT * gate_price,
                        restored=(selected.action_key != "stop").astype(int))
    s = s.assign(harmed=s.harmful * s.restored)
    sums = s.groupby("source_sha256").agg(category=("category", "first"), label=("label", "first"), u=("u", "sum"),
                                          states=("u", "size"), restored=("restored", "sum"), harmed=("harmed", "sum"))
    base = rows[rows.action_key.isin(MENU) & rows.state_id.isin(selected.state_id)]
    b = base.groupby("source_sha256").agg(base_harm=("harmful", "sum"), base_n=("harmful", "size"))
    return sums.join(b)


def forecast(fold_selected, pooled_selected, rows, gate_price):
    """Bootstrap at the hold-out's composition: P(each fold >= 0.01), P(all ten), and jointly with the pooled checks."""
    rng = np.random.default_rng(SEED)
    folds = source_sums(fold_selected, rows, gate_price)
    pooled = source_sums(pooled_selected, rows, gate_price)
    categories = sorted(set(folds.category))
    fold_gain = np.zeros((DRAWS, len(categories)))
    tot = np.zeros((DRAWS, 6))  # u, states, restored, harmed, base_harm, base_n
    for j, category in enumerate(categories):
        for label, k in ((0, HOLDOUT_NORMALS), (1, HOLDOUT_ANOMALIES)):
            ids = folds.index[(folds.category == category) & (folds.label == label)]
            draw = rng.integers(0, len(ids), size=(DRAWS, k))
            f = folds.loc[ids]
            p = pooled.loc[ids]
            fold_gain[:, j] += f.u.to_numpy()[draw].sum(1)
            for col, name in enumerate(("u", "states", "restored", "harmed", "base_harm", "base_n")):
                tot[:, col] += p[name].to_numpy(float)[draw].sum(1)
        n_states = folds[folds.category == category].states.iloc[0] * (HOLDOUT_NORMALS + HOLDOUT_ANOMALIES)
        fold_gain[:, j] /= n_states
    gain = tot[:, 0] / tot[:, 1]
    harm_reduction = 1 - (tot[:, 3] / np.maximum(tot[:, 2], 1)) / (tot[:, 4] / tot[:, 5])
    all_folds = (fold_gain >= FOLD_FLOOR).all(1)
    pooled_ok = (gain >= .01) & (harm_reduction >= .25)
    return {"p_each_fold": {c: float((fold_gain[:, j] >= FOLD_FLOOR).mean()) for j, c in enumerate(categories)},
            "fold_interval_95": {c: [float(np.quantile(fold_gain[:, j], .025)), float(np.quantile(fold_gain[:, j], .975))]
                                 for j, c in enumerate(categories)},
            "fold_sd": {c: float(fold_gain[:, j].std()) for j, c in enumerate(categories)},
            "p_all_folds": float(all_folds.mean()),
            "p_gain_and_harm_reduction": float(pooled_ok.mean()),
            "p_all_folds_gain_and_harm_reduction": float((all_folds & pooled_ok).mean()),
            "expected_failing_folds": float((fold_gain < FOLD_FLOOR).sum(1).mean())}


# --- deployment -------------------------------------------------------------------------------------------------------

def half(source_sha256):
    return int(hashlib.sha256(f"mvtec_r2:half:{source_sha256}".encode()).hexdigest()[0], 16) < 8


def deployment(selected):
    """g2's feasibility check at target 0.10: fit the exact review threshold on one half, score the other."""
    correct = selected.after_correct.to_numpy(int)
    prob = selected.after_prob.to_numpy(float)
    risk = 1 - np.maximum(prob, 1 - prob)
    first = selected.source_sha256.map(half).to_numpy()
    halves = []
    for fitted in (first, ~first):
        threshold, _ = fit_exact_selective_threshold(correct[fitted], risk[fitted], target_risk=TARGET_RISK, delta=DELTA)
        if threshold is None:
            halves.append({"supported": False, "fit_states": int(fitted.sum())})
            continue
        halves.append({"supported": True, "threshold": threshold.threshold, "fit_coverage": threshold.coverage,
                       **evaluate_threshold(threshold, correct[~fitted], risk[~fitted])})
    passed = all(h["supported"] and h["evaluation_coverage"] >= DEV_COVERAGE
                 and h["evaluation_selective_risk"] <= DEV_RISK for h in halves)
    whole, _ = fit_exact_selective_threshold(correct, risk, target_risk=TARGET_RISK, delta=DELTA)
    in_sample = None
    if whole is not None:
        accepted = risk <= whole.threshold
        cats = selected.category.to_numpy()
        in_sample = {"threshold": whole.threshold, "coverage": whole.coverage, "risk": whole.empirical_risk,
                     "per_category": {c: {"coverage": float(accepted[cats == c].mean()),
                                          "risk": float(1 - correct[(cats == c) & accepted].mean())
                                          if accepted[cats == c].any() else None}
                                      for c in sorted(set(cats))}}
    # The largest coverage at which the in-sample point risk stays at or below the target (no bound): a ceiling.
    order = np.argsort(risk, kind="stable")
    cumulative = np.cumsum(1 - correct[order]) / np.arange(1, len(order) + 1)
    ok = np.nonzero(cumulative <= TARGET_RISK)[0]
    labels = selected.label.to_numpy(int)
    confident = {}
    for share in (.1, .25, .5):
        top = order[:int(len(order) * share)]
        wrong = correct[top] == 0
        confident[str(share)] = {"error_rate": float(wrong.mean()), "errors": int(wrong.sum()),
                                 "errors_on_anomalous": int((wrong & (labels[top] == 1)).sum())}
    return {"halves": halves, "passed": bool(passed), "exact_bound_in_sample": in_sample,
            "point_risk_ceiling_coverage": float((ok.max() + 1) / len(order)) if len(ok) else 0.0,
            "most_confident_states": confident,
            "accuracy_by_label": {"normal": float(correct[labels == 0].mean()),
                                  "anomalous": float(correct[labels == 1].mean())}}


def stop_selected(rows):
    return rows[rows.action_key == "stop"].assign(after_prob=lambda d: d.before_prob).reset_index(drop=True)


# --- main -------------------------------------------------------------------------------------------------------------

def population(rows, axes):
    return rows if axes is None else rows[rows.axis.isin(axes)].reset_index(drop=True)


def describe(rows):
    stop = rows[rows.action_key == "stop"]
    by_cat = stop.groupby("category").before_correct.mean()
    by_axis = stop.groupby("axis").before_correct.mean()
    best_axis = {}
    for axis, part in rows.groupby("axis"):
        means = part.groupby("action_key").expected_utility.mean()
        best_axis[axis] = {"stop_accuracy": float(by_axis[axis]), "best_action": means.idxmax(),
                           "best_mean_utility": float(means.max())}
    return {"states": int(len(stop)), "stop_accuracy": float(stop.before_correct.mean()),
            "stop_accuracy_by_category": {k: float(v) for k, v in by_cat.items()}, "by_axis": best_axis}


def run_population(rows, gate_prices=GATE_PRICES):
    out = {"description": describe(rows)}
    oof = rf.out_of_fold(rows)
    loco = loco_gate(rows)
    t_sel, t_tables = loco_table(rows)
    ceiling = ceiling_category(rows)
    orc = oracle(rows)
    full_table = table_apply(table_fit(rows), rows)
    for g in gate_prices:
        key = f"gate_price_{g}"
        block = {"gate": {}, "table": {}}
        for penalty in rf.LAMBDAS:
            block["gate"][str(penalty)] = {
                "out_of_fold": metrics(oof[penalty], rows, g),
                "loco_per_category": per_category(loco[penalty], g),
                "forecast": forecast(loco[penalty], oof[penalty], rows, g)}
        block["table"] = {"in_sample": metrics(full_table, rows, g), "loco_per_category": per_category(t_sel, g),
                          "forecast": forecast(t_sel, full_table, rows, g)}
        block["ceiling_category_in_sample"] = {"pooled": metrics(ceiling, rows, g),
                                               "per_category": per_category(ceiling, g),
                                               "forecast": forecast(ceiling, ceiling, rows, g)}
        block["oracle_per_category"] = per_category(orc, 0.0)
        out[key] = block
    out["table_loco_choices"] = t_tables
    out["deployment"] = {"stop": deployment(stop_selected(rows)),
                         **{f"gate_lambda_{p}": deployment(oof[p]) for p in (1.0, 3.0)}}
    return out


def main(outputs, out_path):
    rows, prices = load(Path(outputs))
    record = {"schema": "mvtec_r2_development_bounds_v1", "report_only": True,
              "inputs": {"r1_development_ledger_sha256": R1_LEDGER_SHA256, "prices": prices,
                         "cost_weight": COST_WEIGHT, "gate_prices": list(GATE_PRICES)},
              "holdout_composition": {"normal": HOLDOUT_NORMALS, "anomalous": HOLDOUT_ANOMALIES, "mix": MIX},
              "bootstrap": {"draws": DRAWS, "seed": SEED, "fold_floor": FOLD_FLOOR},
              "populations": {}}
    for name, axes in POPULATIONS.items():
        record["populations"][name] = run_population(population(rows, axes))
    with open(out_path, "w", newline="\n") as handle:
        handle.write(json.dumps(record, indent=1, sort_keys=True) + "\n")
    for name, block in record["populations"].items():
        d = block["description"]
        print(f"== {name}: {d['states']} states, STOP accuracy {d['stop_accuracy']:.3f}")
        print("   STOP by category", {k: round(v, 3) for k, v in d["stop_accuracy_by_category"].items()})
        print("   best action by axis", {k: (v["best_action"], round(v["best_mean_utility"], 4)) for k, v in d["by_axis"].items()})
        for g in GATE_PRICES:
            b = block[f"gate_price_{g}"]
            print(f"   -- gate price {g}")
            for p, r in b["gate"].items():
                m, f = r["out_of_fold"], r["forecast"]
                print(f"   gate lambda {p}: oof gain@mix {m['gain_over_stop_at_holdout_mix']:.4f} harm {m['harmful_action_rate']:.3f}"
                      f" HR {m['restoration_harm_reduction']:.2f} rate {m['restoration_rate']:.2f} headroom {m['sequential_headroom']:.3f}"
                      f" | loco min {min(v['gain_natural'] for v in r['loco_per_category'].values()):.4f}"
                      f" | P(all folds) {f['p_all_folds']:.3f} joint {f['p_all_folds_gain_and_harm_reduction']:.3f}"
                      f" E[fail] {f['expected_failing_folds']:.2f}")
            t = b["table"]
            print(f"   table: in-sample gain@mix {t['in_sample']['gain_over_stop_at_holdout_mix']:.4f}"
                  f" | loco {({k: round(v['gain_natural'], 3) for k, v in t['loco_per_category'].items()})}"
                  f" | P(all folds) {t['forecast']['p_all_folds']:.3f}")
            c = b["ceiling_category_in_sample"]
            print(f"   ceiling: pooled gain@mix {c['pooled']['gain_over_stop_at_holdout_mix']:.4f}"
                  f" | per cat {({k: round(v['gain_natural'], 3) for k, v in c['per_category'].items()})}"
                  f" | P(all folds) {c['forecast']['p_all_folds']:.3f} E[fail] {c['forecast']['expected_failing_folds']:.2f}")
        print("   oracle per cat", {k: round(v["gain_natural"], 3) for k, v in block["gate_price_0.0"]["oracle_per_category"].items()})
        for k, v in block["deployment"].items():
            print("   deployment", k, "passed", v["passed"], "point-risk ceiling coverage", round(v["point_risk_ceiling_coverage"], 3),
                  [(h.get("evaluation_coverage"), h.get("evaluation_selective_risk")) for h in v["halves"]])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
