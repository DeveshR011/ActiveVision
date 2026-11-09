"""Assemble artifacts/exploration/g4_development_exploration.json from the exploration outputs in
outputs/exploration/g4/ (report-only; development, validation and training pools only).

Usage: py -3.14 -I scripts/exploration/cad3_g4/record.py <out.json>
"""
import json
import sys
from pathlib import Path

import pandas as pd

OUT = Path("outputs/exploration/g4")


def r4(x):
    if isinstance(x, dict):
        return {k: r4(v) for k, v in x.items()}
    if isinstance(x, list):
        return [r4(v) for v in x]
    return round(x, 4) if isinstance(x, float) else x


def rules(path):
    data = json.loads(path.read_text())
    rec = data["record"]
    keep = ("gain_over_stop", "gain_over_cascade_at_mix", "harm_at_half_anomalous", "restoration_rate",
            "restoration_harm_reduction", "min_restorations_per_category", "sequential_oracle_gain",
            "report_only_gain_over_best_fixed", "failed", "loco_gain_over_stop")
    return r4({**{k: rec[k] for k in keep}, "deployment_halves": [
        {k: h.get(k) for k in ("evaluation_coverage", "evaluation_selective_risk")} for h in rec["deployment_feasibility"]["halves"]],
        "table": data["table"], "fold_by_axis": data["fold_by_axis"], "bootstrap": data["bootstrap"],
        "axis_accuracy": data["axis_accuracy"], "gate_price": data["costs"]["gate"]})


def main(target):
    diagnose = json.loads((OUT / "diagnose.json").read_text())
    probe = pd.read_csv(OUT / "severity_probe.csv")
    variants = ["none", "classical:unsharp", "task2"]
    mix = probe.groupby(["category", "axis", "severity", "label"])[variants].mean().reset_index()
    mix = mix.assign(weight=mix.label.map({0: 2 / 3, 1: 1 / 3}))
    acc = mix.assign(**{v: mix[v] * mix.weight for v in variants}).groupby(["category", "axis", "severity"])[variants].sum()
    acc = acc.reset_index()
    clean = acc[acc.axis == "clean"].set_index("category").none
    degraded = acc[acc.axis != "clean"].assign(loss=lambda d: d.category.map(clean) - d.none,
                                                 task2_gain=lambda d: d.task2 - d.none)
    record = {
        "scope": "report-only exploration for g4; development, validation and training pools; never calibration or "
                 "the hold-out (the g3 calibration forecast is recorded separately)",
        "g1_population": {
            "g3_fold_vs_validation_table_vs_in_sample": r4({c: {k: v[k] for k in ("cascade", "g3", "val", "own")}
                                                            for c, v in diagnose.items()}),
            "fusion_min_fold": r4({a: v["min_fold"] for a, v in json.loads((OUT / "fusion.json").read_text()).items()}),
            "ceilings": r4(json.loads((OUT / "ceilings.json").read_text())),
            "cheap_gates": r4({k: {f: v[f] for f in ("price", "axis_accuracy", "min_fold", "mean_fold")}
                               for k, v in json.loads((OUT / "cheap_gate.json").read_text()).items()})},
        "severity_probe": {"sample": "40 normal + 20 anomalous development sources per category, first look only, "
                                     "weighted to 1/3 anomalous",
                           "loss_mean_over_categories": r4(degraded.groupby(["axis", "severity"]).loss.mean().unstack()
                                                           .to_dict(orient="index")),
                           "task2_gain_mean_over_categories": r4(degraded.groupby(["axis", "severity"]).task2_gain.mean()
                                                                 .unstack().to_dict(orient="index"))},
        "narrowed_one_to_six": rules(OUT / "narrow_rules.json"),
        "fault_balanced": {**rules(OUT / "balanced" / "rules.json"),
                           "holdout_size_bootstrap": r4(json.loads((OUT / "holdout_bootstrap.json").read_text()))}}
    with open(target, "w", newline="\n") as handle:
        json.dump(record, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
