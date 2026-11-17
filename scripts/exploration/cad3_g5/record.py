"""Assemble artifacts/exploration/g5_development_exploration.json from outputs/exploration/g5/ (report-only;
validation and development pools only, from g4's frozen-runner ledgers).

Usage: py -3.14 -I scripts/exploration/cad3_g5/record.py <out.json>
"""
import json
import sys
from pathlib import Path

OUT = Path("outputs/exploration/g5")
KEEP = ("gain_over_stop", "gain_over_cascade_at_mix", "harm_at_half_anomalous", "restoration_rate",
        "restoration_harm_reduction", "baseline_restoration_harmful_rate", "selected_restoration_harmful_rate",
        "min_restorations_per_category", "sequential_oracle_gain", "failed", "min_loco", "loco", "deployment",
        "table", "p_harm_reduction", "p_all_folds", "p_both", "unsure_share_lowlight")


def r4(x):
    if isinstance(x, dict):
        return {k: r4(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r4(v) for v in x]
    return round(x, 4) if isinstance(x, float) else x


def rows(path):
    data = json.loads(path.read_text())
    return {name: r4({k: row[k] for k in KEEP if k in row}) for name, row in data.items() if isinstance(row, dict)}


def main(target):
    diagnose = json.loads((OUT / "diagnose_harm.json").read_text())
    record = {
        "scope": "report-only exploration for g5 after g4 was sealed and held; validation and development pools "
                 "only, from g4's frozen-runner ledgers; never calibration or the hold-out. g4's calibration results "
                 "(screen, forecast) were known when this exploration started.",
        "harm_diagnosis": r4({"baseline_harmful_rate": diagnose["baseline_harmful_rate"],
                              "by_axis_severity": diagnose["by_axis_severity"],
                              "stop_confidence_gating": diagnose["stop_confidence_gating"]}),
        "fusion_probe": json.loads((OUT / "fusion_probe.json").read_text()),
        "menu_variants": rows(OUT / "variants.json"),
        "selective_fusion": rows(OUT / "selective.json"),
        "shrinkage_stress": json.loads((OUT / "stress.json").read_text())}
    with open(target, "w", newline="\n") as handle:
        handle.write(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
