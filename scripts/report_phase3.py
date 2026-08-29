"""Aggregate every Phase 3 artefact into one report.

Written so the morning after an unattended run is a single command rather than
a dozen ad-hoc pandas snippets, and so the summary is reproducible instead of
being retyped from a terminal scrollback.

Every section degrades independently: a stage that did not run, or failed,
prints "not present" and the rest still reports. That matters for an overnight
chain where the expensive sweep runs last and may be interrupted.

    py -3.14 scripts/report_phase3.py --config configs/mvtec.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from activevision.aggregate import aggregate_seeds  # noqa: E402
from activevision.config import load_config  # noqa: E402

pd.set_option("display.width", 220)


def header(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def load(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        print(f"  (not present: {path.name})")
        return None
    frame = pd.read_csv(path)
    return frame if len(frame) else None


def baseline_section(out: Path) -> None:
    header("BASELINE A -- full-image inference, calibrated")
    frame = load(out / "baseline_a.csv")
    if frame is None:
        return
    print(aggregate_seeds(
        frame, keys=("severity",), metrics=("accuracy", "auroc", "macro_f1", "ece")
    ).to_string(index=False))

    print("\nby category:")
    print(aggregate_seeds(
        frame, keys=("category", "severity"), metrics=("accuracy", "auroc")
    ).to_string(index=False))

    if "accuracy_uncalibrated" in frame:
        header("WHAT CALIBRATION CHANGED")
        frame = frame.assign(
            d_acc=frame["accuracy"] - frame["accuracy_uncalibrated"],
            d_f1=frame["macro_f1"] - frame["macro_f1_uncalibrated"],
            d_ece=frame["ece"] - frame["ece_uncalibrated"],
        )
        print(frame.groupby("severity")[["d_acc", "d_f1", "d_ece"]].mean().to_string())
        print("\nby category:")
        print(frame.groupby("category")[["d_acc", "d_f1", "d_ece"]].mean().to_string())
        worse = int((frame["d_acc"] < -1e-9).sum())
        print(f"\ncells where calibration hurt accuracy: {worse} of {len(frame)}")


def oracle_section(out: Path, threshold: float) -> None:
    header("ORACLE HEADROOM -- the kill check")
    frame = load(out / "oracle_crop.csv")
    if frame is None:
        return
    print(aggregate_seeds(
        frame,
        keys=("severity",),
        metrics=("baseline_accuracy", "oracle_best_accuracy", "headroom_pp"),
    ).to_string(index=False))

    print("\nby category:")
    print(aggregate_seeds(
        frame, keys=("category", "severity"), metrics=("headroom_pp",)
    ).to_string(index=False))

    # Staleness guard. oracle_crop.csv records its own baseline accuracy, so if
    # it disagrees with baseline_a.csv the two artefacts came from different
    # runs -- which happened here the moment calibration landed and the oracle
    # had not yet been re-run. Silently comparing a calibrated baseline against
    # an uncalibrated oracle would misreport headroom by several points.
    baseline_path = out / "baseline_a.csv"
    if baseline_path.is_file():
        current = pd.read_csv(baseline_path).rename(
            # Renamed explicitly rather than via merge suffixes: those apply
            # only to columns that actually collide, and oracle_crop.csv has no
            # plain "accuracy" column, so the suffix was never appended.
            columns={"accuracy": "accuracy_current"}
        )
        merged = frame.merge(
            current[["category", "seed", "severity", "accuracy_current"]],
            on=["category", "seed", "severity"],
            how="inner",
        )
        if len(merged):
            drift = (merged["baseline_accuracy"] - merged["accuracy_current"]).abs()
            stale = int((drift > 1e-9).sum())
            if stale:
                print(
                    f"\n  *** STALE: {stale} of {len(merged)} cells disagree "
                    f"with baseline_a.csv (max {drift.max():.4f}). "
                    f"oracle_crop.csv predates the current baseline -- re-run "
                    f"oracle_crop before quoting headroom. ***"
                )

    below = frame[frame["headroom_pp"] < threshold]
    total = len(frame)
    print(f"\nVERDICT: {'GO' if len(below) < total else 'NO-GO'} -- "
          f"{total - len(below)} of {total} cells clear {threshold} pp")
    if len(below):
        print("\ncells below threshold:")
        print(below[["category", "seed", "severity", "baseline_accuracy",
                     "oracle_best_accuracy", "headroom_pp"]].to_string(index=False))

    # The relationship the whole project rests on.
    stats_path = Path("outputs/mvtec_stats/defect_area_by_category.csv")
    if stats_path.is_file():
        header("HEADROOM vs DEFECT AREA -- spec 6.1")
        stats = pd.read_csv(stats_path).set_index("category")
        table = frame.groupby("category")["headroom_pp"].agg(["mean", "std"])
        table["median_defect_area"] = stats["median_area_fraction"]
        table = table.sort_values("median_defect_area")
        print(table.to_string())
        monotone = table["mean"].is_monotonic_decreasing
        print(f"\nheadroom falls monotonically with defect area: {monotone}")


def compare_section(out: Path) -> None:
    header("BASELINES A-E")
    frame = load(out / "compare_baselines.csv")
    if frame is None:
        return
    print(aggregate_seeds(
        frame, keys=("method",), metrics=("accuracy", "mean_cost")
    ).sort_values("accuracy_mean", ascending=False).to_string(index=False))


def consistency_section(out: Path) -> None:
    header("CONSISTENCY -- the reliability signal")
    path = out / "consistency_summary.json"
    if not path.is_file():
        print(f"  (not present: {path.name})")
        return
    summary = json.loads(path.read_text(encoding="utf-8"))
    for key in (
        "n", "corr_agreement_vs_error", "corr_prob_std_vs_error",
        "corr_unreliability_vs_error", "flagged_fraction", "flag_precision",
        "flag_recall", "flagging_lift", "best_recall_at_flag_precision",
        "best_precision_at_half_recall", "claim_supported",
    ):
        if key in summary:
            value = summary[key]
            print(f"  {key:34} {value:.4f}" if isinstance(value, float)
                  else f"  {key:34} {value}")
    for caveat in summary.get("caveats", []):
        if caveat:
            print(f"  CAVEAT: {caveat}")

    curve = summary.get("pr_curve") or []
    if curve:
        print(f"\n  PR curve has {len(curve)} operating points. Selected:")
        print(f"  {'recall>=':>10} {'precision':>10} {'recall':>8} {'flagged':>8}")
        for target in (0.25, 0.5, 0.75, 0.9):
            usable = [r for r in curve if r["recall"] >= target]
            if usable:
                best = max(usable, key=lambda r: r["precision"])
                print(f"  {target:>10.2f} {best['precision']:>10.3f} "
                      f"{best['recall']:>8.3f} {best['flagged_fraction']:>8.3f}")


def pareto_section(out: Path) -> None:
    header("PARETO F vs G -- inspection alone against gated restoration")
    frames = []
    for path in sorted(out.glob("pareto_sweep_*_s*.csv")):
        frame = pd.read_csv(path)
        frames.append(frame)
        print(f"  loaded {path.name}: {len(frame)} points")
    if not frames:
        print("  (no per-seed sweep results yet)")
        return
    combined = pd.concat(frames, ignore_index=True)

    keys = [k for k in ("with_restoration", "pricing", "cost_weight") if k in combined]
    print()
    print(aggregate_seeds(
        combined, keys=tuple(keys), metrics=("accuracy", "mean_cost")
    ).to_string(index=False))

    # The internal inconsistency that made the single-seed result unquotable:
    # a cheaper Tier 3 cannot make the optimal policy worse.
    if {"pricing", "with_restoration"} <= set(combined.columns):
        restored = combined[combined["with_restoration"]]
        by_pricing = restored.groupby("pricing")["accuracy"].agg(["mean", "std", "size"])
        print("\nTier 3 pricing, restoration on:")
        print(by_pricing.to_string())
        if {"resident", "counterfactual"} <= set(by_pricing.index):
            free = by_pricing.loc["counterfactual", "mean"]
            costly = by_pricing.loc["resident", "mean"]
            print(f"\n  free (counterfactual) {free:.4f} vs costly (resident) {costly:.4f}")
            if free < costly:
                print("  STILL INCONSISTENT: cheapening an action cannot make the")
                print("  optimal policy worse. Noise floor still exceeds the gap.")
            else:
                print("  ordering is now coherent (free >= costly), as it must be.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mvtec.yaml"))
    args = parser.parse_args(argv)

    config = load_config(args.config)
    out = config.output_dir
    print(f"Phase 3 report -- {out}")
    print(f"categories: {config.categories}")
    print(f"seeds:      {config.seeds}")

    protocol_status = Path("outputs/protocol/STATUS.json")
    historical_status = Path("outputs/overnight/STATUS.txt")
    if protocol_status.is_file():
        header("CURRENT PROTOCOL STATUS")
        print(protocol_status.read_text(encoding="utf-8").strip())
    elif historical_status.is_file():
        header("HISTORICAL OVERNIGHT STATUS (NOT CURRENT)")
        print(historical_status.read_text(encoding="utf-8").strip())

    baseline_section(out)
    oracle_section(out, config.headroom_threshold_pp)
    compare_section(out)
    consistency_section(out)
    pareto_section(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
