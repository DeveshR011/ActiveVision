"""Does restoration consistency predict prediction error? (spec section 7.4)

This is the experiment that decides whether spec section 3's contribution is
real or decorative. The claim under test: when restored candidates disagree,
the restorer is inventing detail rather than recovering it, so the prediction
should be trusted less.

Procedure, per image and per degradation severity:

1. Classify the degraded image -> the original vote.
2. Generate N restored candidates at different seeds and classify each.
3. Score agreement (:func:`score_consistency`).
4. Record whether the final majority prediction was correct.

Then bin by agreement and plot error rate per bin. The claim survives only if
error rate falls as agreement rises. Reported alongside is the flagged-subset
error rate versus the unflagged one -- the number that actually matters
operationally, because it says how much worse the cases you route to a human
really are.

A negative result here is publishable and must not be buried: it says the
signal does not work, which is worth knowing before building a system on it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from activevision.calibration import Calibration  # noqa: E402
from activevision.artifacts import (  # noqa: E402
    atomic_write_csv,
    atomic_write_json,
    experiment_provenance,
    sha256_file,
)
from activevision.config import Config, load_config  # noqa: E402
from activevision.data.mvtec import MVTecDataset  # noqa: E402
from activevision.data.splits import load_manifest  # noqa: E402
from activevision.models.classifier import BinaryClassifier, ClassifierRunner  # noqa: E402
from activevision.restoration.classical import StochasticClassicalRestorer  # noqa: E402
from activevision.restoration.consistency import (
    precision_recall_curve,
    score_consistency,
)  # noqa: E402
from activevision.rl.inference import LocalPredictor  # noqa: E402
from activevision.seeding import set_seed  # noqa: E402
from activevision.vram import vram_report  # noqa: E402


def build_restorer(kind: str, device: str):
    """Return a restorer exposing ``restore_multi``.

    ``diffusion`` is the real Tier 3 and the one to report. ``stochastic`` is a
    jittered-classical stand-in for when diffusion weights are unreachable; its
    results are a stochastic-restoration ablation, not the diffusion result,
    because parameter jitter cannot invent structure the way a generative prior
    can -- and inventing structure is the failure the signal exists to detect.
    """
    if kind == "stochastic":
        return StochasticClassicalRestorer()
    if kind == "diffusion":
        from activevision.restoration.diffusion import (
            DiffusionConfig,
            DiffusionRestorer,
        )

        return DiffusionRestorer(DiffusionConfig(device=device, keep_resident=True))
    raise ValueError(f"unknown restorer {kind!r}; expected 'diffusion' or 'stochastic'")


def result_paths(output_dir: Path, restorer_kind: str) -> dict[str, Path]:
    """Return non-colliding artifact paths for the claim and its ablation."""
    if restorer_kind not in {"diffusion", "stochastic"}:
        raise ValueError(f"unknown restorer {restorer_kind!r}")
    output_dir = Path(output_dir)
    return {
        "raw": output_dir / f"consistency_raw_{restorer_kind}.csv",
        "summary": output_dir / f"consistency_summary_{restorer_kind}.json",
        "plot": output_dir / f"consistency_{restorer_kind}.png",
    }


def run_category(
    config: Config,
    category: str,
    restorer_kind: str,
    seeds: tuple[int, ...],
    threshold: float,
    max_images: int | None = None,
    split_seed: int = 0,
    restorer=None,
) -> pd.DataFrame:
    """Collect per-image agreement and correctness across severities.

    ``max_images`` subsamples the test split. Tier 3 costs seconds per image, so
    the full split is hours of GPU time for a correlation that a couple of
    hundred paired observations already pins down. The subsample is a stratified
    stride, not a head slice, so both classes stay represented.
    """
    set_seed(split_seed)
    manifest = load_manifest(config.manifest_path(category, split_seed))

    checkpoint = torch.load(
        config.checkpoint_path(category, split_seed),
        map_location="cpu",
        weights_only=True,
    )
    model = BinaryClassifier(checkpoint["backbone"], pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    runner = ClassifierRunner(model, device=config.device)
    owns_restorer = restorer is None
    if restorer is None:
        restorer = build_restorer(restorer_kind, config.device)

    rows: list[dict[str, object]] = []
    for severity in config.severities:
        calibration = Calibration.from_dict(
            (checkpoint.get("calibration") or {}).get(str(severity))
        )
        predictor = LocalPredictor(runner, calibration=calibration)
        dataset = MVTecDataset(
            manifest.test,
            image_size=config.image_size,
            degrade_axis=config.degrade_axis,
            degrade_severity=severity,
            seed=config.seed,
        )
        indices = list(range(len(manifest.test)))
        if max_images is not None and max_images < len(indices):
            stride = len(indices) / max_images
            indices = [indices[int(i * stride)] for i in range(max_images)]

        for index in indices:
            sample = manifest.test[index]
            degraded = dataset.raw_image(index)
            original = predictor.predict_view(degraded, config.image_size)

            candidates = restorer.restore_multi(degraded, seeds=seeds)
            candidate_probs = [
                predictor.predict_view(c.image, config.image_size).prob
                for c in candidates
            ]
            consistency = score_consistency(
                original.prob,
                candidate_probs,
                agreement_threshold=threshold,
                calibration=calibration,
            )
            rows.append(
                {
                    "category": category,
                    "seed": split_seed,
                    "severity": severity,
                    "sample_index": index,
                    "sample_path": sample.path,
                    "label": int(sample.label),
                    "original_prob": original.prob,
                    "original_correct": int(original.label == sample.label),
                    "majority_correct": int(consistency.majority_label == sample.label),
                    **consistency.as_dict(),
                    "restorer": restorer_kind,
                    "weights_source": checkpoint.get("weights_source", "unknown"),
                }
            )
        print(
            f"  [{category} sev {severity}] "
            f"flagged {np.mean([r['flagged'] for r in rows if r['severity'] == severity]):.3f}  "
            f"acc {np.mean([r['majority_correct'] for r in rows if r['severity'] == severity]):.3f}"
        )
    if owns_restorer and hasattr(restorer, "unload"):
        restorer.unload()
    return pd.DataFrame.from_records(rows)


def analyse(results: pd.DataFrame) -> dict[str, object]:
    """Test the section 7.4 claim: does low agreement predict error?"""
    restorers = results["restorer"].dropna().unique().tolist()
    if len(restorers) != 1:
        raise ValueError(f"analyse expects exactly one restorer kind, got {restorers}")
    error = 1 - results["majority_correct"].to_numpy()
    agreement = results["agreement"].to_numpy()
    prob_std = results["prob_std"].to_numpy()

    def _correlation(x: np.ndarray) -> float:
        if np.std(x) < 1e-12 or np.std(error) < 1e-12:
            return float("nan")
        return float(np.corrcoef(x, error)[0, 1])

    flagged = results["flagged"].to_numpy().astype(bool)
    summary: dict[str, object] = {
        "restorer": str(restorers[0]),
        "n": int(len(results)),
        "overall_error_rate": float(error.mean()),
        "corr_agreement_vs_error": _correlation(agreement),
        "corr_prob_std_vs_error": _correlation(prob_std),
        "flagged_fraction": float(flagged.mean()),
        "error_rate_flagged": float(error[flagged].mean())
        if flagged.any()
        else float("nan"),
        "error_rate_unflagged": (
            float(error[~flagged].mean()) if (~flagged).any() else float("nan")
        ),
    }
    # Lift alone flatters a signal that fires almost never. Flagging is a
    # retrieval problem, so report precision AND recall: a rule that flags seven
    # images out of 270 can look excellent on lift while missing 85% of the
    # errors it exists to catch.
    n_errors = int(error.sum())
    n_flagged = int(flagged.sum())
    summary["n_flagged"] = n_flagged
    summary["n_errors"] = n_errors
    summary["flag_precision"] = (
        float(error[flagged].sum() / n_flagged) if n_flagged else float("nan")
    )
    summary["flag_recall"] = (
        float(error[flagged].sum() / n_errors) if n_errors else float("nan")
    )

    # The binary flag is one operating point on a curve. Reporting only that
    # point is what left the earlier result stuck at recall 0.207 with no way
    # to say whether a different threshold would do better -- so the whole
    # curve is reported, with the flag kept as a labelled point on it.
    score = results["unreliability"].to_numpy(dtype=np.float64)
    curve = precision_recall_curve(score, error.astype(np.int64))
    summary["corr_unreliability_vs_error"] = _correlation(score)
    summary["pr_curve"] = curve
    if curve:
        # The best recall available at precision no worse than the flag's, and
        # the best precision available at recall >= 0.5. Two honest summary
        # points, chosen before looking at the numbers.
        flag_precision = summary["flag_precision"]
        usable = [
            r
            for r in curve
            if not np.isfinite(flag_precision) or r["precision"] >= flag_precision
        ]
        summary["best_recall_at_flag_precision"] = max(
            (r["recall"] for r in usable), default=float("nan")
        )
        at_half_recall = [r for r in curve if r["recall"] >= 0.5]
        summary["best_precision_at_half_recall"] = max(
            (r["precision"] for r in at_half_recall), default=float("nan")
        )
    else:
        summary["best_recall_at_flag_precision"] = float("nan")
        summary["best_precision_at_half_recall"] = float("nan")

    if np.isfinite(summary["error_rate_flagged"]) and np.isfinite(
        summary["error_rate_unflagged"]
    ):
        summary["flagging_lift"] = (
            summary["error_rate_flagged"] - summary["error_rate_unflagged"]
        )
    else:
        summary["flagging_lift"] = float("nan")

    # A claim resting on a handful of flags is not established, however large
    # the lift. Require a usable flagged sample, a positive lift, and recall
    # good enough for the signal to be worth acting on.
    summary["small_sample"] = bool(n_flagged < 20)
    summary["claim_supported"] = bool(
        summary["flagging_lift"] > 0
        and not summary["small_sample"]
        and summary["flag_recall"] > 0.25
    )
    summary["caveats"] = [
        c
        for c in (
            f"only {n_flagged} images flagged; lift rests on a tiny sample"
            if summary["small_sample"]
            else "",
            f"recall {summary['flag_recall']:.2f}: most errors are never flagged"
            if np.isfinite(summary["flag_recall"]) and summary["flag_recall"] <= 0.25
            else "",
            "corr(prob_std, error) has the wrong sign; the spread variant of the "
            "signal does not hold here"
            if np.isfinite(summary["corr_prob_std_vs_error"])
            and summary["corr_prob_std_vs_error"] < 0
            else "",
        )
        if c
    ]

    bins = results.groupby("agreement").agg(
        n=("majority_correct", "size"),
        error_rate=("majority_correct", lambda s: 1 - float(np.mean(s))),
    )
    summary["by_agreement"] = {
        float(k): {"n": int(v["n"]), "error_rate": float(v["error_rate"])}
        for k, v in bins.to_dict("index").items()
    }
    return summary


def plot(results: pd.DataFrame, summary: dict[str, object], path: Path) -> None:
    """Agreement versus error rate -- the section 7.4 figure."""
    by_agreement = summary["by_agreement"]
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))

    levels = sorted(by_agreement)
    left.bar(
        range(len(levels)),
        [by_agreement[a]["error_rate"] for a in levels],
        color="#b4413c",
    )
    left.set_xticks(range(len(levels)))
    left.set_xticklabels(
        [f"{a:.2f}\n(n={by_agreement[a]['n']})" for a in levels], fontsize=8
    )
    left.set_xlabel("restoration agreement")
    left.set_ylabel("error rate")
    left.set_title(
        "Error rate by agreement\n(claim: should fall to the right)", fontsize=10
    )
    left.grid(axis="y", alpha=0.3)

    right.bar(
        ["flagged", "not flagged"],
        [summary["error_rate_flagged"], summary["error_rate_unflagged"]],
        color=["#b4413c", "#5d878f"],
    )
    right.set_ylabel("error rate")
    right.set_title(
        f"Flagged vs unflagged (lift {summary['flagging_lift']:+.3f})", fontsize=10
    )
    right.grid(axis="y", alpha=0.3)

    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Consistency vs error (spec section 7.4)"
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/train_full_smallcnn.yaml")
    )
    parser.add_argument(
        "--restorer", choices=["diffusion", "stochastic"], default="diffusion"
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="subsample this many test images per category (Tier 3 is seconds each)",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    categories = config.categories_on_disk()
    if not categories:
        print(f"no trained baselines in {config.output_dir}; run train_baseline first")
        return 1

    if args.restorer == "stochastic":
        print(
            "NOTE: using the stochastic-classical stand-in, not Tier 3 diffusion.\n"
            "      Report this as a stochastic-restoration ablation. Parameter\n"
            "      jitter cannot invent structure the way a generative prior can,\n"
            "      which is the exact failure the signal exists to detect."
        )

    paths = result_paths(config.output_dir, args.restorer)
    artifact_hashes = [
        {
            "category": category,
            "seed": seed,
            "manifest": sha256_file(config.manifest_path(category, seed)),
            "checkpoint": sha256_file(config.checkpoint_path(category, seed)),
        }
        for seed in config.seeds
        for category in categories
    ]
    protocol_hash = hashlib.sha256(
        json.dumps(
            {
                "config": args.config.read_text(encoding="utf-8"),
                "restorer": args.restorer,
                "candidate_seeds": args.seeds,
                "threshold": args.threshold,
                "max_images": args.max_images,
                "artifacts": artifact_hashes,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    if paths["raw"].is_file():
        existing = pd.read_csv(paths["raw"], keep_default_na=False)
        frames = (
            [existing[existing["protocol_hash"] == protocol_hash]]
            if "protocol_hash" in existing
            else []
        )
    else:
        frames: list[pd.DataFrame] = []
    completed = {
        (str(row.category), int(row.seed))
        for frame in frames
        for row in frame[["category", "seed"]].drop_duplicates().itertuples()
    }

    restorer = build_restorer(args.restorer, config.device)
    try:
        with vram_report("consistency"):
            for split_seed in config.seeds:
                for category in categories:
                    key = (category, split_seed)
                    if key in completed:
                        print(f"  SKIP completed {category} seed {split_seed}")
                        continue
                    frame = run_category(
                        config,
                        category,
                        args.restorer,
                        tuple(args.seeds),
                        args.threshold,
                        max_images=args.max_images,
                        split_seed=split_seed,
                        restorer=restorer,
                    )
                    frame["protocol_hash"] = protocol_hash
                    frames.append(frame)
                    completed.add(key)
                    atomic_write_csv(paths["raw"], pd.concat(frames, ignore_index=True))
    finally:
        if hasattr(restorer, "unload"):
            restorer.unload()

    results = pd.concat(frames, ignore_index=True)
    atomic_write_csv(paths["raw"], results)
    summary = analyse(results)
    summary["protocol_hash"] = protocol_hash
    summary["provenance"] = experiment_provenance(
        args.config, experiment=f"consistency_{args.restorer}"
    )
    atomic_write_json(paths["summary"], summary)
    plot(results, summary, paths["plot"])
    atomic_write_json(
        config.output_dir / f"consistency_calibration_v1_{args.restorer}.json",
        {
            "decision_rule": "checkpoint calibration by severity",
            "restorer": args.restorer,
            "seeds": config.seeds,
            "protocol_hash": protocol_hash,
            "provenance": summary["provenance"],
        },
    )

    # Backward-compatible generic names always mean the actual diffusion
    # claim. The stochastic ablation must never overwrite what report_phase3
    # reads as the contribution's result.
    if args.restorer == "diffusion":
        atomic_write_csv(config.output_dir / "consistency_raw.csv", results)
        atomic_write_json(config.output_dir / "consistency_summary.json", summary)
        plot(results, summary, config.output_dir / "consistency.png")

    print("\n" + "=" * 70)
    print(f"n                        {summary['n']}")
    print(f"overall error rate       {summary['overall_error_rate']:.4f}")
    print(
        f"corr(agreement, error)   {summary['corr_agreement_vs_error']:+.4f}  "
        f"(claim: negative)"
    )
    print(
        f"corr(prob_std, error)    {summary['corr_prob_std_vs_error']:+.4f}  "
        f"(claim: positive)"
    )
    print(
        f"flagged fraction         {summary['flagged_fraction']:.4f} "
        f"({summary['n_flagged']} of {summary['n']})"
    )
    print(f"flag precision           {summary['flag_precision']:.4f}")
    print(
        f"flag recall              {summary['flag_recall']:.4f}  "
        f"({summary['n_errors']} errors total)"
    )
    print(f"error rate | flagged     {summary['error_rate_flagged']:.4f}")
    print(f"error rate | unflagged   {summary['error_rate_unflagged']:.4f}")
    print(f"flagging lift            {summary['flagging_lift']:+.4f}")
    print("=" * 70)
    print(
        f"VERDICT: section 3's contribution is "
        f"{'SUPPORTED' if summary['claim_supported'] else 'NOT ESTABLISHED'} on this data."
    )
    for caveat in summary["caveats"]:
        print(f"  CAVEAT: {caveat}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
