"""Find a synthetic difficulty at which methods can actually be told apart.

A pretrained backbone can solve the easy synthetic task outright. When every
method sits at ~1.00 the comparison measures nothing, and reporting it as a
result would be reporting the ceiling rather than the methods.

So this bisects the single difficulty scalar in ``cutpaste`` until Baseline A on
clean data lands inside a target band -- low enough that methods have room to
beat it, high enough that the task is still learnable.

Difficulty is monotone: a larger scalar means a larger, higher-contrast defect
and therefore higher accuracy. That is what makes bisection valid, and
``tests/test_difficulty.py`` asserts the monotonicity rather than trusting it.

If no setting lands in band within the iteration cap, that is reported as the
finding -- a pretrained backbone solves this synthetic task and only real data
can discriminate -- rather than quietly returning the closest miss.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from activevision.data.mvtec import MVTecDataset
from activevision.data.splits import build_splits
from activevision.data.synthetic import generate_synthetic_mvtec
from activevision.metrics import evaluate
from activevision.models.classifier import BinaryClassifier, ClassifierRunner, train_classifier
from activevision.seeding import set_seed


def measure(
    difficulty: float,
    root: Path,
    backbone: str,
    categories: tuple[str, ...],
    image_size: int,
    epochs: int,
    seed: int,
    device: str,
) -> float:
    """Generate at this difficulty, train Baseline A, return clean accuracy.

    Deliberately small and fast: this is a search over difficulty, not a final
    measurement, so it uses few images and few epochs. The chosen difficulty is
    then used for the real run.
    """
    set_seed(seed)
    generate_synthetic_mvtec(
        root,
        categories=categories,
        defect_types=("scratch", "blob"),
        n_train_good=40,
        n_test_good=60,
        n_test_defect=30,
        image_size=image_size,
        seed=seed,
        difficulty=difficulty,
    )

    accuracies: list[float] = []
    for category in categories:
        manifest = build_splits(root, category, seed=seed)
        model = BinaryClassifier(backbone, pretrained=True)

        def loader(samples, shuffle=False, augment=False):
            return DataLoader(
                MVTecDataset(samples, image_size=image_size, seed=seed, augment=augment),
                batch_size=32,
                shuffle=shuffle,
                num_workers=0,
            )

        train_classifier(
            model,
            loader(manifest.train, shuffle=True, augment=True),
            epochs=epochs,
            device=device,
            verbose=False,
            resolution_choices=(image_size // 2, image_size),
        )
        labels, prediction, _ = ClassifierRunner(model, device=device).predict_loader(
            loader(manifest.test)
        )
        accuracies.append(evaluate(labels, prediction.prob).accuracy)
        del model
        torch.cuda.empty_cache()

    return float(sum(accuracies) / len(accuracies))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate synthetic difficulty")
    parser.add_argument("--backbone", default="resnet18")
    parser.add_argument("--categories", nargs="+", default=["bracket", "panel"])
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--low", type=float, default=0.75, help="target band lower bound")
    parser.add_argument("--high", type=float, default=0.92, help="target band upper bound")
    parser.add_argument("--max-iterations", type=int, default=6)
    parser.add_argument("--work-dir", type=Path, default=Path("outputs/difficulty_search"))
    parser.add_argument("--output", type=Path, default=Path("outputs/difficulty.json"))
    args = parser.parse_args(argv)

    if not 0.0 < args.low < args.high < 1.0:
        print(f"need 0 < low < high < 1, got low={args.low} high={args.high}")
        return 1

    print(
        f"searching difficulty for {args.backbone!r} (pretrained), "
        f"target Baseline A clean accuracy in [{args.low}, {args.high}]\n"
    )

    # Bisection bracket. Difficulty is monotone increasing in accuracy, so a
    # hard lower bound and the original generator as the upper bound bracket
    # any achievable target.
    lo, hi = 0.05, 1.0
    history: list[dict[str, float]] = []
    chosen: float | None = None

    for iteration in range(args.max_iterations):
        difficulty = (lo + hi) / 2 if iteration else 1.0
        accuracy = measure(
            difficulty, args.work_dir, args.backbone, tuple(args.categories),
            args.image_size, args.epochs, args.seed, args.device,
        )
        history.append({"iteration": iteration, "difficulty": difficulty, "accuracy": accuracy})

        status = "IN BAND" if args.low <= accuracy <= args.high else ""
        print(f"  difficulty {difficulty:.4f} -> Baseline A clean {accuracy:.4f}  {status}")

        if args.low <= accuracy <= args.high:
            chosen = difficulty
            break
        if accuracy > args.high:
            hi = difficulty          # too easy: shrink the defect
        else:
            lo = difficulty          # too hard: grow it

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "backbone": args.backbone,
        "band": [args.low, args.high],
        "history": history,
        "difficulty": chosen,
        "saturated": chosen is None,
    }
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print()
    if chosen is None:
        best = min(history, key=lambda h: abs(h["accuracy"] - (args.low + args.high) / 2))
        print(
            f"NO DIFFICULTY LANDED IN BAND after {len(history)} iterations.\n"
            f"  closest: difficulty {best['difficulty']:.4f} -> {best['accuracy']:.4f}\n"
            f"  Report this as the finding: a pretrained {args.backbone} solves this\n"
            f"  synthetic task, so only real data can discriminate between methods.\n"
            f"  Do NOT quietly adopt the closest miss -- it would put every method\n"
            f"  at the ceiling and make the comparison meaningless."
        )
        return 2

    print(f"chosen difficulty: {chosen:.4f}  (written to {args.output})")
    print(
        "Next: regenerate the full dataset with --difficulty "
        f"{chosen:.4f}, then re-run the pipeline."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
