"""Generate the MVTec-layout stand-in dataset.

MVTec AD is registration- and licence-gated, so it cannot be fetched
automatically. This produces a layout-compatible stand-in with defects spanning
a range of area fractions, so the category-selection logic in defect_stats has
something meaningful to sort.

When the real MVTec AD download lands, point ``dataset_root`` in the config at
it instead. No code changes are required.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from activevision.data.synthetic import generate_synthetic_mvtec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the MVTec-layout stand-in")
    parser.add_argument("--root", type=Path, default=Path("outputs/synthetic_mvtec"))
    parser.add_argument("--categories", nargs="+", default=["bracket", "panel", "weave"])
    parser.add_argument("--defect-types", nargs="+", default=["scratch", "blob"])
    parser.add_argument("--n-train-good", type=int, default=40)
    parser.add_argument("--n-test-good", type=int, default=30)
    parser.add_argument("--n-test-defect", type=int, default=20)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--difficulty", type=float, default=1.0,
        help=(
            "scales defect size and contrast together; 1.0 is the original "
            "generator, lower is harder. Pick this with "
            "scripts/calibrate_difficulty.py rather than by eye -- a value that "
            "saturates the task makes every method tie at the ceiling."
        ),
    )
    args = parser.parse_args(argv)

    root = generate_synthetic_mvtec(
        args.root,
        categories=args.categories,
        defect_types=args.defect_types,
        n_train_good=args.n_train_good,
        n_test_good=args.n_test_good,
        n_test_defect=args.n_test_defect,
        image_size=args.image_size,
        seed=args.seed,
        difficulty=args.difficulty,
    )
    total = len(list(Path(root).rglob("*.png")))
    print(f"wrote {total} images to {root}")
    print(f"categories: {args.categories}  difficulty: {args.difficulty}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
