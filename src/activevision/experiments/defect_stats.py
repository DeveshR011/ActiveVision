"""Per-category defect-area statistics, used to choose which categories to test.

Spec section 6.1. Headroom for cropping is category-dependent by construction:
small defects on large images should show headroom, full-field texture defects
should show close to none. Running the oracle check on a single category could
kill a viable project or greenlight a dead one, so this runs first and selects
categories spanning the defect-area spectrum.

Requires no model.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from activevision.data.mvtec import list_categories, load_mask


def defect_area_fractions(root: Path, category: str) -> list[tuple[str, float]]:
    """Return ``(defect_type, area_fraction)`` for every mask in a category."""
    ground_truth = Path(root) / category / "ground_truth"
    if not ground_truth.is_dir():
        return []
    rows: list[tuple[str, float]] = []
    for type_dir in sorted(p for p in ground_truth.iterdir() if p.is_dir()):
        for mask_path in sorted(type_dir.glob("*_mask.png")):
            mask = load_mask(mask_path)
            rows.append((type_dir.name, float((mask > 0).mean())))
    return rows


def build_table(root: Path, categories: list[str] | None = None) -> pd.DataFrame:
    """Summarise defect-area fraction per category.

    Returns:
        One row per category with count, mean, median, and percentiles of the
        defect-area fraction, sorted smallest-defect first.
    """
    root = Path(root)
    categories = categories or list_categories(root)
    records: list[dict[str, object]] = []
    for category in categories:
        fractions = [f for _, f in defect_area_fractions(root, category)]
        if not fractions:
            continue
        values = np.asarray(fractions, dtype=np.float64)
        records.append(
            {
                "category": category,
                "n_masks": int(values.size),
                "mean_area_fraction": float(values.mean()),
                "median_area_fraction": float(np.median(values)),
                "p10": float(np.percentile(values, 10)),
                "p90": float(np.percentile(values, 90)),
            }
        )
    if not records:
        return pd.DataFrame(
            columns=[
                "category", "n_masks", "mean_area_fraction",
                "median_area_fraction", "p10", "p90",
            ]
        )
    return pd.DataFrame.from_records(records).sort_values("median_area_fraction").reset_index(
        drop=True
    )


def select_spanning_categories(table: pd.DataFrame, n: int = 4) -> list[str]:
    """Pick ``n`` categories evenly spanning the defect-area spectrum.

    The table is already sorted smallest-defect first, so evenly-spaced indices
    give the widest coverage of the axis that determines whether cropping can
    help at all.
    """
    if table.empty:
        return []
    n = min(n, len(table))
    indices = np.linspace(0, len(table) - 1, n).round().astype(int)
    return [str(table.iloc[i]["category"]) for i in dict.fromkeys(indices)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Per-category defect-area statistics")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/step1"))
    parser.add_argument("--n-select", type=int, default=4)
    args = parser.parse_args(argv)

    table = build_table(args.dataset_root)
    if table.empty:
        print(f"no ground-truth masks found under {args.dataset_root}")
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "defect_area_by_category.csv"
    table.to_csv(csv_path, index=False)

    print(table.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    selected = select_spanning_categories(table, args.n_select)
    print(f"\nselected categories spanning the spectrum: {selected}")
    print(f"table written to {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
