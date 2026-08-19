"""The supervised re-split protocol.

Spec section 4.2, resolving risk A1. MVTec AD's ``train/`` split holds only
normal images, so the supervised classifier's training set is constructed here:
a stratified re-split of ``test/`` plus CutPaste positives synthesised onto
``train/good`` images.

The resulting split is written to a JSON manifest so every downstream
experiment consumes an identical split, and so results reproduce without
re-deriving it. Numbers produced under this protocol are **not** comparable to
published unsupervised MVTec AUROC leaderboards; that must be stated in the
writeup.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from activevision.data.cutpaste import synthesize_defect
from activevision.seeding import new_rng

GOOD = "good"


@dataclass(frozen=True)
class Sample:
    """One labelled image on disk."""

    path: str
    mask_path: str | None
    label: int
    defect_type: str
    category: str
    synthetic: bool = False


@dataclass(frozen=True)
class SplitManifest:
    """A reproducible train/val/test partition for one category."""

    category: str
    seed: int
    train: list[Sample]
    val: list[Sample]
    test: list[Sample]

    def counts(self) -> dict[str, int]:
        """Number of non-synthetic samples per split, for consumption checks."""
        return {
            "train": sum(1 for s in self.train if not s.synthetic),
            "val": len(self.val),
            "test": len(self.test),
        }


def _partition(
    items: list[Sample], ratios: tuple[float, float, float]
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    """Split a shuffled list three ways, guaranteeing at least one item per split
    whenever there are enough items to do so.

    Real MVTec categories contain defect types with only a handful of test
    images. Raising on those would abort the whole category even though every
    other defect type has ample data, so tiny strata are distributed
    round-robin (train first, then test, then val) instead: with one item it
    goes to train, with two to train and test. Losing val coverage for a rare
    defect type is a far smaller problem than losing the category.
    """
    total = len(items)
    if total == 0:
        return [], [], []
    if total < 3:
        # train gets the first, test the second. Test is prioritised over val
        # because a defect type absent from test cannot be scored at all.
        return items[:1], items[2:3], items[1:2]

    n_train = max(1, int(round(total * ratios[0])))
    n_val = max(1, int(round(total * ratios[1])))
    if n_train + n_val >= total:
        n_train = max(1, total - 2)
        n_val = 1
    return items[:n_train], items[n_train : n_train + n_val], items[n_train + n_val :]


def build_splits(
    root: Path,
    category: str,
    seed: int,
    ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
    n_synthetic_positives: int = 0,
    cache_dir: Path | None = None,
) -> SplitManifest:
    """Build a stratified train/val/test split for one category.

    Args:
        root: Dataset root containing ``<category>/test/...``.
        category: Category name, e.g. ``"screw"``.
        seed: Controls shuffling and synthetic defect placement.
        ratios: Train/val/test fractions, applied within each defect type.
        n_synthetic_positives: CutPaste positives added to **train only**.
        cache_dir: Where synthetic positives are written. Required when
            ``n_synthetic_positives > 0``.

    Returns:
        A :class:`SplitManifest`. Stratification is per defect type (with
        ``"good"`` treated as its own stratum), so no split is single-class and
        every defect type present appears in train.
    """
    root = Path(root)
    test_root = root / category / "test"
    if not test_root.is_dir():
        raise FileNotFoundError(f"no test split at {test_root}")

    by_type: dict[str, list[Sample]] = defaultdict(list)
    for type_dir in sorted(p for p in test_root.iterdir() if p.is_dir()):
        defect_type = type_dir.name
        label = 0 if defect_type == GOOD else 1
        for image_path in sorted(type_dir.glob("*.png")):
            mask_path = (
                root / category / "ground_truth" / defect_type / f"{image_path.stem}_mask.png"
            )
            by_type[defect_type].append(
                Sample(
                    path=str(image_path),
                    mask_path=str(mask_path) if label == 1 and mask_path.is_file() else None,
                    label=label,
                    defect_type=defect_type,
                    category=category,
                )
            )

    rng = new_rng(seed)
    train: list[Sample] = []
    val: list[Sample] = []
    test: list[Sample] = []
    for defect_type in sorted(by_type):
        items = list(by_type[defect_type])
        order = rng.permutation(len(items))
        shuffled = [items[i] for i in order]
        part_train, part_val, part_test = _partition(shuffled, ratios)
        train.extend(part_train)
        val.extend(part_val)
        test.extend(part_test)

    if n_synthetic_positives > 0:
        if cache_dir is None:
            raise ValueError("cache_dir is required when n_synthetic_positives > 0")
        train.extend(
            _make_synthetic_positives(
                root, category, seed, n_synthetic_positives, Path(cache_dir)
            )
        )

    return SplitManifest(category=category, seed=seed, train=train, val=val, test=test)


def _make_synthetic_positives(
    root: Path, category: str, seed: int, count: int, cache_dir: Path
) -> list[Sample]:
    """Paste synthetic defects onto ``train/good`` images and write them to disk."""
    good_dir = root / category / "train" / GOOD
    sources = sorted(good_dir.glob("*.png"))
    if not sources:
        raise FileNotFoundError(f"no good training images at {good_dir}")

    image_dir = cache_dir / category / "images"
    mask_dir = cache_dir / category / "masks"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    rng = new_rng(seed + 90_001)
    samples: list[Sample] = []
    for index in range(count):
        source = sources[index % len(sources)]
        clean = np.array(Image.open(source).convert("RGB"), dtype=np.uint8)
        defective, mask = synthesize_defect(clean, rng)
        image_path = image_dir / f"synth_{index:05d}.png"
        mask_path = mask_dir / f"synth_{index:05d}_mask.png"
        Image.fromarray(defective).save(image_path)
        Image.fromarray(mask).save(mask_path)
        samples.append(
            Sample(
                path=str(image_path),
                mask_path=str(mask_path),
                label=1,
                defect_type="synthetic",
                category=category,
                synthetic=True,
            )
        )
    return samples


def save_manifest(manifest: SplitManifest, path: Path) -> None:
    """Write a manifest to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(manifest), indent=2), encoding="utf-8")


def load_manifest(path: Path) -> SplitManifest:
    """Read a manifest written by :func:`save_manifest`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return SplitManifest(
        category=data["category"],
        seed=data["seed"],
        train=[Sample(**s) for s in data["train"]],
        val=[Sample(**s) for s in data["val"]],
        test=[Sample(**s) for s in data["test"]],
    )
