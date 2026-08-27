"""Config loading with fail-fast validation.

Experiment scripts carry no magic numbers: every parameter arrives from a YAML
file and is validated here, so a typo surfaces at startup rather than three
hours into a run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import yaml

from activevision.crops import CropGrid
from activevision.data.degrade import AXES, MAX_SEVERITY
from activevision.models.backbone import BACKBONES


@dataclass(frozen=True)
class Config:
    """Every Step 1 parameter, in one validated object."""

    dataset_root: Path
    output_dir: Path
    categories: list[str]
    backbone: str
    pretrained: bool
    allow_random_fallback: bool
    image_size: int
    batch_size: int
    epochs: int
    learning_rate: float
    weight_decay: float
    seed: int
    seeds: list[int]
    device: str
    num_workers: int
    degrade_axis: str
    severities: list[int]
    n_synthetic_positives: int
    split_ratios: tuple[float, float, float]
    zoom_levels: tuple[float, ...]
    min_crop_size: int
    headroom_threshold_pp: float
    source_path: Path = Path("<unknown>")
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def crop_grid(self) -> CropGrid:
        """The action grid this run measures the ceiling of."""
        return CropGrid(zoom_levels=self.zoom_levels, min_size=self.min_crop_size)

    @property
    def cache_dir(self) -> Path:
        """Legacy root for synthetic positives.

        New callers must use :meth:`cache_dir_for_seed`; retaining this root
        keeps old manifests readable without allowing new runs to overwrite
        another seed's images.
        """
        return self.output_dir / "cache"

    def cache_dir_for_seed(self, seed: int) -> Path:
        """Seed-isolated synthetic cache used by a split manifest."""
        return self.cache_dir / f"seed_{seed}"

    def manifest_path(self, category: str, seed: int) -> Path:
        """Per-seed split manifest.

        Artefacts are namespaced by seed because the seed varies the *split*,
        not just model initialisation. Sharing one manifest across seeds would
        leave the split fixed, and the resulting error bars would capture
        optimiser noise while hiding the larger variance from which images land
        in test -- understating uncertainty in the direction that flatters the
        results.
        """
        return self.output_dir / f"manifest_{category}_s{seed}.json"

    def checkpoint_path(self, category: str, seed: int) -> Path:
        """Per-seed Baseline A checkpoint."""
        return self.output_dir / f"baseline_{category}_s{seed}.pt"

    def categories_on_disk(self) -> list[str]:
        """Categories that have at least one trained checkpoint."""
        found = {
            path.stem.removeprefix("baseline_").rsplit("_s", 1)[0]
            for path in self.output_dir.glob("baseline_*_s*.pt")
        }
        return sorted(found)


def _require(data: dict[str, Any], key: str) -> Any:
    if key not in data:
        raise KeyError(f"config is missing required key {key!r}")
    return data[key]


def load_config(path: Path) -> Config:
    """Read and validate a YAML config.

    Raises:
        KeyError: On a missing required key.
        ValueError: On an out-of-range or unrecognised value.
        FileNotFoundError: If the config file does not exist.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no config at {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    backbone = str(_require(data, "backbone"))
    if backbone not in BACKBONES:
        raise ValueError(f"unknown backbone {backbone!r}; expected one of {BACKBONES}")

    axis = str(data.get("degrade_axis", "blur"))
    if axis not in AXES:
        raise ValueError(f"unknown degrade_axis {axis!r}; expected one of {AXES}")

    severities = [int(s) for s in data.get("severities", [0])]
    for severity in severities:
        if not 0 <= severity <= MAX_SEVERITY:
            raise ValueError(f"severity {severity} outside [0, {MAX_SEVERITY}]")

    ratios = tuple(float(r) for r in data.get("split_ratios", (0.6, 0.2, 0.2)))
    if len(ratios) != 3:
        raise ValueError(f"split_ratios must have 3 entries, got {len(ratios)}")
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"split_ratios must sum to 1.0, got {sum(ratios)}")
    if any(ratio <= 0.0 for ratio in ratios):
        raise ValueError(f"split_ratios must all be positive, got {ratios}")

    zoom_levels = tuple(float(z) for z in data.get("zoom_levels", (0.5, 0.25)))
    if not zoom_levels:
        raise ValueError("zoom_levels must not be empty")
    for zoom in zoom_levels:
        if not 0.0 < zoom <= 1.0:
            raise ValueError(f"zoom levels must lie in (0, 1], got {zoom}")

    seeds = [int(v) for v in data.get("seeds", [int(data.get("seed", 0))])]
    if not seeds:
        raise ValueError("seeds must not be empty")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"seeds must be unique, got {seeds}")

    categories = [str(c) for c in data.get("categories", [])]
    if any(not category.strip() for category in categories):
        raise ValueError("categories must not contain blank names")
    if len(set(categories)) != len(categories):
        raise ValueError(f"categories must be unique, got {categories}")

    image_size = int(data.get("image_size", 224))
    if image_size < 16:
        raise ValueError(f"image_size must be at least 16, got {image_size}")

    batch_size = int(data.get("batch_size", 32))
    epochs = int(data.get("epochs", 15))
    learning_rate = float(data.get("learning_rate", 3e-4))
    weight_decay = float(data.get("weight_decay", 1e-4))
    num_workers = int(data.get("num_workers", 0))
    n_synthetic_positives = int(data.get("n_synthetic_positives", 0))
    min_crop_size = int(data.get("min_crop_size", 32))
    headroom_threshold_pp = float(data.get("headroom_threshold_pp", 2.0))
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if epochs < 1:
        raise ValueError(f"epochs must be positive, got {epochs}")
    if not math.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError(
            f"learning_rate must be finite and positive, got {learning_rate}"
        )
    if not math.isfinite(weight_decay) or weight_decay < 0.0:
        raise ValueError(
            f"weight_decay must be finite and non-negative, got {weight_decay}"
        )
    if num_workers < 0:
        raise ValueError(f"num_workers must be non-negative, got {num_workers}")
    if n_synthetic_positives < 0:
        raise ValueError(
            f"n_synthetic_positives must be non-negative, got {n_synthetic_positives}"
        )
    if min_crop_size < 1:
        raise ValueError(f"min_crop_size must be positive, got {min_crop_size}")
    if not math.isfinite(headroom_threshold_pp) or headroom_threshold_pp < 0.0:
        raise ValueError(
            "headroom_threshold_pp must be finite and non-negative, "
            f"got {headroom_threshold_pp}"
        )

    return Config(
        dataset_root=Path(_require(data, "dataset_root")).expanduser(),
        output_dir=Path(data.get("output_dir", "outputs")).expanduser(),
        categories=categories,
        backbone=backbone,
        pretrained=bool(data.get("pretrained", True)),
        allow_random_fallback=bool(data.get("allow_random_fallback", False)),
        image_size=image_size,
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        seed=int(data.get("seed", 0)),
        seeds=[int(s) for s in data.get("seeds", [int(data.get("seed", 0))])],
        device=str(data.get("device", "cuda")),
        num_workers=num_workers,
        degrade_axis=axis,
        severities=severities,
        n_synthetic_positives=n_synthetic_positives,
        split_ratios=(ratios[0], ratios[1], ratios[2]),
        zoom_levels=zoom_levels,
        min_crop_size=min_crop_size,
        headroom_threshold_pp=headroom_threshold_pp,
        source_path=path,
        extra={k: v for k, v in data.items() if k not in _KNOWN_KEYS},
    )


_KNOWN_KEYS = {
    "dataset_root",
    "output_dir",
    "categories",
    "backbone",
    "pretrained",
    "allow_random_fallback",
    "image_size",
    "batch_size",
    "epochs",
    "learning_rate",
    "weight_decay",
    "seed",
    "device",
    "num_workers",
    "degrade_axis",
    "severities",
    "n_synthetic_positives",
    "seeds",
    "split_ratios",
    "zoom_levels",
    "min_crop_size",
    "headroom_threshold_pp",
}
