"""Leakage-safe source-image splits for VOI and abstention experiments."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from activevision.decision.protocol import SPLIT_NAMES


def normalized_source(path: str | Path) -> str:
    """Return a platform-independent source identity."""
    # A Windows path parsed on Linux retains backslashes as literal
    # characters, so Path.as_posix() alone is not cross-platform.
    return str(path).replace("\\", "/").casefold()


def sample_id(category: str, path: str | Path) -> str:
    """Hash category and source path so rows from one image stay together."""
    identity = f"{category.casefold()}|{normalized_source(path)}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _allocation(count: int, ratios: dict[str, float]) -> dict[str, int]:
    if count < len(SPLIT_NAMES):
        raise ValueError(
            f"need at least {len(SPLIT_NAMES)} source images per category, got {count}"
        )
    raw = {name: count * ratios[name] for name in SPLIT_NAMES}
    allocated = {name: max(1, int(raw[name])) for name in SPLIT_NAMES}
    while sum(allocated.values()) > count:
        candidates = [name for name in SPLIT_NAMES if allocated[name] > 1]
        name = max(candidates, key=lambda item: allocated[item] - raw[item])
        allocated[name] -= 1
    while sum(allocated.values()) < count:
        name = max(SPLIT_NAMES, key=lambda item: raw[item] - allocated[item])
        allocated[name] += 1
    return allocated


def build_split_manifest(
    ledger: pd.DataFrame,
    *,
    ratios: dict[str, float],
    seed: int,
) -> pd.DataFrame:
    """Assign each unique source image to one protocol split.

    The stable hash ordering makes the assignment reproducible. Category-wise
    allocation keeps all three splits represented for every category.
    """
    required = {"category", "sample_path"}
    missing = required - set(ledger.columns)
    if missing:
        raise ValueError(f"ledger is missing split columns {sorted(missing)}")
    sources = ledger[["category", "sample_path"]].drop_duplicates().copy()
    sources["sample_id"] = [
        sample_id(category, path)
        for category, path in zip(sources["category"], sources["sample_path"])
    ]
    if sources["sample_id"].duplicated().any():
        raise ValueError("sample_id collision across distinct source images")

    frames: list[pd.DataFrame] = []
    for category, frame in sources.groupby("category", sort=True):
        frame = frame.copy()
        frame["_order"] = [
            hashlib.sha256(f"{seed}|{value}".encode("utf-8")).hexdigest()
            for value in frame["sample_id"]
        ]
        frame = frame.sort_values("_order", kind="mergesort").reset_index(drop=True)
        counts = _allocation(len(frame), ratios)
        assignments: list[str] = []
        for name in SPLIT_NAMES:
            assignments.extend([name] * counts[name])
        frame["protocol_split"] = assignments
        frame["heldout_category_fold"] = str(category)
        frames.append(frame.drop(columns="_order"))
    manifest = pd.concat(frames, ignore_index=True)
    if manifest["sample_id"].duplicated().any():
        raise AssertionError("one source image was assigned more than once")
    return manifest.sort_values(
        ["category", "protocol_split", "sample_id"], kind="mergesort"
    ).reset_index(drop=True)


def attach_splits(ledger: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """Attach one split to every ledger row and reject source leakage."""
    table = ledger.copy()
    table["sample_id"] = [
        sample_id(category, path)
        for category, path in zip(table["category"], table["sample_path"])
    ]
    result = table.merge(
        manifest[["sample_id", "protocol_split", "heldout_category_fold"]],
        on="sample_id",
        how="left",
        validate="many_to_one",
    )
    if result["protocol_split"].isna().any():
        raise ValueError("split manifest does not cover every ledger source")
    leakage = result.groupby("sample_id")["protocol_split"].nunique()
    if (leakage != 1).any():
        raise ValueError("source image appears in more than one protocol split")
    return result
