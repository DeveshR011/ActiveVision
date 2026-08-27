"""Crash-safe experiment outputs and reproducibility metadata."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml

SCHEMA_VERSION = 1


def sha256_file(path: Path) -> str:
    """Return the SHA-256 of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_replace(path: Path, content: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, text=True
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, data: Any) -> None:
    """Atomically replace a JSON artefact."""
    _atomic_replace(path, json.dumps(data, indent=2, sort_keys=True) + "\n")


def atomic_write_csv(path: Path, table: pd.DataFrame) -> None:
    """Atomically replace a CSV artefact."""
    _atomic_replace(path, table.to_csv(index=False))


def experiment_provenance(
    config_path: Path,
    *,
    manifest_path: Path | None = None,
    checkpoint_path: Path | None = None,
    experiment: str,
) -> dict[str, Any]:
    """Capture the code, config, data, model, packages, and accelerator."""
    config_path = Path(config_path)
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except OSError, subprocess.CalledProcessError:
        commit = None
    try:
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except OSError, subprocess.CalledProcessError:
        dirty = None
    packages: dict[str, str] = {}
    for package in ("numpy", "pandas", "torch", "torchvision", "stable-baselines3"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = "not-installed"
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment": experiment,
        "git_commit": commit,
        "git_dirty": dirty,
        "config_path": str(config_path.resolve()),
        "config_sha256": sha256_file(config_path),
        "config": yaml.safe_load(config_path.read_text(encoding="utf-8")),
        "manifest_sha256": (
            sha256_file(manifest_path)
            if manifest_path and manifest_path.is_file()
            else None
        ),
        "checkpoint_sha256": (
            sha256_file(checkpoint_path)
            if checkpoint_path and checkpoint_path.is_file()
            else None
        ),
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": packages,
            "torch_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }
