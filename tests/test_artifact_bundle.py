from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from scripts.pretraining_artifact_bundle import restore_archive, verify_manifest


def test_bundle_verification_rejects_hash_mismatch(tmp_path: Path) -> None:
    artifact = tmp_path / "outputs" / "mvtec" / "x.txt"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("actual", encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "files": [{"path": "outputs/mvtec/x.txt", "size": 6, "sha256": "wrong"}],
    }
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_manifest(tmp_path, manifest)


def test_bundle_verification_rejects_path_traversal(tmp_path: Path) -> None:
    manifest = {
        "schema_version": 1,
        "files": [{"path": "../escape", "size": 0, "sha256": ""}],
    }
    with pytest.raises(ValueError, match="unsafe artifact path"):
        verify_manifest(tmp_path, manifest)


def test_restore_ignores_archive_members_not_covered_by_manifest(tmp_path: Path) -> None:
    archive = tmp_path / "bundle.zip"
    payload = b"safe"
    manifest = {
        "schema_version": 1,
        "files": [
            {
                "path": "outputs/mvtec/safe.txt",
                "size": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        ],
    }
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("artifact-manifest.json", json.dumps(manifest))
        bundle.writestr("outputs/mvtec/safe.txt", payload)
        bundle.writestr("unlisted.txt", b"must not extract")
    destination = tmp_path / "restore"
    destination.mkdir()
    restore_archive(destination, archive)
    assert (destination / "outputs/mvtec/safe.txt").read_bytes() == payload
    assert not (destination / "unlisted.txt").exists()
