from __future__ import annotations

import json
import hashlib
from pathlib import Path

import pandas as pd
import pytest

from activevision.decision.confirmation import validate_confirmation_manifest
from activevision.experiments.freeze_voi_protocol_v5 import main
from activevision.artifacts import sha256_file


def _manifest(path: Path, rows: int = 100, dataset: str = "external_factory") -> Path:
    source_dir = path.parent / f"{path.stem}-sources"
    source_dir.mkdir()
    source_paths = []
    source_hashes = []
    for index in range(rows):
        source = source_dir / f"{index}.bin"
        content = f"external-confirmation-{index}".encode()
        source.write_bytes(content)
        source_paths.append(str(source.relative_to(path.parent)))
        source_hashes.append(hashlib.sha256(content).hexdigest())
    pd.DataFrame(
        {
            "confirmation_id": [f"confirm-{index}" for index in range(rows)],
            "dataset_id": [dataset] * rows,
            "category": [f"family-{index % 3}" for index in range(rows)],
            "sample_path": source_paths,
            "source_sha256": source_hashes,
        }
    ).to_csv(path, index=False)
    return path


def test_confirmation_contract_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="required and missing"):
        validate_confirmation_manifest(tmp_path / "missing.csv")
    forbidden = _manifest(tmp_path / "forbidden.csv", dataset="mvtec_ad")
    with pytest.raises(ValueError, match="forbidden development"):
        validate_confirmation_manifest(forbidden)
    valid = _manifest(tmp_path / "valid.csv")
    with pytest.raises(ValueError, match="overlaps"):
        validate_confirmation_manifest(
            valid,
            known_source_hashes=frozenset(
                {hashlib.sha256(b"external-confirmation-1").hexdigest()}
            ),
        )
    _, audit = validate_confirmation_manifest(valid)
    assert audit.rows == 100


def test_freeze_v5_is_versioned_idempotent_and_confirmation_bound(
    tmp_path: Path,
) -> None:
    predecessor = tmp_path / "v4.json"
    predecessor.write_text('{"schema_version": 4}', encoding="utf-8")
    ledger = tmp_path / "ledger.csv"
    legacy_source = tmp_path / "legacy.bin"
    legacy_source.write_bytes(b"legacy")
    pd.DataFrame({"sample_id": ["legacy"], "sample_path": [legacy_source]}).to_csv(
        ledger, index=False
    )
    confirmation = _manifest(tmp_path / "confirmation.csv")
    exposure = tmp_path / "exposure.json"
    exposure.write_text(json.dumps({"manifest_sha256": sha256_file(confirmation),
        "custodian": "test", "acquisition_uri": "test:external",
        "acquired_at": "2026-09-01T00:00:00+00:00", "declared_at": "2026-09-02T00:00:00+00:00",
        "used_for_development": False, "prior_model_evaluations": 0}), encoding="utf-8")
    output = tmp_path / "voi_protocol_v5.json"
    arguments = [
        "--config",
        "configs/mvtec.yaml",
        "--protocol",
        "configs/voi_protocol_v5.yaml",
        "--predecessor",
        str(predecessor),
        "--ledger",
        str(ledger),
        "--confirmation-manifest",
        str(confirmation),
        "--exposure-record",
        str(exposure),
        "--output",
        str(output),
    ]
    assert main(arguments) == 0
    first = output.read_bytes()
    assert main(arguments) == 0
    assert output.read_bytes() == first
    payload = json.loads(first)
    assert payload["publication_claim_authorized"] is False
    assert payload["model_contract"]["nested_selection"].startswith("development")
    confirmation.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError):
        main(arguments)
