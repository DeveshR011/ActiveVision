"""Fail-closed contract for a genuinely external VOI confirmation population."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REQUIRED_CONFIRMATION_COLUMNS = (
    "confirmation_id",
    "dataset_id",
    "category",
    "sample_path",
    "source_sha256",
)
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def validate_plan_rationale(plan: dict, categories) -> None:
    """Require an explicit pre-evaluation mapping rationale, not proof of transfer."""
    rationale = plan.get("checkpoint_mapping_rationale")
    if not isinstance(rationale, dict) or set(rationale) != set(categories):
        raise ValueError("checkpoint mapping rationale must cover every external category")
    if any(not isinstance(value, str) or not value.strip() for value in rationale.values()):
        raise ValueError("checkpoint mapping rationales cannot be blank")
    if not isinstance(plan.get("baseline_rationale"), str) or not plan["baseline_rationale"].strip():
        raise ValueError("baseline selection requires a rationale")
    if plan.get("uses_confirmation_outcomes_for_selection") is not False:
        raise ValueError("mapping/baseline selection must not use confirmation outcomes")


def validate_exposure_record(path: Path, manifest_path: Path) -> dict:
    """Validate a custodian declaration; never represent it as proof of no exposure."""
    from activevision.artifacts import sha256_file

    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if record.get("manifest_sha256") != sha256_file(manifest_path):
        raise ValueError("exposure record does not bind the manifest")
    for field in ("custodian", "acquisition_uri", "acquired_at", "declared_at"):
        if not isinstance(record.get(field), str) or not record[field].strip():
            raise ValueError(f"exposure record requires {field}")
    acquired = datetime.fromisoformat(record["acquired_at"])
    declared = datetime.fromisoformat(record["declared_at"])
    if acquired.tzinfo is None or declared.tzinfo is None or acquired > declared:
        raise ValueError("exposure timestamps require time zones and acquisition before declaration")
    if record.get("used_for_development") is not False:
        raise ValueError("confirmation population was used for development or status is unknown")
    if record.get("prior_model_evaluations") != 0:
        raise ValueError("confirmation population already evaluated or status is unknown")
    return {**record, "evidence_type": "custodian_attestation_not_independent_proof"}


@dataclass(frozen=True)
class ConfirmationAudit:
    rows: int
    datasets: tuple[str, ...]
    categories: tuple[str, ...]
    status: str = "EXTERNAL_CONFIRMATION_REGISTERED_UNEVALUATED"


def validate_confirmation_manifest(
    path: Path,
    *,
    forbidden_dataset_ids: tuple[str, ...] = ("mvtec_ad", "mvtec_ad_v1"),
    known_source_hashes: frozenset[str] = frozenset(),
    min_sources: int = 1,
    verify_files: bool = True,
) -> tuple[pd.DataFrame, ConfirmationAudit]:
    """Validate identity, provenance, and non-overlap without reading outcomes."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"external confirmation manifest is required and missing: {path}"
        )
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(REQUIRED_CONFIRMATION_COLUMNS) - set(table.columns)
    if missing:
        raise ValueError(f"confirmation manifest is missing {sorted(missing)}")
    table = table[list(REQUIRED_CONFIRMATION_COLUMNS)].copy()
    if table.empty or (table == "").any().any():
        raise ValueError("confirmation manifest contains no rows or blank values")
    if table["confirmation_id"].duplicated().any():
        raise ValueError("confirmation_id values must be unique")
    hashes = table["source_sha256"].str.lower()
    if not hashes.map(lambda value: bool(SHA256_PATTERN.fullmatch(value))).all():
        raise ValueError("source_sha256 values must be lowercase SHA-256 digests")
    if hashes.duplicated().any():
        raise ValueError("confirmation source hashes must be unique")
    forbidden = {value.casefold() for value in forbidden_dataset_ids}
    observed = {value.casefold() for value in table["dataset_id"]}
    overlap_datasets = forbidden & observed
    if overlap_datasets:
        raise ValueError(
            "confirmation manifest reuses forbidden development datasets: "
            f"{sorted(overlap_datasets)}"
        )
    overlap_hashes = set(hashes) & set(known_source_hashes)
    if overlap_hashes:
        raise ValueError(
            f"confirmation manifest overlaps {len(overlap_hashes)} known source hashes"
        )
    if len(table) < min_sources:
        raise ValueError(
            f"confirmation manifest needs at least {min_sources} sources, got {len(table)}"
        )
    if verify_files:
        for row in table.itertuples(index=False):
            sample_path = Path(row.sample_path)
            if not sample_path.is_absolute():
                sample_path = path.parent / sample_path
            if not sample_path.is_file():
                raise FileNotFoundError(
                    f"confirmation source is missing: {sample_path}"
                )
            digest_builder = hashlib.sha256()
            with sample_path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest_builder.update(chunk)
            digest = digest_builder.hexdigest()
            if digest != row.source_sha256.lower():
                raise ValueError(
                    f"confirmation source hash mismatch: {sample_path}"
                )
    table["source_sha256"] = hashes
    return table, ConfirmationAudit(
        rows=len(table),
        datasets=tuple(sorted(table["dataset_id"].unique())),
        categories=tuple(sorted(table["category"].unique())),
    )
