import json

import pandas as pd

from activevision.artifacts import sha256_file
from activevision.experiments.audit_calibration_supply import audit_supply


def test_excludes_manifest_ledger_confirmation_and_content_copies(tmp_path):
    folder = tmp_path / "item" / "train" / "good"
    folder.mkdir(parents=True)
    paths = []
    for i, data in enumerate([b"train", b"ledger", b"confirmation", b"train", b"new"]):
        path = folder / f"{i}.png"
        path.write_bytes(data)
        paths.append(path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"train": [{"path": str(paths[0])}], "val": [], "test": []}))
    ledger = pd.DataFrame([{"sample_path": str(paths[1]), "sample_id": "old",
                           "hardware_profile": "resident", "protocol_split": "calibration"}])
    confirmation = pd.DataFrame({"source_sha256": [sha256_file(paths[2])]})
    report = audit_supply(tmp_path, ["item"], [manifest], ledger, confirmation)
    assert report["candidate_count"] == 1
    assert report["duplicate_content_excluded"] == 2
    assert report["additional_required"] == 763
    assert report["training_authorized"] is False
    paths[0].unlink()
    report = audit_supply(tmp_path, ["item"], [manifest], ledger, confirmation)
    assert report["status"] == "BLOCKED_UNRESOLVED_EXCLUSIONS"
