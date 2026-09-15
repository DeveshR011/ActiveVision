from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from activevision.artifacts import sha256_file
from activevision.experiments.train_voi_v5 import main
from activevision.decision.ranking import model_contract
from tests.test_voi_ranking import _ledger


def test_v5_audit_binds_exact_protocol_and_ledger(tmp_path: Path, monkeypatch) -> None:
    ledger = tmp_path / "ledger.csv"
    dev, cal = _ledger(), _ledger("calibration")
    cal.sample_id = "cal-" + cal.sample_id
    cal.sample_index += 100
    pd.concat([dev, cal]).to_csv(ledger, index=False)
    protocol = Path("configs/voi_protocol_v5.yaml")
    frozen = tmp_path / "voi_protocol_v5.json"
    frozen.write_text(
        json.dumps(
            {
                "schema_version": 5,
                "model_contract": model_contract(),
                "input_hashes": {
                    "protocol": sha256_file(protocol),
                    "unified_ledger": sha256_file(ledger),
                },
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "audit.json"
    arguments = [
        "--protocol",
        str(protocol),
        "--frozen-protocol",
        str(frozen),
        "--input",
        str(ledger),
        "--output",
        str(output),
    ]
    with pytest.raises(ValueError, match="statistically infeasible"):
        main(arguments)
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["training_performed"] is False
    assert payload["status"] == "VOI_V5_BLOCKED_CALIBRATION_INFEASIBLE"
    assert payload["metrics"]["legacy_test_rows_used"] == 0
    def forbidden(*args, **kwargs):
        pytest.fail("infeasible calibration must fail before model selection")
    monkeypatch.setattr("activevision.experiments.train_voi_v5.nested_group_model_selection", forbidden)
    previous_audit = output.read_bytes()
    with pytest.raises(ValueError, match="statistically infeasible"):
        main(arguments + ["--fit", "--authorize-training"])
    assert output.read_bytes() == previous_audit
    assert output.with_name("audit_blocked.json").is_file()
    original = frozen.read_text(encoding="utf-8")
    obsolete = json.loads(original)
    obsolete.pop("model_contract")
    frozen.write_text(json.dumps(obsolete), encoding="utf-8")
    with pytest.raises(ValueError, match="model contract differs"):
        main(arguments)
    frozen.write_text(original, encoding="utf-8")
    ledger.write_text("protocol_split,hardware_profile\ntest,resident\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not bind"):
        main(arguments)
