from __future__ import annotations

from pathlib import Path

import pytest

from activevision.experiments.freeze_voi_protocol import main


def test_frozen_protocol_is_idempotent_but_refuses_changed_inputs(tmp_path: Path) -> None:
    inputs = {}
    for name in (
        "ledger",
        "voi",
        "abstention",
        "restoration",
        "cascade",
        "sequential",
    ):
        path = tmp_path / f"{name}.txt"
        path.write_text(name, encoding="utf-8")
        inputs[name] = path
    output = tmp_path / "voi_protocol_v4.json"
    arguments = [
        "--config",
        "configs/mvtec.yaml",
        "--protocol",
        "configs/voi_protocol.yaml",
        "--ledger",
        str(inputs["ledger"]),
        "--voi-splits",
        str(inputs["voi"]),
        "--abstention-splits",
        str(inputs["abstention"]),
        "--restoration-evaluation",
        str(inputs["restoration"]),
        "--paired-cascade",
        str(inputs["cascade"]),
        "--sequential-oracle",
        str(inputs["sequential"]),
        "--output",
        str(output),
    ]
    assert main(arguments) == 0
    original = output.read_bytes()
    assert main(arguments) == 0
    assert output.read_bytes() == original

    inputs["ledger"].write_text("changed", encoding="utf-8")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        main(arguments)
