"""scripts/voi_decide.py is the deployable boundary: it must fail closed end to end."""

import json
from pathlib import Path
import runpy

import pytest


def _script(loader):
    main = runpy.run_path(str(Path("scripts/voi_decide.py")), run_name="voi_decide")["main"]
    main.__globals__["load_voi_policy"] = loader
    return main


def _argv(tmp_path, candidates):
    source, output = tmp_path / "in.json", tmp_path / "out.json"
    source.write_text(json.dumps(candidates))
    return ["--input", str(source), "--output", str(output), "--model", str(tmp_path / "m"),
            "--summary", str(tmp_path / "s"), "--frozen-protocol", str(tmp_path / "f")], output


def test_writes_the_policy_decision_and_binds_supplied_paths(tmp_path):
    loaded = []

    class Policy:
        def decide(self, table):
            return {"action_key": "stop", "candidates": len(table)}

    main = _script(lambda *paths: loaded.append(paths) or Policy())
    argv, output = _argv(tmp_path, [{"action_key": "stop"}, {"action_key": "crop:0"}])
    assert main(argv) == 0
    assert json.loads(output.read_text()) == {"action_key": "stop", "candidates": 2}
    assert loaded == [(tmp_path / "m", tmp_path / "s", tmp_path / "f")]


@pytest.mark.parametrize("stage", ["load", "decide"])
def test_refusal_writes_no_decision(tmp_path, stage):
    class Policy:
        def decide(self, table):
            raise ValueError("target-only fields at inference")

    def load(*paths):
        if stage == "load":
            raise ValueError("VOI model hash does not match its audit summary")
        return Policy()

    argv, output = _argv(tmp_path, [{"action_key": "stop"}])
    with pytest.raises(ValueError):
        _script(load)(argv)
    assert not output.exists()
