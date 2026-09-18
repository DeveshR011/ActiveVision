import json

import pytest

from activevision.experiments import finalize_expanded_calibration as finalize


@pytest.mark.parametrize("fit", [False, True])
def test_order_and_explicit_fit(tmp_path, monkeypatch, fit):
    calls = []
    def verify(path):
        calls.append("verify")
        return {"config": "config", "protocol": "protocol", "confirmation": "manifest"}, {"verified": True}
    def freeze(args):
        calls.append("freeze")
    def train(args):
        fitting = "--fit" in args
        calls.append("fit" if fitting else "audit")
        if fitting:
            assert "--authorize-training" in args
            output = args[args.index("--output") + 1]
            from pathlib import Path
            Path(output).write_text(json.dumps({"metrics": {"safety_calibration": {
                "threshold": -1, "action_rate": 0, "gain_over_stop": 0, "harmful_rate_upper_bound": 0}}}))
    monkeypatch.setattr(finalize, "verify_completed", verify)
    monkeypatch.setattr(finalize.freeze_voi_protocol_v5, "main", freeze)
    monkeypatch.setattr(finalize.train_voi_v5, "main", train)
    output = tmp_path / "run"
    args = ["--plan", "plan.json", "--exposure-record", "exposure.json", "--output", str(output)]
    finalize.main(args + (["--fit"] if fit else []))
    assert calls == ["verify", "freeze", "audit"] + (["fit"] if fit else [])
    result = json.loads((output / "status.json").read_text())
    assert result["ppo_authorized"] is False
    if fit:
        assert result["useful_actions_on_calibration"] is False


def test_invalid_completion_never_freezes_or_trains(tmp_path, monkeypatch):
    def fail(path):
        raise ValueError("outcome block binding mismatch")
    monkeypatch.setattr(finalize, "verify_completed", fail)
    monkeypatch.setattr(finalize.freeze_voi_protocol_v5, "main", lambda args: pytest.fail("must not freeze"))
    monkeypatch.setattr(finalize.train_voi_v5, "main", lambda args: pytest.fail("must not train"))
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="binding mismatch"):
        finalize.main(["--plan", "plan", "--exposure-record", "exposure", "--output", str(output), "--fit"])
    assert json.loads((output / "status.json").read_text())["stage"] == "verify"
