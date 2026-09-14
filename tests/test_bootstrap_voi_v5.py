import json

import pytest

from activevision.experiments import bootstrap_voi_v5 as bootstrap


@pytest.mark.parametrize("fit", [False, True])
def test_order_and_explicit_training(tmp_path, monkeypatch, fit):
    calls = []
    for name, module in (("prepare", bootstrap.prepare_confirmation_v5),
                         ("freeze", bootstrap.freeze_voi_protocol_v5), ("train", bootstrap.train_voi_v5)):
        monkeypatch.setattr(module, "main", lambda args, name=name: calls.append((name, args)))
    output = tmp_path / "run"
    args = ["--inventory", "inventory.csv", "--acquisition", "record.json", "--output", str(output)]
    bootstrap.main(args + (["--fit"] if fit else []))
    assert [name for name, _ in calls] == ["prepare", "freeze", "train"] + (["train"] if fit else [])
    assert "--fit" not in calls[2][1]
    if fit:
        assert "--fit" in calls[3][1] and "--authorize-training" in calls[3][1]
    assert json.loads((output / "status.json").read_text())["training_performed"] is fit
    with pytest.raises(FileExistsError):
        bootstrap.main(args)


def test_failed_preparation_never_freezes_or_trains(tmp_path, monkeypatch):
    def fail(args):
        raise ValueError("unknown exposure")
    def forbidden(args):
        pytest.fail("must not proceed")
    monkeypatch.setattr(bootstrap.prepare_confirmation_v5, "main", fail)
    monkeypatch.setattr(bootstrap.freeze_voi_protocol_v5, "main", forbidden)
    monkeypatch.setattr(bootstrap.train_voi_v5, "main", forbidden)
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="unknown exposure"):
        bootstrap.main(["--inventory", "x", "--acquisition", "x", "--output", str(output), "--fit"])
    assert json.loads((output / "status.json").read_text())["stage"] == "prepare"
