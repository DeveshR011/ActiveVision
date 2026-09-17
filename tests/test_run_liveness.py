import json

import pytest

from activevision.experiments.run_liveness import effective_status, run_heartbeat


def test_legacy_running_without_heartbeat_is_not_active(tmp_path):
    (tmp_path / "status.json").write_text(json.dumps({"status": "RUNNING", "category": "cable"}))
    assert effective_status(tmp_path)["effective_status"] == "STALE_OR_INTERRUPTED"


def test_live_stale_failure_and_lock_release(tmp_path):
    with pytest.raises(ValueError):
        with run_heartbeat(tmp_path):
            state = effective_status(tmp_path)
            assert state["effective_status"] == "ACTIVE"
            timestamp = state["heartbeat"]["unix_time"]
            assert effective_status(tmp_path, now=timestamp + 91)["effective_status"] == "STALE_OR_INTERRUPTED"
            with pytest.raises(RuntimeError, match="another process"):
                with run_heartbeat(tmp_path):
                    pytest.fail("duplicate run acquired the lock")
            raise ValueError("training failed")
    assert effective_status(tmp_path)["effective_status"] == "FAILED"
    with run_heartbeat(tmp_path):
        (tmp_path / "status.json").write_text(json.dumps({"status": "COMPLETE"}))
    assert effective_status(tmp_path)["effective_status"] == "COMPLETE"


def test_keyboard_interrupt_is_recorded(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        with run_heartbeat(tmp_path):
            raise KeyboardInterrupt
    assert effective_status(tmp_path)["effective_status"] == "INTERRUPTED"
