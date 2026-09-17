"""Process-owned run lock and heartbeat; stale evidence is never called active."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time
import uuid

from activevision.artifacts import atomic_write_json


def effective_status(directory: Path, *, now=None, stale_seconds=90):
    status_path = directory / "status.json"
    result = json.loads(status_path.read_text()) if status_path.exists() else {"status": "UNKNOWN"}
    heartbeat_path = directory / "heartbeat.json"
    heartbeat = json.loads(heartbeat_path.read_text()) if heartbeat_path.exists() else None
    result["heartbeat"] = heartbeat
    if heartbeat and heartbeat.get("state") == "ACTIVE":
        age = (time.time() if now is None else now) - heartbeat["unix_time"]
        result["effective_status"] = "ACTIVE" if 0 <= age <= stale_seconds else "STALE_OR_INTERRUPTED"
    elif heartbeat and heartbeat.get("state") in ("FAILED", "INTERRUPTED"):
        result["effective_status"] = heartbeat["state"]
    elif result.get("status") == "RUNNING":
        result["effective_status"] = "STALE_OR_INTERRUPTED"
    else:
        result["effective_status"] = result.get("status", "UNKNOWN")
    return result


@contextmanager
def run_heartbeat(directory: Path, *, interval=10):
    """OS lock is released on process death; heartbeat file survives for diagnosis."""
    if interval <= 0:
        raise ValueError("heartbeat interval must be positive")
    directory.mkdir(parents=True, exist_ok=True)
    lock = (directory / "run.lock").open("a+b")
    try:
        if lock.seek(0, 2) == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        lock.close()
        raise RuntimeError("another process owns this expansion run") from error
    stop = threading.Event()
    run_id = uuid.uuid4().hex
    errors = []

    def write(state):
        atomic_write_json(directory / "heartbeat.json", {
            "state": state, "pid": os.getpid(), "run_id": run_id,
            "unix_time": time.time(), "updated_at": datetime.now(timezone.utc).isoformat()})

    def beat():
        while not stop.wait(interval):
            try:
                write("ACTIVE")
            except Exception as error:
                errors.append(str(error))
                return  # Old heartbeat becomes stale rather than claiming activity.

    thread = threading.Thread(target=beat, daemon=True)
    outcome = "FAILED"
    try:
        write("ACTIVE")
        thread.start()
        yield
        if errors:
            raise RuntimeError(f"heartbeat writes failed: {errors[0]}")
        outcome = "FINISHED"
    except KeyboardInterrupt:
        outcome = "INTERRUPTED"
        raise
    finally:
        stop.set()
        if thread.ident is not None:
            thread.join()
        try:
            write(outcome)
        finally:
            lock.close()
