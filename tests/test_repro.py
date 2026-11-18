"""The lock records this environment exactly, and a backup copies, verifies and restores without overwriting."""

import json
from importlib import metadata
from pathlib import Path

import pytest

from activevision import repro


def test_the_lock_pins_the_installed_closure_and_the_check_finds_any_difference(tmp_path):
    pins = repro.closure()
    assert "activevision" not in pins and pins["numpy"] == metadata.version("numpy")
    assert all(version == metadata.version(name) for name, version in pins.items())
    lock = tmp_path / "lock.txt"
    assert repro.write_lock(lock) == pins
    assert repro.check(lock) == {}
    text = lock.read_text(encoding="utf-8")
    lock.write_text(text.replace(f"numpy=={pins['numpy']}", "numpy==0.0.1") + "not-a-package==1.0\n",
                    encoding="utf-8")
    assert repro.check(lock) == {"numpy": ("0.0.1", pins["numpy"]), "not-a-package": ("1.0", None)}


def _tree(root, files):
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")


def test_a_backup_is_verified_and_restores_only_missing_files(tmp_path):
    root, dest = tmp_path / "repo", tmp_path / "backup"
    _tree(root, {"outputs/a/one.json": "1", "outputs/b/two.csv": "2,2", "outputs/three.pt": "three"})
    files = [Path("outputs/a/one.json"), Path("outputs/b/two.csv"), Path("outputs/three.pt")]
    manifest = repro.backup(dest, root=root, files=files)
    assert set(manifest["files"]) == {p.as_posix() for p in files} and repro.verify(dest) == []
    with pytest.raises(FileExistsError, match="written once"):
        repro.backup(dest, root=root, files=files)

    (root / "outputs/b/two.csv").unlink()
    assert repro.restore(dest, root=root) == ["outputs/b/two.csv"]
    assert (root / "outputs/b/two.csv").read_text(encoding="utf-8") == "2,2"
    (root / "outputs/three.pt").write_text("changed", encoding="utf-8")
    (root / "outputs/a/one.json").unlink()
    with pytest.raises(FileExistsError, match="outputs/three.pt"):
        repro.restore(dest, root=root)
    assert not (root / "outputs/a/one.json").exists()  # nothing was copied once a conflict was found

    (dest / "files/outputs/a/one.json").write_text("tampered", encoding="utf-8")
    assert repro.verify(dest) == ["outputs/a/one.json"]
    with pytest.raises(ValueError, match="damaged"):
        repro.restore(dest, root=root)


@pytest.mark.skipif(not (repro.ROOT / repro.SEAL).is_file(), reason="needs the sealed g5 outputs")
def test_the_backup_covers_every_file_the_g5_seal_binds():
    files = {p.as_posix() for p in repro.backup_files()}
    seal = json.loads((repro.ROOT / repro.SEAL).read_text(encoding="utf-8"))
    for entry in seal["files"].values():
        assert Path(entry["path"]).resolve().relative_to(repro.ROOT.resolve()).as_posix() in files
    assert repro.SEAL.as_posix() in files and "outputs/cad3_g5_confirmation/applied.csv" in files
    assert "outputs/deploy/cad3_g5/manifest.json" in files and not any(f.startswith("docs/") for f in files)
