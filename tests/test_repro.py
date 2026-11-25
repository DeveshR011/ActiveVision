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


def test_the_backup_lists_what_both_seals_and_every_plan_bind(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    _tree(root, {"outputs/g5/policy.json": "p5", "outputs/g4/ledger.csv": "l", "outputs/g6/plan_input.json": "i",
                 "outputs/g6_policy/policy.json": "p6", "outputs/g6_policy/extra.log": "x", "docs/spec.md": "s"})

    def bound(*names):
        return {n: {"path": str(root / n), "sha256": "-"} for n in names}
    _tree(root, {"outputs/g5_seal.json": json.dumps({"files": bound("outputs/g5/policy.json")}),
                 "outputs/g6_seal.json": json.dumps({"files": bound("outputs/g6_policy/policy.json",
                                                                    "outputs/g5_seal.json")}),
                 "outputs/g6/plan.json": json.dumps({"bindings": bound("outputs/g6/plan_input.json", "docs/spec.md")}),
                 "outputs/g4/plan.json": json.dumps({"bindings": bound("outputs/g4/ledger.csv")})})
    monkeypatch.setattr(repro, "SEALS", (Path("outputs/g5_seal.json"), Path("outputs/g6_seal.json")))
    monkeypatch.setattr(repro, "PLANS", (Path("outputs/g6/plan.json"), Path("outputs/g4/plan.json")))
    monkeypatch.setattr(repro, "FOLDERS", (Path("outputs/g6_policy"),))
    monkeypatch.setattr(repro, "BUNDLES", ())
    assert {p.as_posix() for p in repro.backup_files(root)} == {
        "outputs/g5_seal.json", "outputs/g6_seal.json", "outputs/g5/policy.json", "outputs/g6_policy/policy.json",
        "outputs/g6_policy/extra.log", "outputs/g6/plan_input.json", "outputs/g4/ledger.csv"}
    (root / "outputs/g6_policy/policy.json").unlink()
    with pytest.raises(FileNotFoundError, match="g6_policy"):
        repro.backup_files(root)


@pytest.mark.skipif(not all((repro.ROOT / s).is_file() for s in repro.SEALS), reason="needs the sealed g5 and g6 outputs")
def test_the_backup_covers_every_file_the_g5_and_g6_seals_bind():
    files = {p.as_posix() for p in repro.backup_files()}
    for name in repro.SEALS:
        seal = json.loads((repro.ROOT / name).read_text(encoding="utf-8"))
        for entry in seal["files"].values():
            assert Path(entry["path"]).resolve().relative_to(repro.ROOT.resolve()).as_posix() in files
        assert name.as_posix() in files
    assert "outputs/cad3_g5_confirmation/applied.csv" in files and "outputs/cad3_g6_policy/policy.json" in files
    assert "outputs/cad3_g6/plan.json" in files
    assert "outputs/deploy/cad3_g5/manifest.json" in files and not any(f.startswith("docs/") for f in files)
