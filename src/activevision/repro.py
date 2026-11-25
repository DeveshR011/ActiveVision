"""Keep the confirmed policy rebuildable: the exact package set it runs on, and a verified copy of its sealed files.

The sealed files (looks, restorer, ledgers, policy, seal) live under ``outputs/``, which git does not track, and the
seal records them by absolute path and sha256. Losing them loses the ability to verify the seal or export the bundle;
nothing else can rebuild them, because the hold-out has been read.

    py -3.14 -I -m activevision.repro lock                  write lock-windows-cuda.txt from this environment
    py -3.14 -I -m activevision.repro check                 compare this environment with the lock
    py -3.14 -I -m activevision.repro backup DEST           copy and verify every file below, into a new folder
    py -3.14 -I -m activevision.repro verify DEST           re-hash a backup against its manifest
    py -3.14 -I -m activevision.repro restore DEST          copy a backup's missing files back; never overwrites

A backup holds every file the g5 and g6 seals and the g6, g5 and g4 plans bind by path, the g4, g5 and g6 stage
folders, both seals, and the deployment bundles. g6 is sealed and not yet confirmed; its thresholds were fitted once, on
a calibration ledger no later design can reuse. A backup does not hold the 3CAD images: those are the dataset's, and the
g5 seal's source hashes identify them. Restore into a checkout at the same path as the original, because the seals
record absolute paths.
"""

import argparse
import hashlib
import json
import platform
import re
import shutil
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "lock-windows-cuda.txt"
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
EXTRAS = ("deploy", "onnx", "dev")
# Installed apart from the project: torch's CUDA build (pyproject leaves it out on purpose) and the application builder.
ALSO = ("torch", "torchvision", "pyinstaller")
SEAL = Path("outputs/cad3_g5_seal.json")
G6_SEAL = Path("outputs/cad3_g6_seal.json")
SEALS = (SEAL, G6_SEAL)
PLANS = (Path("outputs/cad3_g6/plan.json"), Path("outputs/cad3_g5/plan.json"), Path("outputs/cad3_g4/plan.json"))
FOLDERS = (Path("outputs/cad3_g4"), Path("outputs/cad3_g4_policy"), Path("outputs/cad3_g5"),
           Path("outputs/cad3_g5_policy"), Path("outputs/cad3_g5_confirmation"), Path("outputs/cad3_g6"),
           Path("outputs/cad3_g6_policy"))
BUNDLES = (Path("outputs/deploy/cad3_g5"), Path("outputs/deploy/cad3_g5_onnx"))
BACKUP_MANIFEST = "backup.json"


def _name(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --- the package set --------------------------------------------------------------------------

def closure(roots=("activevision", *ALSO), extras=EXTRAS):
    """Installed distributions reachable from ``roots`` (the project with ``extras``), by requirement markers."""
    from packaging.requirements import Requirement
    seen, queue = {}, [(r, set(extras) if r == "activevision" else set()) for r in roots]
    while queue:
        name, wanted = queue.pop()
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue  # an optional dependency that is not installed: not part of this environment
        key = _name(dist.metadata["Name"])
        if key in seen:
            continue
        seen[key] = dist.version
        for line in dist.requires or []:
            requirement = Requirement(line)
            if requirement.marker and not any(requirement.marker.evaluate({"extra": e}) for e in (wanted or {""})):
                continue
            queue.append((requirement.name, set(requirement.extras)))
    seen.pop("activevision", None)
    return dict(sorted(seen.items()))


def write_lock(path=LOCK):
    pins = closure()
    lines = ["# The package set the confirmed g5 policy, its deployment parity checks and the application ran on.",
             f"# Recorded {datetime.now(timezone.utc).date()} on Python {platform.python_version()}, {platform.platform()}.",
             "# The g5 seal does not record package versions; this is the environment that reproduced the confirmed",
             "# outcomes in artifacts/deploy_parity_cad3_g5*.json. Rebuild it with:",
             f"#   py -3.14 -m pip install torch=={pins.get('torch')} torchvision=={pins.get('torchvision')} "
             f"--index-url {TORCH_INDEX}",
             f"#   py -3.14 -m pip install -c {Path(path).name} -e \".[{','.join(EXTRAS)}]\" pyinstaller",
             "#   py -3.14 -I -m activevision.repro check",
             f"# python: {platform.python_version()}",
             *(f"{name}=={version}" for name, version in pins.items())]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return pins


def read_lock(path=LOCK):
    pins = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("# python: "):
            pins["python"] = line.removeprefix("# python: ").strip()
        elif line and not line.startswith("#"):
            name, _, version = line.partition("==")
            pins[_name(name)] = version
    return pins


def check(path=LOCK):
    """Differences between this environment and the lock: {name: (locked, installed or None)}."""
    differences = {}
    for name, locked in read_lock(path).items():
        if name == "python":
            installed = platform.python_version()
        else:
            try:
                installed = metadata.version(name)
            except metadata.PackageNotFoundError:
                installed = None
        if installed != locked:
            differences[name] = (locked, installed)
    return differences


# --- the sealed files ------------------------------------------------------------------------------

def backup_files(root=ROOT):
    """Repository-relative paths of everything a backup holds, after checking each exists."""
    root = Path(root)
    bound, entries = set(), []
    for seal in SEALS:
        entries += list(json.loads((root / seal).read_text(encoding="utf-8"))["files"].values())
    for plan in PLANS:
        entries += [e for e in json.loads((root / plan).read_text(encoding="utf-8"))["bindings"].values()
                    if isinstance(e, dict) and "path" in e]
    for entry in entries:
        path = Path(entry["path"])
        try:
            bound.add(path.resolve().relative_to(root.resolve()))
        except ValueError:
            raise ValueError(f"{path} is outside the repository; a backup holds repository files only") from None
    bound.update(SEALS)
    for folder in (*FOLDERS, *BUNDLES):
        if (root / folder).is_dir():
            bound.update(p.relative_to(root) for p in (root / folder).rglob("*") if p.is_file())
    missing = sorted(str(p) for p in bound if not (root / p).is_file())
    if missing:
        raise FileNotFoundError(f"missing {missing[:4]}")
    return sorted(p for p in bound if not str(p).startswith("docs"))  # documents are in git


def backup(dest, root=ROOT, files=None):
    """Copy ``files`` (default :func:`backup_files`) into a new folder ``dest`` and verify every copy."""
    root, dest = Path(root), Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"{dest} is not empty; a backup is written once, to a new folder")
    files = backup_files(root) if files is None else [Path(p) for p in files]
    try:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    manifest = {"schema": "activevision_backup_v1", "created_at": datetime.now(timezone.utc).isoformat(),
                "source_root": str(root.resolve()), "git_commit": commit, "files": {}}
    for relative in files:
        target = dest / "files" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / relative, target)
        manifest["files"][relative.as_posix()] = {"sha256": _sha256(root / relative),
                                                  "bytes": (root / relative).stat().st_size}
    (dest / BACKUP_MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    bad = verify(dest)
    if bad:
        raise OSError(f"copies differ from the originals: {bad[:4]}")
    return manifest


def verify(dest):
    """Files of the backup whose bytes no longer match the manifest (missing ones included)."""
    dest = Path(dest)
    manifest = json.loads((dest / BACKUP_MANIFEST).read_text(encoding="utf-8"))
    return [name for name, entry in manifest["files"].items()
            if not (dest / "files" / name).is_file() or _sha256(dest / "files" / name) != entry["sha256"]]


def restore(dest, root=ROOT):
    """Copy back the files that are missing. A present file that differs from the backup stops the restore before
    anything is copied: the backup never overwrites."""
    dest, root = Path(dest), Path(root)
    bad = verify(dest)
    if bad:
        raise ValueError(f"the backup itself is damaged: {bad[:4]}")
    manifest = json.loads((dest / BACKUP_MANIFEST).read_text(encoding="utf-8"))
    present = {name for name in manifest["files"] if (root / name).is_file()}
    differing = [name for name in sorted(present) if _sha256(root / name) != manifest["files"][name]["sha256"]]
    if differing:
        raise FileExistsError(f"files differ from the backup and were left alone: {differing[:4]}")
    copied = []
    for name in sorted(set(manifest["files"]) - present):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dest / "files" / name, root / name)
        copied.append(name)
    return copied


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m activevision.repro", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("lock", "check", "backup", "verify", "restore"))
    parser.add_argument("dest", nargs="?", type=Path)
    args = parser.parse_args(argv)
    if args.command == "lock":
        print(f"{len(write_lock())} packages pinned in {LOCK}")
        return 0
    if args.command == "check":
        differences = check()
        for name, (locked, installed) in differences.items():
            print(f"{name}: locked {locked}, installed {installed or 'nothing'}")
        print("matches the lock" if not differences else f"{len(differences)} differences from {LOCK.name}")
        return 1 if differences else 0
    if args.dest is None:
        parser.error(f"{args.command} needs the backup folder")
    if args.command == "backup":
        manifest = backup(args.dest)
        size = sum(e["bytes"] for e in manifest["files"].values())
        print(f"{len(manifest['files'])} files, {size / 1e9:.2f} GB, copied to {args.dest} and verified")
        return 0
    if args.command == "verify":
        bad = verify(args.dest)
        print("every file matches" if not bad else f"{len(bad)} files differ or are missing: {bad[:4]}")
        return 1 if bad else 0
    copied = restore(args.dest)
    print(f"{len(copied)} missing files restored")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
