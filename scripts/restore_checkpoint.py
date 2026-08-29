"""Restore a committed checkpoint into the working outputs directory.

Checkpoints live under ``checkpoints/`` and are tracked in git; ``outputs/`` is
not. This copies the former into the latter so a fresh clone can resume without
retraining, then verifies that what it restored actually loads.

Verification is the point. Copying files proves nothing -- a checkpoint saved
against a different backbone, or a manifest that no longer matches the dataset
on disk, fails only later and confusingly. Everything is loaded here instead.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

DEFAULT_SOURCE = Path("checkpoints")
DEFAULT_TARGET = Path("outputs")


def restore(source: Path, target: Path, overwrite: bool) -> list[Path]:
    """Copy every checkpointed run directory into ``target``."""
    if not source.is_dir():
        raise FileNotFoundError(f"no checkpoint directory at {source}")

    copied: list[Path] = []
    for run_dir in sorted(p for p in source.iterdir() if p.is_dir()):
        destination = target / run_dir.name
        destination.mkdir(parents=True, exist_ok=True)
        for item in sorted(run_dir.iterdir()):
            if not item.is_file():
                continue
            out = destination / item.name
            if out.exists() and not overwrite:
                print(f"  keep     {out} (exists; pass --overwrite to replace)")
                continue
            shutil.copy2(item, out)
            copied.append(out)
    return copied


def verify(target: Path) -> tuple[int, list[str]]:
    """Load every restored artefact. Returns ``(checked, problems)``."""
    problems: list[str] = []
    checked = 0

    import torch

    from activevision.data.splits import load_manifest
    from activevision.models.classifier import BinaryClassifier

    for checkpoint_path in sorted(target.rglob("baseline_*.pt")):
        category = checkpoint_path.stem.removeprefix("baseline_")
        try:
            data = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model = BinaryClassifier(data["backbone"], pretrained=False)
            model.load_state_dict(data["state_dict"])
            print(
                f"  ok       {checkpoint_path.name:28s} backbone={data['backbone']} "
                f"seed={data['seed']} weights={data.get('weights_source', '?')}"
            )
            checked += 1
        except Exception as error:  # noqa: BLE001 - report, do not abort the sweep
            problems.append(f"{checkpoint_path}: {type(error).__name__}: {error}")

        manifest_path = checkpoint_path.parent / f"manifest_{category}.json"
        if not manifest_path.is_file():
            problems.append(f"{checkpoint_path.name} has no matching manifest")
            continue
        try:
            manifest = load_manifest(manifest_path)
            missing = [
                s.path
                for s in (manifest.train + manifest.val + manifest.test)
                if not Path(s.path).is_file()
            ]
            if missing:
                problems.append(
                    f"{manifest_path.name}: {len(missing)} referenced images are "
                    f"missing (first: {missing[0]}). Regenerate the dataset with "
                    f"the seed recorded in RESUME.md -- a different split "
                    f"invalidates every recorded number."
                )
            else:
                print(f"  ok       {manifest_path.name:28s} {manifest.counts()}")
                checked += 1
        except Exception as error:  # noqa: BLE001
            problems.append(f"{manifest_path}: {type(error).__name__}: {error}")

    for policy_path in sorted(target.rglob("ppo_*.zip")):
        try:
            from sb3_contrib import MaskablePPO

            try:
                policy = MaskablePPO.load(policy_path, device="cpu")
            except Exception:  # legacy checkpoints predate action masking
                from stable_baselines3 import PPO

                policy = PPO.load(policy_path, device="cpu")
            print(
                f"  ok       {policy_path.name:28s} obs={policy.observation_space.shape} "
                f"actions={policy.action_space.n}"
            )
            checked += 1
        except Exception as error:  # noqa: BLE001
            problems.append(f"{policy_path}: {type(error).__name__}: {error}")

    return checked, problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Restore and verify a checkpoint")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)

    if not args.verify_only:
        print(f"restoring {args.source} -> {args.target}")
        copied = restore(args.source, args.target, args.overwrite)
        print(f"  copied {len(copied)} files\n")

    print("verifying:")
    checked, problems = verify(args.target)

    print()
    if problems:
        print(f"{len(problems)} problem(s):")
        for problem in problems:
            print(f"  FAIL  {problem}")
        return 1
    print(f"all {checked} artefacts loaded cleanly.")
    print("Next: py -3.14 -m pytest tests/ -q   (the section 11.4 guard "
          "re-derives Baseline A and fails if it moved)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
