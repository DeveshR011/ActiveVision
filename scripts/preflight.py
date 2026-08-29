"""The preflight checklist (spec section 11.3), as a runnable script.

Run this before every real training launch, not once at the start of the
project. Checks 1-2 alone catch the majority of "why did this six-hour run
produce garbage" failures, in under a minute.

Checks that do not yet apply at Step 1 are reported as SKIPPED **with a
reason**, never silently omitted, so this script grows into Step 2 without
losing coverage.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from activevision.config import Config, load_config
from activevision.data.mvtec import MVTecDataset, list_categories
from activevision.data.splits import SplitManifest, build_splits, load_manifest
from activevision.metrics import evaluate
from activevision.models.classifier import (
    BinaryClassifier,
    ClassifierRunner,
    train_classifier,
)
from activevision.seeding import set_seed
from activevision.vram import empty_cache, snapshot

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"


@dataclass
class Result:
    name: str
    status: str
    detail: str


def _loader(
    samples: list, config: Config, severity: int = 0, shuffle: bool = False
) -> DataLoader:
    return DataLoader(
        MVTecDataset(
            samples,
            image_size=config.image_size,
            degrade_axis=config.degrade_axis,
            degrade_severity=severity,
            seed=config.seed,
        ),
        batch_size=min(config.batch_size, 8),
        shuffle=shuffle,
        num_workers=0,
    )


def check_environment(config: Config) -> Result:
    """1. Interpreter, torch, and CUDA are what the project expects."""
    if sys.version_info < (3, 14):
        return Result(
            "environment", FAIL, f"python {sys.version_info[:2]}, need >= 3.14"
        )
    if not torch.cuda.is_available():
        return Result(
            "environment", FAIL, f"torch {torch.__version__} reports no CUDA device"
        )
    state = snapshot()
    return Result(
        "environment",
        PASS,
        f"python {sys.version_info.major}.{sys.version_info.minor}, "
        f"torch {torch.__version__}, {torch.cuda.get_device_name(0)}, "
        f"{state.total_mb:.0f} MiB",
    )


def check_dataset(config: Config) -> Result:
    """2. Dataset root exists and yields categories."""
    if not config.dataset_root.is_dir():
        return Result("dataset", FAIL, f"no dataset at {config.dataset_root}")
    categories = config.categories or list_categories(config.dataset_root)
    if not categories:
        return Result("dataset", FAIL, f"no categories under {config.dataset_root}")
    return Result("dataset", PASS, f"{len(categories)} categories: {categories}")


def check_splits(config: Config) -> Result:
    """3. The re-split protocol produces usable, non-leaking, two-class splits."""
    category = (config.categories or list_categories(config.dataset_root))[0]
    manifest = build_splits(
        config.dataset_root, category, seed=config.seed, ratios=config.split_ratios
    )
    for name, part in (
        ("train", manifest.train),
        ("val", manifest.val),
        ("test", manifest.test),
    ):
        if {s.label for s in part} != {0, 1}:
            return Result("splits", FAIL, f"{name} split is single-class")
    paths = [{s.path for s in p} for p in (manifest.train, manifest.val, manifest.test)]
    if paths[0] & paths[1] or paths[0] & paths[2] or paths[1] & paths[2]:
        return Result("splits", FAIL, "splits overlap -- data leak")
    return Result("splits", PASS, f"{category}: {manifest.counts()}, no leakage")


def check_real_artifacts(config: Config) -> Result:
    """Validate every manifest/checkpoint pair and exercise real batched inference."""
    from sb3_contrib.common.maskable.utils import get_action_masks, is_masking_supported

    from activevision.rl.config import load_rl_config
    from activevision.rl.env import InspectionEnv
    from activevision.rl.train_ppo import build_predictor
    from activevision.rl.vec_env import BatchedInspectionVecEnv

    categories = config.categories or list_categories(config.dataset_root)
    missing: list[str] = []
    pairs: list[tuple[str, int, SplitManifest, Path]] = []
    for seed in config.seeds:
        for category in categories:
            manifest_path = config.manifest_path(category, seed)
            checkpoint_path = config.checkpoint_path(category, seed)
            for path in (manifest_path, checkpoint_path):
                if not path.is_file():
                    missing.append(str(path))
            if not manifest_path.is_file() or not checkpoint_path.is_file():
                continue
            manifest = load_manifest(manifest_path)
            if manifest.category != category or manifest.seed != seed:
                return Result(
                    "real_artifacts",
                    FAIL,
                    f"identity mismatch in {manifest_path}",
                )
            parts = [manifest.train, manifest.val, manifest.test]
            paths = [{sample.path for sample in part} for part in parts]
            if paths[0] & paths[1] or paths[0] & paths[2] or paths[1] & paths[2]:
                return Result(
                    "real_artifacts", FAIL, f"split leakage in {manifest_path}"
                )
            for sample in sum(parts, []):
                if not Path(sample.path).is_file():
                    return Result(
                        "real_artifacts", FAIL, f"missing sample {sample.path}"
                    )
                if sample.mask_path and not Path(sample.mask_path).is_file():
                    return Result(
                        "real_artifacts", FAIL, f"missing mask {sample.mask_path}"
                    )
                if sample.synthetic:
                    expected = config.cache_dir_for_seed(seed).resolve()
                    try:
                        Path(sample.path).resolve().relative_to(expected)
                    except ValueError:
                        return Result(
                            "real_artifacts",
                            FAIL,
                            f"seed {seed} synthetic cache escapes {expected}: {sample.path}",
                        )
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=True
            )
            if checkpoint.get("seed") != seed:
                return Result(
                    "real_artifacts", FAIL, f"seed mismatch in {checkpoint_path}"
                )
            required = {str(severity) for severity in config.severities}
            calibration = checkpoint.get("calibration") or {}
            if not required.issubset(calibration):
                return Result(
                    "real_artifacts",
                    FAIL,
                    f"missing calibration {sorted(required - set(calibration))} in {checkpoint_path}",
                )
            pairs.append((category, seed, manifest, checkpoint_path))
    if missing:
        return Result(
            "real_artifacts", FAIL, f"missing {len(missing)} files; first: {missing[0]}"
        )
    if not pairs:
        return Result("real_artifacts", SKIP, "no complete trained artifact pairs")

    category, seed, manifest, checkpoint_path = pairs[0]
    # The key distinction from the old constant-predictor smoke test: load one
    # real checkpoint and batch actual validation images through the real vec env.
    _, env_config, _ = load_rl_config(config.source_path)
    predictor = build_predictor(
        checkpoint_path,
        config.device,
        batched=True,
        max_batch=2,
        severity=env_config.degrade_severity,
    )
    vec = BatchedInspectionVecEnv(
        [lambda: InspectionEnv(manifest.val, predictor, env_config) for _ in range(2)],
        predictor,
    )
    try:
        vec.reset()
        if not is_masking_supported(vec):
            return Result(
                "real_artifacts", FAIL, "real batched environment lost action masks"
            )
        masks = np.asarray(get_action_masks(vec), dtype=bool)
        expected_shape = (vec.num_envs, vec.action_space.n)
        if masks.shape != expected_shape or not masks[:, 0].all():
            return Result(
                "real_artifacts",
                FAIL,
                f"invalid action masks {masks.shape}; expected {expected_shape} with STOP enabled",
            )
        next_observations, rewards, _, _ = vec.step(np.zeros(2, dtype=np.int64))
    finally:
        vec.close()
    if not np.all(np.isfinite(next_observations)) or not np.all(np.isfinite(rewards)):
        return Result(
            "real_artifacts", FAIL, "real batched rollout produced non-finite values"
        )
    return Result(
        "real_artifacts",
        PASS,
        f"{len(pairs)} pairs valid; real batched rollout passed on {category} seed {seed}",
    )


def check_smoke_run(config: Config) -> Result:
    """4. A tiny end-to-end training run completes without crashing."""
    category = (config.categories or list_categories(config.dataset_root))[0]
    set_seed(config.seed)
    manifest = build_splits(
        config.dataset_root, category, seed=config.seed, ratios=config.split_ratios
    )
    model = BinaryClassifier(config.backbone, pretrained=False)
    history = train_classifier(
        model,
        _loader(manifest.train, config, shuffle=True),
        _loader(manifest.val, config),
        epochs=1,
        device=config.device,
        verbose=False,
    )
    return Result(
        "smoke_run",
        PASS,
        f"1 epoch on {category}, loss {history['train_loss'][0]:.4f}, "
        f"val_acc {history['val_accuracy'][0]:.4f}",
    )


def check_finite_values(config: Config) -> Result:
    """5. Losses, probabilities, and embeddings are finite (no NaN/Inf)."""
    category = (config.categories or list_categories(config.dataset_root))[0]
    set_seed(config.seed)
    manifest = build_splits(
        config.dataset_root, category, seed=config.seed, ratios=config.split_ratios
    )
    model = BinaryClassifier(config.backbone, pretrained=False)
    history = train_classifier(
        model,
        _loader(manifest.train, config, shuffle=True),
        epochs=1,
        device=config.device,
        verbose=False,
    )
    if not all(np.isfinite(history["train_loss"])):
        return Result(
            "finite_values", FAIL, f"non-finite loss: {history['train_loss']}"
        )
    runner = ClassifierRunner(model, device=config.device)
    labels, prediction, _ = runner.predict_loader(_loader(manifest.test, config))
    for name, array in (
        ("logits", prediction.logits),
        ("prob", prediction.prob),
        ("embedding", prediction.embedding),
    ):
        if not np.all(np.isfinite(array)):
            return Result("finite_values", FAIL, f"non-finite {name}")
    if not np.all((prediction.prob >= 0.0) & (prediction.prob <= 1.0)):
        return Result("finite_values", FAIL, "probabilities outside [0, 1]")
    report = evaluate(labels, prediction.prob)
    return Result(
        "finite_values",
        PASS,
        f"all finite; acc {report.accuracy:.4f}, ece {report.ece:.4f}",
    )


def check_determinism(config: Config) -> Result:
    """6. Two identical-seed runs produce matching trajectories."""
    category = (config.categories or list_categories(config.dataset_root))[0]
    manifest = build_splits(
        config.dataset_root, category, seed=config.seed, ratios=config.split_ratios
    )
    losses = []
    for _ in range(2):
        set_seed(config.seed)
        model = BinaryClassifier(config.backbone, pretrained=False)
        history = train_classifier(
            model,
            _loader(manifest.train, config, shuffle=True),
            epochs=1,
            device=config.device,
            verbose=False,
        )
        losses.append(history["train_loss"][0])
    if abs(losses[0] - losses[1]) > 1e-4:
        return Result(
            "determinism", FAIL, f"losses diverged: {losses[0]:.6f} vs {losses[1]:.6f}"
        )
    return Result(
        "determinism", PASS, f"identical seeds gave loss {losses[0]:.6f} twice"
    )


def check_vram_headroom(config: Config) -> Result:
    """7. VRAM returns to baseline after the model is released."""
    empty_cache()
    baseline = snapshot().allocated_mb
    model = BinaryClassifier(config.backbone, pretrained=False)
    runner = ClassifierRunner(model, device=config.device)
    runner.predict(
        torch.randn(config.batch_size, 3, config.image_size, config.image_size)
    )
    peak = snapshot().allocated_mb
    del runner, model
    empty_cache()
    after = snapshot().allocated_mb
    if after > baseline + 1.0:
        return Result(
            "vram_headroom",
            FAIL,
            f"leak: baseline {baseline:.1f} -> {after:.1f} MiB after release",
        )
    return Result(
        "vram_headroom",
        PASS,
        f"peak {peak:.1f} MiB at batch {config.batch_size}, returned to {after:.1f} MiB; "
        f"{snapshot().total_mb - peak:.0f} MiB headroom",
    )


def check_env_contract(config: Config) -> Result:
    """8. Gymnasium check_env against the real environment (spec section 11.1).

    Runs before any PPO code touches the env: it catches shape, dtype and
    API-contract bugs that otherwise surface as cryptic SB3 errors hours into a
    training run.
    """
    from gymnasium.utils.env_checker import check_env

    from activevision.rl.env import EnvConfig, InspectionEnv
    from activevision.rl.inference import ConstantPredictor

    category = (config.categories or list_categories(config.dataset_root))[0]
    manifest = build_splits(
        config.dataset_root, category, seed=config.seed, ratios=config.split_ratios
    )
    resolutions = tuple(sorted({config.image_size // 2, config.image_size}))
    env_config = EnvConfig(
        max_steps=8,
        base_resolution=config.image_size,
        resolution_levels=resolutions,
        zoom_levels=config.zoom_levels,
        min_crop_size=config.min_crop_size,
    )
    env = InspectionEnv(manifest.train, ConstantPredictor(0.9, 16), env_config)
    check_env(env, skip_render_check=True)
    return Result(
        "gym_check_env",
        PASS,
        f"{env.action_space.n} actions, obs {env.observation_space.shape}",
    )


def check_parallel_env_vram(config: Config) -> Result:
    """9. VRAM under the real vec-env config, before a multi-hour launch.

    Only DummyVecEnv is exercised, because SubprocVecEnv is deliberately
    refused in train_ppo: it would load one model copy per worker and exhaust
    the 6 GB budget (spec section 10.1, worse on Windows which spawns rather
    than forks).
    """
    from stable_baselines3.common.vec_env import DummyVecEnv

    from activevision.rl.env import EnvConfig

    category = (config.categories or list_categories(config.dataset_root))[0]
    manifest = build_splits(
        config.dataset_root, category, seed=config.seed, ratios=config.split_ratios
    )
    env_config = EnvConfig(
        max_steps=8,
        base_resolution=config.image_size,
        resolution_levels=tuple(sorted({config.image_size // 2, config.image_size})),
        zoom_levels=config.zoom_levels,
        min_crop_size=config.min_crop_size,
    )
    empty_cache()
    before = snapshot().allocated_mb
    n_envs = 4
    vec = DummyVecEnv(
        [
            (lambda rank=rank: _seeded_env(manifest, env_config, config.seed, rank))
            for rank in range(n_envs)
        ]
    )
    vec.reset()
    for _ in range(20):
        vec.step(np.array([0] * n_envs))
    peak = snapshot().allocated_mb
    vec.close()
    empty_cache()
    return Result(
        "parallel_env_vram",
        PASS,
        f"{n_envs} DummyVecEnv envs used {peak - before:.1f} MiB; "
        f"{snapshot().total_mb - peak:.0f} MiB headroom. SubprocVecEnv is refused by design.",
    )


def _seeded_env(manifest, env_config, seed: int, rank: int):
    """One env per rank with a distinct seed, matching train_ppo's factory."""
    from activevision.rl.env import InspectionEnv
    from activevision.rl.inference import ConstantPredictor

    env = InspectionEnv(manifest.train, ConstantPredictor(0.9, 16), env_config)
    env.reset(seed=seed + rank)
    return env


CHECKS: list[Callable[[Config], Result]] = [
    check_environment,
    check_dataset,
    check_splits,
    check_real_artifacts,
    check_smoke_run,
    check_finite_values,
    check_determinism,
    check_vram_headroom,
    check_env_contract,
    check_parallel_env_vram,
]

NON_TRAINING_CHECKS: list[Callable[[Config], Result]] = [
    check_environment,
    check_dataset,
    check_splits,
    check_real_artifacts,
    check_vram_headroom,
    check_env_contract,
    check_parallel_env_vram,
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Preflight checklist (spec section 11.3)"
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/step1_oracle.yaml")
    )
    parser.add_argument(
        "--artifacts-only",
        action="store_true",
        help=(
            "run every non-training check, including all persisted artifacts, "
            "one real batched rollout, environment contracts, and VRAM"
        ),
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    print(f"preflight against {args.config}\n" + "-" * 78)

    results: list[Result] = []
    checks = NON_TRAINING_CHECKS if args.artifacts_only else CHECKS
    for check in checks:
        try:
            result = check(config)
        except Exception as error:  # noqa: BLE001 - a failing check must not abort the run
            result = Result(
                check.__name__.removeprefix("check_"),
                FAIL,
                f"{type(error).__name__}: {error}",
            )
            traceback.print_exc()
        results.append(result)
        print(f"[{result.status}] {result.name:20s} {result.detail}")

    print("-" * 78)
    failed = [r for r in results if r.status == FAIL]
    skipped = [r for r in results if r.status == SKIP]
    print(
        f"{len(results) - len(failed) - len(skipped)} passed, "
        f"{len(failed)} failed, {len(skipped)} skipped"
    )
    if skipped:
        print("skipped (not silently omitted):")
        for result in skipped:
            print(f"  - {result.name}: {result.detail}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
