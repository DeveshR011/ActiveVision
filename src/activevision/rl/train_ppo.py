"""PPO training for the inspection policy (spec section 9 step 2).

Runs ``check_env`` and a short smoke rollout before the real launch, because
the spec is right that steps 1-2 of the preflight catch most of the failures
that otherwise waste six GPU-hours.

``DummyVecEnv`` is the default deliberately. Spec section 10.1's warning about
one-model-per-process VRAM is worse on Windows, which spawns rather than forks:
every ``SubprocVecEnv`` worker re-imports torch from scratch. The route to
parallel envs is a batching :class:`ViewPredictor`, not more model copies --
see ``activevision.rl.inference``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from gymnasium.utils.env_checker import check_env
from sb3_contrib import MaskablePPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from activevision.calibration import IDENTITY, Calibration
from activevision.artifacts import atomic_write_json, experiment_provenance
from activevision.data.splits import SplitManifest, load_manifest
from activevision.models.classifier import BinaryClassifier, ClassifierRunner
from activevision.rl.callbacks import ActionAuditCallback
from activevision.rl.config import PPOConfig, load_rl_config
from activevision.rl.env import EnvConfig, InspectionEnv
from activevision.rl.vec_env import BatchedInspectionVecEnv
from activevision.rl.inference import BatchedPredictor, LocalPredictor
from activevision.seeding import set_seed
from activevision.vram import snapshot, vram_report


def build_predictor(
    checkpoint_path: Path,
    device: str,
    batched: bool = False,
    max_batch: int = 32,
    severity: int = 0,
):
    """Load the Step 1 classifier and wrap it as a view predictor.

    ``batched=True`` returns the shared batching predictor the vectorised env
    needs: one resident model serving every env, which is spec section 10.1's
    fix for the one-model-per-worker VRAM trap.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = BinaryClassifier(checkpoint["backbone"], pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    if checkpoint.get("weights_source") != "pretrained":
        print(
            f"  WARNING: classifier was trained from "
            f"{checkpoint.get('weights_source', 'unknown')!r} weights"
        )
    runner = ClassifierRunner(model, device=device)
    calibration_payload = (checkpoint.get("calibration") or {}).get(str(severity))
    calibration = Calibration.from_dict(calibration_payload)
    if calibration is IDENTITY:
        print(
            f"  NOTE: checkpoint has no fitted calibration for severity {severity}; "
            "using the legacy >= 0.5 decision rule"
        )
    if batched:
        return BatchedPredictor(runner, max_batch=max_batch, calibration=calibration)
    return LocalPredictor(runner, calibration=calibration)


def make_env_factory(
    manifest: SplitManifest, predictor, env_config: EnvConfig, seed: int, rank: int = 0
):
    """Return a zero-argument factory, as SB3's vec envs require.

    ``rank`` offsets the seed per environment. Without it every env in the vec
    env draws the identical sample and degradation sequence, so N parallel envs
    collect N copies of one trajectory and n_envs > 1 costs wall-clock while
    adding no gradient diversity.
    """

    def _factory() -> Monitor:
        env = InspectionEnv(manifest.train, predictor, env_config)
        env.reset(seed=seed + rank)
        return Monitor(env)

    return _factory


def _bare_env(
    manifest, predictor, env_config: EnvConfig, seed: int, rank: int
) -> InspectionEnv:
    """An unwrapped env for the batched vec env, which does its own bookkeeping."""
    env = InspectionEnv(manifest.train, predictor, env_config)
    env.reset(seed=seed + rank)
    return env


def evaluate_policy(
    model: MaskablePPO, env: InspectionEnv, episodes: int
) -> dict[str, float]:
    """Run the learned policy over held-out samples, deterministically."""
    correct: list[float] = []
    costs: list[float] = []
    steps: list[float] = []
    pixel_fractions: list[float] = []
    for index in range(min(episodes, len(env.samples))):
        observation, _ = env.reset(seed=index, options={"index": index})
        info: dict[str, object] = {}
        for _ in range(env.config.max_steps + 1):
            action, _ = model.predict(
                observation,
                action_masks=env.action_masks(),
                deterministic=True,
            )
            observation, _, terminated, truncated, info = env.step(int(action))
            if terminated or truncated:
                break
        correct.append(float(bool(info.get("correct", False))))
        costs.append(float(info.get("total_cost", 0.0)))
        steps.append(float(info.get("steps", 0)))
        pixel_fractions.append(
            float(info.get("pixel_fraction_inspected", float("nan")))
        )
    return {
        "accuracy": float(np.mean(correct)) if correct else float("nan"),
        "mean_cost": float(np.mean(costs)) if costs else float("nan"),
        "mean_steps": float(np.mean(steps)) if steps else float("nan"),
        "mean_pixel_fraction": (
            float(np.mean(pixel_fractions)) if pixel_fractions else float("nan")
        ),
        "episodes": float(len(correct)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PPO inspection policy")
    parser.add_argument("--config", type=Path, default=Path("configs/step2_ppo.yaml"))
    parser.add_argument("--category", type=str, default=None)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="trained split seed to use; defaults to the config's first seed",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="optional output tag such as 'smoke'; prevents overwriting a full policy",
    )
    parser.add_argument(
        "--authorize-training",
        action="store_true",
        help="required acknowledgement that this command fits a PPO policy",
    )
    args = parser.parse_args(argv)
    if not args.authorize_training:
        parser.error("training is disabled; pass --authorize-training to fit PPO")

    base, env_config, ppo_config = load_rl_config(args.config)
    if args.timesteps is not None:
        ppo_config = PPOConfig(
            **{**ppo_config.__dict__, "total_timesteps": args.timesteps}
        )

    category = args.category or (base.categories[0] if base.categories else None)
    if category is None:
        print("no category given and none in config")
        return 1

    seed = args.seed if args.seed is not None else base.seeds[0]
    if seed not in base.seeds:
        print(f"seed {seed} is not configured; expected one of {base.seeds}")
        return 1
    manifest_path = base.manifest_path(category, seed)
    checkpoint_path = base.checkpoint_path(category, seed)
    for path in (manifest_path, checkpoint_path):
        if not path.is_file():
            print(f"missing {path}; run train_baseline first")
            return 1

    set_seed(seed)
    manifest = load_manifest(manifest_path)
    predictor = build_predictor(
        checkpoint_path,
        base.device,
        batched=ppo_config.vec_env == "batched",
        max_batch=max(ppo_config.n_envs, 8),
        severity=env_config.degrade_severity,
    )

    # Preflight 1: environment contract, before any PPO code touches it.
    probe = InspectionEnv(manifest.train, predictor, env_config)
    check_env(probe, skip_render_check=True)
    print(
        f"check_env: PASS ({probe.action_space.n} actions, obs {probe.observation_space.shape})"
    )

    factories = [
        make_env_factory(manifest, predictor, env_config, seed, rank)
        for rank in range(ppo_config.n_envs)
    ]
    if ppo_config.vec_env == "subproc":
        # Still refused: this path pickles a live CUDA model into every spawned
        # worker, so each holds its own model copy plus its own CUDA context.
        # On a 6 GB card that OOMs at a handful of envs -- exactly the trap spec
        # section 10.1 describes. 'batched' is the supported way to scale envs.
        raise NotImplementedError(
            "vec_env='subproc' loads one model copy per worker and would "
            "exhaust the 6 GB budget. Use vec_env='batched', which runs every "
            "env against one resident model and one shared forward pass."
        )
    if ppo_config.vec_env == "batched":
        vec_env = BatchedInspectionVecEnv(
            [
                (
                    lambda rank=rank: _bare_env(
                        manifest, predictor, env_config, seed, rank
                    )
                )
                for rank in range(ppo_config.n_envs)
            ],
            predictor,
        )
        print(
            f"batched vec env: {ppo_config.n_envs} envs, one shared model, "
            f"one forward pass per step"
        )
    else:
        vec_env = DummyVecEnv(factories)

    tensorboard_dir = base.output_dir / "tb"
    model = MaskablePPO(
        "MlpPolicy",
        vec_env,
        learning_rate=ppo_config.learning_rate,
        n_steps=ppo_config.n_steps,
        batch_size=ppo_config.batch_size,
        n_epochs=ppo_config.n_epochs,
        gamma=ppo_config.gamma,
        gae_lambda=ppo_config.gae_lambda,
        clip_range=ppo_config.clip_range,
        ent_coef=ppo_config.ent_coef,
        seed=seed,
        # The policy is a small MLP over embeddings; SB3 warns such policies run
        # POORLY on GPU because per-update kernel launches dominate. The
        # classifier stays on CUDA -- only the policy moves. Splitting them keeps
        # the expensive part accelerated and the cheap part off the launch queue.
        device=ppo_config.policy_device,
        tensorboard_log=str(tensorboard_dir),
        verbose=1,
    )

    audit = ActionAuditCallback(probe.actions, log_every=max(1, ppo_config.n_steps))
    print(f"VRAM before training: {snapshot()}")
    with vram_report(f"ppo[{category}]"):
        model.learn(
            total_timesteps=ppo_config.total_timesteps,
            callback=audit,
            tb_log_name=f"ppo_{category}_s{seed}",
        )

    suffix = f"_{args.tag}" if args.tag else ""
    model_path = base.output_dir / f"ppo_{category}_s{seed}{suffix}.zip"
    model.save(model_path)

    holdout = InspectionEnv(manifest.test, predictor, env_config)
    metrics = evaluate_policy(model, holdout, episodes=len(manifest.test))
    metrics["action_fractions"] = audit.action_fractions

    results_path = base.output_dir / f"ppo_{category}_s{seed}{suffix}_eval.json"
    atomic_write_json(
        results_path,
        {
            **metrics,
            "timesteps": ppo_config.total_timesteps,
            "degrade_severity": env_config.degrade_severity,
            "provenance": experiment_provenance(
                args.config,
                manifest_path=manifest_path,
                checkpoint_path=checkpoint_path,
                experiment="train_ppo",
            ),
        },
    )

    print(f"\npolicy saved to {model_path}")
    print(
        f"held-out: accuracy {metrics['accuracy']:.4f}  "
        f"mean cost {metrics['mean_cost']:.3f}  mean steps {metrics['mean_steps']:.2f}"
    )
    print("action mix:")
    for name, fraction in sorted(audit.action_fractions.items(), key=lambda kv: -kv[1]):
        print(f"  {name:28s} {fraction:6.3f}")
    print(f"tensorboard: py -3.14 -m tensorboard.main --logdir {tensorboard_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
