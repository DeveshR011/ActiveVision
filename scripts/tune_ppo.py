"""PPO hyperparameter search (spec section 5, fairness of the E-vs-G comparison).

The cascade baseline gets its thresholds fitted on validation data. Comparing a
tuned cascade against PPO on untouched library defaults would not be a fair
test of "does RL beat a well-tuned heuristic" -- it would be a test of whether
default hyperparameters happen to work.

So this grids over the handful of PPO settings that actually matter here and
selects on the **validation** split. Test data is never touched during
selection, exactly as in ``tune_thresholds``.

Selection objective is the same one the agent optimises and the cascade is
tuned against: ``accuracy - cost_weight * mean_cost``. Using accuracy alone
would pick whichever setting spends the most compute.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import pandas as pd
from stable_baselines3 import PPO

from activevision.data.splits import load_manifest
from activevision.rl.config import load_rl_config
from activevision.rl.env import InspectionEnv
from activevision.rl.train_ppo import build_predictor, evaluate_policy
from activevision.rl.vec_env import BatchedInspectionVecEnv
from activevision.seeding import set_seed


def train_and_score(
    base,
    env_config,
    manifest,
    predictor,
    params: dict[str, float],
    n_envs: int,
    timesteps: int,
    cost_weight: float,
    seed: int,
    policy_device: str,
) -> dict[str, object]:
    """Train one configuration and score it on the validation split."""
    set_seed(seed)
    vec = BatchedInspectionVecEnv(
        [
            (lambda rank=rank: _env(manifest.train, predictor, env_config, seed, rank))
            for rank in range(n_envs)
        ],
        predictor,
    )
    model = PPO(
        "MlpPolicy",
        vec,
        learning_rate=params["learning_rate"],
        n_steps=int(params["n_steps"]),
        batch_size=int(params["batch_size"]),
        n_epochs=int(params["n_epochs"]),
        gamma=params["gamma"],
        ent_coef=params["ent_coef"],
        seed=seed,
        device=policy_device,
        verbose=0,
    )
    started = time.perf_counter()
    model.learn(total_timesteps=timesteps)
    elapsed = time.perf_counter() - started

    # Selection happens on validation. Test stays untouched.
    validation = InspectionEnv(manifest.val, predictor, env_config)
    metrics = evaluate_policy(model, validation, episodes=len(manifest.val))
    score = metrics["accuracy"] - cost_weight * metrics["mean_cost"]
    return {
        **params,
        "val_accuracy": metrics["accuracy"],
        "val_cost": metrics["mean_cost"],
        "val_steps": metrics["mean_steps"],
        "score": score,
        "train_seconds": elapsed,
    }


def _env(samples, predictor, env_config, seed: int, rank: int) -> InspectionEnv:
    env = InspectionEnv(samples, predictor, env_config)
    env.reset(seed=seed + rank)
    return env


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PPO hyperparameter search")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/train_full_smallcnn.yaml")
    )
    parser.add_argument(
        "--category",
        default=None,
        help="category to tune, or 'all' to tune each one separately",
    )
    parser.add_argument("--timesteps", type=int, default=20000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--cost-weight", type=float, default=0.05)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="trained split seed to tune on; defaults to the config's first seed",
    )
    args = parser.parse_args(argv)

    base, env_config, ppo_config = load_rl_config(args.config)
    seed = args.seed if args.seed is not None else base.seeds[0]
    if seed not in base.seeds:
        parser.error(f"seed {seed} is not configured; expected one of {base.seeds}")
    available = base.categories_on_disk()
    if not available:
        parser.error(f"no trained checkpoints in {base.output_dir}")
    if args.category == "all":
        categories = available
    elif args.category:
        categories = [args.category]
    else:
        categories = [base.categories[0] if base.categories else available[0]]

    for category in categories:
        tune_one(base, env_config, ppo_config, category, seed, args)
    if args.category == "all":
        (base.output_dir / f"ppo_tuning_complete_s{seed}.json").write_text(
            json.dumps({"seed": seed, "categories": categories}, indent=2),
            encoding="utf-8",
        )
    return 0


def tune_one(base, env_config, ppo_config, category: str, seed: int, args) -> None:
    """Search hyperparameters for one category and write its own best file.

    Categories differ in defect scale and how much degradation hurts them, so a
    setting fitted on one is not automatically right for another. Writing per
    category makes that explicit rather than quietly reusing one result.
    """
    manifest = load_manifest(base.manifest_path(category, seed))
    predictor = build_predictor(
        base.checkpoint_path(category, seed),
        base.device,
        batched=True,
        max_batch=max(args.n_envs, 8),
        severity=env_config.degrade_severity,
    )

    # Deliberately small. These are the settings that move the result here; a
    # wider grid would cost hours and mostly re-measure noise.
    grid = {
        "learning_rate": [1e-4, 3e-4, 1e-3],
        "ent_coef": [0.0, 0.01, 0.05],
        "n_steps": [128, 256],
    }
    fixed = {"batch_size": 64, "n_epochs": 10, "gamma": 0.99}

    combinations = list(itertools.product(*grid.values()))
    print(
        f"searching {len(combinations)} configurations on {category!r}, "
        f"{args.timesteps} timesteps each, {args.n_envs} batched envs\n"
    )

    rows: list[dict[str, object]] = []
    for values in combinations:
        params = {**dict(zip(grid.keys(), values)), **fixed}
        row = train_and_score(
            base,
            env_config,
            manifest,
            predictor,
            params,
            args.n_envs,
            args.timesteps,
            args.cost_weight,
            seed,
            ppo_config.policy_device,
        )
        rows.append(row)
        print(
            f"  lr={row['learning_rate']:<7} ent={row['ent_coef']:<5} "
            f"n_steps={row['n_steps']:<4} -> val_acc {row['val_accuracy']:.4f} "
            f"cost {row['val_cost']:5.3f}  score {row['score']:+.4f} "
            f"({row['train_seconds']:.0f}s)"
        )

    table = pd.DataFrame.from_records(rows).sort_values("score", ascending=False)
    base.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(base.output_dir / f"ppo_tuning_{category}.csv", index=False)

    best = table.iloc[0].to_dict()
    (base.output_dir / f"ppo_best_params_{category}.json").write_text(
        json.dumps(
            {
                "category": category,
                "seed": seed,
                "selected_on": "validation split",
                "cost_weight": args.cost_weight,
                "learning_rate": float(best["learning_rate"]),
                "ent_coef": float(best["ent_coef"]),
                "n_steps": int(best["n_steps"]),
                "batch_size": int(fixed["batch_size"]),
                "n_epochs": int(fixed["n_epochs"]),
                "val_accuracy": float(best["val_accuracy"]),
                "val_cost": float(best["val_cost"]),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"\nbest on validation: lr={best['learning_rate']}, "
        f"ent_coef={best['ent_coef']}, n_steps={int(best['n_steps'])}"
    )
    print(f"  val accuracy {best['val_accuracy']:.4f} @ cost {best['val_cost']:.3f}")
    default = table[(table["learning_rate"] == 3e-4) & (table["ent_coef"] == 0.01)]
    if not default.empty:
        gain = float(best["score"]) - float(default.iloc[0]["score"])
        print(f"  improvement over the library defaults: {gain:+.4f} score")
    print(f"\nwritten to {base.output_dir / f'ppo_best_params_{category}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
