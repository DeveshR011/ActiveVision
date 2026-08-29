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
import hashlib
import itertools
import json
import time
from pathlib import Path

import pandas as pd
from sb3_contrib import MaskablePPO

from activevision.artifacts import (
    atomic_write_csv,
    atomic_write_json,
    experiment_provenance,
    sha256_file,
)
from activevision.data.splits import load_manifest
from activevision.rl.callbacks import ActionAuditCallback
from activevision.rl.config import load_rl_config
from activevision.rl.env import InspectionEnv
from activevision.rl.train_ppo import build_predictor, evaluate_policy
from activevision.rl.vec_env import BatchedInspectionVecEnv
from activevision.seeding import set_seed


def passes_learning_gate(
    *,
    pre_score: float,
    mid_score: float,
    final_score: float,
    mean_steps: float,
    stop_fraction: float,
) -> bool:
    """Require useful improvement that survives the second half of training."""
    return bool(
        final_score - pre_score > 0.01
        and final_score >= mid_score - 0.01
        and mean_steps > 0.25
        and stop_fraction < 0.95
    )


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
    model = MaskablePPO(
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

    def validation_metrics() -> tuple[dict[str, float], float]:
        validation = InspectionEnv(manifest.val, predictor, env_config)
        metrics = evaluate_policy(model, validation, episodes=len(manifest.val))
        score = metrics["accuracy"] - cost_weight * metrics["mean_cost"]
        return metrics, score

    pre_metrics, pre_score = validation_metrics()
    audit = ActionAuditCallback(
        InspectionEnv(manifest.train, predictor, env_config).actions,
        log_every=max(1, int(params["n_steps"])),
    )
    started = time.perf_counter()
    first_half = max(n_envs * int(params["n_steps"]), timesteps // 2)
    first_half = min(first_half, timesteps)
    model.learn(total_timesteps=first_half, callback=audit)
    mid_metrics, mid_score = validation_metrics()
    remaining = timesteps - first_half
    if remaining > 0:
        model.learn(
            total_timesteps=remaining,
            callback=audit,
            reset_num_timesteps=False,
        )
    elapsed = time.perf_counter() - started

    # Selection happens on validation. Test stays untouched.
    metrics, score = validation_metrics()
    score_gain = score - pre_score
    stop_fraction = float(audit.action_fractions.get("STOP", 0.0))
    learning_gate = passes_learning_gate(
        pre_score=pre_score,
        mid_score=mid_score,
        final_score=score,
        mean_steps=metrics["mean_steps"],
        stop_fraction=stop_fraction,
    )
    return {
        **params,
        "pre_val_accuracy": pre_metrics["accuracy"],
        "pre_val_cost": pre_metrics["mean_cost"],
        "pre_score": pre_score,
        "mid_val_accuracy": mid_metrics["accuracy"],
        "mid_val_cost": mid_metrics["mean_cost"],
        "mid_score": mid_score,
        "val_accuracy": metrics["accuracy"],
        "val_cost": metrics["mean_cost"],
        "val_steps": metrics["mean_steps"],
        "score": score,
        "score_gain": score_gain,
        "stop_fraction": stop_fraction,
        "action_fractions": audit.action_fractions,
        "learning_gate": learning_gate,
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
        "--stage",
        choices=["pilot", "shortlist"],
        default="pilot",
        help="pilot searches six cheap settings on one category; shortlist evaluates its winners",
    )
    parser.add_argument("--pilot-category", default=None)
    parser.add_argument("--shortlist-size", type=int, default=2)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="trained split seed to tune on; defaults to the config's first seed",
    )
    parser.add_argument(
        "--authorize-training",
        action="store_true",
        help="required acknowledgement that this command fits PPO policies",
    )
    args = parser.parse_args(argv)
    if not args.authorize_training:
        parser.error("training is disabled; pass --authorize-training to tune PPO")
    if args.shortlist_size < 1:
        parser.error("--shortlist-size must be positive")

    base, env_config, ppo_config = load_rl_config(args.config)
    seed = args.seed if args.seed is not None else base.seeds[0]
    if seed not in base.seeds:
        parser.error(f"seed {seed} is not configured; expected one of {base.seeds}")
    available = base.categories_on_disk()
    if not available:
        parser.error(f"no trained checkpoints in {base.output_dir}")
    if args.stage == "pilot" and args.category == "all":
        parser.error("pilot is intentionally one category; omit --category or name one")
    if args.category == "all":
        categories = available
    elif args.category:
        categories = [args.category]
    else:
        categories = [base.categories[0] if base.categories else available[0]]

    for category in categories:
        tune_one(base, env_config, ppo_config, category, seed, args)
    if args.category == "all":
        atomic_write_json(
            base.output_dir / f"ppo_tuning_complete_s{seed}.json",
            {"seed": seed, "categories": categories, "stage": args.stage},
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

    fixed = {
        "batch_size": ppo_config.batch_size,
        "n_epochs": ppo_config.n_epochs,
        "gamma": ppo_config.gamma,
    }
    if args.stage == "pilot":
        # Six runs, not the old 18: identify useful learning-rate/entropy
        # regions while preserving the rollout geometry already validated by
        # the hard-regime config.
        grid = {
            "learning_rate": [1e-4, 3e-4, 1e-3],
            "ent_coef": [0.0, 0.01],
        }
        combinations = [
            {**dict(zip(grid, values)), "n_steps": ppo_config.n_steps, **fixed}
            for values in itertools.product(*grid.values())
        ]
    else:
        pilot_category = args.pilot_category or (
            base.categories[0] if base.categories else base.categories_on_disk()[0]
        )
        pilot_path = base.output_dir / f"ppo_tuning_{pilot_category}_pilot.csv"
        if not pilot_path.is_file():
            raise FileNotFoundError(
                f"no pilot at {pilot_path}; run --stage pilot --category {pilot_category} first"
            )
        pilot = pd.read_csv(pilot_path).sort_values("score", ascending=False)
        pilot_gate = pilot["learning_gate"].map(
            lambda value: value
            if isinstance(value, bool)
            else str(value).lower() == "true"
        )
        eligible_pilot = pilot[pilot_gate]
        if not eligible_pilot.empty:
            pilot = eligible_pilot
        else:
            print(
                "WARNING: no pilot setting passed the sustained-learning gate; "
                "shortlisting the best scores for diagnosis only"
            )
        combinations = [
            {
                "learning_rate": float(row["learning_rate"]),
                "ent_coef": float(row["ent_coef"]),
                "n_steps": int(row["n_steps"]),
                **fixed,
            }
            for _, row in pilot.head(args.shortlist_size).iterrows()
        ]
    print(
        f"searching {len(combinations)} configurations on {category!r}, "
        f"{args.timesteps} timesteps each, {args.n_envs} batched envs\n"
    )

    output_path = base.output_dir / f"ppo_tuning_{category}_{args.stage}.csv"
    protocol_hash = hashlib.sha256(
        json.dumps(
            {
                "config": args.config.read_text(encoding="utf-8"),
                "manifest": base.manifest_path(category, seed).read_text(
                    encoding="utf-8"
                ),
                "checkpoint_sha256": sha256_file(base.checkpoint_path(category, seed)),
                "stage": args.stage,
                "timesteps": args.timesteps,
                "n_envs": args.n_envs,
                "cost_weight": args.cost_weight,
                "combinations": combinations,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    if output_path.is_file():
        existing = pd.read_csv(output_path, keep_default_na=False)
        rows = (
            existing[existing["protocol_hash"] == protocol_hash].to_dict("records")
            if "protocol_hash" in existing
            else []
        )
    else:
        rows: list[dict[str, object]] = []
    completed = {
        (float(row["learning_rate"]), float(row["ent_coef"]), int(row["n_steps"]))
        for row in rows
    }
    for params in combinations:
        key = (
            float(params["learning_rate"]),
            float(params["ent_coef"]),
            int(params["n_steps"]),
        )
        if key in completed:
            print(f"  SKIP completed lr={key[0]} ent={key[1]} n_steps={key[2]}")
            continue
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
        row["protocol_hash"] = protocol_hash
        rows.append(row)
        completed.add(key)
        atomic_write_csv(output_path, pd.DataFrame.from_records(rows))
        print(
            f"  lr={row['learning_rate']:<7} ent={row['ent_coef']:<5} "
            f"n_steps={row['n_steps']:<4} -> val_acc {row['val_accuracy']:.4f} "
            f"cost {row['val_cost']:5.3f}  score {row['score']:+.4f} "
            f"gain {row['score_gain']:+.4f} gate={row['learning_gate']} "
            f"({row['train_seconds']:.0f}s)"
        )

    table = pd.DataFrame.from_records(rows).sort_values("score", ascending=False)
    base.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(output_path, table)

    gate_mask = table["learning_gate"].map(
        lambda value: value if isinstance(value, bool) else str(value).lower() == "true"
    )
    eligible = table[gate_mask]
    best = (eligible.iloc[0] if not eligible.empty else table.iloc[0]).to_dict()
    best_gate = (
        best["learning_gate"]
        if isinstance(best["learning_gate"], bool)
        else str(best["learning_gate"]).lower() == "true"
    )
    atomic_write_json(
        base.output_dir / f"ppo_best_params_{category}.json",
        {
            "category": category,
            "seed": seed,
            "selected_on": "validation split",
            "tuning_stage": args.stage,
            "cost_weight": args.cost_weight,
            "learning_rate": float(best["learning_rate"]),
            "ent_coef": float(best["ent_coef"]),
            "n_steps": int(best["n_steps"]),
            "batch_size": int(fixed["batch_size"]),
            "n_epochs": int(fixed["n_epochs"]),
            "val_accuracy": float(best["val_accuracy"]),
            "val_cost": float(best["val_cost"]),
            "val_steps": float(best["val_steps"]),
            "pre_score": float(best["pre_score"]),
            "mid_score": float(best["mid_score"]),
            "score": float(best["score"]),
            "score_gain": float(best["score_gain"]),
            "stop_fraction": float(best["stop_fraction"]),
            "action_fractions": _normalise_action_fractions(best["action_fractions"]),
            "learning_gate": best_gate,
            "provenance": experiment_provenance(
                args.config,
                manifest_path=base.manifest_path(category, seed),
                checkpoint_path=base.checkpoint_path(category, seed),
                experiment="tune_ppo",
            ),
        },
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
    return None


def _normalise_action_fractions(value: object) -> dict[str, float]:
    """Restore action fractions after a CSV-resumed tuning run."""
    if isinstance(value, dict):
        return {str(key): float(fraction) for key, fraction in value.items()}
    if isinstance(value, str):
        try:
            parsed = json.loads(value.replace("'", '"'))
        except (json.JSONDecodeError, TypeError):
            return {"unparsed": 0.0}
        if isinstance(parsed, dict):
            return {str(key): float(fraction) for key, fraction in parsed.items()}
    return {}


if __name__ == "__main__":
    raise SystemExit(main())
