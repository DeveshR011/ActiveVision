"""The headline plot: accuracy versus compute budget (spec section 6).

Trains one PPO policy per ``cost_weight`` and plots the resulting curve against
the tuned cascade's curve and the fixed baselines. That comparison is the whole
point of spec section 5: E versus G says whether RL beats a well-tuned non-RL
heuristic, and F versus G says whether restoration adds anything beyond
inspection.

A single operating point proves nothing here -- any method can be made to look
good at one budget. Only the curves are comparable.

Baselines drawn for reference:

* **A** full-image inference, cost 1.0 by definition.
* **E** tuned early-exit cascade, from ``cascade_baseline.csv``.
* **F** RL without restoration actions.
* **G** RL with gated restoration.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from activevision.data.splits import load_manifest  # noqa: E402
from activevision.restoration.base import Tier  # noqa: E402
from activevision.restoration.classical import (  # noqa: E402
    ClassicalRestorer,
    StochasticClassicalRestorer,
)
from activevision.rl.callbacks import ActionAuditCallback  # noqa: E402
from activevision.rl.config import load_rl_config  # noqa: E402
from activevision.rl.env import EnvConfig, InspectionEnv  # noqa: E402
from activevision.rl.reward import RewardConfig  # noqa: E402
from activevision.rl.train_ppo import build_predictor, evaluate_policy  # noqa: E402
from activevision.rl.vec_env import BatchedInspectionVecEnv  # noqa: E402
from activevision.seeding import set_seed  # noqa: E402
from activevision.vram import snapshot  # noqa: E402


def load_tuned_params(output_dir: Path, fallback, category: str | None = None) -> dict[str, float]:
    """Prefer hyperparameters fitted on validation over library defaults.

    The cascade gets its thresholds tuned; comparing it against PPO on stock
    defaults would test default hyperparameters rather than the method.
    """
    candidates = [Path(output_dir) / f"ppo_best_params_{category}.json"] if category else []
    candidates.append(Path(output_dir) / "ppo_best_params.json")
    path = next((c for c in candidates if c.is_file()), candidates[-1])
    if not path.is_file():
        print(
            "  NOTE: no ppo_best_params.json; using library defaults. Run "
            "scripts/tune_ppo.py so the RL side is tuned like the cascade is."
        )
        return {
            "learning_rate": fallback.learning_rate,
            "ent_coef": fallback.ent_coef,
            "n_steps": fallback.n_steps,
            "batch_size": fallback.batch_size,
            "n_epochs": fallback.n_epochs,
        }
    data = json.loads(path.read_text(encoding="utf-8"))
    print(
        f"  using tuned PPO params (selected on {data.get('selected_on', 'validation')}): "
        f"lr={data['learning_rate']}, ent_coef={data['ent_coef']}, "
        f"n_steps={data['n_steps']}"
    )
    return {
        "learning_rate": float(data["learning_rate"]),
        "ent_coef": float(data["ent_coef"]),
        "n_steps": int(data["n_steps"]),
        "batch_size": int(data.get("batch_size", fallback.batch_size)),
        "n_epochs": int(data.get("n_epochs", fallback.n_epochs)),
    }


def make_restorers(with_restoration: bool) -> dict[Tier, object]:
    """Baseline F gets no restorers; baseline G gets the full ladder."""
    if not with_restoration:
        return {}
    return {
        Tier.CLASSICAL: ClassicalRestorer(),
        Tier.SUPER_RESOLUTION: ClassicalRestorer(operations=("unsharp", "bilateral")),
        Tier.GENERATIVE: StochasticClassicalRestorer(),
    }


def train_point(
    base,
    env_config: EnvConfig,
    ppo_config,
    manifest,
    predictor,
    cost_weight: float,
    with_restoration: bool,
    timesteps: int,
    tuned: dict[str, float] | None = None,
    n_envs: int = 8,
) -> dict[str, object]:
    """Train one policy at one price of compute and score it on held-out data."""
    set_seed(base.seed)
    variant = EnvConfig(
        max_steps=env_config.max_steps,
        base_resolution=env_config.base_resolution,
        resolution_levels=env_config.resolution_levels,
        zoom_levels=env_config.zoom_levels,
        min_crop_size=env_config.min_crop_size,
        degrade_axis=env_config.degrade_axis,
        degrade_severity=env_config.degrade_severity,
        reward=RewardConfig(
            correct=env_config.reward.correct,
            incorrect=env_config.reward.incorrect,
            cost_weight=cost_weight,
            timeout_penalty=env_config.reward.timeout_penalty,
        ),
        restorers=make_restorers(with_restoration),
        tier_costs=env_config.tier_costs,
        consistency_seeds=env_config.consistency_seeds,
        consistency_threshold=env_config.consistency_threshold,
    )

    params = tuned or {
        "learning_rate": ppo_config.learning_rate,
        "ent_coef": ppo_config.ent_coef,
        "n_steps": ppo_config.n_steps,
        "batch_size": ppo_config.batch_size,
        "n_epochs": ppo_config.n_epochs,
    }

    def _factory(rank: int):
        env = InspectionEnv(manifest.train, predictor, variant)
        env.reset(seed=base.seed + rank)
        return env

    probe = InspectionEnv(manifest.train, predictor, variant)
    vec = (
        BatchedInspectionVecEnv(
            [(lambda rank=rank: _factory(rank)) for rank in range(n_envs)], predictor
        )
        if hasattr(predictor, "predict_views")
        else DummyVecEnv([lambda: Monitor(_factory(0))])
    )
    model = PPO(
        "MlpPolicy",
        vec,
        learning_rate=params["learning_rate"],
        n_steps=int(params["n_steps"]),
        batch_size=int(params["batch_size"]),
        n_epochs=int(params["n_epochs"]),
        gamma=ppo_config.gamma,
        ent_coef=params["ent_coef"],
        seed=base.seed,
        device=base.device,
        verbose=0,
    )
    audit = ActionAuditCallback(probe.actions, log_every=max(1, ppo_config.n_steps))
    model.learn(total_timesteps=timesteps, callback=audit)

    holdout = InspectionEnv(manifest.test, predictor, variant)
    metrics = evaluate_policy(model, holdout, episodes=len(manifest.test))
    return {
        "method": "G (RL + restoration)" if with_restoration else "F (RL, inspection only)",
        "cost_weight": cost_weight,
        "accuracy": metrics["accuracy"],
        "mean_cost": metrics["mean_cost"],
        "mean_steps": metrics["mean_steps"],
        "mean_pixel_fraction": metrics.get("mean_pixel_fraction", float("nan")),
        "action_fractions": audit.action_fractions,
    }


def plot(points: pd.DataFrame, cascade: pd.DataFrame | None, path: Path) -> None:
    """Accuracy against compute, every method on one axis."""
    figure, axis = plt.subplots(figsize=(8.5, 5.5))

    if cascade is not None and not cascade.empty:
        curve = cascade.sort_values("mean_cost")
        axis.plot(
            curve["mean_cost"], curve["accuracy"],
            "o-", color="#5d878f", label="E: tuned early-exit cascade",
        )

    for method, group in points.groupby("method"):
        curve = group.sort_values("mean_cost")
        axis.plot(
            curve["mean_cost"], curve["accuracy"], "s-",
            label=method,
            color="#b4413c" if method.startswith("G") else "#d2ba4c",
        )

    baseline = points.attrs.get("baseline_accuracy")
    if baseline is not None:
        axis.axhline(baseline, ls="--", color="#666", lw=1)
        axis.plot([1.0], [baseline], "k*", markersize=14, label="A: full image (cost 1.0)")

    axis.set_xscale("log")
    axis.set_xlabel("mean compute per image (base forward passes, log scale)")
    axis.set_ylabel("accuracy")
    axis.set_title("Accuracy vs compute budget")
    axis.grid(alpha=0.3, which="both")
    axis.legend(fontsize=8, loc="lower right")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pareto sweep (spec section 6)")
    parser.add_argument("--config", type=Path, default=Path("configs/train_full_smallcnn.yaml"))
    parser.add_argument("--category", default=None)
    parser.add_argument(
        "--cost-weights", nargs="+", type=float, default=[0.0, 0.02, 0.05, 0.15, 0.4]
    )
    parser.add_argument("--timesteps", type=int, default=15000)
    parser.add_argument("--restoration", choices=["both", "off", "on"], default="both")
    parser.add_argument("--n-envs", type=int, default=8)
    args = parser.parse_args(argv)

    base, env_config, ppo_config = load_rl_config(args.config)
    category = args.category or (
        base.categories[0]
        if base.categories
        else sorted(p.stem.removeprefix("baseline_") for p in base.output_dir.glob("baseline_*.pt"))[0]
    )

    manifest = load_manifest(base.output_dir / f"manifest_{category}.json")
    predictor = build_predictor(
        base.output_dir / f"baseline_{category}.pt", base.device,
        batched=True, max_batch=max(args.n_envs, 8),
    )
    tuned = load_tuned_params(base.output_dir, ppo_config, category)

    variants = {"both": [False, True], "off": [False], "on": [True]}[args.restoration]
    rows: list[dict[str, object]] = []
    for with_restoration in variants:
        for cost_weight in args.cost_weights:
            row = train_point(
                base, env_config, ppo_config, manifest, predictor,
                cost_weight, with_restoration, args.timesteps,
                tuned=tuned, n_envs=args.n_envs,
            )
            rows.append(row)
            print(
                f"  [{row['method']:26s} cw={cost_weight:<5}] "
                f"acc {row['accuracy']:.4f}  cost {row['mean_cost']:6.2f}  "
                f"steps {row['mean_steps']:.2f}"
            )

    points = pd.DataFrame.from_records(rows)

    baseline_path = base.output_dir / "baseline_a.csv"
    if baseline_path.is_file():
        baseline = pd.read_csv(baseline_path)
        clean = baseline[(baseline["category"] == category) & (baseline["severity"] == 0)]
        if not clean.empty:
            points.attrs["baseline_accuracy"] = float(clean.iloc[0]["accuracy"])

    cascade_path = base.output_dir / "cascade_baseline.csv"
    cascade = None
    if cascade_path.is_file():
        table = pd.read_csv(cascade_path)
        cascade = table[
            (table["kind"] == "pareto")
            & (table["category"] == category)
            & (table["severity"] == 0)
        ]

    points.drop(columns=["action_fractions"]).to_csv(
        base.output_dir / "pareto_sweep.csv", index=False
    )
    (base.output_dir / "pareto_action_mix.json").write_text(
        json.dumps(
            {f"{r['method']}|cw={r['cost_weight']}": r["action_fractions"] for r in rows},
            indent=2,
        ),
        encoding="utf-8",
    )
    plot(points, cascade, base.output_dir / "pareto.png")

    print(f"\nwritten to {base.output_dir / 'pareto.png'}")
    print(f"VRAM: {snapshot()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
