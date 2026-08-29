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
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sb3_contrib import MaskablePPO  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from activevision.data.splits import load_manifest  # noqa: E402
from activevision.artifacts import (  # noqa: E402
    atomic_write_csv,
    atomic_write_json,
    experiment_provenance,
    sha256_file,
)
from activevision.restoration.base import Tier, TierUnavailable  # noqa: E402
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


def load_tuned_params(
    output_dir: Path, fallback, category: str | None = None
) -> dict[str, float]:
    """Prefer hyperparameters fitted on validation over library defaults.

    The cascade gets its thresholds tuned; comparing it against PPO on stock
    defaults would test default hyperparameters rather than the method.
    """
    candidates = (
        [Path(output_dir) / f"ppo_best_params_{category}.json"] if category else []
    )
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


# Tier 3 pricings, in base-forward-pass units. The measured numbers come from
# scripts/calibrate_tier_costs.py on the RTX 4050.
#
# At either honest price a correctly-priced agent simply never invokes Tier 3,
# so G collapses to F. That is a correct result and an uninformative one: it
# says nothing about whether restoration carries useful information. The
# counterfactual price separates the two questions -- "is it affordable" from
# "does it help at all" -- and must be labelled counterfactual wherever it
# appears.
DEFAULT_TIER3_PRICINGS: dict[str, float] = {
    "resident": 326.0,  # measured, SD-Turbo kept in VRAM
    "swapped": 16180.0,  # measured, model loaded per call (98% load swap)
    "counterfactual": 1.0,  # FICTIONAL: what if restoration were free?
}
# Backward-compatible name for callers that need the documented fallback
# prices. Runtime experiments use ``load_tier3_pricings`` instead.
TIER3_PRICINGS = DEFAULT_TIER3_PRICINGS
DEFAULT_PRICING = "resident"


def load_tier3_pricings(output_dir: Path) -> dict[str, float]:
    """Load measured hardware prices while retaining the labelled counterfactual."""
    pricings = dict(DEFAULT_TIER3_PRICINGS)
    path = Path(output_dir) / "tier_costs.json"
    if path.is_file():
        measured = json.loads(path.read_text(encoding="utf-8")).get(
            "tier3_pricings", {}
        )
        for name in ("resident", "swapped"):
            if name in measured:
                pricings[name] = float(measured[name])
    return pricings


def build_real_restorers(
    tier2_weights: Path | None, device: str, keep_resident: bool = True
) -> dict[Tier, object]:
    """The real restoration ladder: Real-ESRGAN and SD-Turbo.

    Constructed ONCE per sweep and shared across every training point --
    SD-Turbo costs ~97 s to load, so building it per point would dominate the
    run.

    Raises:
        TierUnavailable: If Tier 2 weights are missing or SD-Turbo cannot load.
            Deliberately fatal: silently substituting a sharpener is exactly the
            failure that made every previous F-vs-G conclusion untrustworthy.
    """
    from activevision.restoration.diffusion import DiffusionConfig, DiffusionRestorer
    from activevision.restoration.superres import SuperResolutionRestorer

    if tier2_weights is None or not Path(tier2_weights).is_file():
        raise TierUnavailable(
            f"no Tier 2 weights at {tier2_weights}. Baseline G without real "
            f"restorers is not a test of restoration -- pass --tier2-weights, or "
            f"--restorers standin to run the documented stand-in ablation."
        )

    return {
        Tier.CLASSICAL: ClassicalRestorer(),
        Tier.SUPER_RESOLUTION: SuperResolutionRestorer(
            Path(tier2_weights), device=device, half=True
        ),
        Tier.GENERATIVE: DiffusionRestorer(
            DiffusionConfig(device=device, keep_resident=keep_resident)
        ),
    }


def build_standin_restorers() -> dict[Tier, object]:
    """The original stand-ins, kept as a documented ablation.

    Tier 2 here is a sharpener and Tier 3 is jittered CLAHE. Neither can invent
    structure, which is why results from this ladder must never be reported as
    restoration results -- only as a "real restorer versus sharpener" contrast.
    """
    return {
        Tier.CLASSICAL: ClassicalRestorer(),
        Tier.SUPER_RESOLUTION: ClassicalRestorer(operations=("unsharp", "bilateral")),
        Tier.GENERATIVE: StochasticClassicalRestorer(),
    }


def make_restorers(
    with_restoration: bool, shared: dict[Tier, object]
) -> dict[Tier, object]:
    """Baseline F gets no restorers; baseline G gets the shared ladder."""
    return dict(shared) if with_restoration else {}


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
    shared_restorers: dict | None = None,
    pricing: str = DEFAULT_PRICING,
    seed: int = 0,
    tier3_pricings: dict[str, float] | None = None,
) -> dict[str, object]:
    """Train one policy at one price of compute and score it on held-out data."""
    tier3_pricings = tier3_pricings or DEFAULT_TIER3_PRICINGS
    set_seed(seed)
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
        restorers=make_restorers(with_restoration, shared_restorers or {}),
        tier_costs={**env_config.tier_costs, Tier.GENERATIVE: tier3_pricings[pricing]},
        consistency_seeds=env_config.consistency_seeds,
        consistency_threshold=env_config.consistency_threshold,
        initial_resolution=env_config.initial_resolution,
        compute_budget=env_config.compute_budget,
        target_risk=env_config.target_risk,
        human_review_cost=env_config.human_review_cost,
        hardware_profile=pricing if pricing in {"resident", "swapped"} else "resident",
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
        env.reset(seed=seed + rank)
        return env

    probe = InspectionEnv(manifest.train, predictor, variant)
    vec = (
        BatchedInspectionVecEnv(
            [(lambda rank=rank: _factory(rank)) for rank in range(n_envs)], predictor
        )
        if hasattr(predictor, "predict_views")
        else DummyVecEnv([lambda: Monitor(_factory(0))])
    )
    model = MaskablePPO(
        "MlpPolicy",
        vec,
        learning_rate=params["learning_rate"],
        n_steps=int(params["n_steps"]),
        batch_size=int(params["batch_size"]),
        n_epochs=int(params["n_epochs"]),
        gamma=ppo_config.gamma,
        ent_coef=params["ent_coef"],
        seed=seed,
        device=base.device,
        verbose=0,
    )
    audit = ActionAuditCallback(probe.actions, log_every=max(1, ppo_config.n_steps))
    model.learn(total_timesteps=timesteps, callback=audit)

    holdout = InspectionEnv(manifest.test, predictor, variant)
    metrics = evaluate_policy(model, holdout, episodes=len(manifest.test))
    return {
        "method": "G (RL + restoration)"
        if with_restoration
        else "F (RL, inspection only)",
        "cost_weight": cost_weight,
        "tier3_pricing": pricing if with_restoration else "n/a",
        "tier3_cost": tier3_pricings[pricing] if with_restoration else float("nan"),
        "counterfactual": bool(with_restoration and pricing == "counterfactual"),
        "seed": seed,
        "category": manifest.category,
        "severity": env_config.degrade_severity,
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
            curve["mean_cost"],
            curve["accuracy"],
            "o-",
            color="#5d878f",
            label="E: tuned early-exit cascade",
        )

    for method, group in points.groupby("method"):
        curve = group.sort_values("mean_cost")
        axis.plot(
            curve["mean_cost"],
            curve["accuracy"],
            "s-",
            label=method,
            color="#b4413c" if method.startswith("G") else "#d2ba4c",
        )

    baseline = points.attrs.get("baseline_accuracy")
    if baseline is not None:
        axis.axhline(baseline, ls="--", color="#666", lw=1)
        axis.plot(
            [1.0], [baseline], "k*", markersize=14, label="A: full image (cost 1.0)"
        )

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
    parser.add_argument(
        "--authorize-training",
        action="store_true",
        help="required acknowledgement that this command fits PPO policies",
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/train_full_smallcnn.yaml")
    )
    parser.add_argument("--category", default=None)
    parser.add_argument(
        "--cost-weights", nargs="+", type=float, default=[0.0, 0.02, 0.05, 0.15, 0.4]
    )
    parser.add_argument("--timesteps", type=int, default=15000)
    parser.add_argument("--restoration", choices=["both", "off", "on"], default="both")
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="which trained seed to sweep; defaults to the first in the config",
    )
    parser.add_argument(
        "--restorers",
        choices=["real", "standin"],
        default="real",
        help="real = Real-ESRGAN + SD-Turbo; standin = the sharpener ablation",
    )
    parser.add_argument(
        "--tier2-weights", type=Path, default=Path("weights/RealESRGAN_x4.pth")
    )
    parser.add_argument(
        "--pricings",
        nargs="+",
        default=[DEFAULT_PRICING],
        choices=list(DEFAULT_TIER3_PRICINGS),
        help="Tier 3 prices to sweep. 'counterfactual' is FICTIONAL and labelled as such.",
    )
    args = parser.parse_args(argv)
    if not args.authorize_training:
        parser.error("training is disabled; pass --authorize-training for the sweep")

    base, env_config, ppo_config = load_rl_config(args.config)
    category = args.category or (
        base.categories[0] if base.categories else base.categories_on_disk()[0]
    )
    seed = args.seed if args.seed is not None else base.seeds[0]

    manifest = load_manifest(base.manifest_path(category, seed))
    predictor = build_predictor(
        base.checkpoint_path(category, seed),
        base.device,
        batched=True,
        max_batch=max(args.n_envs, 8),
        severity=env_config.degrade_severity,
    )
    tuned = load_tuned_params(base.output_dir, ppo_config, category)
    tier3_pricings = load_tier3_pricings(base.output_dir)

    variants = {"both": [False, True], "off": [False], "on": [True]}[args.restoration]

    # Built once and shared: SD-Turbo costs ~97 s to load, so constructing it per
    # training point would dominate the sweep.
    shared: dict = {}
    if True in variants:
        if args.restorers == "real":
            shared = build_real_restorers(args.tier2_weights, base.device)
            print("  restorers: REAL (Real-ESRGAN x4 + SD-Turbo)")
        else:
            shared = build_standin_restorers()
            print(
                "  restorers: STAND-IN ablation (sharpener + jittered CLAHE). "
                "These cannot invent structure; do not report as restoration results."
            )

    run_stem = f"{category}_s{seed}"
    result_path = base.output_dir / f"pareto_sweep_{run_stem}.csv"
    action_path = base.output_dir / f"pareto_action_mix_{run_stem}.json"
    protocol_hash = hashlib.sha256(
        json.dumps(
            {
                "config": args.config.read_text(encoding="utf-8"),
                "checkpoint_sha256": sha256_file(base.checkpoint_path(category, seed)),
                "manifest_sha256": sha256_file(base.manifest_path(category, seed)),
                "timesteps": args.timesteps,
                "n_envs": args.n_envs,
                "restorer_backend": args.restorers,
                "tier3_pricings": tier3_pricings,
                "tier_costs": {
                    tier.name: cost for tier, cost in env_config.tier_costs.items()
                },
                "tuned": tuned,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    rows: list[dict[str, object]]
    if result_path.is_file():
        existing = pd.read_csv(result_path, keep_default_na=False)
        rows = (
            existing[existing["protocol_hash"] == protocol_hash].to_dict("records")
            if "protocol_hash" in existing
            else []
        )
        print(f"  resuming with {len(rows)} completed points from {result_path}")
    else:
        rows = []

    def condition_key(row: dict[str, object]) -> tuple[object, ...]:
        return (
            row.get("method"),
            float(row.get("cost_weight", float("nan"))),
            row.get("tier3_pricing"),
            int(row.get("seed", seed)),
            row.get("category", category),
            int(row.get("severity", env_config.degrade_severity)),
            row.get("protocol_hash"),
        )

    completed = {condition_key(row) for row in rows}
    action_mixes = (
        json.loads(action_path.read_text(encoding="utf-8"))
        if action_path.is_file() and rows
        else {}
    )
    for with_restoration in variants:
        # F has no restoration, so its curve does not depend on Tier 3's price.
        pricings = args.pricings if with_restoration else [DEFAULT_PRICING]
        for pricing in pricings:
            for cost_weight in args.cost_weights:
                expected = {
                    "method": (
                        "G (RL + restoration)"
                        if with_restoration
                        else "F (RL, inspection only)"
                    ),
                    "cost_weight": cost_weight,
                    "tier3_pricing": pricing if with_restoration else "n/a",
                    "seed": seed,
                    "category": category,
                    "severity": env_config.degrade_severity,
                    "protocol_hash": protocol_hash,
                }
                if condition_key(expected) in completed:
                    print(
                        f"  SKIP completed {expected['method']} cw={cost_weight} "
                        f"pricing={expected['tier3_pricing']}"
                    )
                    continue
                row = train_point(
                    base,
                    env_config,
                    ppo_config,
                    manifest,
                    predictor,
                    cost_weight,
                    with_restoration,
                    args.timesteps,
                    tuned=tuned,
                    n_envs=args.n_envs,
                    shared_restorers=shared,
                    pricing=pricing,
                    seed=seed,
                    tier3_pricings=tier3_pricings,
                )
                row["protocol_hash"] = protocol_hash
                rows.append(row)
                completed.add(condition_key(row))
                action_mixes["|".join(map(str, condition_key(row)))] = row[
                    "action_fractions"
                ]
                atomic_write_csv(
                    result_path,
                    pd.DataFrame.from_records(rows).drop(columns=["action_fractions"]),
                )
                atomic_write_json(
                    action_path,
                    action_mixes,
                )
                tag = f" [{pricing}]" if with_restoration else ""
                flag = "  COUNTERFACTUAL" if row["counterfactual"] else ""
                print(
                    f"  [{row['method']:26s} cw={cost_weight:<5}]{tag} "
                    f"acc {row['accuracy']:.4f}  cost {row['mean_cost']:8.2f}  "
                    f"steps {row['mean_steps']:.2f}{flag}"
                )

    for restorer in shared.values():
        if hasattr(restorer, "unload"):
            restorer.unload()

    points = pd.DataFrame.from_records(rows)

    baseline_path = base.output_dir / "baseline_a.csv"
    if baseline_path.is_file():
        baseline = pd.read_csv(baseline_path)
        clean = baseline[
            (baseline["category"] == category)
            & (baseline["severity"] == env_config.degrade_severity)
        ]
        if not clean.empty:
            points.attrs["baseline_accuracy"] = float(clean.iloc[0]["accuracy"])

    cascade_path = base.output_dir / "cascade_baseline.csv"
    cascade = None
    if cascade_path.is_file():
        table = pd.read_csv(cascade_path)
        cascade = table[
            (table["kind"] == "pareto")
            & (table["category"] == category)
            & (table["severity"] == env_config.degrade_severity)
        ]

    atomic_write_csv(
        result_path,
        points.drop(columns=["action_fractions"], errors="ignore"),
    )
    plot_path = base.output_dir / f"pareto_{run_stem}.png"
    plot(points, cascade, plot_path)
    atomic_write_json(
        base.output_dir / f"pareto_calibration_v1_{run_stem}.json",
        {
            "decision_rule": "checkpoint calibration by severity",
            "seed": seed,
            "category": category,
            "n_points": len(rows),
            "provenance": experiment_provenance(
                args.config,
                manifest_path=base.manifest_path(category, seed),
                checkpoint_path=base.checkpoint_path(category, seed),
                experiment="pareto_sweep",
            ),
        },
    )

    print(f"\nwritten to {plot_path}")
    print(f"VRAM: {snapshot()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
