"""3CAD g5: g4 with the learned look fused with STOP's look when unsure.

Spec: docs/superpowers/specs/2026-11-09-cad3-g5-design.md (pre-registered 2026-11-09). g5 binds g4's plan, prices,
scored validation, development and calibration ledgers and look recalibration by hash. On the menu, the learned
restoration ``task2`` is replaced by ``task2_fused``: task2's restored 128 px look which, when its confidence is below
0.7, votes with STOP's unrestored look (logits 0.7 : 0.3, then one shift per category fitted on validation) and pays
one more 128 px pass. g3's policy code reads a fixed menu and fixed prices from its own module, so g5 carries its own
copy with per-state prices; g1 to g4 are imported, never edited, because their seals bind their hashes. Stages:

- ``plan``: bind g4's plan, prices, scored ledgers, runner contract and recalibration;
- ``fit``: the fusion shifts on validation, then g1's development rules; on a pass, the policy, the cascade and the
  seven category-fold policies;
- ``calibrate``: the review threshold (target 0.085) on g4's calibration ledger; nothing is rescored;
- ``screen``: the frozen v5 inspection and research checks on calibration; it can only stop g5;
- ``seal``: bind everything before any hold-out outcome exists;
- ``confirm``: the one-shot hold-out evaluation, scored by g4's frozen scorer, through the frozen v5 gate.

The policy never sees category or severity. Each category's looks, their recalibration and the fusion shift are part
of the looks.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from activevision.experiments import cad3_g1 as g1
from activevision.experiments import cad3_g2 as g2
from activevision.experiments import cad3_g3 as g3
from activevision.experiments import cad3_g4 as g4

ROOT = g1.ROOT
VARIANT = "cad3_g5"
G4, G4_POLICY = g4.OUTPUT, g4.POLICY
OUTPUT = Path("outputs/cad3_g5")
POLICY = Path("outputs/cad3_g5_policy")
SEAL = Path("outputs/cad3_g5_seal.json")
CONFIRMATION = Path("outputs/cad3_g5_confirmation")
REGISTRY = Path("artifacts/cad3_attempts_g5")
EARLIER_REGISTRIES = (*g4.EARLIER_REGISTRIES, g4.REGISTRY)
SPEC = Path("docs/superpowers/specs/2026-11-09-cad3-g5-design.md")
PRE_REGISTRATION_COMMIT = "2dbea81"
PROVENANCE = Path("scripts/exploration/cad3_g5")
CATEGORIES = g4.CATEGORIES
LOOK, SECOND, SIZES = g3.LOOK, g3.SECOND, g3.SIZES
CLASSICAL = g3.CLASSICAL
SOURCE_LEARNED = g3.LEARNED  # task2: the restorer whose looks the fused option uses
LEARNED = "task2_fused"
RESTORATIONS = ("none", *CLASSICAL, LEARNED)  # task2_fused replaces task2 (owner decision 1)
MODES, TAU_GRID, FOLDS = g3.MODES, g3.TAU_GRID, g3.FOLDS
FUSION_WEIGHT = .7  # weight of task2's restored look; STOP's look has the rest
KAPPA = .7  # fuse when task2's restored look is less confident than this
EXTRA_PASS = 1.  # STOP's look for fusion: one 128 px ResNet-18 pass, the cost unit itself
FIELDS = ("prob", "pred", "correct", "conf")
COST_WEIGHT, TARGET_RISK, DELTA = g3.COST_WEIGHT, g3.TARGET_RISK, g3.DELTA
REVIEW_TARGET, UNSEEN = g3.REVIEW_TARGET, g3.UNSEEN
PLAN_SCHEMA, POLICY_SCHEMA, SEAL_SCHEMA = "cad3_g5_plan_v1", "cad3_g5_policy_v1", "cad3_g5_seal_v1"
SCREEN_PASS, SCREEN_NO_GO = g4.SCREEN_PASS, g4.SCREEN_NO_GO
BOUND_LEDGERS = {"validation": G4 / "validation_ledger.csv", "development": G4 / "development_ledger.csv",
                 "calibration": G4 / "calibration_ledger.csv"}


# --- the fused learned look ------------------------------------------------------------

def fusion_logit(w):
    """task2's recalibrated 128 px look and STOP's, weighted in logit space (before the per-category shift)."""
    return (FUSION_WEIGHT * g3.logit(w[f"{SOURCE_LEARNED}@{LOOK}|prob"])
            + (1 - FUSION_WEIGHT) * g3.logit(w[f"none@{LOOK}|prob"]))


def fusion_shifts(validation, mix):
    """One logit shift per category for the fused look: g3's fit_shift on that category's validation states."""
    p = 1 / (1 + np.exp(-fusion_logit(validation)))
    y, category = validation.label.to_numpy(int), validation.category.to_numpy()
    return {c: g3.fit_shift(p[category == c], y[category == c], mix) for c in CATEGORIES}


def with_fused(w, shifts):
    """Add task2_fused's columns to a recalibrated ledger: the first look (task2's, or the fused one when task2's is
    unsure), the second look (task2's restored capture) and whether STOP's look was used."""
    w = w.copy()
    shift = w.category.map(shifts).to_numpy(float)
    if np.isnan(shift).any():
        raise ValueError("no fusion shift for some category")
    restored = f"{SOURCE_LEARNED}@{LOOK}"
    unsure = w[f"{restored}|conf"].to_numpy() < KAPPA
    q = 1 / (1 + np.exp(-(fusion_logit(w) - shift)))
    pred = (q >= .5).astype(int)
    fused = {"prob": q, "pred": pred, "correct": (pred == w.label.to_numpy(int)).astype(int), "conf": np.maximum(q, 1 - q)}
    for field in FIELDS:
        w[f"{LEARNED}@{LOOK}|{field}"] = np.where(unsure, fused[field], w[f"{restored}|{field}"].to_numpy())
        w[f"{LEARNED}@{SECOND}|{field}"] = w[f"{SOURCE_LEARNED}@{SECOND}|{field}"].to_numpy()
    w[f"{LEARNED}|fused"] = unsure.astype(int)
    return w


def prepare(raw, maps, shifts):
    return with_fused(g3.recalibrated(raw, maps), shifts)


# --- prices and outcomes ---------------------------------------------------------------

def prices():
    """g4's bound prices; task2_fused restores with task2, so it is priced as task2 at both sizes (paid once)."""
    costs = g4.prices(G4)
    for size in SIZES:
        costs["restoration"][f"{LEARNED}@{size}"] = float(costs["restoration"][f"{SOURCE_LEARNED}@{size}"])
    return costs


def pick(w, restoration, size, field):
    restoration = np.asarray(restoration, dtype=object)
    if not set(np.unique(restoration)) <= set(RESTORATIONS):
        raise ValueError("unknown restoration")
    out = np.empty(len(w), dtype=float)
    for r in RESTORATIONS:
        mask = restoration == r
        if mask.any():
            out[mask] = w[f"{r}@{size}|{field}"].to_numpy(float)[mask]
    return out


def price(costs_now, restoration, size):
    restoration = np.asarray(restoration, dtype=object)
    out = np.zeros(len(restoration))
    for r in RESTORATIONS[1:]:
        mask = restoration == r
        if mask.any():
            out[mask] = float(costs_now["restoration"][f"{r}@{size}"])
    return out


def extra_cost(w, restoration):
    """One more 128 px pass on each state where task2_fused used STOP's look."""
    restoration = g3._broadcast(restoration, len(w))
    return np.where(restoration == LEARNED, EXTRA_PASS * w[f"{LEARNED}|fused"].to_numpy(float), 0.)


def outcomes(w, restoration, mode, tau, costs_now, gate_price=0., cost_weight=COST_WEIGHT):
    """g3's outcomes on g5's menu, with task2_fused's extra pass charged where it was taken."""
    n = len(w)
    rf = g3._broadcast(restoration, n)
    mode = g3._broadcast(mode, n)
    tau = g3._broadcast(tau, n, float)
    rs = np.where(mode == "same", rf, "none").astype(object)
    first_correct, first_conf = pick(w, rf, LOOK, "correct").astype(int), pick(w, rf, LOOK, "conf")
    reinspect = first_conf < tau
    second_correct, second_conf = pick(w, rs, SECOND, "correct").astype(int), pick(w, rs, SECOND, "conf")
    final = np.where(reinspect, second_correct, first_correct).astype(int)
    second_restoration = np.where((rs == "none") | (rs == LEARNED), 0., price(costs_now, rs, SECOND))
    cost = (gate_price + price(costs_now, rf, LOOK) + extra_cost(w, rf)
            + np.where(reinspect, costs_now["second_pass"] + second_restoration, 0.))
    stop = w[f"none@{LOOK}|correct"].to_numpy(int)
    return pd.DataFrame({"state_id": w.state_id.to_numpy(), "source_sha256": w.source_sha256.to_numpy(),
                         "category": w.category.to_numpy(), "label": w.label.to_numpy(), "restoration": rf,
                         "mode": mode, "tau": tau, "reinspect": reinspect, "stop_correct": stop,
                         "first_correct": first_correct, "final_correct": final,
                         "final_conf": np.where(reinspect, second_conf, first_conf), "cost": cost,
                         "utility": final - stop - cost_weight * cost, "harm": ((stop == 1) & (final == 0)).astype(int)})


def candidates():
    return [(r, mode, tau) for r in RESTORATIONS for mode in MODES for tau in TAU_GRID]


class TablePolicy:
    """g3's per-axis table policy on g5's menu."""

    def __init__(self, model, table, gate_price):
        self.model, self.table, self.gate_price = model, dict(table), float(gate_price)

    def keys(self, w):
        return self.model.predict(g3.gate.matrix(w))

    @classmethod
    def fit(cls, w, model, costs_now):
        keys = model.predict(g3.gate.matrix(w))
        table = {}
        for key in sorted(set(keys)):
            part = w[keys == key]
            groups = part.category.to_numpy()
            best = None
            for r, mode, tau in candidates():
                u = outcomes(part, r, mode, tau, costs_now).utility.to_numpy()
                value = g3.trimmed_mean(pd.Series(u).groupby(groups).mean().to_numpy())
                if best is None or value > best[0] + 1e-12:
                    best = (value, (r, mode, tau))
            table[str(key)] = best[1]
        return cls(model, table, costs_now["gate"])

    def decide(self, w):
        chosen = [self.table.get(str(k), UNSEEN) for k in self.keys(w)]
        return (np.array([c[0] for c in chosen], dtype=object), np.array([c[1] for c in chosen], dtype=object),
                np.array([c[2] for c in chosen], dtype=float))

    def apply(self, w, costs_now):
        return outcomes(w, *self.decide(w), costs_now, gate_price=self.gate_price)


class Fixed:
    """g3's fixed policy on g5's menu: ``restorations=("none",)`` is the cascade."""

    def __init__(self, choice):
        self.choice = tuple(choice)

    @classmethod
    def fit(cls, w, costs_now, restorations=("none",)):
        best = None
        for r in restorations:
            for mode in (MODES if r != "none" else ("none",)):
                for tau in TAU_GRID:
                    value = float(outcomes(w, r, mode, tau, costs_now).utility.mean())
                    if best is None or value > best[0] + 1e-12:
                        best = (value, (r, mode, tau))
        return cls(best[1])

    def apply(self, w, costs_now):
        return outcomes(w, *self.choice, costs_now)


# --- metrics and rules -------------------------------------------------------------------

def oracle_utility(w, costs_now, cost_weight=COST_WEIGHT):
    """g3's hindsight oracle on g5's menu, paying task2_fused's extra pass where its first look took it."""
    stop = w[f"none@{LOOK}|correct"].to_numpy(int)
    best = np.zeros(len(w))
    for r in RESTORATIONS:
        first = price(costs_now, [r], LOOK)[0] + extra_cost(w, r)
        second = price(costs_now, [r], SECOND)[0]
        best = np.maximum(best, w[f"{r}@{LOOK}|correct"].to_numpy(int) - stop - cost_weight * first)
        after = first + costs_now["second_pass"] + (0. if r == LEARNED else second)
        best = np.maximum(best, w[f"{r}@{SECOND}|correct"].to_numpy(int) - stop - cost_weight * after)
        best = np.maximum(best, w[f"{r}@{SECOND}|correct"].to_numpy(int) - stop
                          - cost_weight * (costs_now["second_pass"] + second))
    return best


def restoration_metrics(w, applied, costs_now, cost_weight=COST_WEIGHT):
    """g3's restoration metrics on g5's menu; net utility pays task2_fused's extra pass."""
    stop = applied.stop_correct.to_numpy(int)
    candidates_harm = np.concatenate([(stop == 1) & (w[f"{r}@{LOOK}|correct"].to_numpy(int) == 0)
                                      for r in RESTORATIONS[1:]])
    restoration = applied.restoration.to_numpy()
    restored = restoration != "none"
    first = applied.first_correct.to_numpy(int)
    harmed, helped = (stop == 1) & (first == 0), (stop == 0) & (first == 1)
    per_category = pd.Series(restored, index=applied.category).groupby(level=0).sum().reindex(
        sorted(set(applied.category)), fill_value=0)
    baseline = float(candidates_harm.mean())
    selected = float(harmed[restored].mean()) if restored.any() else 0.
    net = first - stop - cost_weight * (price(costs_now, restoration, LOOK) + extra_cost(w, restoration))
    metrics = {"restoration_rate": float(restored.mean()), "min_restorations_per_category": int(per_category.min()),
               "baseline_restoration_harmful_rate": baseline, "selected_restoration_harmful_rate": selected,
               "selected_restoration_helpful_rate": float(helped[restored].mean()) if restored.any() else 0.,
               "selected_restoration_net_utility": float(net[restored].mean()) if restored.any() else 0.,
               "restoration_harm_reduction": (1 - selected / baseline) if restored.any() and baseline > 0 else 0.}
    metrics["restoration_useful"] = bool(metrics["restoration_rate"] > 0
                                         and metrics["selected_restoration_net_utility"] > 0
                                         and metrics["selected_restoration_helpful_rate"]
                                         > metrics["selected_restoration_harmful_rate"])
    return metrics


def evaluate(w, applied, cascade, costs_now, mix, fixed=None):
    if not (applied.state_id.to_numpy() == w.state_id.to_numpy()).all() or \
            not (cascade.state_id.to_numpy() == w.state_id.to_numpy()).all():
        raise ValueError("outcomes are not aligned with the ledger")
    metrics = {"states": int(len(applied)), "sources": int(applied.source_sha256.nunique()),
               "mean_stop_correct": float(applied.stop_correct.mean()),
               "gain_over_stop": float(applied.utility.mean()), "cascade_gain_over_stop": float(cascade.utility.mean()),
               "gain_over_cascade": float(applied.utility.mean() - cascade.utility.mean()),
               "harmful_action_rate": float(applied.harm.mean()), "reinspect_rate": float(applied.reinspect.mean()),
               "cascade_reinspect_rate": float(cascade.reinspect.mean()),
               "harm_at_half_anomalous": g1.reweighted(applied, "harm", .5),
               "gain_over_cascade_at_mix": g1.reweighted(applied.assign(gap=applied.utility - cascade.utility.to_numpy()),
                                                         "gap", mix),
               "accuracy": {"stop": float(applied.stop_correct.mean()), "policy": float(applied.final_correct.mean()),
                            "cascade": float(cascade.final_correct.mean())},
               "sequential_oracle_gain": float(oracle_utility(w, costs_now).mean() - applied.utility.mean()),
               "restorations_used": {str(k): int(v) for k, v in applied.restoration.value_counts().items()},
               "fused_share_of_learned": float(w[f"{LEARNED}|fused"].to_numpy()[applied.restoration.to_numpy() == LEARNED]
                                               .mean()) if (applied.restoration == LEARNED).any() else 0.,
               **restoration_metrics(w, applied, costs_now)}
    if fixed is not None:
        metrics["report_only_gain_over_best_fixed"] = float(applied.utility.mean() - fixed.utility.mean())
    return metrics


def out_of_fold(w, model, costs_now, folds=FOLDS):
    from sklearn.model_selection import GroupKFold
    parts = {"policy": [], "cascade": [], "fixed": []}
    for train, held in GroupKFold(folds).split(w, groups=w.source_sha256):
        training, validation = w.iloc[train], w.iloc[held]
        if set(training.source_sha256) & set(validation.source_sha256):
            raise ValueError("source leakage across folds")
        parts["policy"].append(TablePolicy.fit(training, model, costs_now).apply(validation, costs_now))
        parts["cascade"].append(Fixed.fit(training, costs_now).apply(validation, costs_now))
        parts["fixed"].append(Fixed.fit(training, costs_now, RESTORATIONS).apply(validation, costs_now))
    order = w.state_id.to_numpy()
    return {k: pd.concat(v).set_index("state_id").loc[order].reset_index() for k, v in parts.items()}


def leave_one_category_out(w, model, costs_now):
    return {c: float(TablePolicy.fit(w[w.category != c], model, costs_now).apply(w[w.category == c], costs_now)
                     .utility.mean()) for c in sorted(set(w.category))}


def development_record(w, model, costs_now, mix):
    oof = out_of_fold(w, model, costs_now)
    metrics = evaluate(w, oof["policy"], oof["cascade"], costs_now, mix, oof["fixed"])
    loco = leave_one_category_out(w, model, costs_now)
    deployment = g2.deployment_feasibility(oof["policy"], target_risk=REVIEW_TARGET)
    rules = g1.qualifies(metrics, loco, deployment, len(CATEGORIES))
    return {**metrics, "loco_gain_over_stop": loco, "deployment_feasibility": deployment, "rules": rules,
            "failed": [k for k, v in rules.items() if not v], "qualifies": all(rules.values())}


def verdict(metrics, folds, risk, rules, min_sources=None):
    result = g1.verdict(metrics, folds, risk, rules, min_sources)
    return {**result, "status": result["status"].replace("CAD3_G1_", "CAD3_G5_")}


# --- plan --------------------------------------------------------------------------------

def _bindings():
    from activevision.artifacts import sha256_file
    files = {"g4_plan": G4 / "plan.json", "g4_costs": G4 / "costs.json", "g4_runner_contract": G4 / "runner_contract.json",
             "g4_recalibration": G4_POLICY / "recalibration.json", "spec": SPEC,
             **{f"{split}_ledger": path for split, path in BOUND_LEDGERS.items()}}
    missing = [name for name, path in files.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing {missing[:4]}")
    return {name: {"path": str(path.resolve()), "sha256": sha256_file(path)} for name, path in files.items()}


def _provenance():
    from activevision.artifacts import sha256_file
    return {p.name: sha256_file(p) for p in sorted((ROOT / PROVENANCE).glob("*.py"))}


def _check_g4():
    """g4's plan and bindings hold, its ledgers are the ones its frozen runner wrote, and its runner is unchanged."""
    from activevision.artifacts import sha256_file
    g4_plan, g1_plan = g4.verify(G4 / "plan.json")
    status = json.loads((G4 / "status.json").read_text())
    review = json.loads((G4_POLICY / "review.json").read_text())
    written = {"validation": status.get("validation_ledger_sha256"), "development": status.get("ledger_sha256"),
               "calibration": review.get("calibration_ledger_sha256")}
    if status.get("status") != "G4_DEVELOPMENT_READY" or \
            any(sha256_file(BOUND_LEDGERS[s]) != written[s] for s in BOUND_LEDGERS):
        raise ValueError("g4's ledgers are not the ones its frozen runner wrote")
    if json.loads((G4 / "runner_contract.json").read_text()) != g4._contract(G4 / "plan.json"):
        raise ValueError("g4's runner changed since it scored the ledgers")
    g4.load_policy(G4_POLICY)  # its recalibration is the one g4 fitted
    return g4_plan, g1_plan


def write_plan(output=None):
    from activevision.artifacts import atomic_write_json
    output = output or OUTPUT
    if (output / "plan.json").exists():
        raise FileExistsError("the g5 plan is frozen once")
    g4_plan, _ = _check_g4()
    output.mkdir(parents=True, exist_ok=True)
    plan = {"schema": PLAN_SCHEMA, "experiment_variant": VARIANT, "frozen_at": datetime.now(timezone.utc).isoformat(),
            "pre_registration_commit": PRE_REGISTRATION_COMMIT, "bindings": _bindings(), "provenance": _provenance(),
            "config": g4_plan["config"], "protocol": g4_plan["protocol"], "categories": list(CATEGORIES),
            "restorations": list(RESTORATIONS),
            "learned": {"name": LEARNED, "restorer": SOURCE_LEARNED, "fusion_weight": FUSION_WEIGHT, "kappa": KAPPA,
                        "extra_pass_units": EXTRA_PASS,
                        "rule": "task2's recalibrated 128 px look; below confidence kappa, sigmoid(0.7 logit task2 + "
                                "0.3 logit STOP - shift_c), shift_c fitted per category on validation"},
            "review_target": REVIEW_TARGET, "tau_grid": list(TAU_GRID), "modes": list(MODES),
            "table_rule": "g3's: per recognised axis, best trimmed mean over training categories (highest dropped)",
            "screen": "frozen v5 inspection and research checks and restoration usefulness on calibration; stops only",
            "g4_seal": "retired if g5 is sealed; available if g5 stops (owner decision 4)",
            "holdout_mix": g4_plan["holdout_mix"], "holdout_sources": g4_plan["holdout_sources"]}
    atomic_write_json(output / "plan.json", plan)
    atomic_write_json(output / "status.json", {"status": "G5_PLANNED", "confirmation_evaluated": False})
    return plan


def verify(plan_path):
    from activevision.artifacts import sha256_file
    plan = json.loads(plan_path.read_text())
    if plan.get("schema") != PLAN_SCHEMA or tuple(plan["categories"]) != CATEGORIES:
        raise ValueError("not a g5 plan")
    for name, entry in plan["bindings"].items():
        if name == "spec":
            continue  # later dated notes may be added; the pre-registration commit is recorded
        if sha256_file(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"bound {name} changed")
    if _provenance() != plan["provenance"]:
        raise ValueError("exploration provenance scripts changed")
    _, g1_plan = _check_g4()
    return plan, g1_plan


def _ready(plan_path, split):
    plan, g1_plan = verify(plan_path)
    w = pd.read_csv(Path(plan["bindings"][f"{split}_ledger"]["path"]))
    g4.validate_ledger(w, split)
    if set(w.source_sha256) & set(g1_plan["reserved_confirmation_hashes"]):
        raise ValueError(f"hold-out source found in {split} rows")
    return plan, g1_plan, w


# --- fit -----------------------------------------------------------------------------------

def fit(plan_path=None, output=None):
    import joblib
    from activevision.artifacts import atomic_write_json, sha256_file
    from activevision.decision.protocol import load_voi_protocol
    plan_path, output = plan_path or OUTPUT / "plan.json", output or POLICY
    if output.exists():
        raise FileExistsError("the g5 policy is fitted once")
    plan, _, validation = _ready(plan_path, "validation")
    _, _, development = _ready(plan_path, "development")
    protocol = load_voi_protocol(Path(plan["protocol"]))
    if protocol.cost_weight != COST_WEIGHT or protocol.target_risk != TARGET_RISK:
        raise ValueError("protocol cost weight or target risk differs from the pre-registered values")
    mix, costs_now = float(plan["holdout_mix"]), prices()
    maps = json.loads(Path(plan["bindings"]["g4_recalibration"]["path"]).read_text())["maps"]
    if maps != g4.recalibration_maps(validation, mix):
        raise ValueError("g4's bound recalibration does not reproduce from its validation ledger")
    shifts = fusion_shifts(g3.recalibrated(validation, maps), mix)
    w = prepare(development, maps, shifts)
    model = g4.recogniser()
    g3.check_recogniser(model, w)
    record = development_record(w, model, costs_now, mix)
    print(f"development: qualifies {record['qualifies']}, failed {record['failed']}", flush=True)
    output.mkdir(parents=True)
    atomic_write_json(output / "fusion.json", {"shifts": shifts, "weight": FUSION_WEIGHT, "kappa": KAPPA, "mix": mix,
                                               "extra_pass_units": EXTRA_PASS})
    atomic_write_json(output / "selection.json", {"record": record, "rules": g1._rules(), "review_target": REVIEW_TARGET,
                                                  "costs": costs_now, "holdout_mix": mix})
    base = {"schema": POLICY_SCHEMA, "plan_sha256": sha256_file(plan_path),
            "recalibration_sha256": plan["bindings"]["g4_recalibration"]["sha256"],
            "fusion_sha256": sha256_file(output / "fusion.json"),
            "selection_sha256": sha256_file(output / "selection.json"), "holdout_rows_used": 0}
    if not record["qualifies"]:
        atomic_write_json(output / "policy.json", {**base, "status": "DEVELOPMENT_NO_GO", "failed": record["failed"]})
        return {"status": "DEVELOPMENT_NO_GO", "failed": record["failed"], "record": record}
    final = TablePolicy.fit(w, model, costs_now)
    cascade = Fixed.fit(w, costs_now)
    folds = {c: TablePolicy.fit(w[w.category != c], model, costs_now) for c in CATEGORIES}
    joblib.dump({"policy": final, "cascade": cascade, "folds": folds}, output / "policy.joblib")
    policy = {**base, "status": "DEVELOPMENT_POLICY_CHOSEN", "table": final.table, "cascade": list(cascade.choice),
              "fold_tables": {c: f.table for c, f in folds.items()}, "costs": costs_now, "cost_weight": COST_WEIGHT,
              "policy_joblib_sha256": sha256_file(output / "policy.joblib"),
              "report_only_in_sample": evaluate(w, final.apply(w, costs_now), cascade.apply(w, costs_now), costs_now, mix),
              "calibration_evaluated": False, "confirmation_evaluated": False}
    atomic_write_json(output / "policy.json", policy)
    return {"status": policy["status"], "table": final.table, "record": record}


def load_policy(directory=None):
    """The chosen policy bundle, g4's bound recalibration maps and the fusion shifts."""
    import joblib
    from activevision.artifacts import sha256_file
    directory = directory or POLICY
    policy = json.loads((directory / "policy.json").read_text())
    if policy.get("schema") != POLICY_SCHEMA or policy.get("status") != "DEVELOPMENT_POLICY_CHOSEN":
        raise ValueError("no chosen g5 policy")
    for name, key in (("selection.json", "selection_sha256"), ("policy.joblib", "policy_joblib_sha256"),
                      ("fusion.json", "fusion_sha256")):
        if sha256_file(directory / name) != policy[key]:
            raise ValueError(f"{name} changed after fitting")
    if sha256_file(G4_POLICY / "recalibration.json") != policy["recalibration_sha256"]:
        raise ValueError("g4's recalibration changed after fitting")
    maps = json.loads((G4_POLICY / "recalibration.json").read_text())["maps"]
    shifts = json.loads((directory / "fusion.json").read_text())["shifts"]
    return policy, joblib.load(directory / "policy.joblib"), maps, shifts


# --- calibration, screen, seal, confirmation -------------------------------------------------

def calibrate(plan_path=None, policy_dir=None):
    """The review threshold on g4's calibration ledger, which is not rescored; never touches the hold-out."""
    from activevision.artifacts import atomic_write_json, sha256_file
    from activevision.decision.selective_exact import fit_exact_selective_threshold
    plan_path, policy_dir = plan_path or OUTPUT / "plan.json", policy_dir or POLICY
    if (policy_dir / "review.json").exists():
        raise FileExistsError("the review threshold is fitted once")
    policy, bundle, maps, shifts = load_policy(policy_dir)
    plan, _, raw = _ready(plan_path, "calibration")
    w = prepare(raw, maps, shifts)
    g3.check_recogniser(bundle["policy"].model, w)
    applied = bundle["policy"].apply(w, policy["costs"])
    threshold, tested = fit_exact_selective_threshold(applied.final_correct.to_numpy(), 1 - applied.final_conf.to_numpy(),
                                                      target_risk=REVIEW_TARGET, delta=DELTA)
    review = {"status": g1.review_status(threshold), "target_risk": REVIEW_TARGET, "protocol_target_risk": TARGET_RISK,
              "delta": DELTA, "supported": threshold is not None, "min_calibration_coverage": g1.MIN_CALIBRATION_COVERAGE,
              "threshold": threshold.as_dict() if threshold else None, "tested": tested,
              "calibration_ledger_sha256": sha256_file(Path(plan["bindings"]["calibration_ledger"]["path"])),
              "calibration_states": int(len(w))}
    atomic_write_json(policy_dir / "review.json", review)
    return review


def screen(plan_path=None, policy_dir=None):
    """The calibration screen: the fitted objects as they are, on calibration; it can only stop g5."""
    from activevision.artifacts import atomic_write_json, sha256_file
    from activevision.decision.protocol import load_voi_protocol
    from activevision.decision.selective import SelectiveThreshold
    from activevision.decision.selective_exact import evaluate_threshold
    plan_path, policy_dir = plan_path or OUTPUT / "plan.json", policy_dir or POLICY
    if (policy_dir / "screen.json").exists():
        raise FileExistsError("the calibration screen runs once")
    review = json.loads((policy_dir / "review.json").read_text())
    if review.get("status") != "CALIBRATION_PASS":
        raise ValueError("calibration did not pass; the hold-out stays unread")
    policy, bundle, maps, shifts = load_policy(policy_dir)
    plan, _, raw = _ready(plan_path, "calibration")
    if sha256_file(Path(plan["bindings"]["calibration_ledger"]["path"])) != review["calibration_ledger_sha256"]:
        raise ValueError("calibration ledger changed after the review threshold")
    protocol = load_voi_protocol(Path(plan["protocol"]))
    w = prepare(raw, maps, shifts)
    g3.check_recogniser(bundle["policy"].model, w)
    costs_now, mix = policy["costs"], float(plan["holdout_mix"])
    applied, cascade = bundle["policy"].apply(w, costs_now), bundle["cascade"].apply(w, costs_now)
    metrics = evaluate(w, applied, cascade, costs_now, mix)
    folds = {c: float(bundle["folds"][c].apply(w[w.category == c], costs_now).utility.mean()) for c in CATEGORIES}
    risk = {"supported": True, **evaluate_threshold(SelectiveThreshold(**review["threshold"]),
                                                    applied.final_correct.to_numpy(), 1 - applied.final_conf.to_numpy())}
    data = {**g4.screen_decision(metrics, folds, risk, protocol.go_no_go, g1.MIN_SOURCES),
            "thresholds": "the frozen v5 gate's (protocol go_no_go), not the development margins",
            "category_folds": folds, "metrics": metrics, "calibration_risk_in_sample": risk,
            "calibration_ledger_sha256": review["calibration_ledger_sha256"],
            "review_sha256": sha256_file(policy_dir / "review.json"),
            "policy_refitted": False, "thresholds_retuned": False, "holdout_rows_used": 0}
    atomic_write_json(policy_dir / "screen.json", data)
    return data


def _implementation():
    from activevision.artifacts import sha256_file
    return {**g4._implementation(), "g5": sha256_file(Path(__file__))}


def seal(plan_path=None, policy_dir=None, output=None):
    """Bind everything the confirmation uses; reads neither hold-out labels nor outcomes."""
    from activevision.artifacts import atomic_write_json, sha256_file
    plan_path, policy_dir, output = plan_path or OUTPUT / "plan.json", policy_dir or POLICY, output or SEAL
    if output.exists():
        raise FileExistsError("the g5 seal is written once")
    review = json.loads((policy_dir / "review.json").read_text())
    if review.get("status") != "CALIBRATION_PASS":
        raise ValueError("calibration did not pass; the hold-out stays unread")
    screened = json.loads((policy_dir / "screen.json").read_text()) if (policy_dir / "screen.json").exists() else {}
    if screened.get("status") != SCREEN_PASS:
        raise ValueError("the calibration screen did not pass; the hold-out stays unread")
    policy, _, _, _ = load_policy(policy_dir)
    plan, g1_plan = verify(plan_path)
    g4_plan = json.loads((G4 / "plan.json").read_text())
    files = {"plan": plan_path, "manifest": Path(g1_plan["holdout"]["manifest"]["path"]),
             "labels": Path(g1_plan["holdout"]["labels"]["path"]), "record": g4.G1 / "holdout" / "record.json",
             "policy": policy_dir / "policy.json", "policy_bundle": policy_dir / "policy.joblib",
             "fusion": policy_dir / "fusion.json", "selection": policy_dir / "selection.json",
             "review": policy_dir / "review.json", "screen": policy_dir / "screen.json",
             "protocol": Path(plan["protocol"]), "config": Path(plan["config"]),
             **{name: Path(entry["path"]) for name, entry in plan["bindings"].items() if name != "spec"},
             **{f"g4_{name}": Path(entry["path"]) for name, entry in g4_plan["bindings"].items() if name != "spec"}}
    if sha256_file(files["calibration_ledger"]) != review["calibration_ledger_sha256"] \
            or sha256_file(files["review"]) != screened["review_sha256"]:
        raise ValueError("calibration ledger or review changed after the screen")
    data = {"schema": SEAL_SCHEMA, "files": {k: {"path": str(Path(p).resolve()), "sha256": sha256_file(Path(p))}
                                             for k, p in files.items()},
            "implementation_sha256": _implementation(),
            "provenance": {"g4": g4._provenance(), "g5": _provenance()},
            "source_hashes": g1_plan["reserved_confirmation_hashes"], "holdout_mix": float(plan["holdout_mix"]),
            "min_sources": g1.MIN_SOURCES, "table": policy["table"], "cascade": policy["cascade"],
            "review_threshold": review["threshold"], "scope": "cad3_holdout_not_other_datasets",
            "g4_seal": "retired by this seal (owner decision 4)",
            "confirmation_evaluated": False, "ppo_authorized": False, "deployment_authorized": False}
    atomic_write_json(output, data)
    return data


def load_seal(path=None):
    from activevision.artifacts import sha256_file
    data = json.loads((path or SEAL).read_text())
    if data.get("schema") != SEAL_SCHEMA:
        raise ValueError("not a g5 seal")
    for name, entry in data["files"].items():
        if sha256_file(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"sealed file changed: {name}")
    if _implementation() != data["implementation_sha256"] or \
            {"g4": g4._provenance(), "g5": _provenance()} != data["provenance"]:
        raise ValueError("implementation changed after sealing")
    return data


def earlier_attempts(registries=None):
    """Hold-out attempts recorded by g1 to g4; g5 can only be the first and only read of the 3CAD hold-out."""
    return [str(p) for r in (registries or EARLIER_REGISTRIES) for p in sorted((ROOT / r).glob("attempt-*.json"))]


def confirm(seal_path=None, output=None, registry=None, authorize=False):
    if not authorize:
        raise ValueError("the one confirmation requires --authorize-confirmation")
    if earlier_attempts():
        raise ValueError("an earlier 3CAD design recorded a hold-out attempt; g5 cannot be its first read")
    from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
    from activevision.decision.confirmation_attempts import reserve_attempt
    from activevision.decision.protocol import load_voi_protocol
    from activevision.decision.selective import SelectiveThreshold
    from activevision.decision.selective_exact import evaluate_threshold
    from activevision.experiments.run_liveness import run_heartbeat

    seal_path, output, registry = seal_path or SEAL, output or CONFIRMATION, registry or REGISTRY
    data = load_seal(seal_path)
    if output.exists():
        raise FileExistsError("the g5 confirmation runs once")
    policy_dir = Path(data["files"]["policy"]["path"]).parent
    policy, bundle, maps, shifts = load_policy(policy_dir)
    review = json.loads((policy_dir / "review.json").read_text())
    protocol = load_voi_protocol(Path(data["files"]["protocol"]["path"]))
    g4_plan_path = Path(data["files"]["g4_plan"]["path"])
    attempt = {"sources": data["source_hashes"], "model_hash": data["files"]["policy_bundle"]["sha256"],
               "protocol_hash": data["files"]["protocol"]["sha256"], "seal_hash": sha256_file(seal_path)}
    output.mkdir(parents=True)
    with run_heartbeat(output):
        reserve_attempt(registry, **attempt, stage="generation")  # before any hold-out image is opened
        _, _, config = g4._runtime(g4_plan_path)
        manifest = pd.read_csv(data["files"]["manifest"]["path"])
        labels = pd.read_csv(data["files"]["labels"]["path"]).set_index("source_sha256")
        if set(manifest.source_sha256) != set(data["source_hashes"]):
            raise ValueError("manifest does not match the sealed hold-out")

        def sources_for(category):
            part = manifest[manifest.category == category]
            return [{"path": r.path, "source_sha256": r.source_sha256, "label": int(labels.loc[r.source_sha256, "label"])}
                    for r in part.itertuples()]
        raw = g4._score_split(g4_plan_path, config, "holdout", sources_for, output)  # g4's frozen scorer
        atomic_write_csv(output / "holdout_ledger.csv", raw)
        event = reserve_attempt(registry, **attempt, stage="evaluation")
        w = prepare(raw, maps, shifts)
        g3.check_recogniser(bundle["policy"].model, w)
        costs_now, mix = policy["costs"], data["holdout_mix"]
        applied, cascade = bundle["policy"].apply(w, costs_now), bundle["cascade"].apply(w, costs_now)
        metrics = evaluate(w, applied, cascade, costs_now, mix)
        folds = {c: float(bundle["folds"][c].apply(w[w.category == c], costs_now).utility.mean()) for c in CATEGORIES}
        risk = {"supported": True, **evaluate_threshold(SelectiveThreshold(**review["threshold"]),
                                                        applied.final_correct.to_numpy(),
                                                        1 - applied.final_conf.to_numpy())}
        result = {"schema": "cad3_g5_result_v1", "seal_sha256": attempt["seal_hash"],
                  **verdict(metrics, folds, risk, protocol.go_no_go, data["min_sources"]),
                  "metrics": metrics, "category_folds": folds, "risk": risk,
                  "bootstrap": g1.bootstrap(applied, cascade), "attempt": event, "evaluation_context": event["context"],
                  "ledger_sha256": sha256_file(output / "holdout_ledger.csv"),
                  "policy_refitted": False, "thresholds_retuned": False}
        atomic_write_csv(output / "applied.csv", applied)
        atomic_write_json(output / "result.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    for name in ("plan", "fit", "calibrate", "screen", "seal"):
        sub.add_parser(name)
    s = sub.add_parser("confirm")
    s.add_argument("--authorize-confirmation", action="store_true")
    args = p.parse_args(argv)
    stages = {"plan": write_plan, "fit": fit, "calibrate": calibrate, "screen": screen}
    if args.stage in stages:
        result = stages[args.stage]()
    elif args.stage == "seal":
        result = {k: v for k, v in seal().items() if k != "source_hashes"}
    else:
        result = confirm(authorize=args.authorize_confirmation)
    print(json.dumps(result, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    # Run the package module's main, so the pickled policy classes are importable as
    # activevision.experiments.cad3_g5 rather than __main__ (g3's bundle needs aliasing for that reason).
    from activevision.experiments import cad3_g5 as _package

    raise SystemExit(_package.main())
