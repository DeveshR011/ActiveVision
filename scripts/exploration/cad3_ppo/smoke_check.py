"""Report-only smoke check for the draft 3CAD PPO design: does the repository's PPO stack run end to end on the CPU,
over g5's menu, on a few development states, and does a ledger environment pay exactly g5's utility?

Drafted with docs/superpowers/specs/2026-11-25-cad3-ppo-design.md (a draft awaiting the owner's approval). Nothing
here is a result. No policy's utility, accuracy or gain is computed or written. It checks plumbing only:

1. CPU only: CUDA is hidden before torch is imported, and the check fails if torch initialises CUDA.
2. A prototype ledger environment passes gymnasium's ``check_env``. One episode is one development state, with two
   decisions over g5's menu: the first look's restoration, then STOP or a second look (unrestored, or restored as
   the first look was). Observations hold no category, severity or label.
3. For each of g5's fixed decisions, and for g5's fitted table, the environment's episode return equals g5's own
   ``outcomes(...).utility`` on every state, to 1e-9.
4. The action masks allow exactly the legal actions.
5. sb3-contrib's MaskablePPO trains for one small rollout with the repository's ``ActionAuditCallback`` and reward
   functions, saves, reloads, and its deterministic decisions are legal and are scored identically by the
   environment and by g5's ``outcomes``.
6. The CPU time of one rollout-and-update cycle at the draft's settings (8 envs x 2,048 steps, batch 256, 10 epochs),
   to estimate the fit's budget.

Inputs, all from the checkout that holds outputs/: g4's frozen-runner development ledger (its sha256 checked against
g4's status.json), and g5's fitted policy, g4's recalibration and g5's fusion shifts (through g5's ``load_policy``,
which checks their hashes). The calibration ledger and the hold-out are never opened. A hashed sample of six
development sources per category is used (42 sources, 126 states).

Usage: py -3.14 -I scripts/exploration/cad3_ppo/smoke_check.py --outputs-root D:/Activition
The script puts its own checkout's src first on sys.path. It writes artifacts/exploration/cad3_ppo_smoke_check.json.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # CPU only: hidden before torch is imported (an empty value is not, on Windows)
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sb3_contrib  # noqa: E402
import stable_baselines3  # noqa: E402
import torch  # noqa: E402
from gymnasium import spaces  # noqa: E402
from gymnasium.utils.env_checker import check_env  # noqa: E402
from sb3_contrib import MaskablePPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from activevision.artifacts import atomic_write_json, sha256_file  # noqa: E402
from activevision.experiments import cad3_g3 as g3  # noqa: E402
from activevision.experiments import cad3_g4 as g4  # noqa: E402
from activevision.experiments import cad3_g5 as g5  # noqa: E402
from activevision.rl.callbacks import ActionAuditCallback  # noqa: E402
from activevision.rl.config import PPOConfig  # noqa: E402
from activevision.rl.reward import RewardConfig, step_reward, terminal_reward  # noqa: E402

OUT = REPO / "artifacts/exploration/cad3_ppo_smoke_check.json"
SPEC = "docs/superpowers/specs/2026-11-25-cad3-ppo-design.md"
SOURCES_PER_CATEGORY = 6
SALT = "cad3_ppo:smoke:"
TOLERANCE = 1e-9
# Episode return = final correct - STOP correct - 0.05 x incremental cost: g5's utility. Outcome 1 or 0, as the
# gate counts correctness; STOP's correctness is subtracted at the end (a per-state constant no action changes).
REWARD = RewardConfig(correct=1., incorrect=0., cost_weight=g5.COST_WEIGHT, timeout_penalty=0.)
FIRST = g5.RESTORATIONS
ACTIONS = (*(f"FIRST:{r}" for r in FIRST), "STOP", "SECOND:none", "SECOND:same")
STOP, SECOND_NONE, SECOND_SAME = len(FIRST), len(FIRST) + 1, len(FIRST) + 2
DRAFT = PPOConfig(total_timesteps=200_000, n_envs=8, n_steps=2048, batch_size=256, learning_rate=3e-4, gamma=1.,
                  gae_lambda=.95, ent_coef=.01, clip_range=.2, n_epochs=10, vec_env="dummy", policy_device="cpu")
SMALL = PPOConfig(total_timesteps=256, n_envs=4, n_steps=64, batch_size=64, n_epochs=2, gamma=1.,
                  vec_env="dummy", policy_device="cpu")
FITS = {"out_of_fold": 5 * 5, "leave_one_category_out": 7 * 5, "final": 5}  # folds x seeds, in the draft


class Names:
    """What ActionAuditCallback needs of an action space."""

    n_actions = len(ACTIONS)

    def describe(self, action):
        return ACTIONS[int(action)]


class LedgerEnv(gym.Env):
    """One development state per episode; two decisions over g5's menu; looks, prices and outcomes from g5's ledger.

    Decision 1 picks the first look's restoration (``none`` is STOP's own look). The gate price, the restoration's
    128 px price and task2_fused's extra pass (where it fused) are paid. Decision 2 is STOP, a second look at the
    unrestored 512 px capture, or one restored as the first look was (task2's capture is paid once). The final answer
    is the last look's. An illegal action is never taken under the masks; if one arrives anyway it is counted and
    resolved to the unrestored look (decision 1) or STOP (decision 2), so random-action checks stay well defined.
    """

    metadata = {"render_modes": []}

    def __init__(self, w, model, costs, mean, scale):
        super().__init__()
        x = g3.gate.matrix(w)
        self.n = len(w)
        self.stats = ((x - mean) / scale).astype(np.float32)
        self.recognised = model.predict_proba(x).astype(np.float32)
        self.stop = w[f"none@{g5.LOOK}|correct"].to_numpy(int)
        self.first = {r: {f: w[f"{r}@{g5.LOOK}|{f}"].to_numpy(float) for f in ("prob", "conf", "correct")}
                      for r in FIRST}
        self.second = {r: w[f"{r}@{g5.SECOND}|correct"].to_numpy(int) for r in FIRST}
        self.fused = w[f"{g5.LEARNED}|fused"].to_numpy(float)
        gate = float(costs["gate"])
        self.first_cost = {r: gate + float(g5.price(costs, [r], g5.LOOK)[0]) + g5.extra_cost(w, r) for r in FIRST}
        self.second_cost = {r: float(costs["second_pass"])
                            + (0. if r in ("none", g5.LEARNED) else float(g5.price(costs, [r], g5.SECOND)[0]))
                            for r in FIRST}
        width = x.shape[1] + self.recognised.shape[1] + 1 + len(FIRST) + 3 + 1
        f32 = np.finfo(np.float32)
        self.observation_space = spaces.Box(f32.min, f32.max, (width,), np.float32)
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.illegal = 0
        self._i, self._r, self._cost = 0, None, 0.

    def _observe(self):
        i, r = self._i, self._r
        chosen, look = np.zeros(len(FIRST), np.float32), np.zeros(3, np.float32)
        if r is not None:
            chosen[FIRST.index(r)] = 1.
            look[:] = (self.first[r]["prob"][i], self.first[r]["conf"][i], self.fused[i] if r == g5.LEARNED else 0.)
        return np.concatenate([self.stats[i], self.recognised[i], [float(r is not None)], chosen, look,
                               [self._cost]]).astype(np.float32)

    def action_masks(self):
        mask = np.zeros(len(ACTIONS), bool)
        if self._r is None:
            mask[:len(FIRST)] = True
        else:
            mask[STOP] = mask[SECOND_NONE] = True
            mask[SECOND_SAME] = self._r != "none"
        return mask

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._i = int(options["index"]) if options and "index" in options else int(self.np_random.integers(self.n))
        self._r, self._cost = None, 0.
        return self._observe(), {"index": self._i}

    def step(self, action):
        action = int(action)
        legal = bool(self.action_masks()[action])
        self.illegal += not legal
        i = self._i
        if self._r is None:
            r = FIRST[action] if legal else "none"
            cost = float(self.first_cost[r][i])
            self._r, self._cost = r, cost
            return self._observe(), step_reward(cost, REWARD), False, False, {"index": i, "legal": legal}
        r = self._r
        if not legal or action == STOP:
            cost, final = 0., int(self.first[r]["correct"][i])
        elif action == SECOND_NONE:
            cost, final = self.second_cost["none"], int(self.second["none"][i])
        else:
            cost, final = self.second_cost[r], int(self.second[r][i])
        self._cost += cost
        reward = step_reward(cost, REWARD) + terminal_reward(bool(final), REWARD) - float(self.stop[i])
        info = {"index": i, "legal": legal, "total_cost": self._cost, "correct": bool(final), "steps": 2}
        return self._observe(), float(reward), True, False, info


def episode(env, index, first, second):
    env.reset(options={"index": index})
    expected = np.flatnonzero(env.action_masks())
    _, r1, done, _, _ = env.step(first)
    after = np.flatnonzero(env.action_masks())
    _, r2, done2, _, _ = env.step(second)
    if done or not done2:
        raise AssertionError("an episode is exactly two decisions")
    return r1 + r2, expected, after


def as_g5(first, second):
    """An environment decision as g5's (restoration, mode, tau): tau 0 never re-inspects, 2 always does."""
    if second == STOP:
        return FIRST[first], "none", 0.
    return FIRST[first], "same" if second == SECOND_SAME else "none", 2.


def sample(raw):
    rank = raw.drop_duplicates("source_sha256")[["source_sha256", "category"]].copy()
    rank["key"] = [hashlib.sha256((SALT + s).encode()).hexdigest() for s in rank.source_sha256]
    chosen = rank.sort_values("key").groupby("category").head(SOURCES_PER_CATEGORY).source_sha256
    return raw[raw.source_sha256.isin(set(chosen))].reset_index(drop=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs-root", type=Path, default=Path.cwd(),
                        help="the checkout whose outputs/ holds g4's and g5's frozen files")
    args = parser.parse_args(argv)
    os.chdir(args.outputs_root)
    if torch.cuda.is_available():
        raise RuntimeError("CUDA is visible; this check runs on the CPU only")

    status = json.loads((g4.OUTPUT / "status.json").read_text())
    ledger_path = g5.BOUND_LEDGERS["development"]
    ledger_sha = sha256_file(ledger_path)
    if ledger_sha != status["ledger_sha256"]:
        raise ValueError("the development ledger is not the one g4's frozen runner wrote")
    raw = pd.read_csv(ledger_path)
    g4.validate_ledger(raw, "development")
    policy, bundle, maps, shifts = g5.load_policy(g5.POLICY)  # hashes checked; reads no calibration file
    costs = policy["costs"]
    w = g5.prepare(sample(raw), maps, shifts)
    model = bundle["policy"].model
    g3.check_recogniser(model, w)
    x = g3.gate.matrix(w)
    mean, std = x.mean(axis=0), x.std(axis=0)
    scale = np.where(std > 0, std, 1.)

    def make():
        return LedgerEnv(w, model, costs, mean, scale)

    checks = {}
    env = make()
    check_env(env, skip_render_check=True)
    checks["check_env"] = "pass"
    env.illegal = 0

    # Every fixed decision against g5's outcomes, and the masks along the way.
    worst, mask_errors, combinations = 0., 0, 0
    for first in range(len(FIRST)):
        for second in (STOP, SECOND_NONE, SECOND_SAME):
            if second == SECOND_SAME and FIRST[first] == "none":
                continue
            combinations += 1
            r, mode, tau = as_g5(first, second)
            reference = g5.outcomes(w, r, mode, tau, costs, gate_price=costs["gate"]).utility.to_numpy()
            for i in range(len(w)):
                total, before, after = episode(env, i, first, second)
                worst = max(worst, abs(total - reference[i]))
                legal_after = [STOP, SECOND_NONE] + ([SECOND_SAME] if FIRST[first] != "none" else [])
                mask_errors += (list(before) != list(range(len(FIRST)))) + (list(after) != legal_after)
    checks["fixed_decisions"] = {"combinations": combinations, "states": len(w),
                                 "max_abs_difference_from_g5_outcomes": float(worst), "pass": bool(worst < TOLERANCE)}
    checks["masks"] = {"errors": mask_errors, "pass": mask_errors == 0}

    # g5's fitted table, decided state by state through the environment.
    restoration, mode, tau = bundle["policy"].decide(w)
    reference = bundle["policy"].apply(w, costs).utility.to_numpy()
    worst = 0.
    for i in range(len(w)):
        first = FIRST.index(restoration[i])
        reinspect = env.first[restoration[i]]["conf"][i] < tau[i]
        second = STOP if not reinspect else (
            SECOND_SAME if mode[i] == "same" and restoration[i] != "none" else SECOND_NONE)
        total, _, _ = episode(env, i, first, second)
        worst = max(worst, abs(total - reference[i]))
    checks["g5_table"] = {"table": policy["table"], "max_abs_difference_from_g5_apply": float(worst),
                          "pass": bool(worst < TOLERANCE)}
    checks["illegal_actions_taken_in_scripted_checks"] = env.illegal

    # MaskablePPO end to end, one small rollout; then its deterministic decisions.
    torch.manual_seed(0)
    vec = DummyVecEnv([make for _ in range(SMALL.n_envs)])
    agent = MaskablePPO("MlpPolicy", vec, learning_rate=SMALL.learning_rate, n_steps=SMALL.n_steps,
                        batch_size=SMALL.batch_size, n_epochs=SMALL.n_epochs, gamma=SMALL.gamma,
                        gae_lambda=SMALL.gae_lambda, clip_range=SMALL.clip_range, ent_coef=SMALL.ent_coef,
                        seed=0, device="cpu", verbose=0)
    audit = ActionAuditCallback(Names(), log_every=SMALL.n_steps)
    agent.learn(total_timesteps=SMALL.total_timesteps, callback=audit)
    illegal_in_training = sum(e.illegal for e in vec.envs)
    with tempfile.TemporaryDirectory() as folder:
        agent.save(Path(folder) / "smoke.zip")
        agent = MaskablePPO.load(Path(folder) / "smoke.zip", device="cpu")
    probe, decided = make(), []
    for i in range(len(w)):
        obs, _ = probe.reset(options={"index": i})
        first, _ = agent.predict(obs, action_masks=probe.action_masks(), deterministic=True)
        obs, r1, _, _, _ = probe.step(int(first))
        second, _ = agent.predict(obs, action_masks=probe.action_masks(), deterministic=True)
        _, r2, _, _, _ = probe.step(int(second))
        decided.append((int(first), int(second), r1 + r2))
    choices = [as_g5(f, s) for f, s, _ in decided]
    reference = g5.outcomes(w, [c[0] for c in choices], [c[1] for c in choices], [c[2] for c in choices], costs,
                            gate_price=costs["gate"]).utility.to_numpy()
    worst = float(np.max(np.abs(np.array([d[2] for d in decided]) - reference)))
    checks["maskable_ppo"] = {
        "trained_timesteps": int(agent.num_timesteps), "saved_and_reloaded": True,
        "illegal_actions_in_training": int(illegal_in_training),
        "illegal_actions_in_deterministic_decisions": int(probe.illegal),
        "audit_callback_saw_actions": bool(audit.action_fractions),
        "scored_identically_by_env_and_g5_outcomes": bool(worst < TOLERANCE),
        "pass": bool(illegal_in_training == 0 and probe.illegal == 0 and worst < TOLERANCE),
        "note": "a plumbing run of 256 steps; no utility, accuracy or gain of this policy is computed or recorded"}

    # CPU time of one rollout-and-update cycle at the draft's settings.
    vec = DummyVecEnv([make for _ in range(DRAFT.n_envs)])
    agent = MaskablePPO("MlpPolicy", vec, learning_rate=DRAFT.learning_rate, n_steps=DRAFT.n_steps,
                        batch_size=DRAFT.batch_size, n_epochs=DRAFT.n_epochs, gamma=DRAFT.gamma,
                        gae_lambda=DRAFT.gae_lambda, clip_range=DRAFT.clip_range, ent_coef=DRAFT.ent_coef,
                        seed=0, device="cpu", verbose=0)
    cycle = DRAFT.n_envs * DRAFT.n_steps
    started = time.perf_counter()
    agent.learn(total_timesteps=cycle)
    seconds = time.perf_counter() - started
    per_fit = seconds * DRAFT.total_timesteps / cycle
    timing = {"cycle_timesteps": cycle, "cycle_seconds": seconds, "timesteps_per_second": cycle / seconds,
              "estimated_seconds_per_fit_of_200k_timesteps": per_fit, "fits_in_draft": FITS,
              "estimated_hours_for_all_fits": per_fit * sum(FITS.values()) / 3600,
              "torch_threads": torch.get_num_threads(),
              "note": "one cycle on 126 states; an environment step is an array lookup, so the full ledger's "
                      "3,780 states should not change the rate"}

    if torch.cuda.is_initialized():
        raise RuntimeError("torch initialised CUDA")
    passed = all(v.get("pass", True) for v in checks.values() if isinstance(v, dict)) \
        and checks["illegal_actions_taken_in_scripted_checks"] == 0
    record = {
        "purpose": "report-only plumbing check for the draft 3CAD PPO design; not evidence, and no performance figure",
        "spec": SPEC, "date": datetime.now(timezone.utc).isoformat(), "passed": passed,
        "inputs": {"development_ledger": {"path": str(ledger_path), "sha256": ledger_sha},
                   "g5_policy": {"path": str(g5.POLICY / "policy.json"),
                                 "sha256": sha256_file(g5.POLICY / "policy.json")},
                   "states": int(len(w)), "sources": int(w.source_sha256.nunique()),
                   "per_category_sources": SOURCES_PER_CATEGORY, "sample_rule": f"lowest sha256('{SALT}' + source)",
                   "recogniser_classes": [str(c) for c in model.classes_],
                   "not_read": "the calibration ledger and the 3CAD hold-out"},
        "environment": {"actions": list(ACTIONS), "observation_width": int(env.observation_space.shape[0]),
                        "observation": "8 gate statistics (standardised), 3 recogniser probabilities, decision "
                                       "flag, first restoration one-hot (6), first look probability, confidence "
                                       "and fused flag, cost so far; no category, severity or label"},
        "checks": checks, "timing": timing,
        "cpu_only": {"CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"],
                     "cuda_available": torch.cuda.is_available(), "cuda_initialized": torch.cuda.is_initialized()},
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "stable_baselines3": stable_baselines3.__version__, "sb3_contrib": sb3_contrib.__version__,
                     "gymnasium": gym.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "processor": platform.processor()}
    atomic_write_json(OUT, record)
    print(json.dumps({"passed": passed, "checks": checks, "timing": timing}, indent=2, default=str))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
