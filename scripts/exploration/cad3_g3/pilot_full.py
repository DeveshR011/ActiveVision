"""Report-only: every g-series development rule, out of fold, for candidate g3 designs on the clean-trained pilot
(all categories present in outputs/exploration/clean_pilot). Not evidence.

Prices: unit and the 512 px second look from g2; classical 128 px restorations from g1; the two exposure restorations
measured here on CPU (while other work may run, so they err high); 512 px restorations estimated as 4x the 256 px
price (exposure ones measured at 512 directly).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
from clean_pilot import restore  # noqa: E402

from activevision.experiments import cad3_g1 as g1  # noqa: E402
from activevision.experiments import cad3_g2 as g2  # noqa: E402

OUT = Path("outputs/exploration/clean_pilot")
MENU = ("none", "classical:clahe", "classical:unsharp", "classical:bilateral", "classical:default", "exposure",
        "exposure_bilateral")
RESTORE = MENU[1:]
TAUS = (.5, .6, .7, .8, .9, .95, .99, 1.0)
W, MIX = .05, 1 / 3
FEATURES = ("luma_mean", "luma_std", "log_laplacian_var", "noise_mad", "blockiness")


def measured_prices():
    g1c = json.loads(Path("outputs/cad3_g1/costs.json").read_text())
    g2c = json.loads(Path("outputs/cad3_g2/costs.json").read_text())
    unit = float(g2c["unit_seconds"])
    restorers = g1.Restorers()
    rng = np.random.default_rng(0)
    r128 = {"none": 0.}
    r512 = {"none": 0.}
    for r in RESTORE:
        if r.startswith("classical:"):
            r128[r] = float(g1c["restoration"][f"{r}@128"])
            r512[r] = 4 * float(g1c["restoration"][f"{r}@256"])
            continue
        for size, table in ((128, r128), (512, r512)):
            image = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
            restore(restorers, image, r)
            start = time.perf_counter()
            for _ in range(50):
                restore(restorers, image, r)
            table[r] = (time.perf_counter() - start) / 50 / unit
    return r128, r512, float(g2c["second_pass"])


def load(extra=()):
    """`extra`: further development_<prefix>_*.csv score files to merge (e.g. ("ref",))."""
    paths = [p for p in sorted(OUT.glob("development_*.csv"))
             if not p.name.startswith(("development_ref_", "development_learned_", "development_task_", "development_task2_"))]
    for prefix in extra:
        paths += sorted(OUT.glob(f"development_{prefix}_*.csv"))
    frames = [pd.read_csv(p) for p in paths]
    long = pd.concat(frames, ignore_index=True)
    keys = ["source_sha256", "category", "label", "axis", "severity"]
    w = long.pivot_table(index=keys, columns="restoration", values=["p128", "correct128", "p512", "correct512"])
    w.columns = [f"{a}|{b}" for a, b in w.columns]
    w = w.reset_index()
    feats = pd.read_csv("outputs/cad3_g2/development_ledger.csv", usecols=["source_sha256", "axis", "severity", *FEATURES])
    w = w.merge(feats, on=["source_sha256", "axis", "severity"], how="left", validate="one_to_one")
    if w[[f"correct128|{r}" for r in MENU] + list(FEATURES)].isna().any().any():
        raise ValueError("incomplete pilot rows")
    return w


def conf(p):
    return np.maximum(p, 1 - p)


def pick(w, col, r):
    if isinstance(r, str):
        return w[f"{col}|{r}"].to_numpy()
    out = np.empty(len(w))
    for name in set(r):
        m = r == name
        out[m] = w[f"{col}|{name}"].to_numpy()[m]
    return out


def outcome(w, rf, rs, tau, P):
    r128, r512, sc = P
    n = len(w)
    rf = np.full(n, rf, dtype=object) if isinstance(rf, str) else rf
    rs = np.full(n, rs, dtype=object) if isinstance(rs, str) else rs
    stop = w["correct128|none"].to_numpy(int)
    first_c, first_p = pick(w, "correct128", rf).astype(int), pick(w, "p128", rf)
    re = conf(first_p) < tau
    second_c, second_p = pick(w, "correct512", rs).astype(int), pick(w, "p512", rs)
    final = np.where(re, second_c, first_c)
    cost = np.array([r128[x] for x in rf]) + np.where(re, sc + np.array([r512[x] for x in rs]), 0.)
    return pd.DataFrame({"source_sha256": w.source_sha256.to_numpy(), "category": w.category.to_numpy(),
                         "label": w.label.to_numpy(), "restoration": rf, "reinspect": re, "stop_correct": stop,
                         "first_correct": first_c, "final_correct": final,
                         "final_conf": np.where(re, conf(second_p), conf(first_p)), "cost": cost,
                         "utility": final - stop - W * cost, "harm": ((stop == 1) & (final == 0)).astype(int)})


def tune(w, rf, P, second_options=("none", "same")):
    best = None
    for mode in second_options:
        rs = rf if mode == "same" else "none"
        for t in TAUS:
            v = outcome(w, rf, rs, t, P).utility.mean()
            if best is None or v > best[0] + 1e-12:
                best = (v, mode, t)
    return best[1], best[2]


class Gate:
    """kind: 'recognise' (axis recogniser + per-axis restoration table) or 'utility' (per-restoration regressors)."""

    def __init__(self, kind, min_gain):
        self.kind, self.min_gain = kind, float(min_gain)

    def fit(self, tr, P):
        r128 = P[0]
        x = tr[list(FEATURES)].to_numpy(float)
        stop = tr["correct128|none"].to_numpy(int)
        if self.kind == "recognise":
            self.model = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(x, tr.axis.to_numpy())
            predicted = self.model.predict(x)
            self.table = {}
            for axis in sorted(set(predicted)):
                m = predicted == axis
                gains = {r: float((tr[f"correct128|{r}"].to_numpy(int)[m] - stop[m]).mean() - W * r128[r]) for r in RESTORE}
                best = max(gains, key=gains.get)
                self.table[axis] = best if gains[best] > self.min_gain else "none"
        else:
            p = tr["p128|none"].to_numpy(float)
            xx = np.column_stack([x, p, conf(p)])
            self.models = {r: HistGradientBoostingRegressor(max_iter=200, learning_rate=.05, max_leaf_nodes=15,
                                                            min_samples_leaf=40, l2_regularization=1., random_state=0)
                           .fit(xx, tr[f"correct128|{r}"].to_numpy(int) - stop - W * r128[r]) for r in RESTORE}
        return self

    def choose(self, w):
        x = w[list(FEATURES)].to_numpy(float)
        if self.kind == "recognise":
            return np.array([self.table.get(a, "none") for a in self.model.predict(x)], dtype=object)
        p = w["p128|none"].to_numpy(float)
        xx = np.column_stack([x, p, conf(p)])
        scores = pd.DataFrame({r: m.predict(xx) for r, m in self.models.items()})
        return np.where(scores.max(axis=1) > self.min_gain, scores.idxmax(axis=1), "none").astype(object)


class Design:
    def __init__(self, kind, min_gain):
        self.gate = Gate(kind, min_gain)

    def fit(self, tr, P):
        self.gate.fit(tr, P)
        self.mode, self.tau = tune(tr, self.gate.choose(tr), P)
        return self

    def apply(self, va, P):
        rf = self.gate.choose(va)
        return outcome(va, rf, rf if self.mode == "same" else "none", self.tau, P)


class Cascade:
    """v5 baseline: no restoration, global tau. With fixed=True: the best single restoration everywhere, plus tau."""

    def __init__(self, fixed):
        self.fixed = fixed

    def fit(self, tr, P):
        options = MENU if self.fixed else ("none",)
        best = None
        for r in options:
            mode, t = tune(tr, r, P)
            v = outcome(tr, r, r if mode == "same" else "none", t, P).utility.mean()
            if best is None or v > best[0]:
                best = (v, r, mode, t)
        _, self.r, self.mode, self.tau = best
        return self

    def apply(self, va, P):
        return outcome(va, self.r, self.r if self.mode == "same" else "none", self.tau, P)


def oracle(w, P):
    r128, r512, sc = P
    stop = w["correct128|none"].to_numpy(int)
    best = np.zeros(len(w))
    for r in MENU:
        best = np.maximum(best, w[f"correct128|{r}"].to_numpy(int) - stop - W * r128[r])
        best = np.maximum(best, w[f"correct512|{r}"].to_numpy(int) - stop - W * (r128[r] + sc + r512[r]))
        best = np.maximum(best, w[f"correct512|{r}"].to_numpy(int) - stop - W * (sc + r512[r]))
    return best


def metrics(w, applied, cascade, fixed, P):
    stop = applied.stop_correct.to_numpy()
    cand = np.concatenate([(stop == 1) & (w[f"correct128|{r}"].to_numpy(int) == 0) for r in RESTORE])
    restored = applied.restoration.to_numpy() != "none"
    first = applied.first_correct.to_numpy()
    harmed, helped = (stop == 1) & (first == 0), (stop == 0) & (first == 1)
    per_cat = pd.Series(restored, index=applied.category).groupby(level=0).sum()
    r128 = P[0]
    net = first - stop - W * np.array([r128[x] for x in applied.restoration])
    gap = applied.assign(gap=applied.utility.to_numpy() - cascade.utility.to_numpy())
    return {"gain_over_stop": applied.utility.mean(), "cascade_gain": cascade.utility.mean(),
            "gain_over_cascade": applied.utility.mean() - cascade.utility.mean(),
            "gain_over_cascade_at_mix": g1.reweighted(gap, "gap", MIX),
            "gain_over_best_fixed": applied.utility.mean() - fixed.utility.mean(),
            "fixed_choice_gain": fixed.utility.mean(),
            "harm": applied.harm.mean(), "harm_at_half_anomalous": g1.reweighted(applied, "harm", .5),
            "reinspect_rate": applied.reinspect.mean(), "restoration_rate": restored.mean(),
            "min_restored_per_category": int(per_cat.min()),
            "restoration_harm_reduction": 1 - harmed[restored].mean() / cand.mean() if restored.any() else 0.,
            "restoration_useful": bool(restored.any() and net[restored].mean() > 0
                                       and helped[restored].mean() > harmed[restored].mean()),
            "headroom": oracle(w, P).mean() - applied.utility.mean(),
            "accuracy": {"stop": stop.mean(), "policy": applied.final_correct.mean(), "cascade": cascade.final_correct.mean()}}


def rules(m, loco, deploy):
    return {"harm_at_half_anomalous": m["harm_at_half_anomalous"] <= g1.MAX_HARM_AT_HALF,
            "gain_over_cascade_at_mix": m["gain_over_cascade_at_mix"] >= g1.MIN_GAIN_OVER_CASCADE_AT_MIX,
            "restoration_rate": m["restoration_rate"] >= g1.MIN_RESTORE_RATE,
            "restoration_useful": m["restoration_useful"],
            "restoration_harm_reduction": m["restoration_harm_reduction"] >= g1.MIN_HARM_REDUCTION,
            "restored_per_category": m["min_restored_per_category"] >= g1.MIN_RESTORED_PER_CATEGORY,
            "headroom": m["headroom"] >= g1.MIN_HEADROOM,
            "leave_one_category_out": min(loco.values()) >= g1.MIN_LOCO_GAIN,
            "deployment": deploy["passed"]}


def r4(x):
    if isinstance(x, dict):
        return {k: r4(v) for k, v in x.items()}
    return round(float(x), 4) if isinstance(x, (float, np.floating)) else x


def main(out_path):
    P = measured_prices()
    w = load()
    print("prices@128", r4(P[0]), "\nprices@512", r4(P[1]), "\nsecond", round(P[2], 3))
    print("categories", sorted(set(w.category)), "states", len(w))
    report = {"prices": {"r128": r4(P[0]), "r512": r4(P[1]), "second_pass": P[2]}, "designs": {}}
    folds = list(GroupKFold(5).split(w, groups=w.source_sha256))
    cas_parts, fix_parts = [], []
    for tr, va in folds:
        cas_parts.append(Cascade(False).fit(w.iloc[tr], P).apply(w.iloc[va], P).set_index(w.index[va]))
        fix_parts.append(Cascade(True).fit(w.iloc[tr], P).apply(w.iloc[va], P).set_index(w.index[va]))
    cascade, fixed = pd.concat(cas_parts).loc[w.index], pd.concat(fix_parts).loc[w.index]
    for kind in ("recognise", "utility"):
        for min_gain in ((0., .01) if kind == "recognise" else (.01, .02)):
            name = f"{kind}|{min_gain}"
            parts = [Design(kind, min_gain).fit(w.iloc[tr], P).apply(w.iloc[va], P).set_index(w.index[va]) for tr, va in folds]
            applied = pd.concat(parts).loc[w.index]
            m = metrics(w, applied, cascade, fixed, P)
            loco = {}
            for c in sorted(set(w.category)):
                trc, vac = w[w.category != c], w[w.category == c]
                d = Design(kind, min_gain).fit(trc, P)
                loco[c] = float(d.apply(vac, P).utility.mean())
            deploy = g2.deployment_feasibility(applied)
            rl = rules(m, loco, deploy)
            rec = {**r4(m), "loco": r4(loco), "deployment": [r4({k: v for k, v in h.items() if k in
                                                                  ("supported", "evaluation_coverage", "evaluation_selective_risk")})
                                                              for h in deploy["halves"]],
                   "by_category_gain": r4({c: applied.utility[g.index].mean() for c, g in w.groupby("category")}),
                   "by_category_over_cascade": r4({c: applied.utility[g.index].mean() - cascade.utility[g.index].mean()
                                                   for c, g in w.groupby("category")}),
                   "rules": rl, "qualifies": all(rl.values()), "failed": [k for k, v in rl.items() if not v]}
            report["designs"][name] = rec
            print(f"\n{name}: qualifies {rec['qualifies']} failed {rec['failed']}")
            print(json.dumps({k: rec[k] for k in ("gain_over_stop", "gain_over_cascade_at_mix", "gain_over_best_fixed",
                                                  "harm_at_half_anomalous", "restoration_rate",
                                                  "restoration_harm_reduction", "headroom", "loco", "deployment")}))
    with open(out_path, "w", newline="\n") as handle:
        json.dump(report, handle, indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1])
