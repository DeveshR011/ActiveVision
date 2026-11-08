"""Report-only, development pool: g-series development rules for gate designs over a menu that includes
reference-matched exposure, with the gate's image statistics priced and the review threshold fitted at a stricter
target. Not evidence."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
import pilot_full as pf  # noqa: E402
import pilot_full2 as p2  # noqa: E402
import score_ref as sr  # noqa: E402

from activevision.experiments import cad3_g1 as g1  # noqa: E402
from activevision.experiments import cad3_g2 as g2  # noqa: E402
from activevision.experiments import restoration_r1 as r1  # noqa: E402

MENUS = {
    "ref": ("none", "classical:clahe", "classical:unsharp", "classical:bilateral", "classical:default", "refexposure",
            "refexposure_bilateral"),
    "all": ("none", "classical:clahe", "classical:unsharp", "classical:bilateral", "classical:default", "exposure",
            "exposure_bilateral", "refexposure", "refexposure_bilateral"),
    "learned": ("none", "classical:clahe", "classical:unsharp", "classical:bilateral", "classical:default", "learned"),
    "learned2": ("none", "classical:clahe", "classical:unsharp", "classical:bilateral", "classical:default", "learned",
                 "learned128"),
    "task": ("none", "classical:clahe", "classical:unsharp", "classical:bilateral", "classical:default", "task"),
    "task2": ("none", "classical:clahe", "classical:unsharp", "classical:bilateral", "classical:default", "task2"),
    "task+task2": ("none", "classical:clahe", "classical:unsharp", "classical:bilateral", "classical:default", "task",
                   "task2"),
    "task+learned": ("none", "classical:clahe", "classical:unsharp", "classical:bilateral", "classical:default",
                     "learned", "task"),
    "learned+exp": ("none", "classical:clahe", "classical:unsharp", "classical:bilateral", "classical:default",
                    "exposure", "exposure_bilateral", "learned"),
}
REVIEW_TARGET = .085


def median_seconds(fn, repeats=5, iterations=50):
    fn()
    out = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(iterations):
            fn()
        out.append((time.perf_counter() - start) / iterations)
    return float(np.median(out))


def prices(menu):
    saved = pf.RESTORE
    pf.RESTORE = tuple(r for r in MENUS["all"][1:] if not r.startswith("refexposure") and r in menu)
    base128, base512, second = pf.measured_prices()
    pf.RESTORE = saved
    unit = float(json.loads(Path("outputs/cad3_g2/costs.json").read_text())["unit_seconds"])
    rng = np.random.default_rng(0)
    r128, r512 = {r: base128[r] for r in menu if r in base128}, {r: base512[r] for r in menu if r in base512}
    if "learned" in menu:
        learned = json.loads((pf.OUT / "learned_prices.json").read_text())
        # One restoration of the 512 px capture serves both looks: priced at the first look when chosen there,
        # at the second look when only the second look uses it, and never twice (see shared_outcome).
        r128["learned"], r512["learned"] = float(learned["512"]), float(learned["512"])
    for name in ("task", "task2"):  # same architecture: the interleaved end-to-end price
        if name in menu:
            task = json.loads((pf.OUT / "task_prices.json").read_text())
            r128[name], r512[name] = float(task["512"]), float(task["512"])
    if "learned" in menu:
        if "learned128" in menu:
            r128["learned128"], r512["learned128"] = float(learned["128"]), float(learned["512"])
    for r in menu:
        if r.startswith("refexposure"):
            for size, table in ((128, r128), (512, r512)):
                image = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
                table[r] = median_seconds(lambda: sr.restore(image, r, 200.)) / unit
    view = rng.integers(0, 255, (128, 128, 3), dtype=np.uint8)
    features = median_seconds(lambda: r1.view_features(view)) / unit
    return (r128, r512, second), features


def shared_outcome(w, rf, rs, tau, P):
    """pf.outcome, except that a learned restoration already paid before the first look is not paid again."""
    r128, r512, sc = P
    n = len(w)
    rf_arr = np.full(n, rf, dtype=object) if isinstance(rf, str) else rf
    rs_arr = np.full(n, rs, dtype=object) if isinstance(rs, str) else rs
    out = _outcome(w, rf, rs, tau, P)
    re = out.reinspect.to_numpy()
    shared = np.zeros(n, bool)
    for name in ("learned", "task", "task2"):
        both = (rf_arr == name) & (rs_arr == name) & re
        if both.any():
            out.loc[both, "cost"] = out.loc[both, "cost"] - r512[name]
        shared |= both
    if shared.any():
        out["utility"] = out.final_correct - out.stop_correct - pf.W * out.cost
    return out


_outcome = pf.outcome
pf.outcome = shared_outcome


class Design(p2.Design):
    def __init__(self, kind, min_gain, features, target, feature_cost):
        super().__init__(kind, min_gain, features, target)
        self.feature_cost = feature_cost

    def apply(self, va, P):
        out = super().apply(va, P)
        out["cost"] = out["cost"] + self.feature_cost
        out["utility"] = out["utility"] - pf.W * self.feature_cost
        return out


def main(menu_name, out_path, designs):
    menu = MENUS[menu_name]
    pf.MENU, pf.RESTORE = menu, menu[1:]
    P, feature_cost = prices(menu)
    print("prices@128", pf.r4(P[0]), "\nprices@512", pf.r4(P[1]), "\nfeatures@128", round(feature_cost, 4), flush=True)
    w = p2.with_relative(pf.load(extra=("ref", "learned") + (("task",) if "task" in menu else ())), pd.read_csv(pf.OUT / "reference_features.csv"))
    if w[[f"correct128|{r}" for r in menu]].isna().any().any():
        raise ValueError("incomplete rows")
    stop = w["correct128|none"].to_numpy(int)
    table = pd.DataFrame({r: w[f"correct128|{r}"].to_numpy(int) - stop for r in menu[1:]})
    table["category"], table["axis"] = w.category.values, w.axis.values
    print("\nfirst-look accuracy change by axis (all categories):")
    print(table.groupby("axis")[list(menu[1:])].mean().round(3).to_string())
    print(f"\n{menu[-1]} accuracy change by category and axis:")
    print(table.groupby(["category", "axis"])[menu[-1]].mean().unstack().round(3).to_string(), flush=True)
    folds = list(GroupKFold(5).split(w, groups=w.source_sha256))
    cas, fix = [], []
    for tr, va in folds:
        cas.append(pf.Cascade(False).fit(w.iloc[tr], P).apply(w.iloc[va], P).set_index(w.index[va]))
        f = pf.Cascade(True).fit(w.iloc[tr], P)
        fix.append(f.apply(w.iloc[va], P).set_index(w.index[va]))
        print("fold fixed choice", f.r, f.mode, f.tau, flush=True)
    cascade, fixed = pd.concat(cas).loc[w.index], pd.concat(fix).loc[w.index]
    print("cascade gain", round(cascade.utility.mean(), 4), "best fixed gain", round(fixed.utility.mean(), 4), flush=True)
    sets = {"raw": p2.RAW, "rel": p2.REL, "rel+raw": p2.REL + p2.RAW}
    report = {"prices": {"r128": pf.r4(P[0]), "r512": pf.r4(P[1]), "features": feature_cost},
              "cascade_gain": cascade.utility.mean(), "fixed_gain": fixed.utility.mean(), "designs": {}}
    for spec in designs:
        kind, min_gain, fset, target = spec.split("|")
        make = lambda: Design(kind, float(min_gain), sets[fset], target, feature_cost)  # noqa: E731
        applied = pd.concat([make().fit(w.iloc[tr], P).apply(w.iloc[va], P).set_index(w.index[va])
                             for tr, va in folds]).loc[w.index]
        m = pf.metrics(w, applied, cascade, fixed, P)
        loco = {}
        for c in sorted(set(w.category)):
            inside = (w.category == c).to_numpy()
            loco[c] = float(make().fit(w[~inside], P).apply(w[inside], P).utility.mean())
        deploy = g2.deployment_feasibility(applied, target_risk=REVIEW_TARGET)
        rl = pf.rules(m, loco, deploy)
        rec = {**pf.r4(m), "loco": pf.r4(loco),
               "deployment": [pf.r4({k: v for k, v in h.items() if k in ("evaluation_coverage", "evaluation_selective_risk")})
                              for h in deploy["halves"]],
               "by_category_over_cascade": pf.r4({c: applied.utility[g.index].mean() - cascade.utility[g.index].mean()
                                                  for c, g in w.groupby("category")}),
               "restorations_used": applied.restoration.value_counts().to_dict(),
               "rules": rl, "qualifies": all(rl.values()), "failed": [k for k, v in rl.items() if not v]}
        report["designs"][spec] = rec
        print(f"\n{spec}: failed {rec['failed']}", flush=True)
        print(json.dumps({k: rec[k] for k in ("gain_over_stop", "gain_over_cascade_at_mix", "gain_over_best_fixed",
                                              "harm_at_half_anomalous", "restoration_rate", "restoration_harm_reduction",
                                              "restoration_useful", "min_restored_per_category", "headroom", "loco",
                                              "by_category_over_cascade", "deployment", "restorations_used")}), flush=True)
    with open(out_path, "w", newline="\n") as handle:
        json.dump(report, handle, indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
