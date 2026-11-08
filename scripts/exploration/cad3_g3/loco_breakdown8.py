"""Report-only: loco_breakdown for pilot_full8's recalibrated looks and the priced depth-6 recogniser. Not evidence.
Usage: loco_breakdown8.py <menu> <kind> <fc> <category> ..."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0, str(Path(__file__).parent))
import pilot_full as pf, pilot_full3 as p3, pilot_full6 as p6, pilot_full8 as p8

menu_name, kind, fc = sys.argv[1], sys.argv[2], float(sys.argv[3])
cats = sys.argv[4:]
menu = p3.MENUS[menu_name]
pf.MENU, pf.RESTORE = menu, menu[1:]
P, _ = p3.prices(menu)
cols = p6.SETS["v2"]
TRAIN = pd.read_csv(pf.OUT / "recogniser_train_features_v3.csv")
model = HistGradientBoostingClassifier(max_iter=300, max_depth=6, random_state=0).fit(TRAIN[list(cols)].to_numpy(float), TRAIN.axis)
w = pf.load(extra=("task", "task2"))
w = p8.recalibrate(w, kind, menu, model, cols).merge(pd.read_csv(pf.OUT / "dev_features_v2.csv"), on=["source_sha256", "axis", "severity"])
pd.set_option("display.width", 220)
for c in cats:
    inside = (w.category == c).to_numpy()
    d = p6.Global(model, cols, fc).fit(w[~inside], P)
    own = p6.Global(model, cols, fc).fit(w[inside], P)  # in-sample, for contrast only
    out = d.apply(w[inside], P).reset_index(drop=True)
    wi = w[inside].reset_index(drop=True)
    out["axis"], out["label"], out["src"] = wi.axis, wi.label, wi.source_sha256
    out["dc"] = out.final_correct - out.stop_correct
    print(f"\n== {c}: held-out utility {out.utility.mean():+.4f}; table {d.gate.table} mode {d.mode} tau {d.tau}")
    print(f"   own-category fit (in-sample): table {own.gate.table} mode {own.mode} tau {own.tau} "
          f"utility {own.apply(w[inside], P).utility.mean():+.4f}")
    print(out.groupby("axis").agg(u=("utility", "mean"), dc=("dc", "mean"), cost=("cost", "mean"), re=("reinspect", "mean"),
                                  stop=("stop_correct", "mean"), first=("first_correct", "mean")).round(4).to_string())
    print("dc by label x axis:\n", out.groupby(["label", "axis"]).dc.mean().unstack().round(3).to_string())
    for r in menu:
        a = (wi[f"correct128|{r}"] - wi["correct128|none"]).groupby(wi.axis).mean().round(3).to_dict()
        b = (wi[f"correct512|{r}"] - wi["correct128|none"]).groupby(wi.axis).mean().round(3).to_dict()
        print(f"   {r:22s} first-look vs STOP {a}\n   {'':22s} 512 look   vs STOP {b}")
