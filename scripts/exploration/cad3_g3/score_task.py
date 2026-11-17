"""Exploration, development pool only: score every development state with the task-driven 512 px restorer in front of
the clean-trained pilot looks. The restored capture serves both looks (first look at its 128 px view). Restoration name
"task". Reads no calibration or hold-out source. Not evidence."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import clean_pilot as cp  # noqa: E402
import score_learned as sl  # noqa: E402
from restorer_net import Restorer  # noqa: E402

from activevision.data.mvtec import to_tensor  # noqa: E402
from activevision.experiments import cad3_g1 as g1  # noqa: E402


def main(name, categories):
    import torch
    from activevision.rl.config import load_rl_config
    config, _, _ = load_rl_config(Path("configs/mvtec.yaml"))
    plan = json.loads(Path("outputs/cad3_g1/plan.json").read_text())
    reserved = set(plan["reserved_confirmation_hashes"])
    saved = torch.load(cp.OUT / f"restorer_{name}_512.pt", map_location="cpu", weights_only=False)  # our own file
    net = Restorer(saved["unshuffle"], saved["width"])
    net.load_state_dict(saved["state_dict"])
    net = net.to("cuda").eval()
    print("task restorer: fine-tune epoch", saved["task_epoch"] + 1, "val", saved["val"], flush=True)
    price = sl.price({512: net})[512]
    print("task price (units)", price, flush=True)
    with open(cp.OUT / f"{name}_prices_single.json", "w", newline="\n") as handle:  # never the interleaved file
        json.dump({"512": price}, handle)
    for category in categories:
        target = cp.OUT / f"development_{name}_{category}.csv"
        if target.exists():
            continue
        split = plan["categories"][category]
        if reserved & {s["source_sha256"] for s in split["development"]}:
            raise ValueError("reserved source in development")
        runners = {size: cp.train(category, size, split, config) for size in cp.SIZES}
        rows = []
        for n, s in enumerate(split["development"]):
            source = g1.source_image(s["path"])
            bases = [g1.degraded(source, s["source_sha256"], a, v) for a, v in g1.CONDITIONS]
            restored = sl.run(net, bases)
            views = {128: [g1.view(r, 128) for r in restored], 512: restored}
            probs = {}
            for size in cp.SIZES:
                runner, calibration = runners[size]
                raw = cp.predict(runner, [to_tensor(np.ascontiguousarray(v)) for v in views[size]])
                probs[size] = (calibration.apply(raw), calibration.predict(raw))
            for i, (axis, severity) in enumerate(g1.CONDITIONS):
                row = {"source_sha256": s["source_sha256"], "category": category, "label": int(s["label"]),
                       "axis": axis, "severity": severity, "restoration": name}
                for size in cp.SIZES:
                    row.update({f"p{size}": float(probs[size][0][i]),
                                f"correct{size}": int(int(probs[size][1][i]) == int(s["label"]))})
                rows.append(row)
        tmp = target.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(tmp, index=False)
        os.replace(tmp, target)
        print("done", category, flush=True)
        del runners
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
