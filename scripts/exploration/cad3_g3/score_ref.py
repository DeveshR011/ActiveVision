"""Exploration, development pool only: reference-matched exposure. Each category's clean reference is the median
99.5th-percentile luma of clean training-pool sources (the images a deployed system holds), at the view's size.
A view is scaled up so its bright tail meets that reference; it is never darkened. Scores the two new restorations
with the cached clean-trained pilot classifiers. Reads no calibration or hold-out source. Not evidence."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import clean_pilot as cp  # noqa: E402

from activevision.data.mvtec import load_image, to_tensor  # noqa: E402
from activevision.experiments import cad3_g1 as g1  # noqa: E402

NEW = ("refexposure", "refexposure_bilateral")
PERCENTILE, MAX_GAIN, PER_CATEGORY = 99.5, 6.0, 400
LUMA = np.array([.299, .587, .114], dtype=np.float32)


def bright_tail(image):
    return float(np.percentile(image.astype(np.float32) @ LUMA, PERCENTILE))


def references(plan):
    out = {}
    for category, split in plan["categories"].items():
        pool = split["train"] + split["val"]
        rng = np.random.default_rng(20261108)
        picks = sorted(rng.choice(len(pool), size=min(PER_CATEGORY, len(pool)), replace=False))
        tails = {128: [], 512: []}
        for i in picks:
            image = load_image(g1.cache_path(g1.OUTPUT, pool[int(i)]))
            tails[512].append(bright_tail(image))
            tails[128].append(bright_tail(g1.view(image, 128)))
        out[category] = {str(k): float(np.median(v)) for k, v in tails.items()}
    return out


def refexposure(image, reference):
    gain = float(np.clip(reference / max(bright_tail(image), 1.), 1., MAX_GAIN))
    return np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def restore(image, r, reference):
    import cv2
    out = refexposure(image, reference)
    return cv2.bilateralFilter(out, 5, 40., 40.) if r == "refexposure_bilateral" else out


def main(categories):
    from activevision.rl.config import load_rl_config
    import torch
    config, _, _ = load_rl_config(Path("configs/mvtec.yaml"))
    plan = json.loads(Path("outputs/cad3_g1/plan.json").read_text())
    reserved = set(plan["reserved_confirmation_hashes"])
    ref_path = cp.OUT / "reference_bright_tail.json"
    if not ref_path.exists():
        with open(ref_path, "w", newline="\n") as handle:
            json.dump(references(plan), handle, indent=1)
    refs = json.loads(ref_path.read_text())
    print(json.dumps(refs), flush=True)
    for category in categories:
        target = cp.OUT / f"development_ref_{category}.csv"
        if target.exists():
            continue
        split = plan["categories"][category]
        if reserved & {s["source_sha256"] for s in split["development"]}:
            raise ValueError("reserved source in development")
        runners = {size: cp.train(category, size, split, config) for size in cp.SIZES}
        rows = []
        for n, s in enumerate(split["development"]):
            source = g1.source_image(s["path"])
            views, keys = {128: [], 512: []}, []
            for axis, severity in g1.CONDITIONS:
                base = g1.degraded(source, s["source_sha256"], axis, severity)
                for r in NEW:
                    keys.append((axis, severity, r))
                    views[128].append(restore(g1.view(base, 128), r, refs[category]["128"]))
                    views[512].append(restore(base, r, refs[category]["512"]))
            probs = {}
            for size in cp.SIZES:
                runner, calibration = runners[size]
                raw = cp.predict(runner, [to_tensor(np.ascontiguousarray(v)) for v in views[size]])
                probs[size] = (calibration.apply(raw), calibration.predict(raw))
            for i, (axis, severity, r) in enumerate(keys):
                row = {"source_sha256": s["source_sha256"], "category": category, "label": int(s["label"]),
                       "axis": axis, "severity": severity, "restoration": r}
                for size in cp.SIZES:
                    row.update({f"p{size}": float(probs[size][0][i]),
                                f"correct{size}": int(int(probs[size][1][i]) == int(s["label"]))})
                rows.append(row)
            if n % 60 == 0:
                print(f"  scored {category} {n + 1}/{len(split['development'])}", flush=True)
        tmp = target.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(tmp, index=False)
        os.replace(tmp, target)
        print("done", category, flush=True)
        del runners
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:])
