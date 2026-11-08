"""Exploration: cheaper-to-transfer, mostly scale-free gate statistics of the unrestored 128 px view, for a degradation
recogniser that must work on unseen products. Computes them for (a) every development state (g1's own degradation
seeds) and (b) the training-pool recogniser sample (recogniser_data.py's sources, conditions and seeds).
Reads no calibration or hold-out source."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from activevision.data.mvtec import load_image
from activevision.experiments import cad3_g1 as g1
from activevision.experiments import restoration_r1 as r1

IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
V2 = ("v2_noise", "v2_noise_rel", "v2_p01", "v2_p50", "v2_p99", "v2_sharp_rel", "v2_lap_rel", "v2_dark_frac")


def features(view):
    import cv2
    gray = cv2.cvtColor(view, cv2.COLOR_RGB2GRAY)
    g = gray.astype(np.float32)
    h, w = g.shape
    noise = float(np.sqrt(np.pi / 2) * np.abs(cv2.filter2D(g, -1, IMMERKAER)[1:-1, 1:-1]).sum() / (6 * (w - 2) * (h - 2)))
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    cdf = np.cumsum(hist) / hist.sum()
    p01, p50, p99 = (float(np.searchsorted(cdf, q)) for q in (.01, .5, .99))
    mean, std = float(g.mean()), float(g.std())
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    sharp = float(np.abs(gx).mean() + np.abs(gy).mean())
    lap = float(cv2.Laplacian(g, cv2.CV_32F).var())
    return {"v2_noise": noise, "v2_noise_rel": noise / (mean + 1.), "v2_p01": p01, "v2_p50": p50, "v2_p99": p99,
            "v2_sharp_rel": sharp / (std + 1.), "v2_lap_rel": float(np.log((lap + 1e-3) / (std ** 2 + 1.))),
            "v2_dark_frac": float(cdf[20])}


def dev_job(job):
    category, row = job
    source = g1.source_image(row["path"])
    out = []
    for axis, severity in g1.CONDITIONS:
        view = g1.view(g1.degraded(source, row["source_sha256"], axis, severity), g1.LOOK)
        out.append({"source_sha256": row["source_sha256"], "axis": axis, "severity": severity, **features(view)})
    return out


def train_job(job):
    category, row, index = job
    rng = np.random.default_rng([20261110, index])  # recogniser_data.py's seeds
    clean = load_image(g1.cache_path(g1.OUTPUT, row))
    out = []
    for axis, severity in g1.CONDITIONS:
        image = g1.degraded(clean, row["source_sha256"], axis, severity, seed=int(rng.integers(2 ** 31))) if severity else clean
        view = g1.view(image, g1.LOOK)
        out.append({"category": category, "source_sha256": row["source_sha256"], "axis": axis, "severity": severity,
                    **r1.view_features(view), **features(view)})
    return out


def main(dev_target, train_target, workers):
    plan = json.loads(Path("outputs/cad3_g1/plan.json").read_text())
    reserved = set(plan["reserved_confirmation_hashes"])
    dev_jobs = [(c, r) for c, s in sorted(plan["categories"].items()) for r in s["development"]]
    if reserved & {r["source_sha256"] for _, r in dev_jobs}:
        raise ValueError("reserved source in development")
    train_jobs, index = [], 0
    for category, split in sorted(plan["categories"].items()):
        rows = split["train"]
        rng = np.random.default_rng([20261110, len(train_jobs)])
        for i in sorted(rng.choice(len(rows), size=min(500, len(rows)), replace=False)):
            train_jobs.append((category, rows[int(i)], index))
            index += 1
    with ProcessPoolExecutor(max_workers=workers) as pool:
        dev = [r for part in pool.map(dev_job, dev_jobs, chunksize=4) for r in part]
        pd.DataFrame(dev).to_csv(dev_target, index=False)
        print("dev rows", len(dev), flush=True)
        train = [r for part in pool.map(train_job, train_jobs, chunksize=8) for r in part]
        pd.DataFrame(train).to_csv(train_target, index=False)
        print("train rows", len(train), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
