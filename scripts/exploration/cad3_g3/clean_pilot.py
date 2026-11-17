"""Exploration, development pool only: clean-trained looks meeting degraded inputs, with and without restoration.

Trains a ResNet-18 per category on clean g1 training sources at 128 px (first look) and 512 px (second look),
calibrates each on clean validation sources, then scores every development state at both sizes under each
classical restoration. Reads no calibration or hold-out source. Not evidence; it decides whether a g3 design
is worth pre-registering.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from activevision.experiments import cad3_g1 as g1

OUT = Path("outputs/exploration/clean_pilot")
SIZES = (128, 512)
SEED = 20261108
BATCH = {128: 64, 512: 64}
EXTRA = ("exposure", "exposure_bilateral")
MENU = (*g1.RESTORATIONS, *EXTRA)


def exposure(image, percentile=99.5, target=235.0, max_gain=6.0):
    """Generic auto-exposure: scale so the bright tail reaches `target`; never darkens."""
    luma = image.astype(np.float32) @ np.array([.299, .587, .114], dtype=np.float32)
    gain = float(np.clip(target / max(float(np.percentile(luma, percentile)), 1.), 1., max_gain))
    return np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def restore(restorers, image, r):
    import cv2
    if r == "exposure":
        return exposure(image)
    if r == "exposure_bilateral":
        return cv2.bilateralFilter(exposure(image), 5, 40., 40.)
    return restorers.restore(image, r)


class CleanViews:
    """Clean g1 sources at one size; training adds random flips only."""

    def __init__(self, rows, size, train):
        import torch
        self.items = [(str(g1.cache_path(g1.OUTPUT, r)), int(r["label"])) for r in rows]
        self.train, self.image_size = bool(train), int(size)
        self.state = torch.tensor([0], dtype=torch.int64).share_memory_()

    def set_epoch(self, epoch):
        self.state[0] = int(epoch)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        from activevision.data.mvtec import load_image, to_tensor
        path, label = self.items[index]
        out = g1.view(load_image(Path(path)), self.image_size)
        if self.train:
            rng = np.random.default_rng([SEED, int(self.state[0]), index])
            if rng.random() < .5:
                out = out[:, ::-1]
            if rng.random() < .5:
                out = out[::-1]
        return {"image": to_tensor(np.ascontiguousarray(out)), "label": label}


def predict(runner, images, chunk=32):
    import torch
    out = []
    for i in range(0, len(images), chunk):
        out.extend(np.asarray(runner.predict(torch.stack(images[i:i + chunk])).prob).tolist())
    return np.asarray(out)


def train(category, size, split, config):
    import torch
    from torch.utils.data import DataLoader
    from activevision.calibration import fit_calibration
    from activevision.models.classifier import BinaryClassifier, ClassifierRunner, train_classifier
    from activevision.seeding import set_seed
    path = OUT / f"clean_{category}_{size}.pt"
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=False)  # our own file
        model = BinaryClassifier(config.backbone, pretrained=False)
        model.load_state_dict(saved["state_dict"])
        from activevision.calibration import Calibration
        return ClassifierRunner(model, device=config.device), Calibration.from_dict(saved["calibration"])
    labels = [int(r["label"]) for r in split["train"]]
    counts = [max(1, labels.count(0)), max(1, labels.count(1))]
    weights = torch.tensor([len(labels) / (2 * c) for c in counts], dtype=torch.float32)
    train_set, val_set = CleanViews(split["train"], size, True), CleanViews(split["val"], size, False)
    loader = DataLoader(train_set, batch_size=BATCH[size], shuffle=True, num_workers=g1.LOADER_WORKERS,
                        persistent_workers=True, pin_memory=True, generator=torch.Generator().manual_seed(0))
    val_loader = DataLoader(val_set, batch_size=BATCH[size], num_workers=0, pin_memory=True)
    set_seed(0)
    model = BinaryClassifier(config.backbone, pretrained=config.pretrained, allow_random_fallback=False)
    print(f"Training clean {category} at {size} px: {len(labels)} train ({sum(labels)} anomalous)", flush=True)
    history = train_classifier(model, loader, val_loader, epochs=config.epochs, learning_rate=config.learning_rate,
                               weight_decay=config.weight_decay, device=config.device, class_weights=weights,
                               verbose=True)
    runner = ClassifierRunner(model, device=config.device)
    val_probs = predict(runner, [val_set[i]["image"] for i in range(len(val_set))])
    calibration = fit_calibration(np.asarray([int(r["label"]) for r in split["val"]]), val_probs)
    torch.save({"state_dict": model.state_dict(), "calibration": calibration.to_dict(), "history": history}, path)
    return runner, calibration


def score(category, split, runners, restorers):
    import torch
    from activevision.data.mvtec import to_tensor
    rows = []
    for n, s in enumerate(split["development"]):
        source = g1.source_image(s["path"])
        views = {size: [] for size in SIZES}
        keys = []
        for axis, severity in g1.CONDITIONS:
            base = g1.degraded(source, s["source_sha256"], axis, severity)
            for r in MENU:
                keys.append((axis, severity, r))
                views[128].append(restore(restorers, g1.view(base, 128), r))
                views[512].append(restore(restorers, base, r))
        probs = {}
        for size in SIZES:
            runner, calibration = runners[size]
            raw = predict(runner, [to_tensor(np.ascontiguousarray(v)) for v in views[size]])
            probs[size] = (calibration.apply(raw), calibration.predict(raw))
        for i, (axis, severity, r) in enumerate(keys):
            row = {"source_sha256": s["source_sha256"], "category": category, "label": int(s["label"]),
                   "axis": axis, "severity": severity, "restoration": r}
            for size in SIZES:
                p, y = probs[size][0][i], probs[size][1][i]
                row.update({f"p{size}": float(p), f"correct{size}": int(int(y) == int(s["label"]))})
            rows.append(row)
        if n % 30 == 0:
            print(f"  scored {category} {n + 1}/{len(split['development'])}", flush=True)
    return pd.DataFrame(rows)


def main(categories):
    import torch
    from activevision.rl.config import load_rl_config
    OUT.mkdir(parents=True, exist_ok=True)
    config, _, _ = load_rl_config(Path("configs/mvtec.yaml"))
    plan = json.loads(Path("outputs/cad3_g1/plan.json").read_text())
    reserved = set(plan["reserved_confirmation_hashes"])
    restorers = g1.Restorers()
    for category in categories:
        target = OUT / f"development_{category}.csv"
        if target.exists():
            continue
        split = plan["categories"][category]
        if reserved & {s["source_sha256"] for s in split["development"] + split["train"] + split["val"]}:
            raise ValueError("a reserved hold-out source is in the pilot's pools")
        start = time.time()
        runners = {size: train(category, size, split, config) for size in SIZES}
        table = score(category, split, runners, restorers)
        tmp = target.with_suffix(".tmp")
        table.to_csv(tmp, index=False)
        os.replace(tmp, target)
        print(f"Done {category} in {(time.time() - start) / 60:.1f} min", flush=True)
        del runners
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:])
