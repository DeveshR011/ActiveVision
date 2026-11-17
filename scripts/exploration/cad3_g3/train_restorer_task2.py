"""Exploration, v2: continues the task-driven fine-tune from restorer_task1_512.pt on the protocol's severities (2, 4)
only, with a focal (hard-example) classifier loss, the 128 px first look weighted 2:1 over the 512 px look, and a
larger fixed validation set. Otherwise as v1: Loss = L1 to the clean capture + LAMBDA x the
cross-entropy of the frozen clean-trained pilot classifiers (each source's own category, at 512 px and at the 128 px
view of the restored capture) against the source's label. Training and validation pools only, with their labels;
reads no development, calibration or hold-out source. Starts from restorer_512.pt."""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import train_restorer as tr  # noqa: E402
from restorer_net import Restorer  # noqa: E402

from activevision.experiments import cad3_g1 as g1  # noqa: E402

OUT = tr.OUT
EPOCHS, PER_EPOCH, BATCH, VAL, LAMBDA, LR = 16, 6000, 16, 1400, .1, 2e-4
WEIGHT = {128: 2., 512: 1.}
GAMMA = 1.
START, TARGET = "restorer_task1_512.pt", "restorer_task2_512.pt"
tr.SEVERITIES = (2, 4)
if len(sys.argv) > 2:
    EPOCHS, PER_EPOCH = int(sys.argv[1]), int(sys.argv[2])


class LabelledPairs(tr.Pairs):
    def __getitem__(self, index):
        item = super().__getitem__(index)
        epoch = -1 if self.fixed else int(self.state[0])
        rng = np.random.default_rng([tr.SEED, epoch + 1, index])
        category = sorted(self.pool)[index % len(self.pool)]
        rows = self.pool[category]
        row = rows[int(rng.integers(len(rows)))] if not self.fixed else rows[(index // len(self.pool)) % len(rows)]
        item["category"] = sorted(self.pool).index(category)
        item["label"] = int(row["label"])
        return item


def classifiers(categories, device):
    import torch
    from activevision.models.classifier import BinaryClassifier
    from activevision.rl.config import load_rl_config
    config, _, _ = load_rl_config(Path("configs/mvtec.yaml"))
    out = {}
    for c in categories:
        for size in (128, 512):
            saved = torch.load(OUT / f"clean_{c}_{size}.pt", map_location="cpu", weights_only=False)  # our own file
            model = BinaryClassifier(config.backbone, pretrained=False)
            model.load_state_dict(saved["state_dict"])
            model.to(device).eval()
            for p in model.parameters():
                p.requires_grad_(False)
            out[(c, size)] = model
    return out


def main():
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from activevision.data.mvtec import IMAGENET_MEAN, IMAGENET_STD
    plan = json.loads(Path("outputs/cad3_g1/plan.json").read_text())
    reserved = set(plan["reserved_confirmation_hashes"])
    held = {s["source_sha256"] for c in plan["categories"].values() for s in c["development"] + c["calibration"]}
    train = {c: s["train"] for c, s in plan["categories"].items()}
    val = {c: s["val"] for c, s in plan["categories"].items()}
    if {r["source_sha256"] for p in (train, val) for rows in p.values() for r in rows} & (reserved | held):
        raise ValueError("a development, calibration or hold-out source is in the restorer's pools")
    device = "cuda"
    categories = sorted(train)
    models = classifiers(categories, device)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    saved = torch.load(OUT / START, map_location="cpu", weights_only=False)
    net = Restorer(saved["unshuffle"], saved["width"]).to(device)
    net.load_state_dict(saved["state_dict"])
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    steps = EPOCHS * (PER_EPOCH // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=.1)
    data = LabelledPairs(train, PER_EPOCH, fixed=False)
    loader = DataLoader(data, batch_size=BATCH, num_workers=g1.LOADER_WORKERS, persistent_workers=True,
                        pin_memory=True, drop_last=True)
    val_loader = DataLoader(LabelledPairs(val, VAL, fixed=True), batch_size=BATCH, num_workers=g1.LOADER_WORKERS,
                            pin_memory=True)

    def task_terms(restored, batch):
        ce, correct = {128: 0., 512: 0.}, {128: 0, 512: 0}
        cats, labels = batch["category"].to(device), batch["label"].to(device)
        small = F.interpolate(restored, size=(128, 128), mode="area")
        for ci, c in enumerate(categories):
            m = cats == ci
            if not m.any():
                continue
            for size, image in ((512, restored), (128, small)):
                logits = models[(c, size)]((image[m] - mean) / std)
                each = F.cross_entropy(logits, labels[m], reduction="none")
                focal = (1 - torch.exp(-each)) ** GAMMA * each
                ce[size] = ce[size] + focal.sum()
                correct[size] += int((logits.argmax(1) == labels[m]).sum())
        return ce, correct

    def evaluate():
        net.eval()
        totals = {"l1": 0., "ce128": 0., "ce512": 0., "acc128": 0, "acc512": 0, "raw_acc128": 0, "raw_acc512": 0}
        with torch.inference_mode():
            for batch in val_loader:
                x, y = batch["bad512"].to(device), batch["clean512"].to(device)
                r = net(x)
                totals["l1"] += float((r - y).abs().mean()) * len(x)
                ce, correct = task_terms(r, batch)
                _, raw = task_terms(x, batch)
                for size in (128, 512):
                    totals[f"ce{size}"] += float(ce[size])
                    totals[f"acc{size}"] += correct[size]
                    totals[f"raw_acc{size}"] += raw[size]
        net.train()
        return {k: v / VAL for k, v in totals.items()}

    base = evaluate()
    print("start", {k: round(v, 4) for k, v in base.items()}, flush=True)
    best = WEIGHT[128] * base["acc128"] + WEIGHT[512] * base["acc512"]
    torch.save({**saved, "task_lambda": LAMBDA, "task_epoch": -1, "val": base}, OUT / TARGET)
    for epoch in range(EPOCHS):
        data.set_epoch(epoch)
        start, run_l1, run_ce = time.time(), 0., 0.
        for batch in loader:
            x, y = batch["bad512"].to(device, non_blocking=True), batch["clean512"].to(device, non_blocking=True)
            r = net(x)
            l1 = (r - y).abs().mean()
            ce, _ = task_terms(r.clamp(0, 1), batch)
            loss = l1 + LAMBDA * (WEIGHT[128] * ce[128] + WEIGHT[512] * ce[512]) / len(x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            run_l1 += float(l1.detach())
            run_ce += float((ce[128] + ce[512]).detach()) / len(x)
        v = evaluate()
        n = PER_EPOCH // BATCH
        print(f"epoch {epoch + 1}/{EPOCHS} {time.time() - start:.0f}s train l1 {run_l1 / n:.4f} ce {run_ce / n:.3f} | val "
              + " ".join(f"{k} {val:.4f}" for k, val in v.items()), flush=True)
        if WEIGHT[128] * v["acc128"] + WEIGHT[512] * v["acc512"] > best:
            best = WEIGHT[128] * v["acc128"] + WEIGHT[512] * v["acc512"]
            torch.save({"state_dict": net.state_dict(), "unshuffle": net.unshuffle, "width": saved["width"],
                        "epoch": saved["epoch"], "task_epoch": epoch, "task_lambda": LAMBDA, "val": v},
                       OUT / TARGET)


if __name__ == "__main__":
    main()
