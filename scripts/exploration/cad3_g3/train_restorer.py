"""Exploration: train two blind restorers (128 px view, 512 px capture) on the classifier training pools of all seven
3CAD categories, from g1's lossless 512 px cache. Pairs are made on the fly: a random condition (clean with
probability 1/11, otherwise one of the five axes at a severity 1-5) with a fresh seed from (SEED, epoch, index).
Validation uses the validation pools at fixed seeds. Reads no development, calibration or hold-out source."""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from restorer_net import Restorer  # noqa: E402

from activevision.experiments import cad3_g1 as g1  # noqa: E402

OUT = Path("outputs/exploration/clean_pilot")
SEED, AXES = 20261109, ("blur", "downsample", "noise", "jpeg", "lowlight")
EPOCHS, PER_EPOCH, BATCH, VAL = 24, 6000, 16, 700
if len(sys.argv) > 2:  # smoke runs: epochs, samples per epoch
    EPOCHS, PER_EPOCH = int(sys.argv[1]), int(sys.argv[2])
TAG = sys.argv[3] if len(sys.argv) > 3 else ""


def unit_tensor(image):
    """uint8 H x W x 3 -> float32 3 x H x W in [0, 1] (the restorer's space; not ImageNet-normalised)."""
    import torch
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)).astype(np.float32) / 255.)


SEVERITIES = (1, 2, 3, 4, 5)  # task fine-tuning v2 overrides this with the protocol's (2, 4)


def condition(rng):
    if rng.random() < 1 / 11:
        return "clean", 0
    return AXES[int(rng.integers(len(AXES)))], int(SEVERITIES[int(rng.integers(len(SEVERITIES)))])


class Pairs:
    def __init__(self, pool, length, fixed):
        import torch
        self.pool, self.length, self.fixed = pool, int(length), bool(fixed)
        self.state = torch.tensor([0], dtype=torch.int64).share_memory_()

    def set_epoch(self, epoch):
        self.state[0] = int(epoch)

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        from activevision.data.mvtec import load_image
        epoch = -1 if self.fixed else int(self.state[0])
        rng = np.random.default_rng([SEED, epoch + 1, index])
        category = sorted(self.pool)[index % len(self.pool)]
        rows = self.pool[category]
        row = rows[int(rng.integers(len(rows)))] if not self.fixed else rows[(index // len(self.pool)) % len(rows)]
        clean = load_image(g1.cache_path(g1.OUTPUT, row))
        axis, severity = condition(rng)
        bad = g1.degraded(clean, row["source_sha256"], axis, severity, seed=int(rng.integers(2 ** 31))) if severity else clean
        if not self.fixed and rng.random() < .5:
            clean, bad = clean[:, ::-1], bad[:, ::-1]
        return {"bad512": unit_tensor(np.ascontiguousarray(bad)), "clean512": unit_tensor(np.ascontiguousarray(clean)),
                "bad128": unit_tensor(np.ascontiguousarray(g1.view(np.ascontiguousarray(bad), 128))),
                "clean128": unit_tensor(np.ascontiguousarray(g1.view(np.ascontiguousarray(clean), 128)))}


def main():
    import torch
    from torch.utils.data import DataLoader
    plan = json.loads(Path("outputs/cad3_g1/plan.json").read_text())
    reserved = set(plan["reserved_confirmation_hashes"])
    held = {s["source_sha256"] for c in plan["categories"].values() for s in c["development"] + c["calibration"]}
    train = {c: s["train"] for c, s in plan["categories"].items()}
    val = {c: s["val"] for c, s in plan["categories"].items()}
    used = {r["source_sha256"] for p in (train, val) for rows in p.values() for r in rows}
    if used & (reserved | held):
        raise ValueError("a development, calibration or hold-out source is in the restorer's pools")
    torch.manual_seed(0)
    device = "cuda"
    nets = {128: Restorer(1, 32).to(device), 512: Restorer(4, 32, zero_init=True).to(device)}
    max_lr = {128: 1e-3, 512: 3e-4}  # the 512 net collapsed to identity at 1e-3 in the first attempt
    opts = {k: torch.optim.AdamW(n.parameters(), lr=max_lr[k], weight_decay=1e-4) for k, n in nets.items()}
    steps = EPOCHS * (PER_EPOCH // BATCH)
    scheds = {k: torch.optim.lr_scheduler.OneCycleLR(o, max_lr=max_lr[k], total_steps=steps, pct_start=.1)
              for k, o in opts.items()}
    data = Pairs(train, PER_EPOCH, fixed=False)
    loader = DataLoader(data, batch_size=BATCH, shuffle=False, num_workers=g1.LOADER_WORKERS, persistent_workers=True,
                        pin_memory=True, drop_last=True)
    val_loader = DataLoader(Pairs(val, VAL, fixed=True), batch_size=BATCH, num_workers=g1.LOADER_WORKERS, pin_memory=True)
    best = {128: None, 512: None}
    for epoch in range(EPOCHS):
        data.set_epoch(epoch)
        start, total = time.time(), {128: 0., 512: 0.}
        for k in nets:
            nets[k].train()
        for batch in loader:
            for k in nets:
                x, y = batch[f"bad{k}"].to(device, non_blocking=True), batch[f"clean{k}"].to(device, non_blocking=True)
                loss = (nets[k](x) - y).abs().mean()
                opts[k].zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(nets[k].parameters(), 1.0)
                opts[k].step()
                scheds[k].step()
                total[k] += float(loss.detach())
        val_l1, ident = {128: 0., 512: 0.}, {128: 0., 512: 0.}
        with torch.inference_mode():
            for k in nets:
                nets[k].eval()
            for batch in val_loader:
                for k in nets:
                    x, y = batch[f"bad{k}"].to(device), batch[f"clean{k}"].to(device)
                    val_l1[k] += float((nets[k](x) - y).abs().mean()) * len(x)
                    ident[k] += float((x - y).abs().mean()) * len(x)
        for k in nets:
            v = val_l1[k] / VAL
            if best[k] is None or v < best[k]:
                best[k] = v
                torch.save({"state_dict": nets[k].state_dict(), "unshuffle": nets[k].unshuffle, "width": 32,
                            "epoch": epoch, "val_l1": v}, OUT / f"restorer{TAG}_{k}.pt")
        print(f"epoch {epoch + 1}/{EPOCHS} {time.time() - start:.0f}s train_l1 128 {total[128] / (PER_EPOCH // BATCH):.4f}"
              f" 512 {total[512] / (PER_EPOCH // BATCH):.4f} | val_l1 128 {val_l1[128] / VAL:.4f} (identity {ident[128] / VAL:.4f})"
              f" 512 {val_l1[512] / VAL:.4f} (identity {ident[512] / VAL:.4f})", flush=True)


if __name__ == "__main__":
    main()
