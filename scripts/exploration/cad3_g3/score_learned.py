"""Exploration, development pool only: score every development state with the learned blind restorers in front of
the clean-trained pilot looks. One restorer works on the 512 px capture; the first look sees the restored capture
at 128 px (the view STOP also makes), and a second look reuses the restored capture, so it is paid once. Also measures the restorers' batch-1 price in g2 units, end to end from a uint8 image on the host.
Reads no calibration or hold-out source. Not evidence."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import clean_pilot as cp  # noqa: E402
from restorer_net import Restorer  # noqa: E402

from activevision.data.mvtec import to_tensor  # noqa: E402
from activevision.experiments import cad3_g1 as g1  # noqa: E402


def load_restorers(device="cuda"):
    import torch
    nets = {}
    for k in (128, 512):
        saved = torch.load(cp.OUT / f"restorer_{k}.pt", map_location="cpu", weights_only=False)  # our own file
        net = Restorer(saved["unshuffle"], saved["width"])
        net.load_state_dict(saved["state_dict"])
        nets[k] = net.to(device).eval()
        print(f"restorer {k}: epoch {saved['epoch'] + 1}, val_l1 {saved['val_l1']:.4f}", flush=True)
    return nets


def run(net, images, device="cuda", chunk=32):
    import torch
    out = []
    with torch.inference_mode():
        for i in range(0, len(images), chunk):
            x = torch.from_numpy(np.stack(images[i:i + chunk])).to(device).permute(0, 3, 1, 2).float() / 255.
            y = (net(x) * 255.).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            out.extend(list(y))
    return out


def price(nets, device="cuda"):
    import torch
    unit = float(json.loads(Path("outputs/cad3_g2/costs.json").read_text())["unit_seconds"])
    rng = np.random.default_rng(0)
    out = {}
    for k, net in nets.items():
        image = rng.integers(0, 255, (k, k, 3), dtype=np.uint8)

        def call():
            with torch.inference_mode():
                x = torch.from_numpy(image).to(device).permute(2, 0, 1)[None].float() / 255.
                net(x)
            torch.cuda.synchronize()
        for _ in range(20):
            call()
        times = []
        for _ in range(5):
            start = time.perf_counter()
            for _ in range(50):
                call()
            times.append((time.perf_counter() - start) / 50)
        out[k] = float(np.median(times)) / unit
    return out


def main(categories):
    import torch
    from activevision.rl.config import load_rl_config
    config, _, _ = load_rl_config(Path("configs/mvtec.yaml"))
    plan = json.loads(Path("outputs/cad3_g1/plan.json").read_text())
    reserved = set(plan["reserved_confirmation_hashes"])
    nets = load_restorers()
    prices = price(nets)
    print("learned prices (units)", prices, flush=True)
    with open(cp.OUT / "learned_prices.json", "w", newline="\n") as handle:
        json.dump(prices, handle)
    for category in categories:
        target = cp.OUT / f"development_learned_{category}.csv"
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
            restored = run(nets[512], bases)
            # "learned": the restored capture serves both looks. "learned128": the 128 px restorer on the first
            # look's view; a second look under it uses the restored capture (a separate, separately paid restoration).
            views = {128: [g1.view(r, 128) for r in restored] + run(nets[128], [g1.view(b, 128) for b in bases]),
                     512: restored}
            probs = {}
            for size in cp.SIZES:
                runner, calibration = runners[size]
                raw = cp.predict(runner, [to_tensor(np.ascontiguousarray(v)) for v in views[size]])
                probs[size] = (calibration.apply(raw), calibration.predict(raw))
            probs[512] = tuple(np.concatenate([x, x]) for x in probs[512])  # both options share the restored capture
            keys = [(a, v, r) for r in ("learned", "learned128") for a, v in g1.CONDITIONS]
            for i, (axis, severity, name) in enumerate(keys):
                row = {"source_sha256": s["source_sha256"], "category": category, "label": int(s["label"]),
                       "axis": axis, "severity": severity, "restoration": name}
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
