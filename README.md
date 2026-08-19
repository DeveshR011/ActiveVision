# ActiveVision

Cost-aware visual inspection with gated generative restoration. An RL agent
decides where to look, whether to invoke restoration (classical, GAN, or
diffusion), and when to stop — trading accuracy against compute — and flags its
own predictions as unreliable when restoration changes the answer.

Implements `ActiveVision_MVP_Plus_Spec.md`. Design and risk analysis:
[docs/superpowers/specs/2026-08-19-activevision-step1-design.md](docs/superpowers/specs/2026-08-19-activevision-step1-design.md).

## Environment

Use `py -3.14` for everything. It is the only interpreter here with CUDA torch;
bare `python` resolves to a 3.13 shim with no torch.

| | |
|---|---|
| GPU | RTX 4050 Laptop, 6141 MiB |
| Python | 3.14.2 |
| torch | 2.10.0+cu128 / torchvision 0.25.0 |
| RL | stable-baselines3 2.9.0, gymnasium 0.29.1 |
| Backbones | torchvision + timm 1.0.24 |
| Restoration | spandrel 0.4.2 (Tier 2), diffusers 0.37.1 (Tier 3) |

```bash
py -3.14 -m pip install -e ".[dev]"
```

## Layout

| Path | What it is |
|---|---|
| `src/activevision/crops.py` | Discrete crop/zoom grid. **Shared** by the oracle experiment and the RL action space, so Step 1's measured ceiling is the ceiling the agent actually gets. |
| `src/activevision/data/` | MVTec reader, supervised re-split, CutPaste positives, five-axis degradation |
| `src/activevision/models/` | Backbone factory (MobileNetV3-Small default; ResNet18 / ViT-S / DeiT-S ablations) and the binary classifier |
| `src/activevision/rl/` | Action space, reward, Gymnasium env, PPO, batched-inference seam |
| `src/activevision/restoration/` | Tier 1 classical, Tier 2 spandrel, Tier 3 distilled latent diffusion, consistency scorer, gating |
| `src/activevision/experiments/` | Baseline A, defect stats, the oracle-crop kill check |
| `scripts/` | Preflight checklist, synthetic data, backbone benchmark |

## Running it

```bash
py -3.14 scripts/make_synthetic_data.py
```

```bash
py -3.14 scripts/preflight.py --config configs/step1_oracle.yaml
```

```bash
py -3.14 -m activevision.experiments.defect_stats --dataset-root outputs/synthetic_mvtec
```

```bash
py -3.14 -m activevision.experiments.train_baseline --config configs/step1_oracle.yaml
```

```bash
py -3.14 -m activevision.experiments.oracle_crop --config configs/step1_oracle.yaml
```

```bash
py -3.14 -m activevision.rl.train_ppo --config configs/step2_ppo.yaml
```

```bash
py -3.14 scripts/benchmark_backbones.py --batch-size 1
```

```bash
py -3.14 -m pytest tests/ -q
```

## Configs

| File | Purpose |
|---|---|
| `configs/step1_oracle.yaml` | Real Step 1 run. Requires pretrained weights; fails loudly without them. |
| `configs/step1_plumbing.yaml` | Plumbing verification only — random weights, every result row tagged `weights_source=random`. |
| `configs/step1_vit_s.yaml` | ViT-S backbone ablation. |
| `configs/step2_ppo.yaml` | PPO policy. |
| `configs/step2_ppo_vit_s.yaml` | PPO with the ViT-S backbone. |

## Things that will bite you

**MVTec AD is not included.** It is registration- and licence-gated and cannot
be fetched automatically. `scripts/make_synthetic_data.py` produces a
layout-compatible stand-in so everything runs today; point `dataset_root` at the
real data when you have it — no code changes.

**MVTec ships no positive training images.** `train/` is normal-only. The
supervised split is constructed explicitly (stratified re-split of `test/` plus
CutPaste positives) and written to a manifest. Numbers under this protocol are
**not** comparable to unsupervised MVTec AUROC leaderboards. Say so in the writeup.

**MVTec images are clean.** There is nothing to restore, which is why the
degradation protocol exists — without it the whole Tier 2/3 branch has no input
distribution to act on. See §2.1 of the design doc.

**Do not install `realesrgan` or `basicsr`.** `basicsr` fails its wheel build on
Python 3.14, and its source imports `torchvision.transforms.functional_tensor`,
removed in torchvision 0.17+. Tier 2 uses `spandrel`.

**Tier 2 is feed-forward on purpose.** Making it a latent diffusion model too
would collapse the price gradient, leave the escalation ladder with one rung,
and make the RL problem degenerate. Tier 3 is the only LDM rung.

**Pretrained weights fail loudly.** A silent fall back to random init would
produce accuracy numbers that look real and invalidate every comparison. Set
`pretrained: false` if you want random weights deliberately; every results row
records `weights_source`.

## Measured on this card

`scripts/benchmark_backbones.py`, fp16, 224px. Two results contradict the
parent spec's §4 assumptions and should be re-measured on the final hardware
before the backbone choice is written up:

| Backbone | Params | ms/img @ batch 1 | ms/img @ batch 8 | VRAM |
|---|---|---|---|---|
| MobileNetV3-Small | 0.93M | 6.13 | 0.68 | 8 MiB |
| ResNet18 | 11.18M | **2.52** | **0.44** | 47 MiB |
| ViT-S/16 | 21.67M | 7.04 | 0.82 | 88 MiB |
| DeiT-S/16 | 21.67M | 7.12 | 0.82 | 88 MiB |
| ViT-B/16 | 85.80M | 8.70 | 3.88 | 341 MiB |

1. **ResNet18 is ~2.4x faster than MobileNetV3-Small at batch 1**, not slower.
   MobileNetV3's depthwise convolutions are kernel-launch-bound rather than
   FLOP-bound on a modern GPU, so its parameter count does not predict its
   latency. The spec's "cheap default" argument still holds — it just picks the
   wrong model on this hardware.
2. **ViT-S is only ~1.15x slower than MobileNetV3-Small at batch 1**, not "far
   slower". The projected training-hours gap over 1M RL steps is 1.70 h versus
   1.96 h — small enough that the ViT-S ablation is far cheaper to run than §4
   assumes. VRAM is not the constraint either.
3. **Batching is worth ~9x** on MobileNetV3-Small (6.13 → 0.68 ms/img). This is
   the strongest argument for the batched `ViewPredictor` in §10.1, which is why
   `activevision.rl.inference` isolates that seam already.

## Status

**All six steps of the spec's build order are implemented. 275 tests pass, and
the full pipeline runs end to end** (`scripts/run_all.py`, 7/7 stages green).

Measured results, including the ones that contradict the spec, are in
[RESULTS.md](RESULTS.md). The headline: **a tuned early-exit cascade beats the
RL agent** — same accuracy at 4.5x less compute — which spec §5 explicitly
names as a publishable outcome.

Still outstanding:

- Tier 2 (spandrel) and Tier 3 (SD-Turbo) have never executed: no network
  access to their weights. Both fail loudly rather than degrading silently.
- Tier 2/3 costs in `rl/env.py` are placeholders. Run
  `scripts/calibrate_tier_costs.py` before reporting any Pareto curve.
- The RL env charges a full-resolution observation at `reset()` before the
  agent can act, which structurally handicaps it against a cascade that starts
  cheap. This is the highest-value next experiment.
- Everything ran on synthetic data with from-scratch weights. Nothing transfers
  to MVTec AD without re-running.
