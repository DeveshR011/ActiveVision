# Resume — state as of 2026-08-20

> **The committed checkpoint under `checkpoints/` is HISTORICAL, not a resume
> point.** It holds SmallCNN models with `weights_source=random`, trained on the
> pre-calibration dataset (difficulty 1.0). Phase 2 moved the backbones to real
> ImageNet weights via timm and the dataset to difficulty 0.525, so those
> checkpoints reproduce superseded numbers. Keep them for provenance; retrain
> before quoting anything.

Everything needed to continue is committed under `checkpoints/train_full/`
(15 MB). The 450 MB synthetic dataset is **not** committed because it
regenerates byte-identically from its seed — see step 1.

## Restore in three commands

```bash
py -3.14 -m pip install -e ".[dev]"
```

```bash
py -3.14 scripts/make_synthetic_data.py --root outputs/synthetic_mvtec_large --categories bracket panel weave --defect-types scratch blob --n-train-good 300 --n-test-good 220 --n-test-defect 110 --image-size 256 --seed 0 --difficulty 0.525
```

```bash
py -3.14 scripts/restore_checkpoint.py
```

Then verify nothing drifted:

```bash
py -3.14 -m pytest tests/ -q
```

```bash
py -3.14 scripts/preflight.py --config configs/train_full_smallcnn.yaml
```

The regression guard in `tests/test_regression_guard.py` reproduces Baseline A
from the restored checkpoint and **fails if the number moved**, so a green test
run is real evidence the restore worked, not just that files copied.

## What is checkpointed

| artefact | what it is | why it matters |
|---|---|---|
| `baseline_{bracket,panel,weave}.pt` | trained SmallCNN classifiers, 4.5 MB each | ~2.5 min of training each; every RL and cascade experiment depends on them |
| `manifest_*.json` | the train/val/test split | **the most important file here** — regenerating a different split invalidates every recorded number |
| `ppo_bracket.zip` | a trained PPO policy | |
| `tier_costs.json` | measured Tier 1/2/3 costs | took a 2.5 GB download and a 60 s-per-call benchmark to obtain |
| `ppo_best_params*.json` | tuned hyperparameters | ~25 min of search each |
| `baseline_a_reference.json` | the §11.4 regression guard's reference | |
| `*.csv` | every results table | |

## Not checkpointed, and why

- **Synthetic dataset (450 MB)** — regenerates exactly from seed 0. The command
  above is the one that produced it; the seed is what guarantees identity.
- **`weights/RealESRGAN_x4.pth` (67 MB)** — re-downloadable:
  `hf_hub_download('ai-forever/Real-ESRGAN', 'RealESRGAN_x4.pth')`
- **SD-Turbo (2.5 GB)** — lives in the HuggingFace cache
  (`~/.cache/huggingface`). If that cache is intact it loads offline; the
  loader tries `local_files_only` first. Otherwise re-pull `stabilityai/sd-turbo`.
- **TensorBoard logs** — reproducible, and large.

## Where training left off

All experiments completed. 316 tests pass. Current results are in
[RESULTS.md](RESULTS.md).

Trained and saved:

- Baseline A on 3 categories, 25 epochs, with scale + multi-resolution augmentation
- PPO on `bracket` (batched vec env, 8 envs)
- Hyperparameter searches on `weave`, clean and hard regimes — 18 configs each

## Tomorrow: the one change worth making first

**Rewire the default backbones through `timm` to get real ImageNet weights.**

Every number currently carries `weights_source=random` because
`download.pytorch.org` is unreachable. But `timm` pulls ImageNet weights from
HuggingFace, **which does work** — verified: `timm.create_model('resnet18',
pretrained=True)` downloads successfully and gives genuinely pretrained weights
(conv1 std 0.235 vs 0.025 random).

This is the highest-value remaining change because it removes the single
largest caveat on every result in the project. Concretely, in
`src/activevision/models/backbone.py`, route `resnet18` and
`mobilenetv3_small` through `_build_timm` instead of `_build_torchvision`
(timm names: `resnet18.a1_in1k`, `mobilenetv3_small_100.lamb_in1k`), then:

```bash
py -3.14 scripts/run_all.py --config configs/train_full_smallcnn.yaml --force
```

Expect Baseline A to rise substantially, which may also restore the crop/zoom
headroom that a from-scratch model cannot exploit.

## Then, in order

1. **MVTec AD.** Licence-gated, needs your account. Every current number is
   synthetic; this is what stands between the repo and a thesis result. Download,
   then point `dataset_root` at it — no code changes required.
2. **Seed repeats.** Everything is single-seed, so nothing has error bars. Run
   3–5 seeds before quoting any number.
3. **The consistency signal needs rework.** It fires on 2.6% of images and
   misses 85% of errors. Try a lower flagging threshold, or replace the binary
   flag with a continuous score.
4. **Tier 3 residency.** The load swap is 98% of its cost. Either keep SD-Turbo
   resident and measure what that costs the rest of the pipeline, or treat Tier 3
   as batch-only rather than per-image.

## Known traps, so tomorrow does not rediscover them

- Use `py -3.14`. Bare `python` is a 3.13 shim with no torch.
- Do **not** install `realesrgan` or `basicsr` — the wheel build fails on 3.14.
  Tier 2 goes through `spandrel`.
- Tier 3 `int(num_inference_steps * strength)` must be ≥ 1, or the pipeline
  silently does nothing and crashes in the scheduler.
- `vec_env: subproc` is refused by design; it would load one model copy per
  worker. Use `batched`.
- Two GPU jobs with SD-Turbo resident will nearly OOM a 6 GB card and slow each
  other ~20x. Run diffusion work alone.
