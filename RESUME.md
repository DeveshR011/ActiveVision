# Resume — state as of 2026-08-24

## 2026-08-28 correctness audit

Checkpoint calibration and split-seed provenance now flow through the cascade,
PPO, tuner, and consistency paths. Previously those entry points either fell
back to `probability >= 0.5` or looked for the old non-seeded artifact names.
The stored Baseline A and oracle results remain valid, but regenerate the
cascade, comparison, consistency, and Pareto outputs before quoting them. The
full diffusion consistency run and PPO sweep remain expensive; do not relabel
the existing rows as corrected without rerunning them.

Phase 3 (real MVTec AD) is complete except the Pareto F-vs-G sweep. Results are
in [RESULTS.md](RESULTS.md); regenerate every table with:

```bash
py -3.14 scripts/report_phase3.py --config configs/mvtec.yaml
```

## What is on disk and what is not

`outputs/` and `data/` are gitignored. The repo holds code, configs and docs;
the run artefacts live locally.

- **`data/mvtec_raw/`** — 5.0 GB, 15 categories. MVTec AD, Bergmann et al.,
  CVPR 2019, CC BY-NC-SA 4.0. Attribution is required in the writeup. Re-fetch
  with the Kaggle mirror `ipythonx/mvtec-ad` if lost.
- **`outputs/mvtec/`** — 25 trained checkpoints (5 categories × 5 seeds), each
  carrying its fitted calibration, plus every results CSV.
- **`checkpoints/`** — HISTORICAL. SmallCNN, `weights_source=random`, synthetic
  data. Reproduces superseded numbers. Keep for provenance; do not quote.

If `outputs/mvtec/` is lost, the full rebuild is ~3 h:

```bash
py -3.14 -m activevision.experiments.train_baseline --config configs/mvtec.yaml
```

Calibration alone, from existing checkpoints, is ~6 min and needs no retraining:

```bash
py -3.14 scripts/recalibrate.py --config configs/mvtec.yaml
```

## Pick up here

### 1. The consistency divergence check — minutes, and it is blocking

The consistency signal came back **NOT ESTABLISHED** with real diffusion
(recall 0.092), and the classical stand-in **beat** it on every metric. Two
explanations are not distinguished:

- the premise is wrong, which is a genuine finding; or
- SD-Turbo at 4 steps / strength 0.35 barely changes the image, so its
  candidates are near-identical and disagreement cannot arise.

`zipper` severity 4 flagged 0.000 — not one image — which fits the second.
Measure how far the restored candidates actually diverge (pixel distance, and
spread of their predicted probabilities) before writing this up either way.
It needs no training.

### 2. Finish the sweep, with seeds

The sweep is 3 of 9 points into seed 0 and was stopped deliberately. Restart it
**without `cw=0.0`**: that point is the least informative and the most
expensive, because burning steps means maximum restoration calls. The finished F
points already justify dropping it — `cw=0.0` gives accuracy 0.478 at 7.83
steps, `cw=0.2` gives 0.652 at 0.42 steps.

```bash
FORCE=1 bash run_overnight.sh
```

Edit `--cost-weights 0.0 0.05 0.2` to `--cost-weights 0.05 0.2` first. The
chain is idempotent — completed stages are skipped unless `FORCE=1`.

**Budget honestly:** the earlier 5 h/seed estimate was ~2.5× optimistic. It came
from Phase 2's 6.6 h on synthetic 256 px images; real MVTec at 1024 px costs
more per step throughout.

### 3. Do not repeat this mistake

`consistency_experiment` originally defaulted to `--restorer stochastic`, a
classical parameter-jitter stand-in. Run without the flag it reported
"VERDICT: SUPPORTED" at recall 0.276 — which is an ablation, not the claim. The
tells were runtime (2m39s vs ~70 min) and VRAM (+8.1 MiB vs gigabytes). The
default is now diffusion, and each restorer writes kind-qualified artifacts so
one cannot overwrite the other. **Still pass `--restorer diffusion`
explicitly in recorded runs.** The stand-in remains worth reporting as a
contrast.

### 4. Smaller items

- `toothbrush` has 12 test images. It breaks the headroom-vs-defect-area
  monotonicity and is where threshold calibration overfits. Report it as a
  small-data case; do not drop it silently.
- The 24 pp policy-to-oracle gap from Phase 2 is untested on MVTec. Whether more
  than 234 PPO updates closes it needs a full sweep re-run per point.
- Only the five configured categories are trained. `defect_stats` covers all 15
  and lives at `outputs/mvtec_stats/defect_area_by_category.csv`.

## Environment

`py -3.14` is the **only** interpreter with CUDA torch (2.10.0+cu128). Bare
`python` is a 3.13 Store shim with no torch. RTX 4050 Laptop, 6141 MiB.

```bash
py -3.14 scripts/preflight.py --config configs/mvtec.yaml
```

```bash
py -3.14 -m pytest tests/ -q
```

482 tests pass, 1 skipped. The §11.4 regression guard is armed — if it fails,
Baseline A moved, and the message names the category and seed.
