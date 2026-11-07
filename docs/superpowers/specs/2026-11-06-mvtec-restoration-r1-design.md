# Restoration r1: gated restoration on 10 unused MVTec categories

Pre-registered 2026-11-06. This is before any r1 classifier is trained, before any
restoration outcome exists for these categories, and before the gate is fitted. The
project owner asked for a restoration experiment once VisA v5 had finished.

## What this can and cannot establish

- **Can:** the frozen protocol's three restoration checks, without a vacuous pass. The
  gate has to actually restore. The checks are harm reduction of at least 0.25 against
  ungated restoration, state coverage, and states per category. They are measured on
  300 sources that have never been scored.
- **Cannot:** change the overall research verdict. Gain over the cascade,
  category-held-out folds, sequential headroom and selective risk come from other
  evidence. PPO and deployment stay blocked.
- **Cannot:** make GAN or diffusion restoration pay for itself under the frozen cost
  weight. Section A shows why.
- No pre-registration can guarantee a pass.

## A. Cost arithmetic

The utility is `expected_risk_reduction − 0.05 × incremental_cost`. The incremental
cost is the tier's price plus one classifier pass per candidate, as in
`decision/unified.py`. Resident prices from `outputs/mvtec/tier_costs.json`:

| action | incremental cost | utility penalty | net fixes needed per restoration |
|---|---|---|---|
| classical | 0.1568 + 1 = 1.1568 | 0.058 | 5.8% |
| Real-ESRGAN x4 | 11.7735 + 1 = 12.7735 | 0.64 | 64% |
| SD-Turbo, one seed | 227.1951 + 1 = 228.1951 | 11.41 | impossible: the most it can gain is 1 |

These prices are the ones the MVTec unified ledger used. RESULTS.md section 7 quotes
an earlier 15-iteration measurement (0.1405, 13.05, 200.81). The conclusion is the
same with either set.

Changing the cost weight now would move the goalposts, so it stays at 0.05.
Diffusion is measured only descriptively, in section D.

## B. Population

Ten MVTec categories have never been in a restoration ledger: bottle, cable,
capsule, carpet, grid, hazelnut, leather, metal_nut, transistor and wood. Expanded
calibration v1 trained a seed-0 classifier on each category's train ∪ val. It then
computed inspection outcomes for 60 calibration sources per category, and the
expanded VOI fit used those outcomes.

| pool | per category | status in r1 |
|---|---|---|
| calibration: 40 normal, 20 anomalous | 60 | scored for inspection, never restored: **development** |
| train ∪ val | 202–437 | never scored, used only to train the classifier: **hold-out drawn here** |

The hold-out is, per category, the 22 normal and 8 anomalous real (non-synthetic)
train ∪ val sources with the lowest `sha256("mvtec_restoration_r1:" + source_sha256)`.
That is 300 sources, 26.7% anomalous. `prepare` scans every outcome table the project
holds for these categories:

- the expanded outcome blocks;
- the expanded unified ledger;
- the MVTec unified ledger;
- the restoration outcome tables.

It refuses if any hold-out source appears in them. `holdout/record.json` lists the
tables it checked. It is a computed record, not a custodian attestation.

## C. Classifiers

The current classifiers trained on the hold-out, so all 10 are retrained without it.

- **Pool:** train ∪ val minus the hold-out.
- **Validation:** per class, the first `max(2, n // 5)` sources by r1 rank. Train is
  the rest.
- **Trainer:** the expanded calibration trainer: seed 0, 30 epochs, ResNet-18,
  resolutions 64, 96 and 128.
- **Calibration:** one temperature and one threshold per category, fitted on
  validation pooled over all 11 conditions in section D. A deployed classifier does
  not know which degradation it is looking at, so it gets no per-axis calibration.

Validation fits only calibration, never evidence. Transistor keeps 12 anomalies,
the fewest of any category.

## D. States and actions

Each source gives 11 states:

- the clean image (severity 0);
- each of the 5 axes (blur, downsample, noise, jpeg, lowlight) at severities 2 and 4.

The degradation seed is the first 8 hex digits of
`sha256("r1:" + source_sha256 + ":" + axis + ":" + severity)`. Images are degraded at
source resolution with `resolution_scale`, then viewed at 128 px.

| action | what it does | incremental cost |
|---|---|---|
| `stop` | keeps the degraded view | 0 |
| `classical:clahe` | CLAHE on luminance | 1.1568 |
| `classical:unsharp` | unsharp mask | 1.1568 |
| `classical:bilateral` | bilateral filter | 1.1568 |
| `classical:default` | CLAHE, then unsharp, then bilateral | 1.1568 |
| `esrgan` | Real-ESRGAN x4 on the 128 px view, classified at 128 px | 12.7735 |

The classical subsets are priced at the measured cost of the full pipeline, which is
an upper bound. There are 6,600 development states and 3,300 hold-out states.

**Descriptive arm, never offered to the gate:** SD-Turbo (seed 0, strength 0.35, 4
steps) on the 3,000 development states at severity 4. It is reported only as
accuracy change and help and harm counts, and it runs after the seal. The ungated
harm baseline covers only the five gate actions.

## E. Gate

**Features** come from the degraded view before acting:

- the classifier's probability, confidence and entropy;
- luminance mean and standard deviation;
- log Laplacian variance;
- a noise estimate: the median absolute Laplacian;
- 8×8 JPEG blockiness.

The gate never sees the category, axis or severity.

**Model.** Each restoration action gets two HistGradientBoosting models
(`RankerConfig(31, 1.0)`): a regressor on realized utility and a classifier on harm
(a correct prediction turned wrong). Each action's score is its predicted utility
minus λ times its predicted harm. The gate takes the best-scoring action if that score
is above 0, and STOP otherwise.

**Choosing λ.** The grid is λ ∈ {0, 0.5, 1, 2, 3}. Each λ is scored by a 5-fold,
source-grouped out-of-fold prediction on development. The smallest λ that meets all
of these is chosen:

- harmful-action rate, reweighted to 50% anomalous: at most 0.05;
- gain over STOP, reweighted to 26.7% anomalous: at least 0.015;
- restoration in at least 5% of states, more helped than harmed among selected
  restorations, and positive net utility on them.

If no λ qualifies, r1 ends `DEVELOPMENT_NO_GO`. Nothing is sealed and the hold-out
stays unread. Otherwise the models are refitted on all development with the chosen λ.

## F. Seal, confirmation and gate

The seal binds:

- the plan and the hold-out manifest, labels and record;
- the 10 classifiers;
- the gate models and the λ selection record;
- the config, the protocol and the tier costs;
- the hashes of every runner.

`confirm --authorize-confirmation` reserves a `generation` attempt in
`artifacts/restoration_attempts_r1`, generates hold-out outcomes, reserves an
`evaluation` attempt, then applies the gate once.

| check | required |
|---|---|
| gain over STOP | ≥ 0.01 |
| harmful-action rate | ≤ 0.10 |
| restoration harm reduction against ungated candidates | ≥ 0.25 |
| restoration selected | in ≥ 3% of states, and ≥ 3 states in every category |
| selected restorations | positive net utility, and more helped than harmed |
| sources | 300 |

Source-level bootstrap intervals (2,000 draws) are reported but not gated. A pass
authorises a restoration claim for this population only. The confirmation is one-shot,
and a `NO_GO` is final for r1.

## G. ETA

| step | estimate |
|---|---|
| code and tests | about 2 h, CPU only, done while v5 trains |
| 10 classifiers | about 1 h, after v5 frees the GPU |
| development outcomes | about 25 min |
| fitting, choosing λ, sealing | about 10 min |
| confirmation on 300 sources | about 10 min, after the owner's approval |
| descriptive diffusion arm | about 70 min, after the seal |

## Development outcome (2026-11-07): `DEVELOPMENT_NO_GO`

No λ qualified. Harm and usefulness held at every λ. Gain over STOP, reweighted to the
hold-out's 26.7% anomalous mix, stayed under the 0.015 threshold.

| λ | gain at 26.7% mix | harm at 50% mix | restoration rate | harm reduction |
|---|---|---|---|---|
| 0 | −0.006 | 0.039 | 41% | 0.05 |
| 0.5 | −0.0003 | 0.029 | 35% | 0.22 |
| 1 | 0.005 | 0.021 | 31% | 0.36 |
| 2 | 0.008 | 0.013 | 25% | 0.55 |
| 3 | 0.008 | 0.010 | 22% | 0.60 |

Out of fold, accuracy rose from 74.5% under STOP to about 77%. The 0.058 utility
charge per classical restoration took most of that gain. Real-ESRGAN was chosen in
at most 1 of 6,600 states. As section E requires, nothing is sealed, the 300 hold-out
sources stay unread, and the descriptive diffusion arm does not run. The record is
`artifacts/restoration_r1_development_result.json`.
