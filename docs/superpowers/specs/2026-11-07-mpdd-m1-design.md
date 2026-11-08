# MPDD m1: every research and deployment check on an untouched dataset

Pre-registered 2026-11-07, after MPDD was downloaded and before any MPDD classifier
is trained, any MPDD outcome exists, or any MPDD image is scored. The project owner
asked for a new dataset that is not the largest and is the most compatible with
earlier runs, and for the other design changes proposed after VisA v5.

## What this can and cannot establish

- **Can:** the frozen `voi_protocol_v5.yaml` gate on one sealed population, with every
  check measured rather than marked missing:
  - inspection: gain over STOP, gain over the cascade, harm, source count;
  - research: restoration harm reduction, restoration coverage and per-category
    count, sequential headroom, all category-held-out folds;
  - deployment: test selective risk and coverage.
- **Cannot:** speak for VisA or MVTec, or for any setting beyond MPDD's six metal
  parts and the five synthetic degradations. A pass authorises a research claim on
  this population. It does not start PPO; that stays the owner's decision.
- MPDD is small: 282 anomalies, only 14 in `connector`. Category folds are scored on
  as few as 4 held-out anomalies. No pre-registration can guarantee a pass.

## A. Why MPDD

| dataset | images | categories | layout | licence |
|---|---|---|---|---|
| **MPDD** | 1,346 (+282 masks), 1.82 GB | 6 | MVTec (`train/good`, `test/<defect>`, `ground_truth`) | CC BY-NC-SA 4.0 |
| BTAD | about 2,540 | 3 | `ok`/`ko` folders | sources disagree |
| KolektorSDD2 | about 3,335 | 1 | own format | not checked |
| Real-IAD | about 150,000 | 30 | own format | by request |

MPDD is the smallest, shares MVTec's layout and licence, and has six categories,
enough for category-held-out folds. The protocol forbids only MVTec AD for
confirmation; MPDD has never been read by this project. Source: the authors'
OneDrive folder linked from github.com/stepanje/MPDD, downloaded 2026-11-07. Cite
Jezek et al., ICUMT 2021, doi 10.1109/ICUMT54235.2021.9631567.

## B. Population

A source is one image: 1,064 normal (`train/good` ∪ `test/good`) and 282 anomalous.
Within each category and class, sources are ranked by
`sha256("mpdd_m1:" + source_sha256)`. The lowest ranks go to the hold-out, then
calibration, then development; the rest train the classifier. A share of n is
`floor(share × n + 0.5)`.

| pool | normal share | anomalous share | total |
|---|---|---|---|
| hold-out (confirmation) | 20% | 30% | 213 + 84 = 297 sources, 28.3% anomalous |
| calibration (review threshold only) | 10% | 15% | 106 + 43 = 149 |
| development (policy fitting) | 20% | 25% | 213 + 72 = 285 |
| classifier train and validation | rest | rest | 532 + 83 = 615 |

`prepare` writes the manifest, labels and a record. The hold-out labels are written
but no hold-out image is opened until the confirmation.

## C. Classifiers

One ResNet-18 per category, seed 0, from `configs/mvtec.yaml` (30 epochs, resolutions
64, 96, 128).
- **Validation:** per class, the first `max(2, n // 5)` classifier sources by m1 rank.
- **Training:** the rest. CutPaste positives pasted onto the training normals bring each
  category to 60 training positives. `connector` has 2 real training anomalies.
- **Calibration:** one temperature and threshold per category, fitted on validation
  views pooled over all 11 conditions and both view sizes.

## D. States, views and outcomes

Each source gives 11 states: the clean image, plus blur, downsample, noise, jpeg and
lowlight at severities 2 and 4. As in r1:
- the degradation seed is the first 8 hex digits of `sha256("m1:" + source + ":" + axis + ":" + severity)`;
- images are degraded at source resolution, scaled to a 128 px view.

The degraded image is resized to a 256 px working image. Each of five restorations,
`none` and the four classical variants of r1, is applied to it once. Each result is
viewed at 64 and 128 px, and every view is classified: 10 outcomes per state.

| step | incremental cost | utility charge at weight 0.05 |
|---|---|---|
| first look at 64 px | 0 (the STOP baseline pays it too) | 0 |
| classical restoration before the first look | 0.1568 (the MVTec classical tier price) | 0.0078 |
| re-inspection at 128 px | 1.0 (as in the VisA ledgers) | 0.05 |

Real-ESRGAN and diffusion are not offered. At this cost weight they cannot pay: r1
chose ESRGAN in at most 1 of 6,600 states.

## E. Policy: two decisions, no category or severity

1. **Restore first.** Before any classification, the restore-first gate
   (`decision/restore_first.py`) sees only five statistics of the unrestored 128 px
   view: luminance mean and spread, log Laplacian variance, noise MAD and 8×8
   blockiness. Each restoration has a utility regressor and a harm classifier: change
   in 64 px correctness, minus 0.05 × 0.1568. The gate picks the best score
   `utility − λ × harm` if positive, otherwise no restoration.
2. **Re-inspect.** After the 64 px look at the chosen view, re-inspect at 128 px when
   the calibrated confidence is below one global threshold τ from
   {0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0}. τ maximises mean
   `utility − λ × harm` of re-inspecting on the fitting rows. Ties take the lower τ.

This form follows two exploratory checks on data already used, recorded under
`artifacts/exploration/`:
- **Restore-first on r1's 600 development sources.** Out of fold it qualified under
  r1's rules only at λ = 1, by a narrow margin: gain 0.0163 at r1's hold-out mix
  against 0.015, and harm 2.8%. r1's own design reached 0.008.
- **A learned re-inspection gate without category, leave-one-category-out on VisA.**
  It trailed the global-threshold cascade by 1.1 to 4 points. Re-inspection therefore
  uses one global threshold, and any margin over the cascade has to come from
  restoration.

The final prediction is the last view's. STOP is the unrestored 64 px look. The
cascade is the same re-inspection rule with no restoration, its τ tuned for mean
utility alone.

## F. Choosing λ on development

λ ∈ {0, 0.5, 1, 2, 3}. For each λ, a 5-fold source-grouped out-of-fold prediction on
the 285 development sources fits the gate, τ and the cascade on training folds
only. The smallest λ that meets all of these is chosen:

| development check | required |
|---|---|
| harm, reweighted to 50% anomalous | ≤ 0.05 |
| gain over the cascade, reweighted to 28.3% anomalous | ≥ 0.015 |
| restorations | ≥ 5% of states, helped > harmed, positive net utility |
| restoration harm reduction against restoring every candidate | ≥ 0.25 |
| leave-one-category-out on development, each category fitted on the other five | gain over STOP ≥ 0.01 in all six |

If none qualifies, m1 ends `DEVELOPMENT_NO_GO`. Nothing is sealed, and the
calibration and hold-out stay unread. Otherwise the following are fitted on all
development with the chosen λ:
- the gate, τ and the cascade;
- six fold policies, each fitted on the other five categories' development.

## G. Human-review threshold on calibration

The frozen policy runs on the 149 calibration sources. The risk score is 1 − the
final calibrated confidence. `decision/selective_exact.py` fits the threshold with:
- one-sided Clopper–Pearson bounds at δ = 0.05 and target 0.10;
- a fixed grid 0.01, 0.02, …, 0.50, tested from the strictest;
- grid points with fewer than 100 accepted states skipped;
- a stop at the first failure.

If no threshold is supported, the deployment checks will fail and the seal records
that. The research checks do not depend on it.

## H. Seal and confirmation

The seal binds:
- the plan, manifest, labels and record;
- the six classifiers and both ledgers;
- the gate, τ, λ, the cascade, the six fold policies and the review threshold;
- the protocol, the tier costs and every runner's hash.

`confirm --authorize-confirmation` runs only with the owner's approval:
1. reserve a `generation` attempt in `artifacts/mpdd_attempts_m1`;
2. generate the 3,267 hold-out states;
3. reserve an `evaluation` attempt;
4. apply everything once.

The checks run through `decision/gates.evaluate_go_no_go` with the frozen v5 rules:

| check | measured as | required |
|---|---|---|
| gain over STOP | state-mean utility | ≥ 0.01 |
| gain over the cascade | policy objective − cascade objective | ≥ 0.005 |
| harmful-action rate | state mean | ≤ 0.10 |
| restoration harm reduction | 1 − selected harm rate / harm rate of every restoration candidate | ≥ 0.25 |
| restoration state coverage | share of states the policy restored (not merely carrying candidates) | ≥ 0.03 |
| restorations per category | minimum over the six categories | ≥ 3 |
| sequential headroom | hindsight oracle over all 10 outcomes − policy objective | ≥ 0.02 |
| category-held-out folds | each fold policy on its own category's hold-out, gain over STOP | ≥ 0.01 in all six |
| test selective risk | error among accepted hold-out states | ≤ 0.10 |
| test coverage | accepted share of hold-out states | ≥ 0.50 |
| sources | hold-out sources evaluated | ≥ 250, as in v5 |

A restoration claim also needs the selected restorations to help more than they harm,
with positive net utility. Source-level bootstrap intervals (2,000 draws) are
reported, not gated. The confirmation is one-shot, and a `NO_GO` is final for MPDD.

## I. ETA

| step | estimate |
|---|---|
| code and tests | about 2 h |
| six classifiers and development plus calibration outcomes | about 1 h of GPU |
| choosing λ, fitting and sealing | about 15 min |
| confirmation on 297 sources | about 10 min, after the owner's approval |

## Development outcome (2026-11-07): `DEVELOPMENT_NO_GO`

No λ qualified. At every λ, harm, harm reduction and restoration rate met their
rules, and three failed:
- gain over the cascade stayed below zero;
- the selected restorations did not pay;
- category-held-out gain was negative in four or five of six categories at every λ.

| λ | gain over cascade at 28.3% mix | harm at 50% mix | restoration rate | fixed / broke, of restored states | net restoration utility | categories ≥ 0.01 held out |
|---|---|---|---|---|---|---|
| 0 | −0.0039 | 0.049 | 74% | 5.9% / 5.6% | −0.0053 | 0 of 6 |
| 0.5 | −0.0068 | 0.043 | 70% | 4.9% / 5.1% | −0.0092 | 0 of 6 |
| 1 | −0.0053 | 0.039 | 67% | 4.7% / 4.7% | −0.0074 | 0 of 6 |
| 2 | −0.0013 | 0.029 | 62% | 4.3% / 3.7% | −0.0017 | 0 of 6 |
| 3 | −0.0004 | 0.025 | 58% | 4.2% / 3.4% | −0.0002 | 0 of 6 |

The 0.015 margin over the cascade had to come from restoration, as section E says.
Neither step produced it:
- **STOP.** The unrestored 64 px look is right on 71.8% of development states: 82.3%
  of normal ones and 40.7% of anomalous ones.
- **Re-inspection.** At 128 px correctness rises only to 74.5%, below the 0.05 utility
  charge. τ therefore re-inspects nothing, and the cascade equals STOP.
- **Restoration.** CLAHE and the default variant lower 64 px correctness to 63%,
  unsharp to 70.5%, and bilateral lifts it to 72.3%. The gate cannot pick out the
  states where restoration helps from the five image statistics.

The hindsight oracle over the 10 outcomes sits about 0.19 above every policy. The
headroom exists, but these classifiers and features cannot reach it. As section F
requires, nothing is sealed, no calibration outcome is generated, and the 297
hold-out sources stay unread. The record is `artifacts/mpdd_m1_development_result.json`.

## Changes after pre-registration

**Line endings, 2026-11-07, before any development outcome was read.** A checkout at
08:54, under `core.autocrlf=true`, rewrote 125 tracked files from LF to CRLF. Frozen
records hash the bytes on disk, so two VisA v2 tests failed. m1's runner contract had
also bound the CRLF bytes of `restoration_r1.py`. The fix:
- Every recorded hash was matched against each tracked file's LF and CRLF variants.
  Each file was restored to the bytes its records bind: LF for all but two;
  `visa_v4_threshold.py` and `visa_v5_plan.py` back to CRLF, as both seals bound them.
- After that, 432 recorded hashes match the bytes on disk. One does not: m1's own
  `r1_sha256`.
- `.gitattributes` now pins line endings, so a fresh checkout reproduces all 320
  tracked files byte for byte. `configs/mvtec.yaml` is stored with its mixed endings,
  exactly as the m1 contract binds it.
- m1's `r1_sha256` changed from `c74d67bd…` (CRLF) to `0f61b4d3…` (LF). The LF bytes
  are the committed blob and the hash restoration r1's own contract records; no other
  field changed. The record is `artifacts/mpdd_m1_contract_amendment.json`.
- At that point bracket_black's classifier and development outcomes had been written,
  by code identical apart from line endings, and not read. No calibration outcome
  existed and no hold-out image had been opened. bracket_brown's interrupted training
  restarted from the beginning.
