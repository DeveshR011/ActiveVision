# VisA joint policy v3: three-seed classifier ensemble

Pre-registered 2026-11-06, before any v3 classifier is trained and before any fresh
outcome exists. The project owner chose this route after the re-split v2 selection
ended `DEVELOPMENT_NO_GO`.

## Purpose

v3 asks one question: **with less prediction instability in the classifiers, can the
unchanged v2 method freeze a policy that a fresh population can certify?**

Everything except the classifiers stays fixed. Selection still reads only the 540
development sources. The 1,512 fresh sources and the 120 confirmation sources stay
unread until a policy is frozen and the owner authorizes collection.

## Diagnosis from development data

This diagnosis used only the development ledgers of `outputs/visa_experiment_v1` and
`outputs/visa_experiment_v2`, with out-of-fold predictions for the cell frozen in
`outputs/visa_joint_v2_1` (margin 0.05, cap 0.05, penalty 0, all actions).

| active harm | v1 classifiers | re-split classifiers |
|---|---|---|
| normal sources | 2.9% | 3.5% |
| anomalous sources | 7.6% | 15.3% |
| CROP actions | 5.0% | 9.4% |
| SET_RESOLUTION actions | 4.1% | 4.4% |

The extra harm sits almost entirely on anomalous sources and crops. That matches
classifiers that flip a correct anomaly call when the view changes. The re-split
classifiers trained on 31 anomalies per category instead of 40, from one seed.

## Design

### A. Classifier ensemble

| item | value |
|---|---|
| members per category | seeds 0, 1 and 2 |
| seed 0 | the existing re-split checkpoint, copied and re-receipted, not retrained |
| seeds 1 and 2 | trained exactly as seed 0: same splits, config, epochs, loaders and class weights; only the seed changes |
| combination | mean of the members' temperature-calibrated probabilities |
| ensemble rule | one temperature and threshold per severity, fitted on classifier validation only |
| embedding | mean of the members' embeddings |

Each member keeps its own per-severity temperature, fitted on classifier validation.
No development, fresh or confirmation outcome is used to fit or weight members.

### B. Unchanged

- The plan's splits: identical to the re-split plan, which stays the parent.
- The VOI method: `voi_joint_v2 fit-freeze` with `configs/voi_joint_v2.json`
  byte-identical, including the grid, `N_plan = 1500`, `P ≥ 0.80`, the guard
  `≥ 0.60` and certificate A.
- Fresh certification: `voi_joint_v2_certify`, applied once.

### C. One population, one collection

The 1,512 fresh sources are shared with the re-split plan. A collection for either
plan reserves the population in the re-split directory first, so the other plan can
never also call it fresh.

## Decision rule

| selection result | next step |
|---|---|
| `DEVELOPMENT_NO_GO` | VisA stops. v3 is the last design on these 540 development sources. |
| `DEVELOPMENT_POLICY_FROZEN` | Report it, then ask the owner before the one-shot fresh collection. |

## Known limits

- This is the third design selected on the same 540 development sources. The guard and
  pass probabilities reuse them, so a v3 freeze is more optimistic than a first try.
  That lowers the chance of passing, but not the validity of a fresh certificate.
- Seeds differ only in initialization and data order. They share training data, so the
  ensemble reduces variance, not the shortage of anomalies.
- A pass would certify the ensemble policy on held-out VisA images, not transfer to
  other datasets.

## Commands

```powershell
py -3.14 -m activevision.experiments.visa_ensemble prepare
py -3.14 -m activevision.experiments.visa_ensemble run --authorize-training
py -3.14 -m activevision.experiments.voi_joint_v2 fit-freeze `
  --plan outputs/visa_experiment_v3/plan.json `
  --output outputs/visa_joint_v3 --authorize-training
```

## Selection outcome (2026-11-06)

Run from clean commit `6dfd3d7`: 540 development sources, 32,400 outcome rows.
**Result: `DEVELOPMENT_POLICY_FROZEN`** in `outputs/visa_joint_v3`, model sha256
`264b1441…b7f4b`. No fresh or confirmation outcome was read.

| chosen cell | value |
|---|---|
| margin, harm cap, penalty, actions | 0, 0.05, 0, all |
| action rate | 34.3% of states (351 of 540 sources act) |
| gain over STOP | 0.026 |
| active harm | 2.5% (same cell on the re-split ledger: 7.5%) |
| policy source mean harm | 0.009 |
| development pass probability at `N_plan` | 1.00 (in-sample, optimistic) |
| development certificate on 540 sources | not passed: active-harm bound 0.0032 > 0, gain 0.026 |

The guard passed narrowly: mean held-out pass probability 0.619 against 0.60, with
folds at 1.00, 0.45, 0.14, 1.00 and 0.51. Four of five folds chose the final cell.
The in-sample 1.00 and the weak folds disagree, so the fresh certificate is a real
test, not a formality.

## Fresh certification (2026-11-06)

The owner approved the one-shot collection. Run from clean commit `d1391a6`, it wrote
36 blocks of 2,520 rows for the 1,512 fresh sources, reserved in
`outputs/visa_experiment_v2`. Certificate A was applied once, with no refit.
**Result: `CALIBRATION_PASS`** in `outputs/visa_joint_v3_certified`.

| measure | fresh | limit | development |
|---|---|---|---|
| sources | 1,512 | ≥ 1,500 | 540 |
| action rate | 32.4% (968 sources act) | > 0 | 34.3% |
| gain over STOP | 0.024 | ≥ 0.01 | 0.026 |
| active harm | 2.9% | — | 2.5% |
| excess active-harm EB upper bound | −0.011 | ≤ 0 | +0.003 |
| excess active-harm KL upper bound (reported) | −0.002 | — | +0.011 |
| policy-harm upper bound | 0.021 | ≤ 0.10 | 0.035 |

Fresh results sit close to development, so the narrow guard did not turn into a
large optimism gap. A pass certifies this ensemble policy on held-out VisA sources
only. The sealed confirmation still needs development-tuned baselines and the
confirmation adapter. PPO and deployment stay separately gated.
