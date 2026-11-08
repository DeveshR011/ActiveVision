# 3CAD g3 exploration code (provenance, report-only)

This is the code that produced the exploration checkpoints g3 binds by hash, and the
development numbers in `docs/superpowers/specs/2026-11-08-cad3-g3-design.md` and
`artifacts/exploration/g3_development_exploration.json`. It is committed as it ran, for
provenance. The frozen runner is `src/activevision/experiments/cad3_g3.py`, which does
not import these scripts.

Run each script from the repository root with `py -3.14 -I scripts/exploration/cad3_g3/<script>.py`.
Every output lands in `outputs/exploration/clean_pilot/`, which is gitignored. None of
these scripts reads the calibration pool or the hold-out.

| script | produced | pools read |
|---|---|---|
| `clean_pilot.py` | `clean_{category}_{128,512}.pt` (the 14 looks), `development_{category}.csv` (classical restorations) | train, val; development |
| `restorer_net.py` | the restorer architecture | none |
| `train_restorer.py` | `restorer_128.pt`, `restorer_512.pt` (L1) | train, val |
| `train_restorer_task.py` | `restorer_task_512.pt` (task v1, copied to `restorer_task1_512.pt`) | train, val |
| `train_restorer_task2.py` | `restorer_task2_512.pt` (task v2; the run stopped at epoch 9 of 16) | train, val |
| `score_learned.py`, `score_task.py` | `development_{learned,task,task2}_{category}.csv`, restorer prices | development |
| `score_ref.py` | reference-matched exposure (explored, not used by g3) | train; development |
| `recogniser_data.py`, `features_v2.py`, `features_v3.py`, `features_v3_data.py` | gate statistics, `dev_features_v{2,3}.csv`, `recogniser_train_features_v{2,3}.csv` | train; development |
| `fast_recogniser.py` | vectorised tree evaluation | none |
| `score_val.py` | `val_{category}.csv`, `val_features_{category}.csv` (the recalibration data) | val |
| `price_features.py`, `price_recogniser.py`, `price_gate.py` | interleaved prices | none |
| `pilot_full*.py`, `pass_probability8.py`, `loco_breakdown8.py`, `rethreshold_bound.py` | development rules, bootstraps, breakdowns | development; val scores |

The design g3 pre-registered is:

```bash
py -3.14 -I scripts/exploration/cad3_g3/pilot_full8.py task2 out.json shift:all:pooled 0.1003 "robusttrim|axis|v2"
```
