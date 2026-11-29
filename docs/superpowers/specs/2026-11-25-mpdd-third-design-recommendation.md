# MPDD: recommendation against a third design

Dated 2026-11-25. A recommendation to the owner, not a design: nothing is pre-registered
and no runner exists. The owner asked to pursue a third MPDD design. This records why none
is drafted.

**Accepted by the owner on 2026-11-29.** No third MPDD design is pre-registered, and MPDD's
calibration and hold-out pools stay unread. MPDD's line closes here.

## Recommendation

Do not pre-register a third MPDD design under `configs/voi_protocol_v5.yaml`. Keep MPDD's
149 calibration and 297 hold-out sources unread.

MPDD's development pool shows no plausible path past the gate. The binding check is
`category_heldout_folds`, which needs a gain of at least 0.01 over STOP in every one of
the six categories. In `bracket_black`, no restoration can produce that gain with MPDD
g5's looks, the strongest built for MPDD so far. The gate also requires restoration, so a
design without it cannot pass.

## Earlier MPDD stops, disclosed

Neither design scored a calibration or hold-out image. MPDD g5's audit did read every
file's header and a 16 × 16 thumbnail, hold-out files included, to find near-copies.

- **m1** (`docs/superpowers/specs/2026-11-07-mpdd-m1-design.md`), `DEVELOPMENT_NO_GO` on
  2026-11-07 (`artifacts/mpdd_m1_development_result.json`).
  - It decided on restoration from five image statistics, before any classification.
  - At the hold-out mix, its gain over the cascade was −0.004 to −0.0004.
  - It passed 0 of 6 category folds at every λ.
  - STOP's look was right on 71.8% of states.
- **MPDD g5** (`docs/superpowers/specs/2026-11-18-mpdd-g5-design.md`),
  `DEVELOPMENT_NO_GO` on 2026-11-18 (`artifacts/mpdd_g5_development_result.json`).
  - It refitted g5's looks, recogniser, shifts and table on MPDD, and kept g5's menu,
    which includes 3CAD's learned restorer.
  - STOP's look was right on 83.5% of states.
  - Out of fold, the policy gained −0.006 over STOP.
  - All six category folds were negative.
  - Five of its nine development rules failed.

Any later MPDD design has to disclose both stops, and this recommendation too. Its
development estimates would come from a third pass over the same 285 development
sources, so they would be optimistic.

## What the gate needs

These rules are frozen and are not reopened here.

- **Restoration.** Three of the eleven checks need it:
  - at least 3% of captures restored;
  - at least 3 restored captures in every category;
  - harm reduction of at least 0.25 against the menu's ungated restorations.

  A policy that never restores scores 0 on all three.
- **Category folds.** A gain of at least 0.01 over STOP in every category fold. The table
  is fitted on the other categories and may not use category identity.
- **Review.** A threshold fitted on calibration must hold selective risk at or below 0.10
  on the hold-out, at a coverage of at least 0.50.

## Evidence

Every number below is report-only. It comes from MPDD g5's validation and development
ledgers (855 development captures from 285 sources), and from m1's pool counts for the
hold-out sizes. No calibration or hold-out row was opened.

The shifts were fitted on the same states they score, so every number favours a design.
Script: `scripts/exploration/mpdd_third/bounds.py`. Record:
`artifacts/exploration/mpdd_third_design_bounds.json`.

### 1. Undoing the degradation is bounded by the clean capture, which adds almost nothing in two categories

Each degraded capture has a clean capture of the same source. A restorer that undoes the
degradation can at best return that clean image, and so the clean capture's call. That
bounds every such restorer on these looks, including an MPDD-trained one, the one lever
MPDD g5 did not try. A restorer could in principle also enhance a clean image; section 3
checks that on g5's menu.

| category | STOP: clean / blur / low light | low-light captures the clean call would fix / break | perfect low-light restorer, task2's price | same, unsharp's price |
|---|---|---|---|---|
| `bracket_black` | 0.842 / 0.842 / 0.842 | 0 / 0 | −0.013 | −0.005 |
| `bracket_brown` | 0.927 / 0.873 / 0.836 | 8 / 3 | +0.017 | +0.026 |
| `bracket_white` | 0.861 / 0.833 / 0.778 | 3 / 0 | +0.015 | +0.023 |
| `connector` | 0.972 / 0.972 / 0.944 | 2 / 1 | −0.004 | +0.005 |
| `metal_plate` | 0.941 / 0.912 / 0.559 | 14 / 1 | +0.114 | +0.123 |
| `tubes` | 0.917 / 0.833 / 0.688 | 12 / 1 | +0.063 | +0.072 |

The two price columns are the expected gain over STOP after the gate, at the frozen cost
weight 0.05.

- **`bracket_black`.** STOP's look called none of the category's 228 development captures
  anomalous, although 12 of its 76 sources are anomalous. Its accuracy is the normal share
  under every condition, so there is nothing for a restorer to fix. Any restoring policy
  loses at least the gate's price there (0.0037).
- **`connector`.** There are 4 anomalous sources in development and 4 in the hold-out. A
  perfect restorer would fix 2 low-light captures and break 1, a net gain of one in 36.
- **Blur.** Restoring blurred captures as well lowers `bracket_black` and `connector`
  further at task2's price, to −0.022 and −0.013.

### 2. On simulated hold-outs, the six folds never all pass

I drew 4,000 hold-outs at MPDD's hold-out sizes per category and label (seed 20261125).
On each, a low-light restorer returned the clean call on a fraction f of the captures it
could change.

| restorer | overall gain ≥ 0.01 | all six folds ≥ 0.01 | `bracket_black` | `connector` | `bracket_white` |
|---|---|---|---|---|---|
| f = 1, task2's price | 99.8% | 0% | 0% | 14.0% | 59.9% |
| f = 0.75, task2's price | 90.6% | 0% | 0% | 7.8% | 41.0% |
| f = 0.5, task2's price | 30.6% | 0% | 0% | 2.5% | 19.5% |
| f = 1, unsharp's price | 100% | 0% | 0% | 37.9% | 82.5% |

A restorer that matched the clean capture every time would clear the overall bar but
never the folds. At task2's price, the expected overall gain is 0.0063 at f = 0.5 and
0.0159 at f = 0.75, so even the overall bar needs f of about 0.6. MPDD g5's
menu reached nothing like that: under low light its best restoration scored 0.779,
against STOP's 0.786.

### 3. Even the most favourable table on g5's menu stays below 0.01 in two categories

For this bound, the table was allowed per category and per true condition, which the
protocol forbids. Each cell was chosen on the same captures it was scored on. Even so,
two categories stay under the bar after the gate:

| category | `bracket_black` | `bracket_white` | `connector` | `metal_plate` | `bracket_brown` | `tubes` |
|---|---|---|---|---|---|---|
| ceiling | 0.0046 | 0.0047 | 0.0134 | 0.0213 | 0.0227 | 0.0466 |

`bracket_black`'s 0.0046 does not come from restoration. It comes from a 512 px second
look at every clean capture, which is right on 0.868 of them, against 0.842. At 1.09
units a capture, that look costs more than it adds anywhere else. The hindsight oracle is
0.095, chosen capture by capture, but no table that sees only the condition and the first
look's confidence comes near it.

### 4. The review step is marginal even in the best case

The protocol's exact review threshold was fitted on one half of the development sources
and scored on the other, both ways round (δ 0.05, target 0.10):

- For STOP's look, neither half supported a threshold.
- If every capture behaved like its clean one:
  - one half held risk at 0.044, at 0.75 coverage;
  - the other went to 0.12, above the 0.10 limit.

The hold-out's threshold would be fitted on 149 calibration sources. That is between the
two halves' 121 and 164.

## What a passing design would need, and why it is not on offer

A design would need looks that see defects in `bracket_black` and still leave
restorable degradation in all six categories, including `connector` with its 4 anomalous
hold-out sources.

That is a classifier project, not a policy design. MPDD has 12 anomalous `bracket_black`
training sources plus synthetic positives, and its development pool has already been
explored twice. Relaxing the gate's folds or its restoration checks now would be shaped by
these results.

## What this leaves

- MPDD's calibration (149 sources) and hold-out (297) stay unread. They remain available
  to a design whose development record shows headroom above 0.01 in every category. None
  on record does.
- This recommendation spends nothing. It fits nothing that is kept, and it changes no
  record that a seal or plan binds.
