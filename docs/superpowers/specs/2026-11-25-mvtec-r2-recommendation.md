# MVTec r2: a recommendation not to spend r1's hold-out

**Accepted by the owner on 2026-11-29** (section 6). Written 2026-11-25. Nothing was fitted. No
calibration or hold-out image, ledger, manifest or label was opened. The only data read
is r1's development ledger, which r1 scored on 2026-11-07.

The question was whether any design deserves the one-shot read of MVTec r1's 300 unread
hold-out sources under the frozen v5 gate's eleven checks. This note answers no, and
recommends keeping them unread. Section 5 says what evidence would change that.

## 1. Stops to disclose

| attempt | outcome |
|---|---|
| MVTec r1 (`2026-11-06-mvtec-restoration-r1-design.md`) | `DEVELOPMENT_NO_GO` on these ten categories. Gain at the hold-out mix peaked at 0.008, against the pre-registered 0.015. Harm reduction reached 0.60. |
| MPDD m1 | `DEVELOPMENT_NO_GO`. Restore-first gating; gain over the cascade −0.0004 at best. |
| MPDD g5 (`2026-11-18-mpdd-g5-design.md`, branch `claude/peaceful-stonebraker-a8058d`) | `DEVELOPMENT_NO_GO`. 3CAD g5's design, refitted on MPDD, failed 5 of 9 development rules. No restoration beat STOP's 128 px look under low light. |
| 3CAD g5 | Passed all eleven checks on the 3CAD hold-out. The claim stops at 3CAD. |

m1's pre-registration had already explored restore-first gating on this same
development pool (`artifacts/exploration/restore_first_r1_development.json`). This note
was written knowing that result.

## 2. Pools on r1's ten categories

Checked from r1's plan structure and record files. The plan's hold-out entries were not
opened.

| pool | sources | status |
|---|---|---|
| development: expanded calibration v1's calibration pool | 600 (400 normal, 200 anomalous) | **Read.** Scored for inspection by the expanded seed-0 classifiers, used by the expanded VOI v5 fit, scored for restoration by r1 (6,600 states), and explored by m1's draft and this note. |
| classifier training and validation | 2,700 (2,167 and 533) | **Read.** Trained r1's ten classifiers. |
| hold-out, from the old training and validation pool | 300 (220 normal, 80 anomalous; 22 and 8 per category) | **Unread.** Never scored. There is no r1 seal, `outputs/restoration_r1_confirmation/` or `artifacts/restoration_attempts_r1/`. |
| calibration | **none** | r1's plan has no calibration pool. Its ten categories' 3,600 images are all in the three pools above. |

"Unread" carries two qualifications:
- **Hashing.** r1's `prepare` hashed every hold-out file and wrote its manifest and
  labels.
- **Training.** The expanded seed-0 classifiers trained on these 300 sources
  (`prior_role: expanded_v1_classifier_train_or_val` in r1's record). r1 retrained its
  own classifiers without them.

## 3. The bar: the frozen v5 gate, unchanged

The eleven checks of `configs/voi_protocol_v5.yaml`:

| group | check | required |
|---|---|---|
| inspection | gain over STOP | ≥ 0.01 |
| | gain over a tuned cascade | ≥ 0.005 |
| | harmful-action rate | ≤ 0.10 |
| | confirmation sources | ≥ 250 |
| research | restoration harm reduction | ≥ 0.25 |
| | share of states restored | ≥ 0.03 |
| | restorations per category | ≥ 3 |
| | sequential headroom | ≥ 0.02 |
| | gain over STOP in every category-held-out fold | each ≥ 0.01 |
| deployment | selective risk | ≤ 0.10 |
| | coverage | ≥ 0.50 |

On this hold-out, each category fold rests on 30 sources: 330 states under r1's eleven
conditions, or 150 under g4's clean, blur and low-light states at r1's severities.

## 4. What development says (report-only)

Record: `artifacts/exploration/mvtec_r2_development_bounds.json`, made by
`scripts/exploration/mvtec_r2/development_bounds.py` from r1's development ledger. The
script checks the ledger's sha256 against r1's record.

Prices are restore-first: a classical restoration costs 0.1568, with no second pass.
Each policy is shown with no gate price and with 3CAD's recogniser price, 0.074. The
forecast resamples development sources at the hold-out's composition (22 normal and
8 anomalous per category, 4,000 draws). It treats development estimates as the truth,
so it flatters every design.

### 4.1 Deployment is out of reach with r1's looks

r1's looks find 43.5% of anomalous states. Their confident errors are missed defects.
Among the 10% of states where STOP is most confident, 12% are wrong, and all 79 of those
errors are anomalous parts called normal.

| look (r1's eleven conditions, in sample) | best coverage with point risk ≤ 0.10 | required coverage |
|---|---|---|
| STOP | 0.068 | ≥ 0.50 |
| restore-first gate, λ = 1, out of fold | 0.142 | ≥ 0.50 |
| restore-first gate, λ = 3, out of fold | 0.123 | ≥ 0.50 |

These ceilings choose the threshold on the states they score, and still reach a third
of the required coverage at best. g2's half-split check, with the exact bound at target
0.10, supports no threshold in at least one half for every policy above. Under g4's
three axes the ceilings are lower: 0.018 for STOP and 0.131 for the gate.

### 4.2 The category folds cannot all pass

Gain over STOP per held-out category, under r1's eleven conditions, at 3CAD's gate price:

| policy | folds ≥ 0.01 on development | weakest fold | P(all ten ≥ 0.01) at the hold-out's size |
|---|---|---|---|
| restore-first gate, λ = 1, fitted on the other nine | 0 of 10 | −0.062 (bottle) | 0.000 |
| restore-first gate, λ = 3 | 0 of 10 | −0.116 (bottle) | 0.000 |
| per-axis table with a perfect recogniser, fitted on the other nine | 4 of 10 | −0.020 (bottle) | 0.000 |
| each category's own best action per axis, in sample (no policy may use this) | 8 of 10 | 0.005 (transistor), 0.006 (grid) | 0.050 |

The last row is a ceiling for any per-axis restore-first table. It knows the category,
picks on the states it scores, and still leaves two categories under 0.01. With no gate
price, the same ceiling reaches P = 0.14. Under g4's three axes it falls to 0.008 to
0.036.

The gate does not transfer between categories. Its image statistics (luminance,
sharpness, noise, blockiness) differ more between categories than between conditions.
Fitted on nine categories, it misjudges the tenth. The hindsight oracle per category is
0.08 to 0.24, so the room exists. As on MPDD, the available features cannot locate it.

### 4.3 What does pass

The pooled checks pass on development. The restore-first gate at λ = 1, out of fold:
- gain over STOP 0.013 at the hold-out mix (0.016 with no gate price);
- harm 2.6%, harm reduction 0.56, 59% of states restored;
- sequential headroom 0.12.

r1's ledger has no second look that does not restore, so the tuned cascade is STOP
itself, and the gain over the cascade equals the gain over STOP. These are r1's
restoration checks. They are not the eleven.

## 5. Why no other design is recommended either

A design with new looks would refit 3CAD g5's design on these categories: clean-trained
128 and 512 px looks, a recogniser and a per-axis table. It was considered and is not
recommended:

1. **The folds stay small.** Thirty sources per fold leave a source-bootstrap standard
   deviation of 0.007 to 0.021 per fold for the in-sample ceiling under r1's eleven
   conditions, and up to 0.032 under g4's three axes. For all ten folds to pass with
   probability 0.8, each must pass with probability about 0.98. That needs a true gain
   of roughly 0.01 plus two standard deviations in every category: about 0.025 to 0.05,
   or up to 0.075 under g4's axes. 3CAD g5's hold-out folds were 0.014 to 0.051, from
   150 sources per fold.
2. **The recipe has already failed once off 3CAD.** On MPDD, g5's design stopped in
   development with stronger looks than m1's. MVTec's classifiers are supervised on
   CutPaste positives and real anomalies, as MPDD's were. No evidence on these
   categories says the looks would be strong enough.
3. **There is no calibration pool.** The review threshold and the screen would be fitted
   on the development pool the policy is fitted on, which r1, m1's draft and this note
   have explored. The one hold-out read would be the first and only check of the
   deployment rows. In g5 those rows had the least margin.
4. **The protocol excludes MVTec as confirmation data.** `voi_protocol_v5.yaml` lists
   `mvtec_ad` under `confirmation.forbidden_dataset_ids`, and
   `decision/confirmation.validate_confirmation_manifest` refuses such a manifest. The
   VOI method was developed on MVTec, and its frozen MVTec test was exposed. r1
   pre-registered its MVTec hold-out with the claim limited to restoration, under its
   own checks. An eleven-check claim on MVTec would need the owner to set that frozen
   line aside. That would be a protocol change made after results are known.

**What would reopen the question.** Two things, both shown on data already read, before
any pre-registration:
- looks on these ten categories whose most confident half is at least 90% right;
- leave-one-category-out gains near 0.05 in every category.

New looks would train on r1's classifier pool and score on development. That reads no
unread pool, but it is a fit, and it needs the owner's approval of its own.

**A narrower option, not drafted.** r1's own restoration-only checks are not the v5
gate. They ask for gain over STOP ≥ 0.01, harm ≤ 0.10, harm reduction ≥ 0.25 and enough
restorations. On development at the hold-out's size, the restore-first gate at λ = 1
passes gain and harm reduction together in 0.89 of draws with no gate price, and 0.69
at 3CAD's. Two cautions apply:
- **Selection.** That form was chosen after r1 stopped, on the pool m1's draft had
  already explored.
- **Scope.** A pass would support a restoration claim on these ten categories, not the
  eleven checks that REPORT.md section 7 asks for.

## 6. The owner's decisions

1. **Keep r1's 300 hold-out sources unread, and pre-register no eleven-check design on
   them now.** Alternative: ask for a full g5-style pre-registration anyway, accepting
   that the folds and deployment rows are the binding risks and that the protocol's
   MVTec line would have to be set aside.
2. **Whether to authorize the development-only look probe of section 5.** It trains new
   looks and reads only pools already read. Alternative: leave MVTec as it is.
3. **Whether to have the restoration-only option drafted.** It would be scoped as r1 was.
   Alternative: do not draft it.

**Decided 2026-11-29.** The owner asked for the recommended answers, keeping the
project's scope as it is:
1. **Kept unread.** r1's 300 hold-out sources are not spent, and no eleven-check design
   is pre-registered on them.
2. **No look probe.** It would train new looks, which is new work for a claim the
   folds already rule out.
3. **No restoration-only draft.**

MVTec's line closes here.
