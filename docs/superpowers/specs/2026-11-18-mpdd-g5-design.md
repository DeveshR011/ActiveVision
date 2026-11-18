# MPDD g5: 3CAD g5's confirmed design, refitted on MPDD

**Pre-registered 2026-11-18,** after the owner approved the draft as written, including
all eleven decisions. That was before an MPDD g5 runner existed, before anything was
computed under this design, and before any MPDD calibration or hold-out file was opened,
loaded or counted for it. Later changes go in a dated "Changes after pre-registration"
section.

The draft was written on 2026-11-18 and revised the same day, before approval, to
remove the first version's blocker and to cut the ways MPDD's small pools could stop a
sound design on noise.

3CAD g5 (`2026-11-09-cad3-g5-design.md`) passed all eleven checks of the frozen v5 gate
on its one hold-out read, and its claim stops at 3CAD. This draft asks whether the same
design passes the same gate on MPDD's hold-out, which no design has read. Every part g5
fitted to 3CAD is refitted on MPDD by g5's rules, and nothing is tuned on MPDD outcomes.
`REPORT.md` section 7 lists this as a remaining candidate.

## What has already been read on MPDD

Checked on 2026-11-18 from records and output file names only. m1's plan, hold-out
manifest, labels and record were not opened.

| pool (m1's plan) | sources | status |
|---|---|---|
| hold-out | 297 (213 normal, 84 anomalous) | **Unread.** No image decoded or scored. |
| calibration | 149 (106, 43) | **Unread.** No calibration outcome exists. |
| development | 285 (213, 72) | **Read.** m1 scored all 3,135 states (11 conditions) with its own classifiers, and `artifacts/exploration/gate_bottlenecks.json` and g1's bottleneck table used those outcomes. |
| classifier train and validation | 615 (532, 83) | **Read.** m1 trained its six classifiers on them and made CutPaste positives from the training normals. |

"Unread" needs one qualification, stated plainly:
- **m1's `prepare` (2026-11-07) read the bytes of every MPDD file,** the calibration and
  hold-out pools included, to hash them. It assigned pools by hash rank and folder
  name, and wrote the hold-out's manifest, labels and per-category counts. The
  hold-out's membership and labels are therefore on disk. No calibration or hold-out
  image has been decoded, and no classifier has scored one.
- `artifacts/mpdd_m1_development_result.json` records `calibration_outcomes_generated`,
  `holdout_outcomes_generated`, `sealed` and `confirmation_evaluated` all false.
- `outputs/mpdd_m1/` holds development blocks and a development ledger, and no
  calibration file. There is no `outputs/mpdd_m1_seal.json`, no
  `outputs/mpdd_m1_confirmation/` and no `artifacts/mpdd_attempts_m1/`.
- No commit after m1's `DEVELOPMENT_NO_GO` changes an MPDD file. Later commits only
  describe m1 in write-ups.

m1's development outcomes are known (`2026-11-07-mpdd-m1-design.md`): its 64 px STOP
look was right on 71.8% of states and found 40.7% of anomalies. This draft was written
knowing them.

## What this can and cannot establish

- **Can.** Whether g5's design carries to a second dataset. On MPDD's hold-out, under
  g5's population (each source clean, under low light and under blur, severities 3 to 5
  by hash), the frozen `voi_protocol_v5.yaml` gate measures all eleven checks. A pass
  would be the first evidence for g5's design outside 3CAD, and the first sealed MPDD
  result on any check.
- **Cannot.**
  - **It does not test g5's fitted policy.** The looks, recalibration, recogniser,
    table, cascade and review threshold are all refitted. What carries over is the
    design: the menu, the policy rule, the fusion parameters, the prices, the pooled
    margins and, under decision 5, the `task2` restorer itself.
  - **Scope.** It says nothing about real degradation, about noise, JPEG, downsampling
    or severities 1 and 2, about other datasets, or about categories outside MPDD's
    six. It does not start PPO.
  - **3CAD.** g5's 3CAD result stands either way. A NO_GO would say the design does
    not carry to MPDD with these looks, nothing more.
  - **Size.** 297 hold-out sources, and each category fold rests on 36 to 78 of them
    (section C). Intervals will be wide.
  - **No guarantee.** No honest design can be made sure to pass. This draft removes
    avoidable stops, meaning rules that would end the design on noise rather than on
    evidence. It takes no leeway from the gate (next section).
- **Selection and optimism.**
  - **Lighter than g5's.** No design has been explored on MPDD under this design, and
    no parameter is chosen on MPDD outcomes. Development was scored once, by m1, with
    other classifiers. Calibration and hold-out were never scored.
  - **Not none.** The choice to try MPDD was made knowing m1's development results and
    g5's 3CAD pass. The departures below were chosen from pool sizes, m1's design and
    arithmetic, not from any MPDD outcome.
  - **Fixed values from 3CAD.** The fusion weight, κ and the trimmed-mean rule were
    chosen on 3CAD's development pool. On MPDD they are untuned, which errs towards
    pessimism.

**Main risks, and what the draft does about each:**

| risk | evidence | what the draft does | what remains |
|---|---|---|---|
| weak looks | m1's look found 40.7% of anomalies; among its 50% most confident first looks, 27% were wrong (g1's bottleneck table). The classifier pool has 66 real training anomalies, 2 for `connector`. | m1's CutPaste top-up to 60 positives per category; the last of 30 epochs instead of selection by AUROC on 2 to 4 anomalies (section D) | The looks may still be weak. The development rules will show it before calibration is read. |
| thin recalibration | 2 to 4 anomalous validation sources per category | shifts cross-fitted on validation and development: 6 to 22 anomalous sources per category (section D) | `connector` rests on 6. |
| small category folds | 36 to 78 hold-out sources per fold, against 150 on 3CAD. Scaling g4's per-category spread (0.011 to 0.015 at 150 sources) by √(150 / n) gives about 0.015 to 0.03. | Per-category stop rules before the hold-out fail only on clear evidence (sections E and F). A joint forecast is shown to the owner before confirmation. | The hold-out folds stay small. A fold needs a true gain near 0.05 to pass reliably. |
| review threshold | 447 calibration states. At g5's target 0.085 the exact bound allows at most 5.3% to 5.8% observed error. | the protocol's own target 0.10, as m1 registered for MPDD: up to 6.5% to 7.0% (section F) | a thinner margin under the hold-out's 0.10 ceiling than g5 had |
| screen source count | g5's screen requires 250 sources; calibration has 149. | The count is left out of the screen and checked on the hold-out (297). | none |
| `task2` on MPDD | trained on 3CAD only | The table may pick another restoration, or none, for low light, and fusion limits harm. | Low light may gain less than on 3CAD. |
| no chance estimate | no exploration under this design | report-only development bootstrap before calibration, and a calibration forecast before confirmation | The owner's decision to confirm rests on them. |

## What differs from g5, and why

| item | g5 on 3CAD | MPDD g5 | why |
|---|---|---|---|
| look training | best epoch by clean validation AUROC | the last of 30 epochs; temperature and threshold still on clean validation | AUROC on 2 to 4 anomalous validation sources cannot rank epochs |
| training positives | real anomalies only | real anomalies plus m1's CutPaste positives, to 60 per category | 2 to 17 real training anomalies per category |
| look and fusion shifts | fitted on validation | cross-fitted on validation and development | 2 to 4 anomalous validation sources per category |
| recogniser and gate price | g4's, 0.074 | retrained on MPDD's training pool, priced before scoring | different images and lighting; the tree count may change |
| mix | one third, 3CAD's hold-out mix | 0.283, MPDD's hold-out mix, as m1 used | the same rule on MPDD's numbers |
| review target | 0.085 | 0.10, the protocol's and m1's | at 447 states the exact bound already carries about 0.03 of margin |
| per-category stop rules before the hold-out | point estimates | fail only when a one-sided 95% source-bootstrap upper bound is below the bar | 18 to 78 sources per category |
| screen | nine checks, including 250 sources | eight checks, without the source count | 149 calibration sources |
| audit | g1's, before g1's pools were fixed | sizes and near-copies of MPDD files, before scoring | m1 did not check them |

**Not changed, on purpose:**
- the gate's eleven checks and their thresholds;
- the population rule, the menu, w = 0.7, κ = 0.7, the prices that depend on input size
  only, and the table rule;
- the pooled development margins;
- the one-shot hold-out rule.

**No leeway is taken from the gate.** Loosening a threshold, choosing an option after
reading a calibration or hold-out outcome, or reading the hold-out twice would each void
the result. Nothing in this draft does any of them.

## A. What carries over from g5, unchanged

- **Population rule.** Every source appears clean, under low light and under blur, each
  fault at g4's hashed severity:

  `v_a(s) = (3, 4, 5)[int(sha256("g4:severity:" + a + ":" + source_sha256).hexdigest(), 16) % 3]`

  Images are degraded by g1's `degraded` with g1's seeds, on a 512 × 512 source made
  by area interpolation. The draws depend only on each source's hash, so they are fixed
  before any outcome exists.
- **Look architecture.** One ImageNet-pretrained ResNet-18 per category and size (128
  and 512 px), trained on clean images with random flips only (`configs/mvtec.yaml`,
  30 epochs, AdamW, learning rate 1e-3, weight decay 1e-4, seed 0, inverse-frequency
  class weights), with a temperature and threshold fitted on clean validation. The
  first look is the 128 px view. The second look is the 512 px capture in mode `none`
  or `same`.
- **Menu.** None, the four classical restorations and `task2_fused`, with g5's fusion:
  w = 0.7, κ = 0.7, and one extra 128 px pass priced at one unit when the restored look
  is unsure.
- **Policy rule.** g3's per-axis table: restoration, second-look mode and τ from {0.5,
  0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0}, each entry by the trimmed mean over training
  categories (highest dropped), ties to the earlier candidate, unseen keys to STOP's
  action. The policy never sees category or severity.
- **Baselines and oracle.** The cascade never restores, pays no gate price, and its τ
  maximises development utility. The best fixed policy (report-only) and the hindsight
  oracle are g5's, with the extra pass charged.
- **Recalibration procedure.** g3's `fit_shift`: one logit shift per category, look
  size and restoration, STOP's look included, plus g5's per-category fusion shift. Only
  the states it is fitted on change (section D).
- **Gate.** g3's eight statistics (`features_v3`), the three-class recogniser's
  hyperparameters (`HistGradientBoostingClassifier(max_iter=300, max_depth=6,
  random_state=0)`) and the vectorised tree walk, which must match sklearn on every
  state or the stage stops. The gate is charged on every state.
- **Prices.** The unit (one 128 px ResNet-18 pass, batch 1, RTX 4050), the cost weight
  0.05 and every frozen price that depends only on input size: classical restoration
  at 128 px (g1's `costs.json`) and 512 px (g3's), `task2` at 0.562 (g3's), and the
  512 px second look at 1.088 (g2's). Bound by hash.
- **Pooled development margins, the calibration stop rule, the seal and the one-shot
  rule,** as in sections E, F and H.

## B. What is refitted on MPDD, and on which pool

| object | in g5 on 3CAD | in MPDD g5 | fitted on |
|---|---|---|---|
| looks | 14 checkpoints | 12: six categories × 128 and 512 px | m1's classifier training pool, clean, plus m1's CutPaste positives. Temperature and threshold on m1's classifier validation pool. |
| recogniser | g4's, from 3CAD's training-pool table | retrained by g4's recipe | m1's classifier training pool: each source clean and under low light and blur at 3, 4 and 5 with fresh seeds, 493 × 7 = 3,451 states |
| gate price | 0.074 | measured once by g3's interleaved method | random input, before any MPDD image is scored under this design |
| look shifts and fusion shifts | 3CAD validation | cross-fitted (section D) | m1's classifier validation pool and MPDD development, three states per source, weighted to 0.283 |
| table, cascade τ, best fixed, six category-fold policies | 3CAD development | same rules | MPDD development, 855 states |
| review threshold | 0.16 on 3CAD calibration | target 0.10 (section F) | MPDD calibration, 447 states |

**The gate price is measured before scoring.** On 3CAD it was measured after
development outcomes existed. Here it is frozen first.

**`task2` is not refitted** under decision 5. It stays 3CAD's checkpoint
`outputs/exploration/clean_pilot/restorer_task2_512.pt`, bound by hash, trained on
3CAD's seven training pools and never on MPDD.

## C. Population and pools

MPDD g5 binds m1's frozen plan (`outputs/mpdd_m1/plan.json`, sha256 `940d2a10…`) by
hash and uses its pools unchanged, including m1's split of the classifier pool into
training and validation. Re-splitting is not an option: it would move images m1 already
scored into the calibration or hold-out pools.

**Per-category sizes.** These are not read from m1's plan. They are derived from MPDD's
published per-category counts (Jezek et al., ICUMT 2021) and m1's share rule
(`floor(share × n + 0.5)`; validation is `max(2, rest // 5)`), and they reproduce every
total in m1's design. The runner checks them against m1's plan.

| category | hold-out N / A | calibration N / A | development N / A | validation N / A | training N / A |
|---|---|---|---|---|---|
| bracket_black | 64 / 14 | 32 / 7 | 64 / 12 | 32 / 2 | 129 / 12 |
| bracket_brown | 42 / 15 | 21 / 8 | 42 / 13 | 21 / 3 | 85 / 12 |
| bracket_white | 28 / 9 | 14 / 5 | 28 / 8 | 14 / 2 | 56 / 6 |
| connector | 32 / 4 | 16 / 2 | 32 / 4 | 15 / 2 | 63 / 2 |
| metal_plate | 16 / 21 | 8 / 11 | 16 / 18 | 8 / 4 | 32 / 17 |
| tubes | 31 / 21 | 15 / 10 | 31 / 17 | 15 / 4 | 62 / 17 |
| **total** | **297** | **149** | **285** | **122** | **493** |

With three states per source, the hold-out gives 891 states, calibration 447 and
development 855. The anomalous share differs by pool and category: 28.3% of the
hold-out overall, 11% of `connector`'s hold-out and 57% of `metal_plate`'s.

**Mix.** Wherever g5 weighted states to one third anomalous, which was 3CAD's hold-out
mix, MPDD g5 weights them to MPDD's hold-out mix, 84 / 297 = 0.283, as m1 did. That
covers the look and fusion shifts and the development rule on the gain over the
cascade. Harm stays reweighted to one half.

**Audit before scoring (decision 3).** m1 rejected byte-identical copies but did not
check image sizes or near-copies, which g1's audit found to carry labels on 3CAD.
Before any image is scored under this design, the runner reads every MPDD file's size,
content hash, 16 × 16 difference hash and folder name, scores nothing, and records them
in `outputs/mpdd_g5/audit.json`. This reads the calibration and hold-out files' headers
and 16 × 16 thumbnails. The rules:
- **Size.** If any file is smaller than 512 px on a side, the stage stops, because g1's
  rule never enlarges a source. If a category's normal and anomalous files differ in
  size, only that category's most common size is kept, by g1's rule, in every pool.
- **Near-copies** are recorded, not excluded.
- **Stop.** If exclusions leave fewer than 250 hold-out sources, MPDD g5 ends
  `AUDIT_NO_GO` before anything is scored.

## D. Looks, recalibration and the restorer on MPDD

**Looks.**
- **Training data.** Each category's two looks train on m1's classifier training pool,
  clean only. Real anomalies are scarce: 2 (`connector`) to 17 per category. m1's
  CutPaste top-up brings each category to 60 training positives. It reuses the
  synthetic positives m1 already made from training normals, bound by the hashes m1's
  classifier records hold. CutPaste adds no degradation, so the looks stay
  clean-trained in g3's sense.
- **No epoch selection.** g3 kept the epoch with the best clean validation AUROC. With
  2 to 4 anomalous validation sources per category that ranking is mostly noise, so
  every look trains for the configured 30 epochs and keeps the last. The trainer
  (`models/classifier.py`, unchanged) is called without a validation loader, which
  keeps the final weights. The temperature and threshold are then fitted on clean
  validation, as in g3.
- **Who trains them.** On 3CAD the looks came from an exploration script
  (`scripts/exploration/cad3_g3/clean_pilot.py`) and were bound afterwards. Here the
  frozen runner trains them with that script's code, before development is scored, and
  binds the checkpoints by hash. GPU training is not bit-for-bit reproducible, so the
  seal relies on the hashes, not the code.

**Recalibration, cross-fitted.** g5 fitted each shift on validation alone, which on
MPDD means 2 to 4 anomalous sources per category. MPDD g5 fits the same shifts on
validation and development together, without ever scoring a state with a shift fitted
on that state:
1. **Folds.** The same `GroupKFold(5)` by source over the development sources that the
   out-of-fold rules use.
2. **Out-of-fold metrics.** For each fold k, every look shift and fusion shift is fitted
   on the validation states and the development states outside fold k. The table and
   the cascade are fitted on development outside fold k with those shifts, and fold k
   is scored with them.
3. **Category folds.** Each development state is recalibrated with the shifts of its
   own fold k, which never saw it. The leave-one-category-out tables are fitted and
   scored on that ledger. Shifts are per category, so a held-out category's states
   never touch the shifts of the categories its table is fitted on.
4. **Final objects.** The shifts are fitted on validation and all of development. The
   table, the cascade and the six fold policies are fitted on all of development with
   those shifts, and calibration and the hold-out are scored with them.

For the final fit, the anomalous sources behind each category's shifts become 14, 16,
10, 6, 22 and 21 (bracket_black to tubes), against 2 to 4. Within each fold, about four
fifths of the development share is used.

**`task2`.** 3CAD's checkpoint, unchanged (decision 5). On MPDD it is a transferred
restorer: its task loss was taken against 3CAD's looks. The table can still pick
another restoration, or none, for low light.

## E. Development rules: g1's margins

As in g5: out-of-fold `GroupKFold(5)` by source over the 285 development sources, each
category fold fitted on the other five categories and scored on the sixth, and one
design with no grid. If any rule fails, MPDD g5 ends `DEVELOPMENT_NO_GO`, nothing is
sealed, and calibration and the hold-out stay unread.

| rule | required |
|---|---|
| harm, reweighted to 50% anomalous | ≤ 0.05 |
| gain over the cascade, reweighted to the hold-out mix (0.283) | ≥ 0.015 |
| restoration rate | ≥ 5% of states |
| restorations fix more than they break, with positive net utility | required |
| restoration harm reduction | ≥ 0.25 |
| restored states in every category | ≥ 10 |
| sequential headroom | ≥ 0.03 |
| leave-one-category-out gain over STOP, all six | fails only if the upper bound is below 0.015 (below) |
| deployment feasibility, both halves (`cad3_g2:half:` hash split, target 0.10) | coverage ≥ 0.55, selective risk ≤ 0.09 |

**Per-category rule.** Each category fold rests on 34 to 76 development sources. At
that size a point estimate has a standard deviation of about 0.02 to 0.03 (g4's spread,
scaled), so a fixed 0.015 bar would stop sound designs on noise. A fold therefore fails only when its one-sided 95%
upper bound is below 0.015. The bound comes from 2,000 source-bootstrap draws (seed
20261118), resampling the category's normal and anomalous sources separately. Point
estimates are recorded beside it.

**Deployment feasibility** fits at the protocol's target 0.10, as g1 did, and
keeps g1's margins on the other half: coverage at least 0.55 and risk at most 0.09.

With six categories, each category fold's table is the trimmed mean of four category
means: five training categories, the highest dropped.

**Report-only development bootstrap.** If every rule passes, and before calibration is
read, the runner records a joint source bootstrap of the development result at the
hold-out's per-category sizes (section C), 4,000 draws, as g5's spec did. It gives
P(harm reduction and all six folds pass), with g4's falls from development to
calibration as a stress row. It cannot stop or change the design.

## F. Review threshold and calibration screen

**Review threshold.** The policy fitted on all of development runs on the 447
calibration states. `decision/selective_exact.py` fits the threshold: one-sided
Clopper–Pearson at δ = 0.05, **target 0.10**, the fixed grid 0.01 to 0.50, at least 100
accepted states, stopping at the first failure. **Stop rule, g5's:** if no threshold is
supported, or calibration coverage is below 0.55, MPDD g5 ends `CALIBRATION_NO_GO` and
the hold-out stays unread.

**Why 0.10 and not g5's 0.085.**
- g3 tightened the target to 0.085 on 3CAD, where 2,520 calibration states made the
  exact bound's own margin small.
- On 447 states the bound carries about 0.03 of margin by itself. At least 246 accepted
  states (coverage 0.55) may hold at most 16 errors (6.5%) at 0.10, against 13 (5.3%)
  at 0.085. At 300 accepted states the limits are 21 (7.0%) and 17 (5.7%).
- 0.10 is the protocol's `target_risk`, and the target m1 pre-registered for MPDD.
- **The cost is a thinner margin on the hold-out.** Suppose the true risk is 0.067, about
  what passing at 0.10 implies. The hold-out's point estimate on about 650 accepted
  states (g5's hold-out coverage) then exceeds 0.10 with probability about 0.001 if
  states were independent, and about 0.035 if a source's three states counted as one.
  At a true risk of 0.075 those become about 0.008 and 0.09.
- The bound treats a source's three states as independent, as g5's did.

**Screen.** As in g5, with two changes. The fitted policy, the cascade and the six fold
policies run on calibration as they are, with nothing refitted. `evaluate` and the
verdict compute, at the frozen v5 floors:
- gain over STOP ≥ 0.01, gain over the cascade ≥ 0.005, harm ≤ 0.10;
- restoration harm reduction ≥ 0.25, coverage ≥ 0.03, ≥ 3 restored states per
  category;
- sequential headroom ≥ 0.02;
- restorations fix more than they break, with positive net utility;
- every category fold, by the per-category rule of section E at the gate's 0.01. Folds
  here rest on 18 to 39 calibration sources.

**The source count (≥ 250) is left out** of the screen. Calibration has 149 sources, so
g5's screen would fail on pool size alone. The count is checked on the hold-out, which
has 297. If any screened check fails, MPDD g5 ends `CALIBRATION_SCREEN_NO_GO`, and the
hold-out stays unread.

**Report-only calibration forecast.** After a passing screen, the runner records g4's
predictive source bootstrap on calibration, as g4 and g5 did. With 149 sources it is a
weak forecast. It cannot change the design.

## G. The gate: the frozen v5 checks, unchanged

At confirmation, the eleven checks run through `decision/gates.evaluate_go_no_go` with
the frozen `voi_protocol_v5.yaml` thresholds. Nothing is loosened.

| group | check | required | on MPDD's hold-out |
|---|---|---|---|
| inspection | gain over STOP | ≥ 0.01 | state mean over 891 states |
| | gain over the cascade | ≥ 0.005 | policy minus cascade |
| | harmful-action rate | ≤ 0.10 | state mean |
| | confirmation sources | ≥ 250 | 297 |
| research | restoration harm reduction | ≥ 0.25 | against every candidate on the menu |
| | share of states restored | ≥ 0.03 | |
| | restorations per category | ≥ 3 | minimum over six |
| | sequential headroom | ≥ 0.02 | hindsight oracle minus policy |
| | category-held-out folds | each ≥ 0.01 | all six, each fold policy on its own category's hold-out, point estimates |
| deployment | selective risk | ≤ 0.10 | error among accepted states |
| | coverage | ≥ 0.50 | accepted share |

The per-category rule of sections E and F applies only before the hold-out. At
confirmation every check is a point estimate against its frozen threshold, as in g5.
The restoration claim also needs the selected restorations to fix more than they break,
with positive net utility. Source-level bootstrap intervals are reported, not gated.
g6's escape rate (anomalous captures passed automatically) is reported, not gated.

## H. Seal and the one-shot hold-out rule

**Seal.** It binds:
- m1's plan, hold-out manifest, labels and record, and m1's CutPaste files;
- MPDD g5's plan, audit record and costs, with g1's, g2's and g3's frozen prices;
- the 12 looks, 3CAD's `task2`, the recogniser's table and the recogniser;
- the validation, development and calibration ledgers;
- the final and per-fold shifts, the table, the six fold policies, the cascade τ, the
  review threshold, the screen, the development bootstrap and the calibration forecast;
- the protocol and every runner module's hash: g1 to g5, g3's gate and restorer, m1
  and MPDD g5. None of them is edited.

**One-shot rule.**
- `confirm --authorize-confirmation` runs only after the seal, and only with the
  owner's explicit approval. The owner decides with the development bootstrap and the
  calibration forecast in hand, as with g3, g4 and g5.
- The registry is `artifacts/mpdd_attempts_g5`. It reserves a `generation` attempt
  before any hold-out image is opened, and an `evaluation` attempt before any outcome
  is computed.
- `confirm` refuses to start if `artifacts/mpdd_attempts_m1` or its own registry
  records an attempt.
- The frozen scorer produces the 891 hold-out states once. Nothing is refitted or
  retuned.
- **The hold-out is read once, whatever the result.** A NO_GO is final for MPDD, as
  m1's design already said. After the read, MPDD has no unread hold-out. g6's review
  step, PPO or any later MPDD design would need new MPDD data.
- **If MPDD g5 stops before the seal,** the hold-out stays unread. Any calibration
  outcomes it computed become known, and a later MPDD design must disclose that.
- 3CAD's hold-out and g5's result there are not touched.

## Implementation

- **New module.** `src/activevision/experiments/mpdd_g5.py`. It imports g1 to g5, g3's
  gate and restorer, and m1, and edits none of them: their seals and m1's contract bind
  their hashes. `models/classifier.py` is called as it is.
- **Reused as they are:**
  - g5's `with_fused`, `outcomes`, `TablePolicy`, `Fixed`, `oracle_utility`,
    `restoration_metrics` and `evaluate`, which take categories from the ledger;
  - g4's `severity` and `conditions`;
  - g3's `logit`, `fit_shift`, `recalibrated`, `trimmed_mean`, gate features and tree
    walk;
  - g1's `degraded`, `reweighted`, `qualifies`, verdict and bootstrap;
  - `decision/selective_exact.py` at target 0.10, and g2's deployment feasibility.
- **Code MPDD g5 needs of its own,** because g5's versions read 3CAD's seven categories,
  g4's bound files or validation-only shifts:
  - the plan (binding m1's), the audit and the per-category size check;
  - look training (g3's `clean_pilot.py` code, with m1's CutPaste positives and no
    validation loader), the recogniser table and gate pricing;
  - `score`, the same steps as g4's on MPDD's 512 px sources;
  - cross-fitted recalibration, and the out-of-fold and leave-one-category-out loops
    that use it;
  - the per-category bootstrap rule, `development_record` over six categories, the
    screen without the source count, `prices`, the stage functions and the verdict's
    status names.
- **Tests:**
  - with 3CAD's ledgers, validation-only shifts and the point-estimate rules, the
    reused g5 functions give g5's development record exactly;
  - no development state is ever scored with a shift fitted on its own fold;
  - the pools equal m1's, and the derived sizes match its plan;
  - the severity draws are fixed and balanced;
  - the per-category rule fails a clearly negative fold and passes a clearly positive
    one on synthetic data;
  - the screen runs without the source-count check and otherwise as `confirm` does;
  - every stage refuses out-of-order or repeated runs;
  - `confirm` refuses when m1's registry holds an attempt.

## ETA

| step | estimate |
|---|---|
| runner and tests (new module; nothing sealed is edited) | about 3.5 h |
| plan and audit (no scoring) | about 5 min |
| recogniser table, recogniser and gate price | about 15 min |
| 12 looks | about 1 h of GPU |
| validation and development scores (1,221 states) | about 10 min |
| cross-fitted shifts, rules, fit and bootstrap | about 15 min |
| calibration, review threshold, screen and forecast (447 states) | about 5 min |
| seal | about 1 min |
| confirmation (891 states) | about 5 min, after the owner's approval |

## The owner's decisions

The owner approved the draft as written on 2026-11-18, including all eleven decisions.
Each item names the choice made, then the alternative not taken.

1. **Spend MPDD's only hold-out on g5's design.** Alternative: keep it for a later
   design, such as g6's review step or a PPO evaluation. Once read, MPDD has no hold-out
   left.
2. **Reuse m1's frozen pools and its classifier split,** bound by hash. No real
   alternative exists: a new split would move images m1 scored into the evaluation
   pools.
3. **Audit before scoring:** sizes and 16 × 16 difference hashes of every file, g1's
   size rule applied, near-copies recorded but not excluded. Alternatives: g1's rules in
   full, which may take the hold-out below 250; or no audit, as in m1. Both audits read
   the calibration and hold-out files' headers and thumbnails, and score nothing.
4. **Looks:** g3's recipe on m1's training pool, plus m1's CutPaste top-up to 60
   positives per category, keeping the last of 30 epochs. Alternatives: real anomalies
   only (`connector` would train on 2); or g3's selection by validation AUROC.
5. **`task2`: carry 3CAD's restorer over unchanged,** bound by hash. Alternative:
   retrain it on MPDD by g3's recipe. That costs about 3 h of GPU, chooses a new
   restorer on MPDD's thin validation, and follows a recipe whose 3CAD run stopped at
   epoch 9 of 16.
6. **Recogniser: retrain it by g4's recipe on MPDD's training pool, and price the gate
   before scoring.** Alternative: 3CAD's recogniser and its 0.074 price. Its statistics
   include grey-level percentiles and the dark fraction, which depend on MPDD's lighting
   and backgrounds.
7. **Shifts cross-fitted on validation and development** (section D). Alternative:
   validation only, as in g5, with 2 to 4 anomalous sources per category.
8. **Mix 0.283,** MPDD's hold-out mix, wherever g5 used one third. Alternative: one
   third.
9. **Review target 0.10,** with g5's exact bound and coverage stop rule. Alternative:
   g5's 0.085. That gives a safer hold-out margin if calibration passes, and a much
   likelier `CALIBRATION_NO_GO`.
10. **Per-category stop rules on clear evidence, and the screen without the source
    count.** Alternative: g5's point-estimate rules. At these pool sizes they stop sound
    designs on noise.
11. **No tuning on MPDD outcomes.** w = 0.7, κ = 0.7, the table rule and g1's pooled
    margins keep their 3CAD values. The owner decides on confirmation with the
    development bootstrap and calibration forecast in hand.

## Result, 2026-11-18: `DEVELOPMENT_NO_GO`

MPDD g5 stopped at its development rules. Nothing was sealed. No calibration or hold-out
image was scored, and `confirm` cannot run. Record:
`artifacts/mpdd_g5_development_result.json`. Runner: commit `d88b799`.

**No change after pre-registration.** The runner implements the design as written.
Details the design left open:
- The look flip seed is `clean_pilot.py`'s (20261108), and the recogniser table seed is
  g4's (20261109).
- Category `i` (alphabetical) bootstraps from `default_rng([20261118, i])`.

**What ran, in order.**

| stage | result |
|---|---|
| plan | m1's plan bound by hash. Its pool sizes match section C exactly. |
| audit | `AUDIT_PASS`. All 1,346 files are 1024 × 1024, so nothing was excluded. The hold-out keeps 297 sources at mix 84 / 297. Near-copies were recorded, not excluded: 9 groups of 2 or 3 sources (7 `bracket_white`, 2 `bracket_black`). 8 groups span pools, 3 include a hold-out source, and 1 spans labels (a calibration normal and a development anomaly). |
| costs | Recogniser on 493 × 7 = 3,451 training states. Gate price 0.0732, against 0.074 on 3CAD. Priced before any scoring. |
| train | 12 looks, the last of 30 epochs each, on 92 to 189 training sources with 60 positives per category. |
| run | 366 validation and 855 development states |
| fit | `DEVELOPMENT_NO_GO` |

**The looks are much stronger than m1's.** STOP's 128 px look was right on 83.5% of
development states, against m1's 71.8%. On clean development states its AUROC was at
least 0.97 in four categories, 0.92 in `bracket_white` and 0.79 in `bracket_black`.
Recalibration was cross-fitted as section D sets out.

**Development rules, out of fold.**

| rule | required | MPDD g5 | |
|---|---|---|---|
| harm, reweighted to 50% anomalous | ≤ 0.05 | 0.007 | pass |
| gain over the cascade at the hold-out mix | ≥ 0.015 | −0.006 | **fail** |
| restoration rate | ≥ 5% | 6.7% | pass |
| restorations fix more than they break, net utility > 0 | required | fixed 0%, broke 1.8%, net −0.020 | **fail** |
| restoration harm reduction | ≥ 0.25 | 0.64 | pass |
| restored states in every category | ≥ 10 | 7 | **fail** |
| sequential headroom | ≥ 0.03 | 0.115 | pass |
| category folds, 95% upper bound | ≥ 0.015 each | all six below, highest −0.0002 (`connector`) | **fail** |
| deployment feasibility | both halves | one half supported no threshold; the other covered 0.44 | **fail** |

The policy's gain over STOP was −0.006. The cascade's τ was 0.5 in every fold, so it
never took a second look, and its gain over STOP was 0. The policy restored 57 states,
all with unsharp masking, and fixed none of them. It also paid the gate's 0.0037 on
every state. Every category-fold point estimate was negative (−0.004 to −0.044).

**Why, report-only, computed after the stop from development alone.** Fit the shifts on
validation and all of development, then pick each axis's best candidate on the same
states it is scored on. That optimistic ceiling for any per-axis table still ends
0.0009 below STOP after the gate.

| axis | STOP, 128 px | best restored first look | 512 px second look, unrestored |
|---|---|---|---|
| clean | 0.902 | none | 0.909 |
| blur | 0.870 | unsharp 0.874 | 0.811 |
| low light | 0.786 | CLAHE and default 0.779, `task2_fused` 0.775 | 0.621 |

On MPDD no restoration improves the 128 px look under low light, including 3CAD's
`task2`. Under degradation the clean-trained 512 px looks lose more than the 128 px
view does. Neither restoration nor a second look pays its price, so the design has
nothing to sell on MPDD at the frozen cost weight. That answers the question this
design asked: **g5's design does not carry to MPDD with clean-trained looks.**

**What this leaves.**
- MPDD's hold-out (297 sources) and calibration pool (149) are still unscored. The audit
  read their headers and 16 × 16 thumbnails. Any later MPDD design must disclose both
  m1's and MPDD g5's development stops, and this section's diagnosis.
- 3CAD g5's result is untouched.
