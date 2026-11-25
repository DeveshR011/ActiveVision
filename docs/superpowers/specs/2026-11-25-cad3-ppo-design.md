# 3CAD PPO: a trained controller over g5's menu

**Draft, awaiting the owner's approval.** Written 2026-11-25. Nothing has been fitted or
trained under this design, and no runner exists. The only code run for it is a
report-only smoke check on 126 development states (section K), which computed no
performance figure. Writing this draft read neither the 3CAD calibration pool nor its
hold-out. Once the owner approves it, this file becomes the pre-registration, and later
changes go in a dated "Changes after pre-registration" section.

## Why

g5 passed all eleven checks of the frozen v5 gate on 2026-11-09, so the research gate now
authorizes PPO on 3CAD (REPORT.md section 7). A trained RL controller is still listed as
not supported (section 5). Since the VOI design (2026-08-29), the plan has been to train
PPO only after a cheaper policy passed the gate. g5 is that policy.

g5's controller is a table with three rows. The recogniser names the capture condition,
and each row fixes a restoration, a second-look mode and a confidence bound τ:
- **blur:** unsharp masking, and no second look;
- **clean:** no restoration, and a second look at the unrestored 512 px capture when the
  first look's confidence is below 0.8;
- **low light:** `task2_fused`, and no second look.

Every state in a row gets the same treatment, whatever its severity. The second-look
decision reads one number, and its mode is fixed before the first look. On the hold-out,
a hindsight oracle over the same menu was 0.108 above g5. Most of that gap is hindsight
that no controller can have. Some of it may be reachable from evidence the table ignores:
the eight gate statistics beyond the recogniser's answer, and the first look's answer
before choosing how to look again. PPO is the authorized way to try.

## 1. What the research gate's authorization covers

- **Where it comes from.**
  - The VOI design (2026-08-29, Phase C) gives PPO training authorization only after a
    policy passes the frozen gate's research checks.
  - g1's design says a research GO makes PPO training authorizable, and that starting it
    stays the owner's decision.
  - g5's confirmation recorded `research_authorized: true` and `ppo_started: false`
    (`artifacts/cad3_g5_confirmation_result.json`). Its sequential-headroom check, which
    the gate code describes as "PPO requires measured sequential headroom over greedy
    VOI", was 0.108 against 0.02.
- **It covers** training a PPO controller on 3CAD inside g5's scope:
  - g1's seven categories and pools, with the development pool for training;
  - g4's population: clean, low light and blur, at severities 3 to 5 by hash, all
    synthetic;
  - g5's looks, restorations, recogniser, recalibration, fusion and prices, at the
    frozen cost weight of 0.05;
  - no category or severity in what the controller sees. The v5 protocol sets
    `category_identity_permitted: false`.
- **It does not cover:**
  - **Any claim about PPO.** A trained controller must pass the same frozen gate on its
    own evaluation data, which no design has read.
  - **Deploying PPO,** or replacing g5 in deployment. That needs the deployment checks on
    that data and the owner's decision.
  - **Other data:** other datasets (MPDD, MVTec, VisA), other degradations or new looks.
  - **Actions g5's ledgers cannot price:** crops, other resolutions, generative
    restoration, or restoring twice. Each needs new GPU scoring and its own design.
  - **Spent pools:** reading any of them as evidence.
  - **The frozen protocol:** editing it. `configs/voi_protocol_v5.yaml` keeps
    `training_authorized: false`. The owner's approval of this draft is recorded in PPO's
    plan by its pre-registration commit, as g5's plan records its own.

## 2. What PPO replaces, adds and keeps

| | g5's table | PPO |
|---|---|---|
| what it sees before restoring | the recogniser's answer (one of three) | the eight gate statistics and the recogniser's three probabilities |
| restoration | one per condition | one per state, from the same six |
| second look | when confidence is below τ, one τ per condition, with the mode fixed before the first look | chosen after the first look, from that look's probability and confidence, whether it fused, and everything above |
| fitted by | trimmed mean over training categories, row by row | PPO on development states, five seeds averaged |

- **Replaces:** the table, and the rule that fills it.
- **Adds two things:**
  - a restoration that can depend on severity, which the statistics carry;
  - a second look whose trigger and mode can depend on the first look's answer and the
    condition together.

  g5's table is one of the policies PPO can represent. Its row is the argmax of the
  probabilities PPO sees, and its τ test reads the confidence PPO sees.
- **Keeps,** bound by hash:
  - the looks, the recalibration, the restorations and `task2_fused`;
  - the recogniser and its price, and every other price;
  - the review procedure;
  - g5's own code for outcomes and metrics. PPO's decisions are scored by g5's
    `outcomes`, `evaluate` and `restoration_metrics`, unchanged.
- **Does not use the existing pixel environment** (`rl/env.py`), or anything it offers
  beyond g5's menu:
  - Its crops and resolution changes have no 3CAD looks to score them. g5's looks were
    trained on whole captures at 128 and 512 px.
  - `train_ppo.py` and `tune_ppo.py` read MVTec-style manifests and one classifier, and
    they classify on the GPU at every step. Neither is used to train.
  - What PPO reuses from `rl/`: the MaskablePPO setup, the reward accounting in
    `rl/reward.py`, `PPOConfig`'s checks and `ActionAuditCallback`.

## 3. What this can and cannot establish

- **Can.** On data no design has read, it measures two things:
  - whether a PPO controller over g5's menu passes the frozen v5 gate's eleven checks;
  - whether it beats g5's table by the margin in section H.

  A pass would make "a trained RL controller" supported, within g5's scope.
- **Cannot.**
  - It cannot guarantee a pass, or that PPO beats g5.
  - It says nothing about crops, resolution, other restorers or other datasets.
  - It says nothing about real low light or blur, unless the evaluation data holds real
    faults. Those would be reported apart.
- **Optimism.**
  - **Development pool:** g1 to g6 have explored it, and g5's menu, looks and prices were
    chosen there. Absolute development figures therefore flatter both PPO and g5. The
    comparison between the two is fairer, because both are fitted on the same states by
    the same folds.
  - **Settings:** PPO's settings were fixed before any PPO run on 3CAD (section C).
- **Main risk: PPO may not beat the table.** No PPO has been trained on 3CAD, and no
  exploration has estimated what it might gain. On development, g5 beats the best single
  fixed action by 0.035, so conditioning on the condition pays. Whether finer
  conditioning pays more is unknown. If PPO misses the development margin over g5's
  table, it stops in development (section E). That stop costs about two CPU hours and no
  evaluation data.
- **Second risk: the category folds,** as for g3 to g5. g5's weakest hold-out fold
  (Copper) passed by 0.004.
- **Third risk: production captures.** g5's looks were trained on 3CAD's native image
  sizes. Production cameras will differ, and g6's confirmation shares this risk.
  g6's result will show how g5's looks fare on such captures before PPO's period starts
  (section G).

## A. What PPO binds, unchanged

- **g5's seal,** bound by its sha256, and each file of it that PPO uses:
  - g4's plan, prices, runner contract and recalibration;
  - g4's scored validation and development ledgers;
  - g5's fusion shifts, table, cascade and fold policies.

  As in g6's seal, PPO's seal does not list the 3CAD hold-out's manifest, labels or
  record.
- **g4's calibration ledger,** for the review threshold and the screen only (section F).
- **No new GPU scoring before the evaluation data.** Everything PPO needs during training
  is a column of g4's development ledger: each look's probability under each
  restoration, and the eight gate statistics.

## B. The environment

One episode is one development state: a row of g4's development ledger, prepared as g5
prepares it (g4's recalibration, then g5's fusion). The controller makes two decisions:

1. **First look.** Choose the restoration: none, `classical:clahe`, `classical:unsharp`,
   `classical:bilateral`, `classical:default` or `task2_fused`. This pays the gate, the
   restoration at 128 px, and `task2_fused`'s extra pass where it fused.
2. **Then, one of three:**
   - STOP;
   - a second look at the unrestored 512 px capture;
   - a second look at the 512 px capture, restored as the first look was. This one is
     masked when the first look was unrestored.

   Each is paid as g5 pays it.

The final answer is the last look's. There are nine discrete actions. A mask allows six
at the first decision and two or three at the second, through MaskablePPO's
`action_masks` contract.

**What the controller sees** (22 numbers):
- the eight gate statistics of the unrestored 128 px view, standardised by the training
  fold's means and standard deviations;
- the recogniser's three class probabilities. The gate's measured price covers them:
  they are the softmax of the scores its priced tree walk already computes;
- which decision it is making;
- after the first look:
  - the restoration taken, one-hot;
  - the look's recalibrated probability and confidence;
  - whether `task2_fused` used STOP's look;
- the cost paid so far.

It never sees the category, the severity, the label, or a look it did not take.

**Prices.** These are g5's, bound by hash. The unit is one ResNet-18 pass at 128 px.

| step | price |
|---|---|
| gate (statistics and recogniser), every state | 0.074 |
| first look, unrestored | 0 (STOP pays it too) |
| restoration at 128 px: clahe, unsharp, bilateral, default | 0.062, 0.054, 0.077, 0.194 |
| `task2_fused` | 0.562, plus 1.0 when task2's look is below confidence 0.7 |
| second look at 512 px | 1.088 |
| restoring the 512 px capture for a restored second look | 0.349, 1.599, 1.114, 2.512; `task2` is already paid |

**Reward.**
- Each step pays −0.05 × its price (`rl.reward.step_reward`).
- The second decision also pays the outcome: 1 if the answer is right and 0 if wrong
  (`terminal_reward` with `correct` = 1 and `incorrect` = 0).
- It subtracts STOP's correctness on that state, a constant per state that no action
  changes.

The episode return is therefore g5's utility exactly: the change in correctness against
STOP, minus 0.05 × the incremental cost. γ is 1, so nothing is discounted.

**Mix.** The development pool is a third anomalous by construction, with 120 normal and
60 anomalous sources per category. Sampling states uniformly therefore trains at the
protocol's mix.

## C. Training

- **Pool:** g4's development ledger only, 3,780 states from 1,260 sources.
  - Validation enters only through g4's bound recalibration and g5's bound fusion
    shifts.
  - Calibration and evaluation data never enter training.
- **Algorithm:** `sb3_contrib.MaskablePPO` with `MlpPolicy`, on the CPU. The policy has
  two hidden layers of 64 with tanh, the library default.
- **Settings, fixed, with no search:**

  | setting | value |
  |---|---|
  | environments | 8 (`DummyVecEnv`) |
  | steps per rollout, per environment | 2,048 |
  | batch | 256 |
  | epochs per update | 10 |
  | learning rate | 3e-4 |
  | γ / GAE λ | 1.0 / 0.95 |
  | clip range | 0.2 |
  | entropy coefficient | 0.01 |
  | timesteps per fit | 200,000 (100,000 episodes) |

  - **Defaults:** these are stable-baselines3's PPO defaults, with three exceptions:
    - γ is 1 rather than 0.99, so that the return equals the gate's utility;
    - the batch is 256 rather than 64, so each update of 16,384 steps takes 640
      gradient steps rather than 2,560;
    - the entropy coefficient is 0.01, the repository's `PPOConfig` default, rather
      than 0.
  - **No grid:** `tune_ppo.py`'s grid is not used. Searching it would select on the same
    development folds that the development rules then score.
- **Seeds:** 0 to 4. Each seed sets torch, NumPy, the policy and the environments.
  Environment *k* resets with seed + *k*.
- **The controller is the five seeds together.**
  - At each decision, the five policies' masked action probabilities are averaged, and
    the largest wins. Ties go to the lower action index.
  - This is deterministic and selects nothing among seeds.
  - Each seed alone is reported.
- **Fits:**
  - out of fold: `GroupKFold(5)` by source, as in g5, five seeds each (25 fits);
  - leave one category out: trained on the other six categories, five seeds each
    (35 fits);
  - final: all of development, five seeds (5 fits).
- **Budget.** 65 fits × 200,000 timesteps is 13 million steps.
  - **Measured rate:** the smoke check ran 1,792 steps a second on this laptop's CPU at
    these settings. That is about 112 s a fit, and 2.0 h in all.
  - **Cap:** the fit stage stops at 8 h of wall clock (`FIT_BUDGET_EXCEEDED`).
  - **Reruns:** nothing is rerun with other settings without a dated change that the
    owner approves, and any rerun is disclosed.
- **No GPU.**
  - The fit stages hide CUDA before torch is imported, by setting
    `CUDA_VISIBLE_DEVICES` to `-1`. On Windows an empty value does not hide the GPU.
  - They refuse to run if torch can see a GPU, and fail if torch initialises CUDA.

## D. Baselines

Every baseline is scored by g5's `outcomes` on the same states.
- **STOP:** the unrestored 128 px look.
- **The cascade:** the gate's baseline, fitted as g5 fits it.
  - It never restores and pays no gate price.
  - It takes the unrestored 512 px look when confidence is below τ, with τ maximising
    development utility.
- **g5's table,** in two forms:
  - refitted on each development fold by g5's `TablePolicy.fit`, for the development
    comparison;
  - g5's sealed table, fitted on all of development and deployed, on calibration and on
    the evaluation data.
- **Hindsight oracle:** g5's `oracle_utility`, unchanged. It also allows an unrestored
  first look followed by a restored second look, which PPO cannot take. It therefore stays
  an upper bound.

For reference, g5's own out-of-fold development figures:

| measure | g5 |
|---|---|
| gain over STOP | 0.048 |
| gain over the cascade, at the mix | 0.047 |
| harm, at half anomalous | 0.022 |
| restoration harm reduction | 0.509 |
| sequential headroom | 0.107 |
| category folds | 0.028 (Copper) to 0.071 (Pc) |

## E. Development rules

The figures are out of fold and by category fold, as in g3 to g5.

**Before any fit (preflight).** If any of these fails, PPO ends `PREFLIGHT_NO_GO`:
- the environment reproduces g5's `outcomes` utility, to 1e-9, on all 3,780 development
  states, for each of g5's 17 fixed decisions and for g5's table;
- its masks allow exactly the legal actions;
- gymnasium's `check_env` passes.

The smoke check ran these on 126 states (section K).

**g1's margins, unchanged.** If any fails, PPO ends `DEVELOPMENT_NO_GO`:

| rule | required |
|---|---|
| harm, reweighted to 50% anomalous | ≤ 0.05 |
| gain over the cascade, reweighted to a third | ≥ 0.015 |
| restoration rate | ≥ 5% of states |
| restorations fix more than they break, with positive net utility | required |
| restoration harm reduction | ≥ 0.25 |
| restored states in every category | ≥ 10 |
| sequential headroom | ≥ 0.03 |
| leave-one-category-out gain over STOP, all seven | ≥ 0.015 |
| deployment feasibility, both halves (g2's split, target 0.085) | coverage ≥ 0.55, risk ≤ 0.09 |

**PPO against g5's table (new).** If either fails, PPO ends
`DEVELOPMENT_NO_GAIN_OVER_G5`:

| rule | required |
|---|---|
| gain over g5's out-of-fold table, reweighted to a third | ≥ 0.015 |
| seeds alone that beat g5's out-of-fold table | at least 4 of 5 |

The 0.015 margin is the one g1 set for the cascade: what a new design had to clear in
development to be worth a hold-out read. Here g5's table plays the cascade's part.

## F. Review threshold and calibration screen

These run as in g5, on g4's calibration ledger (2,520 states), with nothing rescored or
refitted. g3 to g5 used that ledger, and so did g6's threshold fit. g5's outcomes on it
are known. PPO uses it only for this:

- **Review threshold.** g5's procedure, on 1 − the final look's confidence:
  - `selective_exact`, one-sided Clopper–Pearson at δ = 0.05;
  - target 0.085, the grid 0.01 to 0.50, at least 100 accepted decisions;
  - stopping at the first failure.

  PPO ends `CALIBRATION_NO_GO` if no threshold is supported or coverage is below 0.55.
  PPO needs its own threshold: its final looks differ from g5's, so g5's 0.16 does not
  carry over.
- **Screen.**
  - **What runs:** the final controller, the cascade, the seven fold controllers and
    g5's sealed table, on the calibration ledger as they are.
  - **What must pass:** the nine inspection and research checks and restoration
    usefulness, at the frozen v5 floors; and PPO's gain over g5's sealed table, at least
    0.005.
  - **On a failure,** PPO ends `CALIBRATION_SCREEN_NO_GO`.

  The screen can only stop PPO; it changes nothing. It is a weaker check than g5's
  screen was, because g5's results on these states are known.

## G. Evaluation data: the blocker, and how it is reserved

**No 3CAD image is left.** g1 allocated every usable 3CAD image:
- **hold-out (1,050 sources):** read once, by g5's confirmation;
- **calibration (840):** used by g3 to g6;
- **development (1,260):** explored by g1 to g6, and PPO's training pool;
- **training and validation:** used to train and recalibrate the looks, the restorer and
  the recogniser.

What g1 excluded cannot serve either:
- a category's images of other sizes carry the label in their geometry (the audit's
  finding);
- byte copies and difference-hash collisions duplicate pool images;
- Aluminum_New_Middle_Frame has no looks.

**g6 comes first.** g6's confirmation will use the next pre-declared period of production
captures labelled by people (g6's owner decision 3). PPO needs data that no design has
read and that g6 cannot claim. Two sources qualify.

**1. A second production period, after g6's (proposed).**
- **Order.** PPO's period can be declared only when both of these hold:
  - PPO is sealed (section I), so nothing in the period exists when PPO is fitted;
  - g6's confirmation data is frozen: every g6 window has closed, and g6's frozen data
    record exists. PPO's declaration records that record's sha256.
- **Declaration.** It is made before the start, built the way the draft of g6's
  confirmation stage builds its own. `artifacts/cad3_ppo_evaluation_period.json` holds:
  - the start in UTC, later than the declaration and later than g6's last capture;
  - the station's audit and review logs for this period. They must be files g6 did not
    declare (`activevision review --log`);
  - the sha256 of PPO's seal and of PPO's confirmation module.

  The owner commits and pushes it before the start, so the commit dates it.
- **Population.** Every file first inspected at or after the start: one source per file
  sha256, of the seven part types. These are left out by hash, before anything is scored:
  - any file in g1's plan or pools;
  - any file in g6's manifest or exclusions;
  - any file inspected before the start, in any log.
- **Labels.** A person labels every capture, whatever the policy decided. Review cases
  alone would leave the automatic decisions unmeasured.
- **Windows.**
  - Each category closes at the first capture at which it has at least 50 labelled
    anomalous sources and at least 100 labelled normal sources.
  - Until all seven have closed, only counts per category and label are looked at. A
    `status` command prints no verdict, agreement or confidence.
- **Freeze.** It runs once, as in the draft of g6's confirmation stage:
  - each declared log is read once and copied;
  - it writes a manifest of sha256, category and path, the labels, and the exclusions
    with their reasons;
  - one record binds them all.
- **The evaluation set.**
  - **Which sources:** in each category, the 50 anomalous sources and the 100 normal
    sources with the lowest sha256("cad3_ppo:evaluation:" + source sha256). That gives
    1,050 sources, a third anomalous and 150 per category: g5's hold-out's shape.
  - **What the selection reads:** labels and hashes only.
  - **Production's own mix:** figures at the period's observed share of anomalous
    captures are report-only, by g1's reweighting of the same set.
- **States and scoring.** These are as in the draft of g6's confirmation stage:
  - g4's three states per source: clean, and low light and blur at severities 3 to 5 by
    g4's hash;
  - the faults are applied by g1's code and scored by g4's frozen scorer;
  - g1's native-size rule is not carried over, because production cameras will not
    match it;
  - a capture that is already dark or blurred counts as clean, with the synthetic fault
    added.
- **If g6's stage changes.** If the owner changes g6's confirmation stage before
  approving it, PPO's period follows the approved mechanics. The order and the
  disjointness rules above stay as they are.
- **The blind-labelling question.** g6's draft asks whether people should label without
  seeing the policy's verdict. The same answer should hold for PPO's period.
- **g6's result.** If g6's confirmation result is known before PPO is sealed, the decision
  to go on is made knowing it. Nothing in PPO's design may change because of it.

**2. New 3CAD data from its authors.** This is accepted instead, if it comes first, on one
condition: g6 does not need it. That holds in either of two cases:
- g6's confirmation data is already frozen when it arrives;
- the owner assigns it to PPO in writing before anyone opens it, and g6 stays on
  production captures.

It is reserved on arrival, before any image is decoded:
- the delivery's file list and sha256s are recorded in
  `artifacts/cad3_ppo_evaluation_delivery.json`, and committed;
- g1's rules apply: one size per category, and copies and difference-hash collisions
  with g1's pools left out;
- the evaluation set is drawn by the same hash rule, 100 normal and 50 anomalous sources
  per category.

**Either way:**
- **Read once.** PPO's confirmation reads the data once.
- **Before that,** no design may be fitted, tuned or screened on it.
- **After that,** it cannot test another design.
- **Short data.** If neither source reaches the minimum, PPO is not confirmed. A smaller
  set needs the owner's approval before any of it is scored.

## H. The gate

- **The frozen v5 gate's eleven checks, unchanged.** g5's code computes them on PPO's
  outcomes. Research authorization needs the first nine; deployment needs all eleven.

  | group | check | required |
  |---|---|---|
  | inspection | gain over STOP | ≥ 0.01 |
  | | gain over the cascade | ≥ 0.005 |
  | | harmful-action rate | ≤ 0.10 |
  | | sources | ≥ 250 |
  | research | restoration harm reduction | ≥ 0.25 |
  | | share of states restored | ≥ 0.03 |
  | | restorations per category | ≥ 3 |
  | | sequential headroom | ≥ 0.02 |
  | | every category-held-out fold | ≥ 0.01 |
  | deployment | selective risk | ≤ 0.10 |
  | | coverage | ≥ 0.50 |

- **One check added, for replacing g5 only.**
  - **The check:** PPO's gain over g5's sealed table, on the same states, must be at
    least 0.005. g1's source-bootstrap interval is reported beside it.
  - **What it decides:** whether PPO may be proposed to the owner as g5's replacement.
  - **What it leaves alone:** the research and deployment verdicts.
- **Sequential headroom, read plainly.** For PPO, it asks whether a hindsight oracle over
  the same menu still beats PPO by 0.02. It is not expected to bind, and it does not
  measure what sequencing earned. The gain over g5's table does.
- **Report-only:**
  - each seed alone;
  - the escape rate (anomalous captures passed automatically), as g6 defines it;
  - g5's table's own checks on the same states;
  - results at production's own mix;
  - real faults, apart from synthetic ones.

| outcome | meaning |
|---|---|
| `CAD3_PPO_RESEARCH_AND_DEPLOYMENT_GO` | all eleven checks pass. A trained RL controller is supported within g5's scope. |
| `CAD3_PPO_RESEARCH_GO` | the nine inspection and research checks pass, and a deployment check fails |
| `CAD3_PPO_NO_GO` | an inspection or research check fails |

Separately, `replaces_g5` is true only if all eleven checks and the added check pass.
Replacing g5 in deployment stays the owner's decision. It would also need its own export
and parity check, as g5 had (`artifacts/deploy_parity_cad3_g5.json`).

## I. Seal and confirmation

- **Seal.** It is written after the screen passes and before the evaluation period is
  declared. It binds:
  - PPO's plan;
  - the five final policies, the 35 fold policies and the standardisation;
  - the review threshold and the screen;
  - the bound g4 and g5 files, and g5's seal file by its sha256;
  - PPO's runner and environment code, and every script in
    `scripts/exploration/cad3_ppo/`.

  It does not list the 3CAD hold-out's manifest, labels or record.
- **Confirmation.** It runs once, with `--authorize-confirmation`, after the owner
  approves it. It refuses if:
  - the seal or any bound file has changed;
  - the declaration or delivery record is not later than the seal;
  - the period starts before g6's data was frozen, or its logs overlap g6's;
  - any evaluation source is in g1's pools or g6's manifest;
  - the minimum is not met;
  - `artifacts/cad3_attempts_ppo/` already records an attempt.
- **Registry.** As in g5 and g6, `reserve_attempt` records two attempts:
  - a generation attempt, before the first capture is opened;
  - an evaluation attempt, before any outcome is computed.
- **GPU.** The GPU is used only here, for g4's frozen scorer. `nvidia-smi` is checked
  first, and no other heavy GPU job may run alongside it.

## J. Stop rules

| stage | stop | what stays unread or unused |
|---|---|---|
| preflight | `PREFLIGHT_NO_GO`: the environment does not reproduce g5's utility, the masks are wrong, `check_env` fails, or CUDA is visible | everything; no PPO is trained |
| fit | `FIT_BUDGET_EXCEEDED`: past 8 h, or a fit produces non-finite values | the calibration ledger and the evaluation data |
| development | `DEVELOPMENT_NO_GO`: a g1 margin fails | the calibration ledger and the evaluation data |
| development | `DEVELOPMENT_NO_GAIN_OVER_G5`: below 0.015 over g5's table, or fewer than 4 of 5 seeds beat it | the calibration ledger and the evaluation data |
| calibration | `CALIBRATION_NO_GO`: no review threshold, or coverage below 0.55 | the evaluation data |
| screen | `CALIBRATION_SCREEN_NO_GO`: a v5 floor fails on calibration, or the gain over g5's sealed table is below 0.005 | the evaluation data; no period is declared |
| evaluation data | not confirmed: the minimum is not reached, or a reservation check fails | the data, unless the owner approves a smaller set before scoring |
| confirmation | one verdict, final: no refit, retune or second read | — |

A stop at any stage is final for this design. A later design must disclose this one and
the stage at which it stopped.

## K. Smoke check (report-only)

`scripts/exploration/cad3_ppo/smoke_check.py` writes
`artifacts/exploration/cad3_ppo_smoke_check.json`.
- **Where it ran:** on the CPU only, on 126 development states (six sources per category,
  by hash).
- **What it ran:** a prototype of section B's environment.
- **What it computed:** plumbing checks only. It computed no utility, accuracy or gain of
  any trained policy.

| check | result |
|---|---|
| `check_env` | pass |
| return against g5's `outcomes`, 17 fixed decisions × 126 states | largest difference 2.2e-16 |
| return against g5's fitted table | largest difference 2.2e-16 |
| masks | exact |
| MaskablePPO, 256 steps with `ActionAuditCallback`; saved, reloaded, decisions legal, and scored alike by the environment and by g5 | pass |
| one rollout and update at section C's settings (16,384 steps) | 9.1 s, 1,792 steps a second |
| CUDA | hidden (`CUDA_VISIBLE_DEVICES=-1`) and never initialised |

## Implementation, after approval

- **New modules:**
  - `src/activevision/rl/ledger_env.py`: section B's environment, built from the smoke
    check's prototype;
  - `src/activevision/experiments/cad3_ppo.py`: the stages `plan`, `preflight`, `fit`,
    `calibrate`, `screen` and `seal`, then `declare`, `status`, `freeze` and `confirm`.

  g1 to g6 are imported and never edited.
- **Reused as they are:**
  - g5's `prepare`, `price`, `extra_cost`, `outcomes`, `oracle_utility`,
    `restoration_metrics`, `evaluate`, `TablePolicy` and `Fixed`;
  - g4's ledger check, recogniser, scorer and severity rule;
  - g1's rules, reweighting, verdict and bootstrap, and g2's deployment feasibility;
  - `rl.reward`, `PPOConfig` and `ActionAuditCallback`.
- **Tests:**
  - the environment reproduces g5's utility on a synthetic ledger;
  - the masks;
  - an ensemble of one seed equals that seed, and ties go to the lower index;
  - the CUDA refusal;
  - each confirmation refusal in section I.

## Decisions for the owner

1. **The menu.** PPO chooses among g5's own actions, in two decisions, on g4's scored
   development ledger. It does not use the pixel environment.
2. **Fixed settings.** stable-baselines3's defaults except γ = 1, batch 256 and entropy
   0.01; five seeds averaged; no search.
3. **The margin over g5's table.**
   - **Development:** 0.015, or PPO stops.
   - **Evaluation data:** 0.005, to propose replacing g5.

   The research verdict is reported either way.
4. **Calibration.** The review threshold and the screen on g4's spent calibration ledger.
5. **Evaluation data.** One of two sources, reserved as section G says:
   - a second production period, declared after PPO is sealed and after g6's
     confirmation data is frozen;
   - new 3CAD data from its authors, when g6 does not need it.
6. **Its size and mix.**
   - **Proposed:** 50 anomalous and 100 normal sources per category, a third anomalous by
     hash, like g5's hold-out.
   - **Cheaper:** g6's minimum of 30 anomalous sources per category, with every capture
     in the window, at production's own mix. It needs about 40% fewer labels. Its
     category folds, though, would be measured at a mix PPO was not trained for.
7. **A feasibility estimate before approving?** No exploration has estimated PPO's gain
   over g5.
   - **What it would be:** a report-only check on development only. A cross-fitted value
     model over section B's observation would estimate the out-of-fold gain that any
     controller over this menu might reach.
   - **Cost:** it is cheap and runs on the CPU.
   - **Drawback:** like every exploration, it would make the development numbers more
     optimistic.

## ETA

| step | estimate |
|---|---|
| environment, runner and tests | about 5 h |
| preflight | minutes |
| fit (65 PPO fits, CPU) | about 2 h, from the smoke check's measured rate |
| review threshold, screen and seal | minutes |
| labelling period | set by the defect rate: about 1,000 labelled captures per category at 5% defective |
| confirmation (3,150 states scored) | about 12 min on the GPU, after the owner's approval |
