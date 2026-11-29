# ActiveVision: research report

Status on 2026-11-29, final. Every number here comes from a record in this repository;
section 9 lists them. `RESULTS.md` covers the MVTec phase in more depth, and
`RESUME.md` lists every stage.

## Summary

ActiveVision asked whether a cost-aware controller can beat fixed inspection without
making more decisions worse than it fixes. The controller chooses where to look,
whether to restore a degraded image, and when to stop. The project would not train
the reinforcement-learning controller until a cheaper test passed first. A
value-of-information (VOI) policy is fitted on development data. It must then pass a
frozen gate on images it has never seen, under a design registered before those
images were scored.

| claim | outcome |
|---|---|
| Selective re-inspection beats fixed inspection | **Passed on VisA**, first sealed evaluation, 252 sources: gain over STOP 0.081, over a tuned cascade +0.016, harm 3.7%. The cascade margin's 95% bootstrap interval, −0.013 to +0.043, includes zero. |
| A sharper second look pays | **Development only, on 3CAD.** A 512 px second look lifted accuracy from 80.3% to 90.3% for about one first look's cost. A plain confidence cascade turns it into +0.074 over STOP, and no policy beat that cascade. Not sealed. |
| Restoration is worth its cost | **Passed on 3CAD (g5), for cheap restoration only.** On a sealed hold-out of 1,050 parts, a policy that restores blurred and low-light captures beat a tuned cascade by 0.037 (95% bootstrap 0.026 to 0.049). Its restorations fixed 9.2% of the captures they touched and broke 2.4%. The restorers are unsharp masking and a small task-trained network. Generative restoration cannot pay at the frozen cost weight. Gated classical restoration fixed more than it broke on MVTec, but gained 0.008 against the pre-registered 0.015. On MPDD it did not pay, under m1's gate or under g5's design. On 3CAD it added nothing once a second look was available. |
| Restoration disagreement flags unreliable answers | **Not shown.** Cheap parameter jitter beat diffusion on every metric, and neither reached the pre-registered recall. |
| Policies transfer to unseen categories | **Passed on 3CAD (g5), for the policy table only.** A table fitted on six categories gained at least 0.014 over STOP on the seventh, in all seven folds. Each category still has its own classifiers. Category-held-out gain failed on MVTec, on MPDD (m1, and g5's design) and on 3CAD g1 and g2, and trailed the cascade in an exploratory VisA check. |
| Autonomous decisions meet a 10% selective-risk target | **Passed on 3CAD (g5).** 73.5% of hold-out captures were decided automatically, and 8.5% of those were wrong. The margin under the 10% ceiling is 0.015. |

One design has passed all eleven checks of the gate on sealed data: 3CAD g5, on
2026-11-09 (section 3.9). That authorizes the research claim and deployment within
g5's scope: seven 3CAD categories under clean, low-light and blurred captures, with
synthetic degradation. It does not carry to other datasets: refitted on MPDD, g5's
design stopped in development (section 3.10). Before g5, four of the
eleven checks had passed on sealed data, all in the inspection group, on VisA. The RL
controller has still not been trained.

## 1. The question and the gate

Every decision is scored by the same utility:

    utility = change in correctness − 0.05 × incremental cost

Cost is counted in classifier forward passes on an RTX 4050 laptop GPU. STOP, the
cheap first look, scores 0. The frozen gate (`configs/voi_protocol_v5.yaml`) has
eleven checks in three groups:

| group | check | required |
|---|---|---|
| inspection | gain over STOP | ≥ 0.01 |
| | gain over a tuned cascade | ≥ 0.005 |
| | harmful-action rate | ≤ 10% |
| | confirmation sources | ≥ 250 (v5 and later) |
| research | restoration harm reduction against restoring every candidate | ≥ 0.25 |
| | share of states restored | ≥ 3% |
| | restorations per category | ≥ 3 |
| | hindsight oracle minus policy (sequential headroom) | ≥ 0.02 |
| | gain over STOP in every category-held-out fold | ≥ 0.01 |
| deployment | error among accepted decisions (selective risk) | ≤ 10% |
| | share of decisions accepted (coverage) | ≥ 50% |

Research authorization needs every inspection and research check. Deployment also
needs the two deployment checks.

## 2. Data and discipline

| dataset | used for | size |
|---|---|---|
| MVTec AD | Phase 3 headroom and baselines (5 categories); restoration r1 (the 10 others) | 15 categories |
| VisA | VOI policies v1 to v5 | 12 categories, 10,821 images |
| MPDD | m1, then g5's design; every check on one population | 6 categories, 1,346 images |
| 3CAD | g1 and g2, every check on one population | 7 of 8 categories; 16,121 of 27,039 images after exclusions |

Images are degraded synthetically on five axes: blur, downsampling, noise, JPEG and
low light. Classifiers are supervised. On MVTec, VisA and MPDD they use CutPaste
positives; on 3CAD they train on the dataset's own anomalous images. Their accuracy
cannot be compared with anomaly-detection leaderboards.

The same discipline ran through every experiment:
- **Frozen pools.** Pools were fixed by hash rank before any classifier was trained.
- **Development only.** Policies were fitted on development data alone.
- **Seals.** A seal bound the plan, models, policy and every runner's code by sha256.
- **One-shot confirmations.** Each confirmation ran once, after the owner approved
  it, and an append-only registry recorded every attempt.
- **Early stops.** A design that failed in development sealed nothing, and its
  hold-out stayed unread.
- **No reuse.** Images already scored were never reused as fresh evidence.

## 3. Findings

### 3.1 In hindsight, where you look matters (MVTec)

Over the full action space of crops and resolutions, the hindsight oracle beats the
full-image classifier by 20.0 to 39.4 points of accuracy. The gap is larger for
smaller defects (Pearson −0.82 against defect area), and it is large even on
undegraded images.

Simple rules did not capture it:
- **Confidence escalation** was worse than doing nothing, at 3.7× the cost.
- **A tuned cascade** matched full-image accuracy (0.635 against 0.633) at 0.89 of the
  cost.
- **Candidate actions** fixed 4,878 decisions and broke 5,291, so any useful policy
  has to predict which actions help.

### 3.2 A learned VOI policy on MVTec

The first estimator gave every state the same advantage, acted everywhere, and had
14.1% harm, so it was rejected. A corrected estimator with nonlinear utility and harm
heads cut harm to 6.4% and kept a 4.6-point gain over STOP. It still trailed the paired
cascade by 2.6 points and passed only 2 of 5 category folds. It was designed after the
first test failure, so that test counts as regression evidence, not confirmation.

### 3.3 VisA: from NO_GO to a sealed pass

| version | outcome |
|---|---|
| v1 joint policy | `CALIBRATION_NO_GO`: active-harm bound 0.145 against 0.10 |
| v2, re-split classifiers | `DEVELOPMENT_NO_GO`: 0 of 54 cells eligible |
| v3, three-seed ensemble | `CALIBRATION_PASS` on 1,512 fresh sources, gain 0.024, but it trailed the cascade on fresh images |
| v4 threshold rule | **sealed `NO_GO`**, 120 sources: gain over cascade +0.026, harm 10.56% against 10% |
| v5 harm-penalized rule | **sealed pass**, 252 sources |

The v5 rule re-inspects at 128 px when STOP's confidence is below a threshold for the
state's category and severity. Thresholds were fitted with a harm penalty λ, chosen
out of fold: λ = 1 gave 4.0% harm at a 50% anomalous mix.

| check | v5 result | required | 95% source bootstrap |
|---|---|---|---|
| gain over STOP | 0.081 | ≥ 0.01 | 0.044 to 0.120 |
| gain over the tuned cascade | +0.016 | ≥ 0.005 | −0.013 to +0.043 |
| harmful-action rate | 3.7% | ≤ 10% | |
| sources | 252 | ≥ 250 | |

Accuracy rose from 66.8% to 76.6%, and the rule acted in 33% of states. Four limits
apply:
- **Margin.** The cascade margin met its threshold but is not statistically clear.
- **Second confirmation.** This was VisA's second sealed confirmation. v5 was designed
  after v4 failed, on a disjoint hold-out.
- **No category transfer.** The thresholds are per category, so the rule cannot
  transfer to an unseen category.
- **Scope.** The result covers held-out VisA images, not an unseen dataset.

### 3.4 Restoration does not pay for itself

At a cost weight of 0.05, a restoration must fix more decisions than its price.

| action | incremental cost | utility charge | net fixes needed per restoration |
|---|---|---|---|
| classical, restore first | 0.157 | 0.008 | 0.8% |
| classical, plus a second classifier pass | 1.157 | 0.058 | 5.8% |
| Real-ESRGAN x4 | 12.8 | 0.64 | 64% |
| SD-Turbo, one seed | 228 | 11.4 | impossible |

Unconditional restoration breaks more decisions than it fixes. On a powered MVTec
subset, SD-Turbo fixed 47 of 324 decisions and broke 78. Four pre-registered gated
experiments followed: MVTec r1, MPDD m1, and 3CAD g1 and g2. None reached its
development rule, so none was sealed.

**MVTec r1**, 10 unused categories, 600 development sources. Classical restoration was
priced with a second classifier pass.

| λ | gain at the hold-out mix | restored | fixed / broke, of restored states | harm reduction |
|---|---|---|---|---|
| 0 | −0.006 | 41% | 15.5% / 9.6% | 0.05 |
| 1 | 0.005 | 31% | 14.9% / 6.5% | 0.36 |
| 3 | 0.008 | 22% | 14.7% / 4.0% | 0.60 |

The pre-registered development gain was 0.015. Gated restoration was useful:
- it fixed several times more decisions than it broke;
- it cut harm by up to 60% against ungated restoration;
- it raised accuracy from 74.5% to about 77%.

The total stayed small because only one state in three to five was restored, and each
restoration paid for a second pass. Real-ESRGAN was chosen in at most 1 of 6,600
states.

**MPDD m1**, 285 development sources. Restoration was decided before any
classification, from five image statistics, at 0.008 per restoration.

| λ | gain over cascade at the hold-out mix | restored | fixed / broke, of restored states | net utility per restoration |
|---|---|---|---|---|
| 0 | −0.004 | 74% | 5.9% / 5.6% | −0.005 |
| 1 | −0.005 | 67% | 4.7% / 4.7% | −0.007 |
| 3 | −0.0004 | 58% | 4.2% / 3.4% | −0.0002 |

MPDD's classifiers are weaker: STOP is right on 71.8% of states and finds 40.7% of
anomalies. CLAHE and the default classical variant lower accuracy, from 71.8% to 63%.
The hindsight oracle sits 0.19 above every policy. The room exists, but the five image
statistics cannot locate it. Re-inspection at 128 px added 2.7 points, less than its
cost, so the MPDD cascade never re-inspected.

**3CAD g1 and g2**, 1,260 development sources. The restore-first gate is m1's design,
on restoration-aware classifiers, at 0.003–0.010 per restoration. g2 kept g1's gate
and first looks unchanged, so its restoration figures are g1's. The first column
compares g2's whole policy with the cascade.

| λ | gain over cascade at the hold-out mix (g2) | restored | fixed / broke, of restored states | net utility per restoration | harm reduction |
|---|---|---|---|---|---|
| 0 | −0.025 | 80% | 3.8% / 3.7% | −0.003 | 0.08 |
| 1 | −0.033 | 61% | 3.6% / 3.0% | +0.002 | 0.25 |
| 3 | −0.040 | 40% | 3.3% / 2.5% | +0.005 | 0.39 |

At λ ≥ 1 the gate meets the restoration rules, but each restoration is worth at most
half a point. Once g2's 512 px second look was available, restoration subtracted.
Out of fold, the learned re-inspection gate gained +0.067 over STOP on its own and
+0.049 after restore-first (λ = 0, report-only diagnosis).

### 3.5 Disagreement under restoration is not a reliable error signal

The premise was that a generative prior betrays unreliability by inventing structure.
SD-Turbo does change answers: it flipped 38.6% of comparisons. But classical parameter
jitter detected errors better on every metric. Recall of the error flag was 0.135 for
diffusion and 0.224 for jitter, against the pre-registered 0.25. A continuous
disagreement score reaches 51% recall at 56% precision while flagging 40% of samples.
That makes it a way to prioritise review, not an error detector.

### 3.6 No policy transferred to unseen categories

| population | category-held-out result |
|---|---|
| MVTec, corrected estimator | 2 of 5 folds ≥ 0.01 |
| VisA, category-free gate (exploratory) | trailed the global cascade by 1.1 to 4 points |
| MPDD m1 | 0 of 6 folds ≥ 0.01 at every λ; negative in 4 or 5 |
| MPDD g5 | all 6 folds negative; every 95% upper bound below 0.015 |
| 3CAD g1 | negative in 5 of 7 folds at every λ |
| 3CAD g2 | 4 of 7 folds ≥ 0.01 at every λ; Aluminum_Ipad and Aluminum_Pc negative throughout |

### 3.7 Deployment safety was never measured on sealed data

On MVTec, a Hoeffding bound at a 10% target supported no threshold on 738 calibration
observations. m1 replaced it with exact Clopper–Pearson bounds tested in a fixed
sequence (`decision/selective_exact.py`). m1, g1 and g2 stopped in development, so no
sealed policy ever reached calibration.

3CAD produced the first development estimates. g2 splits development sources in half
by an independent hash, fits the threshold on one half and scores the other, both
ways:
- **g2 policy.** Coverage 0.77–0.89; selective risk 0.080–0.088 one way and
  0.101–0.114 the other.
- **Plain cascade, out of fold (report-only).** Coverage 0.98–1.00; selective risk
  0.083 and 0.099.

Both sit at the frozen 10% target. g1's version of this check split by pool rank,
which put 99.5% of states in one half. g2 fixed the split.

### 3.8 3CAD: a sharper second look pays, and a cascade captures it

3CAD, aluminium, copper and iron parts, was downloaded on 2026-11-07, and no earlier
stage had read it. An audit before scoring found that image size carried label
information, so g1:
- kept one image size per category;
- dropped Aluminum_New_Middle_Frame, which has 72 sizes;
- excluded byte-identical and near-identical copies.

Pools hold 1,050 hold-out sources, 840 calibration and 1,260 development (13,860
states), each a third anomalous.

| attempt | design | outcome |
|---|---|---|
| g1 | restoration-aware ResNet-18 per category at 128 px; restore-first gate; re-inspection at 256 px | `DEVELOPMENT_NO_GO`: best gain over the cascade −0.0007; the policy never re-inspected |
| g2 | adds a ResNet-18 per category on the whole 512 px source, a learned re-inspection gate and centred confidence | `DEVELOPMENT_NO_GO`: −0.025 to −0.040 against the cascade |

| look on development | incremental cost | accuracy | fixed / broke, against the first look |
|---|---|---|---|
| first look, 128 px | 0 | 80.3% | |
| g1 second look, 256 px | 1.12 | 81.4% | 7.0% / 5.9% |
| g2 second look, 512 px | 1.09 | 90.3% | 14.4% / 4.5% |

The 512 px look helps most where the first look is weakest. Copper_Stator's
validation AUROC rises from 0.68 to 0.91, and its development accuracy from 54.9% to
88.8%. A plain cascade uses that look well: with no restoration, it re-inspects when
`max(p, 1 − p)` < 0.9. That gains +0.074 over STOP, re-inspecting 52% of states. The
g2 policy gains +0.035 to +0.049.

Upper bounds, computed in-sample on the spent development data, ask whether any design
could still pass (`artifacts/exploration/g2_development_bounds.json`). They flatter
every design, and still fall short:
- **Gain over the cascade.** A cascade with its own threshold per category beats the
  global cascade by only +0.0034, against the frozen +0.005. Restoration added nothing
  once a second look was available.
- **Category folds.** Aluminum_Ipad reaches +0.0061 even with its own tuned cascade,
  against 0.01 per category. Its first look is already 90% right.

With these looks and classical restoration, v5's research checks are out of reach on
3CAD. g2 was designed on the development pool g1 had already explored, so its
development numbers are optimistic. Neither attempt read the calibration or hold-out
pools.

### 3.9 3CAD g3 to g5: restoration in front of clean-trained looks passes the gate

g1 and g2 trained each look on degraded images, so restoration had nothing left to
fix. g3 changed the premise: each category's looks are trained on clean images only,
recalibrated per category, and a restorer in front of them undoes the degradation. A
small recogniser names the capture condition from eight image statistics, and a table
maps the condition to a restoration, a second-look mode and a confidence bound.

| design | population | what happened |
|---|---|---|
| g3 | eleven states per source, all five degradation axes | Sealed, never confirmed. Development passed, but a forecast on calibration put the chance of seven passing category folds near 0.02, and the owner kept the hold-out unread. |
| g4 | clean, low light and blur, each fault at a hashed severity of 3 to 5 | Sealed, then retired. Its calibration screen passed, with restoration harm reduction at 0.260 against 0.25. |
| g5 | g4's | **Confirmed.** g4 with the learned look fused with STOP's look when unsure. |

g5's one change came from diagnosing g4's harm: almost all of it was the learned
restorer on low light. When the restored look's confidence is below 0.7, g5 lets it
vote with the unrestored look, for one more 128 px pass.

The owner authorized one confirmation on 2026-11-09. It was the first read of the 3CAD
hold-out by any design: 1,050 sources, 3,150 states, nothing refitted.

| check | hold-out | required |
|---|---|---|
| gain over STOP | 0.037 (95% bootstrap 0.027 to 0.048) | ≥ 0.01 |
| gain over the cascade | 0.037 (0.026 to 0.049) | ≥ 0.005 |
| harmful-action rate | 0.022 | ≤ 0.10 |
| confirmation sources | 1,050 | ≥ 250 |
| restoration harm reduction | 0.482 | ≥ 0.25 |
| share of states restored | 0.669 | ≥ 0.03 |
| restorations per category | 300 | ≥ 3 |
| sequential headroom | 0.108 | ≥ 0.02 |
| category-held-out folds | 7 of 7, lowest 0.014 (Copper_Stator) | each ≥ 0.01 |
| selective risk | 0.085 | ≤ 0.10 |
| coverage | 0.735 | ≥ 0.50 |

Accuracy rose from 0.784 for one look to 0.844 for the policy; the cascade reached
0.787.

Two things limit how far this result reaches:
- **Narrow margins.** The Copper_Stator fold passed by 0.004, and selective risk by
  0.015.
- **Selection.** Five designs explored the development pool, and g5 was chosen after
  g4's calibration results were known. The hold-out was unread until the confirmation,
  and it was read once, so the result itself is not selected. A second 3CAD design
  could not be tested without new hold-out data.

The confirmed policy is deployable as built. `activevision.deploy` exports it and runs
it one capture at a time. On all 3,150 hold-out states its decisions matched the
recorded outcomes, and 3,149 states matched in every respect
(`artifacts/deploy_parity_cad3_g5.json`).

### 3.10 MPDD g5: g5's design does not carry to MPDD

On 2026-11-18 g5's design was applied to MPDD, which no design had read past
development. Its looks, recogniser, gate price, shifts and policy were refitted on m1's
frozen pools, and its menu, fusion, prices and table rule were carried over unchanged
(`docs/superpowers/specs/2026-11-18-mpdd-g5-design.md`, pre-registered before any
runner existed). It stopped at its development rules.

The new looks are much stronger than m1's: STOP's 128 px look was right on 83.5% of
development states, against 71.8%. But nothing on the menu improved on it at the
frozen prices:

| axis | STOP, 128 px | best restored first look | 512 px second look |
|---|---|---|---|
| clean | 0.902 | none | 0.909 |
| blur | 0.870 | unsharp 0.874 | 0.811 |
| low light | 0.786 | CLAHE and default 0.779, `task2_fused` 0.775 | 0.621 |

Out of fold, the policy gained −0.006 over STOP. The cascade never took a second look.
All six category folds were negative, and each one's 95% bootstrap upper bound was
below 0.015. Five of the nine development rules failed. Fitting the table on the same
states it is scored on still left it 0.0009 below STOP after the gate (report-only).

On MPDD no restoration helps the 128 px look under low light, and 3CAD's learned
restorer did not transfer. The clean-trained 512 px looks degrade faster than the
128 px view. Nothing was sealed. MPDD's calibration and hold-out pools are still
unscored.

## 4. Scorecard

| check | sealed evidence | best development evidence |
|---|---|---|
| gain over STOP | ✅ 0.081, VisA v5; ✅ 0.037, 3CAD g5 | |
| gain over the cascade | ✅ +0.016, VisA v5; ✅ +0.037, 3CAD g5 | |
| harmful-action rate | ✅ 3.7%, VisA v5; ✅ 2.2%, 3CAD g5 | |
| sources | ✅ 252, VisA v5; ✅ 1,050, 3CAD g5 | |
| restoration harm reduction | ✅ 0.482, 3CAD g5 | 0.60, r1 |
| restoration coverage | ✅ 66.9%, 3CAD g5 | 22–80%, r1, m1 and 3CAD |
| restorations per category | ✅ 300, 3CAD g5 | ≥ 85, r1 |
| sequential headroom | ✅ 0.108, 3CAD g5 | about 0.19, m1 |
| category-held-out folds | ✅ 7 of 7, 3CAD g5 | ❌ at best 4 of 7, 3CAD g2 |
| selective risk | ✅ 0.085, 3CAD g5 | ⚠️ 0.080–0.114, 3CAD g2 (≤ 0.10 one way only) |
| coverage | ✅ 0.735, 3CAD g5 | 0.77–0.89, 3CAD g2 |

Before g5, the restoration rows were met in development only alongside a gain too
small (r1) or negative (m1, 3CAD g1 and g2) to pass the development rules.

## 5. What can and cannot be claimed

Supported, within the stated scope:
1. **VisA re-inspection.** On held-out VisA images, a harm-penalized confidence
   threshold for re-inspecting at 128 px beat STOP by 0.081. It met the pre-registered
   cascade margin with 3.7% harm, on 252 sources in a first sealed evaluation.
2. **Generative restoration's price.** Under a 0.05 cost weight and measured RTX 4050
   costs, Real-ESRGAN and SD-Turbo cannot pay for themselves.
3. **Gating.** Unconditional restoration breaks more decisions than it fixes. Gating
   cuts that harm by up to 60%, but the gain left over was small on MVTec, negative
   on MPDD, and nothing on 3CAD once a second look was available.
4. **Diffusion disagreement.** It is not a better error signal than cheap parameter
   jitter.
5. **Learnability.** The hindsight headroom is large: 20 to 39 points from crops on
   MVTec, about 0.19 utility on MPDD and 0.11–0.12 on 3CAD. The failures are about
   what can be learned from the available features, not a lack of room.
6. **A sharper second look, on development data only.** On 3CAD, a dedicated 512 px
   look lifted accuracy from 80.3% to 90.3% for about one first look's cost. A
   confidence cascade turns it into +0.074 over STOP. This is not sealed, and v5
   cannot credit it, because the cascade is v5's baseline.
7. **Restoration in front of clean-trained looks, on 3CAD.** g5 passed all eleven
   checks on a sealed hold-out (section 3.9). Within its scope, cheap restoration
   chosen by capture condition improves inspection on unseen images, beats a tuned
   cascade, holds up when the table is fitted without the tested category, and
   supports automatic decisions at 8.5% error for 73.5% of captures.

Not supported:
- a trained RL controller;
- generative restoration paying for itself;
- g5's result on other datasets, on other degradations, or on real rather than
  synthetic low light and blur. Refitted on MPDD, its design stopped in development
  (section 3.10);
- transfer of the classifiers themselves to unseen categories: each 3CAD category has
  its own looks;
- a policy beating a confidence cascade with degradation-trained looks: in-sample
  bounds ruled it out for g1 and g2.

## 6. Limitations

- **Small hold-outs.** 252 sources leave a bootstrap interval that includes zero.
  MPDD has 14 anomalies in `connector`.
- **Synthetic degradation.** Five axes at fixed severities may not match real
  degradation.
- **Fixed economics.** The cost weight stayed at 0.05 throughout. Lowering it would
  change restoration's economics, but changing it after seeing results would move the
  goalposts.
- **Iterations on VisA.** VisA took five design iterations. Sealing and disjoint
  hold-outs limit the effect of those choices, but do not remove it.
- **Iterations on 3CAD.** g2 reused the development pool g1 had explored, so its
  development estimates are optimistic. That makes its NO_GO more certain, not less.
- **One machine.** All costs were measured on one laptop GPU.

## 7. Evidence still unread

- 297 hold-out and 149 calibration sources on MPDD. Two designs, m1 and g5's, stopped
  on its development pool. On 2026-11-25 their records were checked for a third. In
  `bracket_black`, STOP's look calls no development capture anomalous under any
  condition, so no restoration can gain there, and every category fold must. The
  recommendation is to leave both pools unread
  (`docs/superpowers/specs/2026-11-25-mpdd-third-design-recommendation.md`), and the
  owner accepted it on 2026-11-29;
- 300 hold-out sources on MVTec r1. No design built on r1's looks can pass the
  deployment checks or the ten category folds, even in sample. On 2026-11-29 the owner
  decided to keep them unread
  (`docs/superpowers/specs/2026-11-25-mvtec-r2-recommendation.md`).

3CAD's 1,050 hold-out sources were read on 2026-11-09 by g5's confirmation, and its
840 calibration sources were used by g3, g4 and g5, and to fit g6's review thresholds.
Neither can test another design.

Any further attempt should be pre-registered before it reads the MPDD or MVTec pools.

**Where the project ends (2026-11-29).** The owner closed every line that would need new
data, new training or new labelling. g5 is confirmed and deployed. g6 is sealed, and its
confirmation procedure is approved and implemented (`cad3_g6_confirm.py`), but no
labelling period is declared. What remains open, and would each need a new labelled
period:
- real rather than synthetic degradation. g6's confirmation procedure reports real low
  light and blur as a report-only group;
- fewer missed defects. g5 passed automatically 13.9% of anomalous captures. g6
  (`docs/superpowers/specs/2026-11-17-cad3-g6-design.md`, pre-registered 2026-11-18)
  keeps g5 and gives NORMAL and ANOMALOUS calls their own review thresholds, so that at
  most 10% of anomalous captures pass automatically. On development data it roughly
  halves g5's rate, at about 0.59 automatic coverage instead of 0.73. Its runner fitted
  `t_N` = 0.09 and `t_A` = 0.41 on the calibration ledger and sealed them on
  2026-11-18. In sample, the escape rate was 0.075 against g5's 0.126, at 0.677
  coverage. It needs new labelled 3CAD-like data to be tested. Its confirmation
  procedure (blind labels, per-category windows, one attempt only) was approved on
  2026-11-29;
- PPO, which the research gate authorizes on 3CAD. A pre-registration was drafted on
  2026-11-25 (pull request #10). The owner did not adopt it on 2026-11-29: it needs a
  runner, training, and a second labelled period of about 1,000 captures per category,
  which is outside this project's scope. The RL controller remains untrained.

## 8. Integrity record

- **Frozen evaluations.** Three populations were evaluated after freezing:
  - the MVTec frozen test, which the first estimator failed (the corrected re-test is
    regression evidence);
  - VisA v4, `NO_GO`;
  - VisA v5, pass;
  - 3CAD g5, pass on all eleven checks. Its registry records one generation and one
    evaluation reservation, and no earlier 3CAD registry records any.
- **Development stops.** VisA v1 (at calibration), VisA v2, MVTec r1, MPDD m1 and g5,
  and 3CAD g1 and g2.
- **Sealed and never confirmed.** 3CAD g3 (the owner kept the hold-out unread) and
  3CAD g4 (retired when g5 was sealed, by a rule fixed before any g5 calibration
  outcome existed). Only one design could read the hold-out, and only g5 did.
- **3CAD g1 restart.** g1's first run crashed when 16 data-loading workers exhausted
  the Windows paging file. It was restarted with 4, before any classifier or outcome
  existed, and the change is recorded in its design.
- **History rewrite.** Commit hashes changed on 2026-11-07, when co-author trailers
  were removed from history. `artifacts/commit_hash_map_2026-11-07.json` maps old
  hashes to new. On 2026-11-25, before they were pushed, MPDD g5's three commits were rebased
  onto master. `artifacts/commit_hash_map_2026-11-25.json` maps the hashes its records
  name to the new ones.
- **Line endings.** On 2026-11-07 a checkout rewrote 125 files' line endings. Every
  file was restored to the bytes its records bind, and `.gitattributes` now pins them.
  One m1 contract hash was amended before any outcome was read
  (`artifacts/mpdd_m1_contract_amendment.json`).

## 9. Records

| result | record |
|---|---|
| MVTec Phase 3 tables | `RESULTS.md`, regenerated by `scripts/report_phase3.py` |
| VisA v4 confirmation | `artifacts/visa_confirmation_v4_result.json` |
| VisA v5 development and confirmation | `artifacts/visa_v5_development_result.json`, `artifacts/visa_confirmation_v5_result.json`, `artifacts/visa_confirmation_seal_v5.json` |
| Confirmation attempts | `artifacts/voi_confirmation_attempts_v5/` |
| Restoration r1 | `artifacts/restoration_r1_development_result.json` |
| MPDD m1 | `artifacts/mpdd_m1_development_result.json`, `artifacts/mpdd_m1_contract_amendment.json` |
| MPDD g5 | `artifacts/mpdd_g5_development_result.json`; its design, with the dated result |
| MPDD, a third design (not pursued) | `docs/superpowers/specs/2026-11-25-mpdd-third-design-recommendation.md`, `artifacts/exploration/mpdd_third_design_bounds.json` |
| 3CAD g1 | `artifacts/cad3_g1_development_result.json`, `artifacts/exploration/3cad_data_audit.json` |
| 3CAD g2 | `artifacts/cad3_g2_development_result.json`, `artifacts/exploration/g2_development_bounds.json` |
| 3CAD g3, g4 and g5 | their designs in `docs/superpowers/specs/`, each with dated results; `artifacts/exploration/g3_calibration_forecast.json`, `g4_holdout_forecast.json`, `g5_holdout_forecast.json` |
| 3CAD g5 confirmation | `artifacts/cad3_g5_confirmation_result.json`, `artifacts/cad3_g5_confirmation_seal.json`, `artifacts/cad3_attempts_g5/` |
| Deployment parity | `artifacts/deploy_parity_cad3_g5.json` |
| Exploratory checks on used data | `artifacts/exploration/` |
| Designs | `docs/superpowers/specs/` |
| Gate | `configs/voi_protocol_v5.yaml`, `src/activevision/decision/gates.py` |
