<div align="center">

# ActiveVision

**Cost-aware visual inspection for manufactured parts.**

For every capture, a policy decides whether to restore the image, whether to look again at a
higher resolution, and whether to decide on its own or hand the part to a person.

![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![PyTorch 2.10](https://img.shields.io/badge/PyTorch-2.10%20%2B%20CUDA%2012.8-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20build-005CED?logo=onnx&logoColor=white)
![Frozen gate](https://img.shields.io/badge/frozen%20gate-11%20of%2011%20checks%20passed-2ea44f)
![Tests](https://img.shields.io/badge/tests-1%2C153%20passed-2ea44f)
![Lint](https://img.shields.io/badge/lint-ruff-261230?logo=ruff&logoColor=D7FF64)
![CI](https://img.shields.io/badge/CI-Ubuntu%20%2B%20Windows-0969da?logo=githubactions&logoColor=white)

</div>

![The ActiveVision application sending an unsure decision to review](docs/images/app_review.png)

> **Final status, 29 November 2026.** The **3CAD g5** policy passed all eleven checks of a
> frozen evaluation gate on a sealed hold-out of 1,050 parts (3,150 captures) that no design
> had read before (`CAD3_G5_RESEARCH_AND_DEPLOYMENT_GO`). It raised accuracy from 78.4% to
> 84.4%, decided 73.5% of captures on its own with 8.5% of those wrong, and takes about 10 ms
> per capture on a laptop GPU. It ships as a command-line tool, a Windows desktop application
> and a Python API. Each one verifies a hash-sealed bundle before it inspects anything.

## Contents

1. [At a glance](#at-a-glance)
2. [The problem](#the-problem)
3. [How a part is inspected](#how-a-part-is-inspected)
4. [Results on the sealed hold-out](#results-on-the-sealed-hold-out)
5. [How the evidence was produced](#how-the-evidence-was-produced)
6. [Research journey](#research-journey)
7. [Architecture](#architecture)
8. [Quick start](#quick-start)
9. [Command reference](#command-reference)
10. [Desktop application](#desktop-application)
11. [Reproducibility and integrity](#reproducibility-and-integrity)
12. [Testing and CI](#testing-and-ci)
13. [Repository layout](#repository-layout)
14. [Reproducing the research stages](#reproducing-the-research-stages)
15. [Glossary](#glossary)
16. [Documentation map](#documentation-map)
17. [Data and licences](#data-and-licences)

## At a glance

```mermaid
flowchart LR
    subgraph RESEARCH["Research: may this policy be used?"]
        direction TB
        R1["Pre-register a design<br/>before its runner exists"] --> R2["Fit on development data"]
        R2 --> R3["Screen on calibration data"]
        R3 --> R4["Seal: sha256 of every input,<br/>fitted object and module"]
        R4 --> R5["One authorised read<br/>of the unread hold-out"]
        R5 --> R6{"Frozen gate<br/>11 checks"}
    end
    subgraph DEPLOY["Deployment: run the authorised policy"]
        direction TB
        D1["export-bundle<br/>re-verifies the seal"] --> D2["Bundle, 44 files<br/>each verified by hash"]
        D2 --> D3["export-onnx<br/>optional CPU runtime"]
        D3 --> D5["Inspector"]
        D2 --> D5
        D5 --> D6["CLI, desktop app,<br/>Python API"]
        D6 --> D7[("audit.jsonl<br/>reviews.jsonl")]
    end
    RESEARCH == "GO for research<br/>and deployment" ==> DEPLOY
```

| | |
|---|---|
| **Confirmed policy** | 3CAD g5: name the capture condition, restore by table, look at 128 px, look again at 512 px when unsure, send uncertain calls to a person |
| **Evidence** | 11 of 11 checks passed on a sealed hold-out, read once on 9 November 2026 |
| **Accuracy** | 84.4%, against 78.4% for one look and 78.7% for a tuned confidence cascade |
| **Automatic decisions** | 73.5% of captures, with 8.5% of those wrong (gate ceiling: 10%) |
| **Harmful actions** | 2.2% of captures (gate ceiling: 10%) |
| **Mean cost** | 0.45 units per capture (1 unit = one ResNet-18 pass at 128 px) |
| **Speed** | median about 10 ms on an RTX 4050 (PyTorch); median 0.12 s on a laptop CPU (ONNX Runtime) |
| **Deployment parity** | 3,149 of 3,150 hold-out decisions reproduced exactly on PyTorch, 3,145 on ONNX Runtime, accuracy unchanged |
| **Scope** | seven 3CAD part categories, captures of 512 px or more, clean, low-light or blurred |

**The project in numbers**

| | |
|---|---|
| Duration | 19 August to 29 November 2026 |
| History | 178 commits on `master` and 13 merged pull requests, as of 29 November 2026 |
| Source | 136 Python modules, about 28,900 lines, in one package (`activevision`) |
| Tests | 1,154 tests in 92 files, about 14,700 lines; 1,153 pass and one skips by design |
| Experiments | 59 experiment runners, 20 dated design documents, 54 result records in `artifacts/` |
| Datasets | MVTec AD, VisA, MPDD and 3CAD |
| Runtimes | PyTorch with CUDA, and ONNX Runtime without PyTorch |

## The problem

An inspection camera rarely delivers a perfect frame. Parts arrive blurred or under-lit, and a
small defect may cover a few pixels of the frame. Each extra step costs compute and time:
restoring the image, cropping, or looking again at a higher resolution. A step can also turn a
correct answer into a wrong one.

ActiveVision prices every step and measures what it buys. One utility scores every decision:

```text
utility = change in correctness − 0.05 × incremental cost
```

- **Cost** counts classifier forward passes measured on an RTX 4050 laptop GPU. One unit is one
  ResNet-18 pass at 128 px.
- **STOP**, the cheap first look with no further action, scores 0. A policy must beat it.
- A **tuned confidence cascade** looks again whenever confidence falls below a threshold tuned on
  development data. A policy must beat it too, which rules out wins that a one-line rule could
  have delivered.
- A **harmful action** turns a correct decision into a wrong one. The gate caps how often a
  policy may cause one.

The price decides which restorations can ever pay. At a cost weight of 0.05, a restoration must
fix, net of what it breaks, a share of decisions at least equal to its utility charge:

| restoration | incremental cost (units) | utility charge | net share of decisions it must fix |
|---|---:|---:|---:|
| unsharp masking at 128 px (g5, blur) | 0.054 | 0.003 | 0.3% |
| learned low-light restorer (g5) | 0.562 | 0.028 | 2.8% |
| classical restoration, restore first (MVTec) | 0.157 | 0.008 | 0.8% |
| classical restoration plus a second classifier pass (MVTec) | 1.157 | 0.058 | 5.8% |
| Real-ESRGAN ×4 | 12.8 | 0.64 | 64% |
| SD-Turbo, one seed | 228 | 11.4 | more than every decision |

That table explains the shape of the confirmed policy: cheap restorations, chosen per capture,
in front of classifiers that are good at clean images.

## How a part is inspected

The confirmed policy takes six steps, in order, and stops as soon as it has an answer.

```mermaid
flowchart TD
    A["Capture of 512 px or more,<br/>viewed at 128 px"] --> C["Gate: 8 image statistics into a<br/>gradient-boosted recogniser, 0.074 units"]
    C --> COND{"Condition?"}
    COND -- "clean" --> N0["No restoration"]
    COND -- "blur" --> N1["Unsharp masking<br/>0.054 units"]
    COND -- "low light" --> N2["Learned U-Net restorer<br/>0.562 units"]
    N0 --> L1["First look: the category's<br/>ResNet-18 at 128 px"]
    N1 --> L1
    N2 --> L1
    L1 --> F{"Low light,<br/>conf. < 0.7?"}
    F -- "yes" --> FU["Fuse with the unrestored look,<br/>logits 0.7 to 0.3, 1.0 unit"]
    F -- "no" --> S{"Clean,<br/>conf. < 0.8?"}
    FU --> S
    S -- "yes" --> L2["Second look: ResNet-18<br/>at 512 px, 1.088 units"]
    S -- "no" --> T{"In scope,<br/>uncertainty ≤ 0.16?"}
    L2 --> T
    T -- "yes" --> CR{"Critical part<br/>and NORMAL?"}
    T -- "no" --> REV["REVIEW: a person decides"]
    CR -- "yes" --> REV
    CR -- "no" --> AUTO["Automatic verdict:<br/>NORMAL or ANOMALOUS"]
```

1. **Gate.** The inspector computes eight statistics of the 128 px view: an Immerkaer noise
   estimate (absolute, and relative to brightness), the 1st, 50th and 99th intensity
   percentiles, Sobel sharpness and Laplacian variance (both relative to contrast), and the
   share of dark pixels. A gradient-boosted tree classifier (scikit-learn's
   `HistGradientBoostingClassifier`, depth 6) names the condition: clean, low light or blur.
   The bundle stores its trees as arrays, and the inspector walks them with NumPy, so
   deployment never loads a pickle.
2. **Restore, by table.** The table maps the condition to a restoration and to a bound for the
   second look:

   | recognised condition | restoration before the first look | second look at 512 px |
   |---|---|---|
   | clean | none | when first-look confidence is below 0.8 |
   | blur | unsharp masking | none |
   | low light | learned restorer `task2`, a three-level U-Net with a global-context bottleneck | none |

3. **First look.** The part category's ResNet-18, trained on clean images only and recalibrated
   for each restoration, gives P(anomaly) at 128 px. Confidence is `max(p, 1 − p)`.
4. **Fuse when unsure.** When the restored low-light look's confidence is below 0.7, it votes
   with the unrestored look: the policy weights their logits 0.7 to 0.3 and applies a shift per
   category. That costs one more 128 px pass.
5. **Second look.** For clean captures below the table's bound, a dedicated ResNet-18 looks at
   the full 512 px capture.
6. **Review threshold.** If the final uncertainty, `1 − confidence`, is above 0.16, a person
   decides. The project fitted that threshold on 2,520 calibration captures with a one-sided
   Clopper–Pearson bound (δ = 0.05) at an 8.5% risk target (`decision/selective_exact.py`).

Three safeguards sit around the policy:

- **Scope guard.** If any gate statistic falls outside the range the recogniser was trained
  on, widened by a tenth of that range, a person decides whatever the policy says. It catches
  gross cases such as a blank frame, pure static or very heavy noise, and it sent none of the
  3,150 hold-out captures to review.
- **Category hint.** The category comes from the operator. If the file sits in a folder named
  after a different bundled category, the command and the application say so.
- **Critical-part switch.** With `--critical`, or the application's "Critical part" box, every
  automatic NORMAL goes to a person. ANOMALOUS calls stay automatic.

Here is what the inspector prints for two real samples from the bundle:

```text
Aluminum_Middle_Frame, as captured                       verdict NORMAL, 1.162 units
  Gate: capture recognised as clean (0.074 units)
  First look, 128 px: P(anomaly) 0.267, confidence 0.733
  Confidence below 0.8: second look, 512 px: P(anomaly) 0.049, confidence 0.951 (1.088 units)
  Review threshold: uncertainty 0.049 against 0.16: decided automatically

Aluminum_Camera_Cover, simulated low light at severity 4  verdict REVIEW, 1.636 units
  Gate: capture recognised as lowlight (0.074 units)
  Restore: task2_fused (0.562 units)
  First look, 128 px: P(anomaly) 0.543, confidence 0.543
  Unsure (below 0.7): fused with the unrestored look, P(anomaly) 0.576, confidence 0.576 (1.000 units)
  Review threshold: uncertainty 0.424 against 0.16: sent to a person
```

The sequence below follows one command-line inspection from start to finish:

```mermaid
sequenceDiagram
    autonumber
    actor OP as Operator
    participant UI as CLI or app
    participant B as Bundle
    participant I as Inspector
    participant RT as PyTorch or ONNX
    OP->>UI: inspect part.png
    UI->>B: load, check every sha256
    B-->>UI: manifest, policy table
    UI->>I: inspect(capture, category)
    I->>I: gate statistics, recogniser
    alt low light
        I->>RT: learned restorer
    else blur
        I->>I: unsharp masking
    end
    I->>RT: first look, 128 px
    opt unsure
        I->>RT: fused or 512 px look
    end
    I-->>UI: verdict, steps, cost
    UI->>UI: append to audit.jsonl
    UI-->>OP: NORMAL, ANOMALOUS or REVIEW
```

## Results on the sealed hold-out

The hold-out holds 1,050 parts from seven 3CAD categories, one third of them anomalous. Each
part appears three times, as captured, in simulated low light and with simulated blur, at a
severity of 3 to 5 fixed by hash. That makes 3,150 captures. The confirmation read them once,
on 9 November 2026, with nothing refitted and no threshold retuned.

```mermaid
pie showData
    title Where the 3,150 hold-out captures went
    "Decided automatically and right" : 2119
    "Decided automatically and wrong" : 197
    "Sent to a person" : 834
```

```mermaid
xychart-beta
    title "Hold-out accuracy if every capture were decided (%)"
    x-axis ["One look (STOP)", "Tuned cascade", "g5 policy"]
    y-axis "Accuracy (%)" 70 --> 90
    bar [78.4, 78.7, 84.4]
```

### The eleven checks

| group | check | required | g5 on the hold-out | 95% source bootstrap |
|---|---|---:|---:|---:|
| inspection | gain over STOP | ≥ 0.01 | **0.037** | 0.027 to 0.048 |
| inspection | gain over the tuned cascade | ≥ 0.005 | **0.037** | 0.026 to 0.049 |
| inspection | harmful-action rate | ≤ 10% | **2.2%** | |
| inspection | confirmation sources | ≥ 250 | **1,050** | |
| research | restoration harm reduction, against restoring with every option | ≥ 0.25 | **0.482** | |
| research | share of states restored | ≥ 3% | **66.9%** | |
| research | restorations per category | ≥ 3 | **300** | |
| research | sequential headroom | ≥ 0.02 | **0.108** | |
| research | gain over STOP in every category-held-out fold | ≥ 0.01 each | **7 of 7**, lowest 0.014 | |
| deployment | error among automatic decisions (selective risk) | ≤ 10% | **8.5%** | |
| deployment | share decided automatically (coverage) | ≥ 50% | **73.5%** | |

### A table that carries to a category it never saw

For each category, the project refitted the policy table on the other six and scored it on the
seventh. Every fold cleared the 0.01 floor. Each category keeps its own classifiers.

```mermaid
xychart-beta
    title "Gain over STOP with the table fitted without that category"
    x-axis ["Camera_Cover", "Ipad", "Middle_Frame", "New_Ipad", "Pc", "Copper_Stator", "Iron_Stator"]
    y-axis "Utility gain" 0 --> 0.06
    bar [0.051, 0.046, 0.033, 0.039, 0.033, 0.014, 0.037]
    line [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01]
```

| category | fold gain |
|---|---:|
| Aluminum_Camera_Cover | 0.051 |
| Aluminum_Ipad | 0.046 |
| Aluminum_Middle_Frame | 0.033 |
| Aluminum_New_Ipad | 0.039 |
| Aluminum_Pc | 0.033 |
| Copper_Stator | 0.014 |
| Iron_Stator | 0.037 |

The line in the chart marks the 0.01 floor each fold had to clear.

### What the policy did

| | |
|---|---|
| captures left unrestored | 1,043 |
| captures restored with unsharp masking | 1,057 |
| captures restored with the learned restorer | 1,050, of which 22.2% were fused with the unrestored look |
| second looks at 512 px | 8.8% of captures |
| restorations that fixed a wrong answer | 9.2% of restored captures |
| restorations that broke a right answer | 2.4% of restored captures, against 4.6% when every option is applied to every capture |
| hindsight oracle over the same actions | 0.108 utility above the policy |

### Automatic decisions by true class

| | called ANOMALOUS | called NORMAL | total |
|---|---:|---:|---:|
| anomalous captures | 558 | 146 | 704 |
| normal captures | 51 | 1,561 | 1,612 |

Where a missed defect costs more than a false alarm, the critical-part switch sends every
automatic NORMAL to a person. On the hold-out's counts, 609 captures (19.3%) would then have
stayed automatic, all of them ANOMALOUS calls.

### The same decisions in deployment

`scripts/deploy/parity.py` ran the deployed inspector on all 3,150 hold-out states and compared
every decision with the recorded confirmation outcome.

| runtime | identical in every respect | labels that differ | accuracy | automatic coverage | automatic error | median time | 95th percentile |
|---|---:|---:|---:|---:|---:|---:|---:|
| recorded confirmation | | | 84.4% | 73.5% | 8.51% | | |
| PyTorch, RTX 4050 | 3,149 of 3,150 | 0 | 84.4% | 73.5% | 8.51% | 9.4 ms | 26 ms |
| ONNX Runtime, CPU | 3,145 of 3,150 | 2, one each way | 84.4% | 73.6% | 8.46% | 0.12 s | 0.55 s |

On PyTorch, the one difference took the same path to the same label; its confidence sat on the
review threshold and landed on the other side. On ONNX Runtime, the five differences sat next
to a policy threshold: the confirmation ran in half precision on the GPU, and ONNX Runtime runs
in single precision on the CPU. Mean cost was 0.449 units on PyTorch, as recorded, and 0.450 on
ONNX Runtime.

## How the evidence was produced

Every result in this repository follows the same rules:

- **Frozen pools.** The project fixed every pool by hash rank before training any classifier.
- **Development only.** Policies fit on development data alone.
- **Pre-registration.** A dated design, approved before its runner exists, fixes the rules a
  stage must meet.
- **Seals.** A seal binds the plan, the models, the policy and every runner's code by sha256.
  Editing any of them voids it.
- **One-shot confirmations.** Each confirmation runs once, after the owner approves it. An
  append-only registry reserves the attempt before any outcome exists.
- **Early stops.** A design that misses a development rule seals nothing, and its hold-out stays
  unread.
- **No reuse.** Images already scored never count as fresh evidence.

### The frozen gate

`configs/voi_protocol_v5.yaml` and `src/activevision/decision/gates.py` define eleven checks in
three groups. Research authorisation needs every inspection and research check. Deployment
needs all eleven.

```mermaid
flowchart TB
    INS["<b>Inspection, 4 checks</b><br/>gain over STOP ≥ 0.01<br/>gain over cascade ≥ 0.005<br/>harmful actions ≤ 10%<br/>sources ≥ 250"]
    RES["<b>Research, 5 checks</b><br/>harm reduction ≥ 0.25<br/>states restored ≥ 3%<br/>restorations per category ≥ 3<br/>sequential headroom ≥ 0.02<br/>each held-out fold ≥ 0.01"]
    DEP["<b>Deployment, 2 checks</b><br/>selective risk ≤ 10%<br/>coverage ≥ 50%"]
    INS --> RA(["Research authorised"])
    RES --> RA
    RA --> DA(["Deployment authorised"])
    DEP --> DA
```

### The life of a design

```mermaid
stateDiagram-v2
    state "Pre-registered" as PRE
    state "Development" as DEV
    state "Stopped, nothing sealed" as STOP
    state "Calibration screen" as CAL
    state "Sealed" as SEAL
    state "One-shot confirmation" as CONF
    state "GO" as GO
    state "NO_GO" as NOGO
    state "Deployed" as DEPL
    [*] --> PRE: owner approves the design
    PRE --> DEV: fit on development data
    DEV --> STOP: misses a rule
    DEV --> CAL: meets every rule
    CAL --> SEAL: screen passes
    SEAL --> CONF: owner authorises one read
    CONF --> GO: every check passes
    CONF --> NOGO: any check fails
    GO --> DEPL: export-bundle
    STOP --> [*]
    NOGO --> [*]
```

### The 3CAD data and its pools

3CAD (Yang et al., AAAI 2025) holds aluminium, copper and iron parts. The project downloaded it
on 7 November 2026, and no earlier stage had read it. An audit before any scoring found that
image size carried label information, so the project changed the population before training.

```mermaid
flowchart TD
    A["3CAD: 27,039 images in 8 categories"] --> B["Audit before any scoring"]
    B --> C["Keep one image size per category,<br/>drop Aluminum_New_Middle_Frame with 72 sizes,<br/>drop byte-identical and near-identical copies"]
    C --> D["16,121 images in 7 categories"]
    D --> E["Pools fixed by hash rank before any training,<br/>one third anomalous in each"]
    E --> P1["Development: 1,260 sources<br/>fits looks, restorer, recogniser and table"]
    E --> P2["Calibration: 840 sources, 2,520 captures<br/>screen and review threshold"]
    E --> P3["Hold-out: 1,050 sources, 3,150 captures<br/>read once, on 9 November 2026"]
```

### Degradation and classifiers

- **Degradation.** The project degrades images on five axes: blur, downsampling, noise, JPEG
  and low light. It degrades at native resolution, and each ladder is calibrated so that a
  severity means the same measured damage whatever the source size. g5's population uses clean
  captures, low light and blur, at severities 3 to 5.
- **Classifiers.** Every classifier is supervised. On MVTec, VisA and MPDD they train with
  CutPaste positives; on 3CAD they train on the dataset's own anomalous images. Their accuracy
  answers a different question from unsupervised anomaly-detection leaderboards.
- **Statistics.** g5's intervals come from a source-level bootstrap (2,000 draws). Category
  transfer uses leave-one-category-out folds. Review thresholds use exact binomial bounds tested
  in a fixed sequence, so searching many thresholds does not spend the error allowance twice.

## Research journey

ActiveVision began as a reinforcement-learning design: an agent choosing where to look and when
to call classical, GAN or diffusion restoration. Before committing GPU hours to that agent, the
project required a cheaper value-of-information policy to beat fixed inspection under a frozen
gate. That gate shaped every later stage, and the policy that passed it is a compact table
policy with cheap restoration.

```mermaid
timeline
    title ActiveVision, August to November 2026
    August : Step 1 design and restoration tiers
           : MVTec Phase 3, oracle headroom of 20 to 39 points
           : Action ledger and the frozen VOI gate
    September to October : Utility and harm heads with safety bounds
                         : Sealed confirmation workflow
                         : VisA workflow and joint policies
    5 to 9 November : VisA v5 passes its sealed hold-out
                    : Gated restoration on MVTec and MPDD
                    : 3CAD g1 to g5, and g5 passes 11 of 11
    11 to 29 November : Bundle, inspector, CLI and desktop app
                      : ONNX app, review log, critical switch
                      : g6 sealed, and the final report
```

| stage | what it tested | outcome |
|---|---|---|
| MVTec AD, Phase 3 | Hindsight headroom over crops and resolutions, 5 categories × 5 split seeds | Headroom of 20.0 to 39.4 points, larger for smaller defects (Pearson −0.82 against defect area); 74 of 75 kill-check cells clear 2 points |
| MVTec decision layer | A counterfactual ledger, utility and harm heads, a harm cutoff chosen on calibration only | Harmful actions fell from 14.1% to 6.4% while keeping a 4.6-point gain over STOP |
| VisA v1 to v4 | Joint policies, re-split and three-seed ensemble classifiers, per-category thresholds | v3 passed fresh calibration on 1,512 sources; the gate rejected v4 on its sealed hold-out by 0.56 points of harm |
| **VisA v5** | Harm-penalised re-inspection thresholds on a 252-source sealed hold-out | **All four inspection checks passed**: gain over STOP 0.081, harm 3.7%, accuracy from 66.8% to 76.6% |
| MVTec r1, MPDD m1 | Gated classical restoration on new categories | Gating cut restoration harm by up to 60% against ungated restoration; both stopped at their development gain rules |
| 3CAD g1, g2 | Restoration-aware looks; a dedicated 512 px second look and a learned re-inspection gate | The 512 px look lifted development accuracy from 80.3% to 90.3%, and Copper_Stator's AUROC from 0.68 to 0.91; a plain cascade captured that gain, so both stopped in development |
| 3CAD g3, g4 | Clean-trained looks behind a restoration table keyed by the recognised condition | Both sealed; g4's calibration screen passed |
| **3CAD g5** | g4, with the learned look fused with the unrestored look when unsure | **11 of 11 checks on the sealed hold-out** |
| Deployment | Bundle, inspector, CLI, desktop app, ONNX runtime | Parity of 3,149 of 3,150 decisions on PyTorch and 3,145 on ONNX Runtime |
| 3CAD g6 | Separate review thresholds for NORMAL and ANOMALOUS calls, with an escape target | Fitted and sealed (`t_N` = 0.09, `t_A` = 0.41); in sample, the share of anomalous captures passed automatically fell from 12.6% to 7.5% at 67.7% coverage. Its one-shot confirmation on people-labelled captures is implemented in `cad3_g6_confirm.py` |
| MPDD g5 | g5's design refitted on a second dataset | Stopped at its development rules: on MPDD, no restoration on the menu improved the 128 px look under low light |

### Key findings

1. **Where you look matters most for small defects.** On MVTec, the hindsight oracle beats the
   full-image classifier by 20 to 39 points, and the gap grows as defects shrink. A 0.29% defect
   on `screw` covers about 7 × 7 pixels at 128 px.
2. **Cheap restoration, chosen per capture, pays in front of clean-trained looks.** On 3CAD, g5
   beat a tuned cascade by 0.037 on unseen parts. Its restorations fixed 9.2% of the captures
   they touched and broke 2.4%.
3. **Generative restoration costs too much at this price.** Real-ESRGAN costs 12.8 units and
   SD-Turbo 228. Unconditional SD-Turbo fixed 47 of 324 MVTec decisions and broke 78.
4. **Gating decides whether restoration helps.** Candidate actions on MVTec fixed 4,878
   decisions and broke 5,291, so a useful policy has to predict which action helps. Gating cut
   restoration harm by up to 60%.
5. **Selective re-inspection beats fixed inspection.** VisA v5 passed every inspection check on
   its sealed hold-out, with 3.7% harm.
6. **Cheap parameter jitter flags errors better than diffusion disagreement.** Error-flag recall
   was 0.224 for jitter against 0.135 for SD-Turbo. A continuous disagreement score reaches 51%
   recall at 56% precision, which makes it a way to prioritise review.

[REPORT.md](REPORT.md) gives every number with the record it comes from.

## Architecture

ActiveVision is one Python package with two halves that share code and follow different
rules. The research half decides whether a policy may be used. The deployment half uses a
policy the research half has authorised, and nothing else.

```mermaid
flowchart TB
    subgraph BLOCKS["Shared building blocks"]
        direction LR
        DATA["data/ and models/<br/>readers, splits, CutPaste,<br/>degradation, backbones"]
        RESTO["restoration/<br/>classical, Real-ESRGAN,<br/>SD-Turbo, gating"]
        DEC["decision/<br/>gate, protocol, VOI policies,<br/>selective thresholds, risk bounds"]
    end
    RUN["experiments/<br/>59 runners, from MVTec<br/>baselines to 3CAD g6"]
    RL["rl/<br/>Gymnasium environment,<br/>MaskablePPO trainer"]
    subgraph DEPLOY["deploy/"]
        BUN["bundle.py<br/>export and verify"]
        INSP["inspector.py and backends.py<br/>one capture at a time,<br/>on PyTorch or ONNX Runtime"]
        UI["cli.py, gui.py, reviews.py"]
    end
    REPRO["repro.py<br/>lock, backup, verify, restore"]
    BLOCKS --> RUN
    BLOCKS --> RL
    RUN -- "sealed artifacts" --> BUN
    RUN -- "the same gate, tree walk<br/>and restorer functions" --> INSP
    BUN --> INSP
    INSP --> UI
    REPRO -. "pins and backs up" .-> BUN
```

The chain of custody runs from the seal to every logged decision:

```mermaid
flowchart TB
    S["Seal: sha256 of inputs,<br/>fitted objects and runner source"] --> REG["Append-only attempt registry,<br/>reserved before any outcome"]
    REG --> RES["Result record:<br/>cad3_g5_confirmation_result.json"]
    RES --> EXP["export-bundle re-verifies<br/>the seal and the verdict"]
    S --> EXP
    EXP --> MAN["Bundle manifest:<br/>sha256 for each of 44 files"]
    MAN --> LOAD["Inspector refuses a changed,<br/>missing or extra file"]
    LOAD --> AUD["Audit log: the bundle's hash<br/>on every decision"]
```

### Design decisions

| decision | why | cost accepted |
|---|---|---|
| **One package, two halves.** `activevision.deploy` imports the research modules' own functions for the gate statistics, the tree walk, the degradations, the classical restorers and the calibration. | The inspector computes the same numbers the confirmation measured, by construction. | The PyTorch application ships the research modules, and pandas with them. |
| **A bundle of plain files, verified by hash.** Torch state dicts loaded with `weights_only`, or ONNX graphs, an `.npz` of the recogniser's trees and one JSON manifest. | No pickle runs at deployment, and nothing breaks across scikit-learn versions. | About 600 MB (fourteen ResNet-18 looks), so `export-bundle` builds it locally and git does not hold it. |
| **A lazy inspector.** It takes the policy's steps in order and stops when the policy does. | A clean capture the first look is sure of costs one gate call and one 128 px pass. | Its path has to match the exhaustive research scorer's; the parity runs and `tests/test_deploy.py` check that. |
| **A Tkinter application, packaged as a folder.** | No new dependency; all logic lives in the tested inspector. | The PyTorch build is 5.1 GB because of CUDA libraries. |
| **A second runtime, ONNX, checked twice.** The export compares each converted network with its PyTorch original; parity checks the whole policy. | The application drops to 0.8 GB and runs without PyTorch. The check caught a real exporter bug in `pixel_unshuffle`. | A few small helpers live as copies in `deploy/mirror.py`, kept equal to the research originals by tests. |

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) covers each decision in full.

## Quick start

### Environment

Use `py -3.14` for every command. It is the interpreter with CUDA PyTorch on the development
machine; bare `python` resolves to a 3.13 shim without PyTorch.

| | |
|---|---|
| GPU | NVIDIA RTX 4050 Laptop, 6,141 MiB |
| Python | 3.14.2 |
| PyTorch | 2.10.0+cu128, torchvision 0.25.0 |
| Classifiers | timm 1.0.24 (ResNet-18 looks), scikit-learn 1.8 (recogniser fitting) |
| Restoration | OpenCV (classical), spandrel 0.4.2 (Real-ESRGAN), diffusers 0.37.1 (SD-Turbo) |
| RL | stable-baselines3 2.9.0, sb3-contrib 2.9.0, gymnasium 0.29.1 |
| Deployment | ONNX 1.17+, ONNX Runtime 1.20+, Tkinter, PyInstaller |

### Install

The package does not list PyTorch, so pip never replaces a CUDA build with a CPU one. Install
`torch` and `torchvision` for your machine first, then pick the extras you need:

```bash
py -3.14 -m pip install -e ".[deploy,onnx]"
```

```bash
py -3.14 -m pip install -e ".[rl,restoration,onnx,dev]"
```

The first line installs what inspection needs. The second installs the research stack and the
development tools. `lock-windows-cuda.txt` pins the exact package set the confirmed policy runs
on.

### Export, verify and inspect

Export the policy from its sealed research artifacts. The command refuses unless the seal still
verifies and the recorded confirmation authorised deployment:

```bash
activevision export-bundle outputs/deploy/cad3_g5
```

```bash
activevision verify --bundle outputs/deploy/cad3_g5
```

`verify` prints the bundle's hash, the 44 verified files, `CAD3_G5_RESEARCH_AND_DEPLOYMENT_GO`,
`11 of 11` checks and the scope.

Inspect one image, or a whole folder:

```bash
activevision inspect part.png --category Copper_Stator
```

```bash
activevision inspect parts/ --category Copper_Stator --csv results.csv --audit audit.jsonl
```

Show the policy at work on a degraded capture, using the confirmed population's own
degradation code and seed:

```bash
activevision inspect part.png --category Copper_Stator --simulate lowlight:4
```

Record what a person found, as labelled data for a later design:

```bash
activevision review part.png --category Copper_Stator --label anomalous --note "scratch, left edge"
```

```bash
activevision reviews --export labels.csv
```

Open the desktop application:

```bash
activevision gui
```

### Use it from Python

```python
from activevision.deploy import bundle, inspector

policy = inspector.Inspector(bundle.load("outputs/deploy/cad3_g5"))
capture, digest = inspector.read_capture("part.png")
decision = policy.inspect(capture, "Copper_Stator", critical=False)
print(decision.verdict, decision.confidence, decision.cost_units)
for step in decision.steps:
    print(step)
```

`decision.verdict` is `NORMAL`, `ANOMALOUS` or `REVIEW`. `decision.to_dict()` gives the full
record the audit log stores.

## Command reference

| command | what it does | options |
|---|---|---|
| `activevision export-bundle OUT` | Re-verifies the g5 seal and the recorded verdict, then writes a hash-verified bundle | `--samples N`: sample images per category and class (default 2, `0` for none) |
| `activevision export-onnx SRC OUT` | Converts a PyTorch bundle for ONNX Runtime; refuses if any probability moves by more than 1e-4 or a restored pixel by more than one level | |
| `activevision verify` | Checks every file's hash and prints the authorisation and scope | `--bundle DIR` |
| `activevision inspect PATH` | Inspects an image or a folder; prints one JSON line per image | `--category` (required), `--simulate lowlight:4` or `blur:3`, `--critical`, `--device cuda\|cpu`, `--csv FILE`, `--audit FILE`, `--bundle DIR` |
| `activevision review PATH` | Inspects one image and appends a person's label to the review log | `--label normal\|anomalous` (required), `--reviewer`, `--note`, `--log FILE`, plus the `inspect` options except `--csv` and `--audit` |
| `activevision reviews` | Summarises the review log: entries, parts, conflicts, agreement, missed defects and false alarms among audits | `--export CSV`, `--log FILE`, `--bundle DIR` |
| `activevision gui` | Opens the desktop application | `--bundle DIR` |

Without `--bundle`, a command uses `outputs/deploy/cad3_g5`, or the `bundle/` folder beside a
packaged `ActiveVision.exe`. An ONNX bundle runs on ONNX Runtime and imports neither PyTorch nor
pandas.

**What a decision records.** Each JSON line, CSV row and audit entry carries the verdict, label,
probability and confidence, the recognised condition, the restoration, whether the policy fused
or took a second look, whether the capture was in scope, the cost in units, the time taken and
every step. The audit entry adds the time, the bundle's hash, the image's path and sha256, any
simulated condition and the category hint. The audit log is append-only.

**What a review records.** Each line in `reviews.jsonl` holds the policy's verdict, label and
confidence, the person's label, whether they agree, the reviewer, the note and the reason the
person looked: `review` when the policy sent the capture to a person, `audit` when a person
checked an automatic decision. Labels never change the policy.

## Desktop application

![A low-light capture, restored before the first look](docs/images/app_lowlight.png)

Choose a category, pick a sample or open an image, simulate low light or blur if you want to,
tick "Critical part" if every NORMAL should go to a person, and press **Inspect**. The window
shows:

- the capture, and what the first and second looks saw;
- the verdict: NORMAL, ANOMALOUS or SEND TO REVIEW;
- every step the policy took, with its cost;
- for samples, whether an automatic decision matched the known label;
- two buttons, "It is normal" and "It is anomalous", that record what a person found.

"Inspect a folder…" runs every image in a folder and saves the results as CSV. "Evidence…"
shows the eleven gate checks and the scope.

### Build the Windows application

```mermaid
flowchart TB
    A["Sealed files in outputs/"] --> B["activevision export-bundle"]
    B --> C["PyTorch bundle, about 600 MB"]
    C --> D["activevision export-onnx<br/>with a conversion check"]
    D --> E["ONNX bundle"]
    E --> F["packaging/build_exe.py"]
    C --> G["packaging/build_exe.py<br/>--runtime torch"]
    F --> H["dist/app/ActiveVision<br/>0.8 GB, runs on the CPU"]
    G --> I["dist/app-cuda/ActiveVision<br/>5.1 GB, uses an NVIDIA GPU"]
```

```bash
py -3.14 packaging/build_exe.py
```

```bash
py -3.14 packaging/build_exe.py --runtime torch
```

| build | size | runtime | time per capture |
|---|---:|---|---|
| `dist/app/ActiveVision/` (default) | 0.8 GB, of which the bundle is 0.6 GB | ONNX Runtime on the CPU | median 0.12 s, 95th percentile 0.55 s |
| `dist/app-cuda/ActiveVision/` | 5.1 GB, of which PyTorch and CUDA are 4.2 GB | PyTorch on an NVIDIA GPU | median about 10 ms, 95th percentile under 30 ms |

Copy the folder to another Windows machine as a whole; the bundle sits beside the executable
and the application verifies it at start. Check a built application without opening a window:

```bash
dist/app/ActiveVision/ActiveVision.exe --self-test self_test.json
```

The self-test inspects every bundled sample as captured, in simulated low light and with
simulated blur, and writes each decision to the JSON file.

## Reproducibility and integrity

The sealed files live under `outputs/`, which git does not track: the looks, the restorer, the
ledgers, the fitted policy and the seal. The seal records each one by absolute path and sha256.

**Pin the environment.** `lock-windows-cuda.txt` pins every package the project, its
deployment and the application build use, together with the Python version:

```bash
py -3.14 -I -m activevision.repro check
```

The command prints any difference and exits with status 1. After a deliberate upgrade, re-run
the parity check before writing a new lock with `activevision.repro lock`.

**Back up the sealed files** to another disk:

```bash
py -3.14 -I -m activevision.repro backup E:/ActiveVision-backup
```

```bash
py -3.14 -I -m activevision.repro verify E:/ActiveVision-backup
```

```bash
py -3.14 -I -m activevision.repro restore E:/ActiveVision-backup
```

`backup` copies every file the g4, g5 and g6 seals and plans bind, their stage folders, the
seals and both bundles, then re-hashes every copy. `verify` re-checks a backup at any time.
`restore` copies back only missing files, and stops before copying anything if a present file
differs. Restore into a checkout at the original path, because the seal records absolute paths.
Two draft releases of this private repository hold an off-machine copy.

**Integrity record.** The repository keeps the evidence that makes the history auditable:

- `artifacts/cad3_attempts_g5/` and `artifacts/voi_confirmation_attempts_v5/`: the append-only
  attempt registries, with each exposure reserved before any outcome existed;
- `artifacts/commit_hash_map_2026-11-07.json` and `artifacts/commit_hash_map_2026-11-25.json`:
  maps from old to new commit hashes after two history rewrites, so run provenance that names an
  old hash still resolves;
- `.gitattributes`: pins line endings, so every file keeps the bytes its seal binds;
- `artifacts/mpdd_m1_contract_amendment.json`: the one contract hash amended before any outcome
  was read.

## Testing and CI

The suite holds 1,154 tests in 92 files. On the development machine, 1,153 pass and one skips
by design, because simulated low light does not depend on resolution. The tests cover:

- **Policy parity.** `tests/test_deploy.py` checks the inspector's decisions against the
  research outcomes on synthetic data, across every branch of the policy, on both runtimes.
- **Runtime isolation.** The ONNX inspection runs with PyTorch, pandas and scikit-learn blocked,
  and each helper copied into `deploy/mirror.py` must equal its research original.
- **Refusals.** A bundle loads only if every file matches its manifest and its policy was
  authorised; export needs the gate's deployment authorisation under the same seal; the
  inspector refuses inputs it was not built for.
- **Every pre-registered runner.** Each 3CAD, MPDD and VisA runner has tests for its rules,
  splits, seals and one-shot guards.
- **Statistics.** Risk bounds, selective thresholds, bootstrap intervals and category folds.
- **Determinism and regression.** Seeded runs reproduce exactly, and an armed regression guard
  compares checkpoints with recorded references.

```mermaid
flowchart TB
    P["push or pull request"] --> U["Ubuntu job"]
    P --> W["Windows job"]
    U --> U1["CPU PyTorch and all extras"] --> U2["ruff check"] --> U3["pytest, not cuda"] --> U4["build wheel and sdist"]
    W --> W1["CPU PyTorch and all extras"] --> W2["pytest, not cuda"]
```

Run the same checks locally:

```bash
py -3.14 -m ruff check .
```

```bash
py -3.14 -m pytest -m "not cuda"
```

Tests that need a GPU carry the `cuda` marker; slow ones carry `slow`.

## Repository layout

```text
.
├── src/activevision/
│   ├── data/             MVTec reader, supervised re-split, CutPaste positives, 5-axis degradation
│   ├── models/           backbone factory (MobileNetV3-Small, ResNet18, ViT-S, DeiT-S) and classifier
│   ├── restoration/      Tier 1 classical, Tier 2 Real-ESRGAN via spandrel, Tier 3 SD-Turbo,
│   │                     consistency scorer, gating
│   ├── decision/         frozen gate, protocol, VOI policies, selective thresholds, risk bounds
│   ├── experiments/      one runner per experiment; cad3_g*.py are the pre-registered 3CAD designs
│   ├── deploy/           bundle, ONNX export, inspector, backends, review log, CLI, desktop app
│   ├── rl/               action space, reward, Gymnasium environment, MaskablePPO trainer
│   ├── crops.py          crop and zoom grid shared by the oracle and the RL action space
│   ├── repro.py          environment lock; backup, verify and restore of the sealed files
│   └── ...               calibration, metrics, seeding, VRAM checks, artifact helpers
├── tests/                92 test files
├── configs/              protocols, budgets and experiment configs (voi_protocol_v5.yaml is the gate)
├── artifacts/            result records, seals, attempt registries, parity runs, explorations
├── docs/
│   ├── ARCHITECTURE.md   how research and deployment fit together
│   ├── DEPLOYMENT.md     the bundle, the application, the audit log and the scope
│   ├── images/           application screenshots
│   └── superpowers/specs/  20 dated designs and recommendations
├── scripts/              preflight, synthetic data, benchmarks, deploy parity, explorations
├── packaging/            Windows application build (PyInstaller)
├── checkpoints/          small synthetic-phase checkpoints, kept for provenance
├── REPORT.md             the full research report
├── RESULTS.md            the MVTec Phase 3 results
├── RESUME.md             stage-by-stage record
├── pyproject.toml        package, extras and the activevision command
└── lock-windows-cuda.txt the pinned environment
```

`data/`, `outputs/`, `build/` and `dist/` stay out of git: datasets, sealed run outputs and build
products.

## Reproducing the research stages

The 3CAD, MPDD and VisA designs run stage by stage, as their specs in
`docs/superpowers/specs/` describe. The sections below cover the MVTec phase and the decision
layer.

<details>
<summary><b>MVTec Phase 3: synthetic stand-in, baselines and the oracle</b></summary>

```bash
py -3.14 scripts/make_synthetic_data.py
```

```bash
py -3.14 scripts/preflight.py --config configs/step1_oracle.yaml
```

```bash
py -3.14 -m activevision.experiments.defect_stats --dataset-root outputs/synthetic_mvtec
```

```bash
py -3.14 -m activevision.experiments.train_baseline --config configs/step1_oracle.yaml
```

```bash
py -3.14 -m activevision.experiments.oracle_crop --config configs/step1_oracle.yaml
```

```bash
py -3.14 scripts/benchmark_backbones.py --batch-size 1
```

```bash
py -3.14 scripts/report_phase3.py --config configs/mvtec.yaml
```

`scripts/report_phase3.py` regenerates every table in [RESULTS.md](RESULTS.md) and refuses
stale inputs. On MVTec, the tuned cascade matched full-image accuracy (0.635 against 0.633) at
0.89 of the cost.

| method | accuracy | mean cost |
|---|---|---|
| E, tuned cascade | 0.635 ± 0.149 | 0.891 |
| A, full image | 0.633 ± 0.134 | 1.000 |
| D, confidence heuristic | 0.561 ± 0.098 | 3.698 |
| B, fixed resolution | 0.552 ± 0.094 | 0.250 |
| C, random | 0.510 ± 0.071 | 2.287 |

</details>

<details>
<summary><b>The pre-training evidence gate</b></summary>

The expensive MVTec policy sweep sits behind a gate. The default command completes the
fixed-baseline matrix, the consistency experiments, the unified action ledger, the
source-grouped calibration splits, the calibrated risk-coverage evaluation, the VOI feature
audit, dependency checks, real-checkpoint inference and VRAM checks. It freezes budgets and
go/no-go rules, then stops at `READY_FOR_TRAINING`:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_pretraining_protocol.ps1
```

Progress goes to `outputs/protocol/STATUS.json`, with one log per stage. Every stage writes
atomically and resumes completed units after an interruption. Training needs an explicit flag:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_pretraining_protocol.ps1 -StartTraining
```

With that flag, the runner fits the small VOI estimator first and applies the frozen research
gate. PPO starts only after the VOI policy beats STOP and the paired tuned cascade, reduces
harmful restoration calls and shows measured sequential-oracle headroom.

</details>

<details>
<summary><b>The value-of-information decision layer</b></summary>

The decision layer treats each crop, resolution change and restoration call as a
counterfactual action with measured utility. Build the resumable validation ledger without
training:

```powershell
py -3.14 -m activevision.experiments.action_ledger --config configs/mvtec.yaml
py -3.14 -m activevision.experiments.evaluate_action_ledger --config configs/mvtec.yaml
py -3.14 -m activevision.experiments.unify_action_ledger --config configs/mvtec.yaml
py -3.14 -m activevision.experiments.paired_cascade --config configs/mvtec.yaml
py -3.14 -m activevision.experiments.sequential_oracle --config configs/mvtec.yaml
py -3.14 -m activevision.experiments.split_consistency --config configs/mvtec.yaml
py -3.14 -m activevision.experiments.audit_voi_model --config configs/mvtec.yaml
py -3.14 -m activevision.experiments.freeze_voi_protocol --config configs/mvtec.yaml
```

- **Fitting is explicit.** `audit_voi_model` fits nothing unless it receives both `--fit` and
  `--authorize-training`. It reports calibration, test, category-held-out and seed-held-out
  metrics.
- **Two heads.** The estimator has separate nonlinear utility and harm heads, trained on
  development rows only. A fail-closed harm cutoff comes from the calibration split alone, by
  maximising utility under a 95% one-sided harmful-action bound. STOP stays available at every
  cutoff.
- **A guarded inference boundary.** `scripts/voi_decide.py` verifies the model, audit, ledger,
  protocol and feature-schema hashes, rejects target-only fields, filters unaffordable and
  harm-unsafe actions, and explains every candidate, with STOP as the fallback.
- **Honest labelling.** Every frozen-test evaluation lands in an append-only registry; reuse
  of the same population is labelled `corrective`, never confirmatory.
- **The v5 cycle.** It adds pairwise ranking, source-grouped calibration with conformal and
  simultaneous Hoeffding bounds, and an external confirmation manifest whose every file the
  freezer verifies by sha256. [docs/VOI_V5_WORKFLOW.md](docs/VOI_V5_WORKFLOW.md) and
  [docs/VOI_VISA_WORKFLOW.md](docs/VOI_VISA_WORKFLOW.md) walk through it.

```powershell
py -3.14 -m activevision.experiments.freeze_voi_protocol_v5 `
  --confirmation-manifest path/to/external_confirmation.csv `
  --exposure-record path/to/acquisition_exposure.json
py -3.14 -m activevision.experiments.train_voi_v5
```

Fit an abstention threshold on the calibration partition and score it on the separate test
partition:

```powershell
py -3.14 -m activevision.experiments.risk_coverage `
  --input outputs/mvtec/consistency_test_diffusion.csv `
  --calibration-input outputs/mvtec/consistency_calibration_diffusion.csv `
  --target-risks 0.10 `
  --output-prefix outputs/mvtec/risk_coverage_diffusion_calibrated
```

The command rejects one file serving both roles. Create or verify the artifact inventory,
without MVTec source images:

```powershell
py -3.14 scripts/pretraining_artifact_bundle.py manifest
py -3.14 scripts/pretraining_artifact_bundle.py verify
```

</details>

<details>
<summary><b>Configs</b></summary>

| file | purpose |
|---|---|
| `configs/voi_protocol_v5.yaml` | The frozen eleven-check gate |
| `configs/mvtec.yaml` | Frozen five-category MVTec evaluation protocol |
| `configs/mvtec_hard.yaml` | Severity-4 PPO protocol |
| `configs/step1_oracle.yaml` | Step 1 run with pretrained weights; fails loudly without them |
| `configs/step1_plumbing.yaml` | Plumbing check with random weights; rows record `weights_source=random` |
| `configs/step1_vit_s.yaml` | ViT-S backbone ablation |
| `configs/step2_ppo.yaml`, `configs/step2_ppo_vit_s.yaml` | PPO policy, with ResNet or ViT-S |
| `configs/visa_*.json`, `configs/voi_*.json` | VisA baselines and VOI policy variants |
| `configs/voi_confirmation_manifest.schema.json` | Columns an external confirmation manifest must carry |

</details>

<details>
<summary><b>Hardware measurements</b></summary>

Restoration tiers, 15 iterations at 128 px on the RTX 4050, normalised by a 6.59 ms ResNet18
pass:

| tier | implementation | latency | cost (forward passes) |
|---|---|---|---|
| 1 | CLAHE, unsharp masking and bilateral filter | 0.93 ms | 0.14 |
| 2 | Real-ESRGAN ×4 via spandrel | 86.0 ms | 13.05 |
| 3 | SD-Turbo, resident | 1.324 s | 200.81 |
| 3 | SD-Turbo, load-swapped | 4.099 s | 621.87 |

Backbones, `scripts/benchmark_backbones.py`, fp16 at 224 px:

| backbone | parameters | ms per image, batch 1 | ms per image, batch 8 | VRAM |
|---|---|---|---|---|
| MobileNetV3-Small | 0.93 M | 6.13 | 0.68 | 8 MiB |
| ResNet18 | 11.18 M | **2.52** | **0.44** | 47 MiB |
| ViT-S/16 | 21.67 M | 7.04 | 0.82 | 88 MiB |
| DeiT-S/16 | 21.67 M | 7.12 | 0.82 | 88 MiB |
| ViT-B/16 | 85.80 M | 8.70 | 3.88 | 341 MiB |

ResNet18 runs about 2.4 times faster than MobileNetV3-Small at batch 1: depthwise convolutions
are bound by kernel launches on a modern GPU, so parameter count does not predict latency.
Batching is worth about 9 times on MobileNetV3-Small.

</details>

<details>
<summary><b>Engineering notes</b></summary>

- **Datasets stay outside the repository.** MVTec AD is registration- and licence-gated.
  `scripts/make_synthetic_data.py` builds a layout-compatible stand-in; point `dataset_root` at
  the real data when you have it.
- **MVTec ships no positive training images.** The code builds a supervised split from a
  stratified re-split of `test/` plus CutPaste positives, and writes it to a manifest.
- **MVTec images are clean.** The degradation protocol gives the restoration branch an input
  distribution to act on.
- **Do not install `realesrgan` or `basicsr`.** `basicsr` fails its wheel build on Python 3.14
  and imports a module torchvision removed in 0.17. Tier 2 uses `spandrel`.
- **Tier 2 stays feed-forward.** A second latent diffusion rung would flatten the price
  gradient and leave the escalation ladder with one rung; Tier 3 is the only diffusion tier.
- **Pretrained weights fail loudly.** A silent fall back to random weights would produce
  plausible numbers and void the comparison. Set `pretrained: false` for a random-weights run;
  result rows record `weights_source`.
- **Sealed runners never change.** The seals hash the 3CAD runners and their exploration
  scripts as they ran, which is why `pyproject.toml` exempts a few of them from lint rules. Add
  new behaviour in a new module.

</details>

## Glossary

| term | meaning |
|---|---|
| **Source** | One physical part image in a pool. |
| **Capture** or **state** | One source under one condition. g5's population has three per source: as captured, low light and blur. |
| **Look** | One pass of a category's ResNet-18 classifier, at 128 px or 512 px. |
| **STOP** | Accept the first 128 px look and do nothing more. Its utility is 0 by definition. |
| **Tuned cascade** | Look again whenever confidence `max(p, 1 − p)` falls below a threshold tuned on development data. |
| **Utility** | Change in correctness minus 0.05 times the incremental cost in units. |
| **Harmful action** | An action that turns a correct decision into a wrong one. |
| **Restoration harm reduction** | One minus the policy's harmful-restoration rate divided by the rate of applying every restoration to every capture. |
| **Selective risk** | The error rate among automatic decisions. |
| **Coverage** | The share of captures decided automatically. |
| **Sequential headroom** | How far a hindsight oracle over the same action sequences beats the policy: measured room for a sequential controller. |
| **Category-held-out fold** | Refit the policy table without one category, then score that category. |
| **λ** | The harm penalty in a policy's fitting objective. |
| **Pre-registration** | A dated design, approved before its runner exists, that fixes a stage's rules. |
| **Seal** | A record of the sha256 of every input file, fitted object and runner module. Any change voids it. |
| **Sealed** and **confirmed** | A sealed design is frozen. A confirmed design has also passed its one-shot hold-out. |
| **Development, calibration, hold-out** | Pools fixed by hash rank before training: fit on the first, screen and set thresholds on the second, confirm on the third. |
| **Bundle** | The deployable folder: looks, restorer, recogniser arrays, samples and a manifest of hashes. |
| **Parity** | Re-running the deployed inspector on every hold-out state and comparing each decision with the recorded outcome. |

## Documentation map

| document | read it for |
|---|---|
| [REPORT.md](REPORT.md) | The full research report: the gate, every dataset, every finding and the record behind each number |
| [RESULTS.md](RESULTS.md) | MVTec Phase 3 in depth: headroom, baselines, consistency, calibration and hardware |
| [RESUME.md](RESUME.md) | Every stage in order, with its status and record |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | How research and deployment are wired together, and why |
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | The bundle, the application, the audit and review logs, and the scope of the claim |
| [docs/VOI_V5_WORKFLOW.md](docs/VOI_V5_WORKFLOW.md) | The v5 research workflow: external evidence sealing, generation and paired evaluation |
| [docs/VOI_VISA_WORKFLOW.md](docs/VOI_VISA_WORKFLOW.md) | The VisA experiment workflow |
| [g5 design](docs/superpowers/specs/2026-11-09-cad3-g5-design.md) | The confirmed design, with its dated result |
| [docs/superpowers/specs/](docs/superpowers/specs/) | All 20 dated designs and recommendations |

## Data and licences

This repository includes no dataset, and its code downloads none.

| dataset | terms | used for |
|---|---|---|
| MVTec AD (Bergmann et al., CVPR 2019) | CC BY-NC-SA 4.0: non-commercial, with attribution | Phase 3 and restoration r1 |
| VisA | the dataset's own terms | the re-inspection experiments |
| MPDD | CC BY-NC-SA 4.0 | m1 and MPDD g5 |
| 3CAD (Yang et al., AAAI 2025) | **the authors state no licence** | the confirmed g5 policy |

Because 3CAD's authors state no licence, everything derived from it is for research and
demonstration only until they say otherwise:

- the g5 weights in the deployment bundle and the application;
- the sample images `export-bundle` copies into the bundle (`--samples 0` leaves them out);
- the two screenshots in `docs/images/`, which each show one 3CAD image.

Do not share the bundle or the application folder outside that use, and do not make this
repository public with those screenshots, without the authors' permission.
