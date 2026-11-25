# Deploying the confirmed policy

This covers the 3CAD g5 policy, the only one that has passed the frozen gate. The
design and its result are in `docs/superpowers/specs/2026-11-09-cad3-g5-design.md`.

## What the policy does with a capture

1. **Gate.** Eight statistics of the 128 px view go to a small recogniser, which names
   the capture condition: clean, low light or blur.
2. **Restore, by table.**
   - clean: no restoration;
   - blur: unsharp masking;
   - low light: the learned restorer (`task2`).
3. **First look** at 128 px, by the category's classifier.
4. **Fuse when unsure.** If the restored low-light look's confidence is below 0.7, it
   votes with the unrestored look. That costs one more 128 px pass.
5. **Second look** at 512 px, when the first look's confidence is below the table's
   bound (0.8 for clean captures; never for the other two).
6. **Review threshold.** If the final uncertainty is above 0.16, the decision goes to a
   person. Otherwise it is automatic.

Two checks sit around the policy. Neither changed a decision on the confirmed
population:
- **Scope guard.** If any of the eight gate statistics falls outside the range of the
  recogniser's training states, widened by a tenth of that range, the capture goes to a
  person whatever the policy says. It fired on none of the 3,150 hold-out states. It is
  coarse: it catches a blank frame, pure static and some very heavy noise, but not
  JPEG artefacts, low resolution or moderate noise.
- **Category hint.** If the file sits in a folder named after a different category
  than the one chosen, the command and the application say so. Nothing checks the
  image itself against the category, so choosing the wrong category still gives a
  confident and meaningless answer.

One switch is yours to set:
- **Critical part.** With `--critical`, or the application's "Critical part" box, every
  NORMAL goes to a person, however confident. ANOMALOUS calls are unaffected. No defect is
  then passed without a person, at the price of coverage: on the hold-out's counts, 609
  of 3,150 captures (19.3%) would have been decided automatically, all ANOMALOUS calls,
  and 51 of those were normal parts.

## What was measured

On the sealed hold-out (1,050 parts, 3,150 captures; a third each clean, low light and
blur), read once:

| | |
|---|---|
| decided automatically | 73.5% of captures |
| wrong among automatic decisions | 8.5% (gate ceiling: 10%) |
| accuracy if every capture were decided | 84.4% (one look alone: 78.4%) |
| captures restored | 66.9% |
| restorations that broke a correct answer | 2.4% (4.6% if every option were applied to every capture) |
| mean cost | 0.45 units (1 unit = one ResNet-18 pass at 128 px) |
| time per capture, RTX 4050 (PyTorch) | median about 10 ms, 95th percentile under 30 ms |
| time per capture, laptop CPU (ONNX Runtime) | median 0.12 s, 95th percentile 0.55 s |

The timings come from the parity runs (`artifacts/deploy_parity_cad3_g5.json` and
`artifacts/deploy_parity_cad3_g5_onnx.json`). The other figures are the confirmation's
(`artifacts/cad3_g5_confirmation_result.json`).

## Limits of the claim

- **Parts.** Seven 3CAD categories: Aluminum_Camera_Cover, Aluminum_Ipad,
  Aluminum_Middle_Frame, Aluminum_New_Ipad, Aluminum_Pc, Copper_Stator and Iron_Stator.
  Each has its own classifiers, so the category must be given.
- **Captures.** 512 px or more on each side. Smaller images are refused.
- **Conditions.** Clean, low light and blur. The low light and blur in the evidence
  were synthetic, at severities 3 to 5. Real low light and real blur were not measured.
- **Missed defects.** The 8.5% error rate is an average over a population with one
  anomalous part in three. Among automatic decisions on anomalous captures, 20.7% were
  called normal (146 of 704); among those on normal captures, 3.2% were called
  anomalous (51 of 1,612). Where a missed defect costs more than a false alarm,
  inspect with the critical-part switch. A design that halves missed defects at a
  smaller cost in coverage is pre-registered as g6 in
  `docs/superpowers/specs/2026-11-17-cad3-g6-design.md`. It needs new data to be tested.
- **Uneven across categories and conditions.** The automatic error rate was 12.6% on
  Iron_Stator and 10.1% on blurred captures, against 5.8% on Aluminum_New_Ipad and 7.4%
  on clean captures. Only 61% of low-light captures were decided automatically.
- **Narrow margins.** One category fold (Copper_Stator) passed its floor by 0.004, and
  the automatic error rate was 0.015 under its ceiling.
- **Outside the scope,** the policy still returns an answer unless the scope guard
  catches it, and the guard catches only gross cases. Nothing measured says how good
  that answer is.
- **Licence.** 3CAD's authors state no licence. The weights and the bundled samples
  derive from it, so the bundle and the application are for research and demonstration
  only, and are not to be shared further without the authors' permission.

## Install

The package does not list PyTorch, so that a CUDA build is never replaced by a CPU one.
Install `torch` and `torchvision` for your machine first, then:

```bash
py -3.14 -m pip install -e ".[deploy,onnx]"
```

The exact versions this was measured with are in `lock-windows-cuda.txt` (see "Keeping it
rebuildable"). The packaged Windows application needs none of this.

## Export the bundle

From the repository root, on the machine that holds the sealed artifacts:

```bash
activevision export-bundle outputs/deploy/cad3_g5
```

It refuses unless all of these hold:
- the g5 seal verifies: every sealed file and source module has its sealed hash;
- the recorded confirmation ran under that seal;
- the gate authorised research and deployment, with every check passed;
- each look and the restorer are the sealed files.

The bundle is about 600 MB and is not in git. It includes two normal and two anomalous
hold-out images per category as samples. They are the first by hash order, not chosen
by outcome, and they were never used to fit anything. Pass `--samples 0` to leave them
out.

### Convert it for ONNX Runtime

```bash
activevision export-onnx outputs/deploy/cad3_g5 outputs/deploy/cad3_g5_onnx
```

This writes a second bundle that runs on ONNX Runtime, without PyTorch. Its manifest
holds the same policy, the source bundle's hash and the same authorisation. Before
writing anything, the export runs each converted network against its PyTorch original
on the CPU: every sample image as captured, in simulated low light and in simulated
blur, plus one random image per look. It refuses if a probability differs by more than
1e-4 or a restored pixel by more than one level. For the g5 bundle the largest gaps
were 1.0e-5 in probability and one level in a restored pixel.

That checks the conversion, not the policy. The ONNX inspector was also run on all
3,150 hold-out states against the recorded confirmation outcomes
(`artifacts/deploy_parity_cad3_g5_onnx.json`):
- 3,145 of the 3,150 took the same steps to the same outcome.
- The other five sat close to one of the policy's thresholds, where small numeric
  differences decide the side: the confirmation's looks ran in half precision on
  the GPU, and these run in single precision on the CPU; the mean confidence gap is
  0.0006.
- Two decisions differ, one each way, so accuracy is the same, 84.4%.
- Automatic coverage is 73.6% against 73.5%, and the automatic error rate 8.46% against
  8.51%.

Check a bundle at any time:

```bash
activevision verify --bundle outputs/deploy/cad3_g5
```

## Inspect from the command line

```bash
activevision inspect part.png --category Copper_Stator
```

```bash
activevision inspect parts/ --category Copper_Stator --csv results.csv --audit audit.jsonl
```

Each image prints one JSON line. `--simulate lowlight:4` or `--simulate blur:3` applies
the confirmed population's degradation first, for demonstration. `--critical` sends
every NORMAL to a person. `--device cpu` runs without a GPU. `--bundle` picks the
bundle; an ONNX bundle runs on ONNX Runtime.

## Recording a person's decision

When a person has checked a part, record what they found beside the policy's decision:

```bash
activevision review part.png --category Copper_Stator --label anomalous --note "scratch, left edge"
```

The command inspects the image again (the same decision, since nothing is random) and
appends one line to `reviews.jsonl` beside the bundle (`--log` to choose another file).
The line holds the policy's verdict, label and confidence, the person's label, whether
they agree, who decided (`--reviewer`, default the signed-in user), the note, and why
the person looked:
- **review:** the policy sent the capture to a person;
- **audit:** a person checked an automatic decision.

In the application, the buttons "It is normal" and "It is anomalous" under the verdict
do the same for the capture just inspected.

```bash
activevision reviews --export labels.csv
```

This prints counts: entries, parts, conflicting labels, and agreement, missed defects
and false alarms among audits. `--export` writes one row per part with its latest
label.

How to use these labels:
- **They do not change the policy.** They are new data for a later design, which needs
  its own pre-registration and confirmation.
- **Review cases alone are biased.** They are only the captures the policy was unsure
  of. Missed defects are automatic decisions, so measuring their rate needs audits of
  captures picked without looking at them: every capture in a period, or a random
  share.
- **Bundle samples are flagged** (`bundle_sample`). They belong to the hold-out the
  confirmation already read, so they are not new data.

## Use it from Python

```python
from activevision.deploy import bundle, inspector

policy = inspector.Inspector(bundle.load("outputs/deploy/cad3_g5"))
capture, digest = inspector.read_capture("part.png")
decision = policy.inspect(capture, "Copper_Stator")
print(decision.verdict, decision.confidence, decision.steps)
```

`decision.verdict` is `NORMAL`, `ANOMALOUS` or `REVIEW`.

## The desktop application

```bash
activevision gui
```

Choose a category, pick a sample or open an image, optionally simulate low light or
blur, tick "Critical part" if every NORMAL should go to a person, and press Inspect.
The window shows:
- the capture, and what the first and second looks saw;
- the verdict: NORMAL, ANOMALOUS, or SEND TO REVIEW;
- every step the policy took, with its cost;
- for samples, whether an automatic decision matched the known label;
- two buttons to record what a person found (see "Recording a person's decision").

![A low-light capture, restored before the first look](images/app_lowlight.png)

"Inspect a folder…" runs every image in a folder and can save the results as CSV.
"Evidence…" shows the eleven gate checks and the scope.

### Build the Windows application

```bash
py -3.14 packaging/build_exe.py
```

This builds on the ONNX bundle and writes `dist/app/ActiveVision/` (0.8 GB, of which
the bundle is 0.6 GB). Run `ActiveVision.exe` inside it; the folder can be copied to
another Windows machine as a whole. It runs on the CPU, at a median of 0.12 s per
capture on this laptop's CPU (95th percentile 0.55 s).

The GPU build uses the PyTorch bundle and an NVIDIA GPU when one is present:

```bash
py -3.14 packaging/build_exe.py --runtime torch
```

It writes `dist/app-cuda/ActiveVision/`, 5.1 GB, of which PyTorch with its CUDA
libraries is 4.2 GB. It is about 13 times faster per capture.

To check a built application without opening a window:

```bash
dist/app/ActiveVision/ActiveVision.exe --self-test self_test.json
```

## Keeping it rebuildable

The sealed files live under `outputs/`, which git does not track. They are the looks,
the restorer, the ledgers, the fitted policy and the seal. The seal records each one by
absolute path and sha256. Without them, the seal cannot be verified and the bundle
cannot be exported again. Nothing can recreate them, because the hold-out has been
read.

**Pin the environment.** `lock-windows-cuda.txt` pins every package the project, its
deployment and the application build use, with the Python version:

```bash
py -3.14 -I -m activevision.repro check
```

It prints any difference and exits 1. After a deliberate upgrade, re-run the parity
check before writing a new lock with `activevision.repro lock`.

**Back up the sealed files.**

```bash
py -3.14 -I -m activevision.repro backup E:/ActiveVision-backup
```

This copies every file the g5 and g6 seals or the g6, g5 and g4 plans bind, the g4, g5
and g6 stage folders, both seals and both bundles into a new folder, then re-hashes
every copy. Use a different disk from the repository's, and keep one copy off the
machine.

The off-machine copy is two draft releases of this private repository. Restore them in
order, by their notes:
1. `sealed-backup-2026-11-17`: everything up to g5 (210 files).
2. `sealed-backup-2026-11-25-g6`: g6's six files. A full backup on 2026-11-25 matched
   the first release's 210 files byte for byte, so these six are all that changed.

Only people who can push to the repository can see a draft release, and it stays a draft
if the repository is made public. Never publish either, because 3CAD has no licence.

The full 2026-11-25 backup is at `C:\Users\rawat\ActiveVision-backup\2026-11-25`, on a
different disk from the repository's.

```bash
py -3.14 -I -m activevision.repro verify E:/ActiveVision-backup
```

```bash
py -3.14 -I -m activevision.repro restore E:/ActiveVision-backup
```

`verify` re-checks a backup at any time. `restore` copies back only missing files. A
file that is present but differs stops the restore before anything is copied. Restore
into a checkout at the original path, because the seal records absolute paths.

The 3CAD images are not in the backup. They are the dataset's, and the seal's source
hashes identify them.

## The audit log

Every decision is appended as one JSON line: the time, the bundle's hash, the image's
path and hash, any simulated condition, each step, the cost and the verdict. The
application writes `audit.jsonl` beside the bundle. The command line writes where
`--audit` points. The log is only ever appended to.

## Changing the policy

The bundle cannot be edited: any changed, missing or extra file makes it fail to load.
A different threshold, table or model is a new design. It needs its own
pre-registration, seal and confirmation on data no design has read. The 3CAD hold-out
has now been read, so a new 3CAD design would need new hold-out data.
