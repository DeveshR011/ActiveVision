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

Two checks sit around the policy. Neither changes a decision on the confirmed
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
| time per capture, RTX 4050 | median about 10 ms, 95th percentile under 30 ms |

The timing comes from the parity run (`artifacts/deploy_parity_cad3_g5.json`). The
other figures are the confirmation's (`artifacts/cad3_g5_confirmation_result.json`).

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
  anomalous (51 of 1,612). Where a missed defect costs more than a false alarm, send
  every automatic NORMAL on a critical part to a second check.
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
py -3.14 -m pip install -e ".[deploy]"
```

The packaged Windows application needs none of this.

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
the confirmed population's degradation first, for demonstration. `--device cpu` runs
without a GPU.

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
blur, and press Inspect. The window shows:
- the capture, and what the first and second looks saw;
- the verdict: NORMAL, ANOMALOUS, or SEND TO REVIEW;
- every step the policy took, with its cost;
- for samples, whether an automatic decision matched the known label.

![A low-light capture, restored before the first look](images/app_lowlight.png)

"Inspect a folder…" runs every image in a folder and can save the results as CSV.
"Evidence…" shows the eleven gate checks and the scope.

### Build the Windows application

```bash
py -3.14 packaging/build_exe.py
```

This writes `dist/app/ActiveVision/`. Run `ActiveVision.exe` inside it; the folder can
be copied to another Windows machine as a whole. It uses an NVIDIA GPU when one is
present and the CPU otherwise. The folder is several gigabytes, because it carries
PyTorch with its CUDA libraries.

To check a built application without opening a window:

```bash
dist/app/ActiveVision/ActiveVision.exe --self-test self_test.json
```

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
