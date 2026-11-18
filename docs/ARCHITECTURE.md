# Architecture

ActiveVision is one Python package with two halves that share code but have different
rules. The research half decides *whether* a policy may be used. The deployment half
*uses* a policy the research half has authorised, and nothing else.

```mermaid
graph TD
    subgraph Research ["Research: activevision.experiments"]
        SPEC[Pre-registered design<br/>docs/superpowers/specs] --> RUN[Frozen runner<br/>cad3_g5.py]
        RUN --> SEAL[Seal<br/>hashes of every file and module]
        SEAL --> CONFIRM[One-shot confirmation<br/>on the unread hold-out]
        GATE[Frozen v5 gate<br/>11 checks] --> CONFIRM
        CONFIRM --> RESULT[Result record<br/>artifacts/]
    end
    subgraph Deployment ["Deployment: activevision.deploy"]
        EXPORT[export-bundle] --> BUNDLE[Bundle<br/>manifest + weights, by sha256]
        BUNDLE --> ONNX[export-onnx<br/>conversion checked]
        ONNX --> OBUNDLE[ONNX bundle]
        BUNDLE --> INSPECTOR[Inspector<br/>one capture at a time]
        OBUNDLE --> INSPECTOR
        INSPECTOR --> CLI[activevision inspect / review]
        INSPECTOR --> APP[Desktop application<br/>ActiveVision.exe]
        CLI --> AUDIT[(Audit log, JSONL)]
        APP --> AUDIT
        CLI --> REVIEWS[(Review log, JSONL)]
        APP --> REVIEWS
    end
    REVIEWS -. labelled data for a later design .-> SPEC
    SEAL -- must still verify --> EXPORT
    RESULT -- must authorise deployment --> EXPORT
    RUN -. same image, gate and look functions .-> INSPECTOR
    PARITY[Parity checks<br/>scripts/deploy/parity.py] -. each runtime against recorded outcomes .-> INSPECTOR
```

## The path from a design to a decision

1. **Pre-register.** A design is written in `docs/superpowers/specs/` and approved
   before its runner exists.
2. **Fit and seal.** The runner fits on development data, screens on calibration, and
   writes a seal: the sha256 of every input file, fitted object and source module.
3. **Confirm once.** The owner authorises one read of the hold-out. The frozen gate
   (`configs/voi_protocol_v5.yaml`) turns the outcomes into a verdict.
4. **Export.** `activevision export-bundle` re-verifies the seal, checks that the
   recorded result ran under that seal and authorised deployment, and copies the
   sealed weights into a bundle with a manifest of hashes.
5. **Inspect.** The inspector verifies the bundle, then runs the policy on one capture
   at a time. Each decision is appended to an audit log with the bundle's hash.

Each step refuses to run if the one before it does not hold, so a policy that failed
its gate cannot reach step 5.

## Decisions

### 1. One package, two halves (a modular monolith)

- **Context.** One developer, one machine, and research code whose exact bytes are
  bound by seals.
- **Decision.** Deployment lives in `activevision.deploy`, beside the research code,
  and imports the research modules' functions for the gate statistics, the tree walk,
  the degradations, the classical restorers, the calibration and, on the PyTorch
  runtime, the look and restorer loaders. A few small helpers are copied instead
  (decision 5).
- **Why.** The inspector must compute the same numbers the confirmation measured.
  Calling the same functions makes that true by construction; a separate
  re-implementation would have to be proved equal and kept equal.
- **Cost accepted.** The PyTorch application ships the research modules, and pandas
  with them. The sealed runners are large files that cannot be split without voiding
  their seals.

### 2. A bundle of plain files, verified by hash

- **Decision.** The bundle holds torch state dicts (loaded with `weights_only`) or, in
  an ONNX bundle, ONNX graphs, plus an `.npz` of the recogniser's trees and one JSON
  manifest. No pickle is loaded at deployment.
- **Why.** The research policy is a joblib pickle of scikit-learn objects, which can
  run code when loaded and breaks across library versions. The recogniser's trees are
  exported as arrays and walked by the same vectorised code the gate price was
  measured on.
- **Cost accepted.** The bundle is about 600 MB (fourteen ResNet-18 looks), so it is
  built locally by `export-bundle` and is not in git.

### 3. The inspector is lazy; the research scorer is exhaustive

- **Context.** The research runners score every restoration of every state into a
  ledger, because they must compare policies. Deployment pays for compute.
- **Decision.** The inspector takes the policy's steps in order and stops when the
  policy does. A clean capture the first look is sure of costs one gate call and one
  128 px pass.
- **How it is kept honest.** `scripts/deploy/parity.py` ran the inspector on all 3,150
  hold-out states and compared each with the recorded confirmation outcome
  (`artifacts/deploy_parity_cad3_g5.json`). 3,149 were identical. The other one took the
  same path and reached the same decision, but its confidence sat on the review
  threshold and landed on the other side. `tests/test_deploy.py` repeats the comparison
  on synthetic data in CI, across every branch of the policy.

### 4. A Tkinter application, packaged as a folder

- **Decision.** The desktop application uses Tkinter from the standard library and is
  packaged with PyInstaller as a folder (`ActiveVision.exe` plus its libraries).
- **Why.** No new dependency, and the window is a thin shell: all logic is in the
  inspector, which the tests cover. A single folder also keeps the bundle beside the
  executable, where it is verified at start.
- **Cost accepted.** The PyTorch build is several gigabytes, because it carries PyTorch's
  CUDA libraries; that is too large for a single-file executable. Decision 5 makes the
  default build much smaller.

### 5. A second runtime, ONNX, checked twice

- **Context.** PyTorch with its CUDA libraries was 4.2 GB of the 5.1 GB application.
  Inspection needs only two kinds of network pass, and runs one capture at a time.
- **Decision.** `activevision export-onnx` converts a verified PyTorch bundle into an
  ONNX bundle with the same manifest, the source bundle's hash and its authorisation.
  The inspector runs either through one interface (`deploy/backends.py`). On ONNX
  Runtime it imports neither PyTorch nor pandas. The few helpers that live in research
  modules importing torch are copied into `deploy/mirror.py`: reading and resizing an
  image, the degradation seed, the logit, the input normalisation, the file hash and
  the classical-restoration table.
- **How it is kept honest.**
  - The export compares every converted network with its PyTorch original on the CPU,
    and refuses above 1e-4 in probability or one level in a restored pixel. This
    check caught a real bug: torch 2.10's newer exporter converts `pixel_unshuffle`
    wrongly, so the export uses the TorchScript exporter.
  - Tests compare each copied helper with its research original for exact equality,
    and run the ONNX inspection with PyTorch, pandas and scikit-learn blocked.
  - A parity check ran the ONNX inspector on all 3,150 hold-out states against the
    recorded confirmation outcomes (`artifacts/deploy_parity_cad3_g5_onnx.json`).
    3,145 were identical. The other five sat close to one of the policy's thresholds,
    where small numeric differences decide the side: the confirmation ran in half
    precision on the GPU and ONNX Runtime runs in single precision on the CPU. Two
    decisions differ, one each way, and accuracy is the same.
- **Cost accepted.** These helpers are copies, kept equal by tests rather than by
  construction. ONNX Runtime here runs on the CPU, so a capture takes longer than on
  the GPU build.

## What deployment does not do

- It does not retrain, recalibrate or adapt. A new policy needs a new pre-registered
  design and its own confirmation.
- It does not extend the claim. The manifest carries the scope, and the application
  shows it: seven 3CAD categories, captures of 512 px or more, clean, low-light or
  blurred. An image outside that scope still gets an answer, and nothing measured says
  how good that answer is.
- It does not decide everything. Decisions below the review threshold go to a person, and so does a capture whose
  gate statistics fall outside the range the policy was built from. A critical part sends every NORMAL to a person.
- It does not learn from what people decide. The review log is data for a later design, which needs its own
  pre-registration and confirmation.
