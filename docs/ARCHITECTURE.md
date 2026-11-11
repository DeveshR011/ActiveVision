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
        BUNDLE --> INSPECTOR[Inspector<br/>one capture at a time]
        INSPECTOR --> CLI[activevision inspect]
        INSPECTOR --> APP[Desktop application<br/>ActiveVision.exe]
        CLI --> AUDIT[(Audit log, JSONL)]
        APP --> AUDIT
    end
    SEAL -- must still verify --> EXPORT
    RESULT -- must authorise deployment --> EXPORT
    RUN -. same image, gate and look functions .-> INSPECTOR
    PARITY[Parity check<br/>scripts/deploy/parity.py] -. inspector against recorded outcomes .-> INSPECTOR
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
  and imports the research modules' functions for image handling, the gate
  statistics, the tree walk, the restorers and the look loader.
- **Why.** The inspector must compute the same numbers the confirmation measured.
  Calling the same functions makes that true by construction; a separate
  re-implementation would have to be proved equal and kept equal.
- **Cost accepted.** The application ships the research modules, and pandas with
  them. The sealed runners are large files that cannot be split without voiding
  their seals.

### 2. A bundle of plain files, verified by hash

- **Decision.** The bundle holds torch state dicts (loaded with `weights_only`), an
  `.npz` of the recogniser's trees and one JSON manifest. No pickle is loaded at
  deployment.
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
  inspector, which the tests cover. A single-file executable is not possible, because
  PyTorch with its CUDA libraries exceeds the 4 GB limit of a Windows executable.
- **Cost accepted.** The application folder is several gigabytes.

## What deployment does not do

- It does not retrain, recalibrate or adapt. A new policy needs a new pre-registered
  design and its own confirmation.
- It does not extend the claim. The manifest carries the scope, and the application
  shows it: seven 3CAD categories, captures of 512 px or more, clean, low-light or
  blurred. An image outside that scope still gets an answer, and nothing measured says
  how good that answer is.
- It does not decide everything. Decisions below the review threshold go to a person, and so does a capture whose
  gate statistics fall outside the range the policy was built from.
