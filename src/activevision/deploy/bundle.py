"""The deployment bundle: one confirmed policy, self-contained and verified by hash.

Layout::

    manifest.json            policy table, recalibration, fusion shifts, review threshold, scope envelope, prices,
                             the authorising gate result, and the sha256 of every other file
    looks/<category>_<px>.pt the clean-trained looks (torch state dicts, loaded with ``weights_only``)
    restorer.pt              the learned restorer
    recogniser.npz           the condition recogniser as plain arrays (no pickle)
    samples/<category>/      optional demonstration images

:func:`export_g5` builds it from 3CAD g5's sealed artifacts and refuses unless the seal still verifies and the recorded
confirmation authorised deployment. :func:`load` verifies every hash before anything is used. An ONNX bundle
(``"runtime": "onnx"``, from :mod:`activevision.deploy.onnx_export`) has the same layout with ``.onnx`` networks.
Loading a bundle needs neither PyTorch nor pandas.
"""

import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from activevision.deploy.mirror import sha256_file

SCHEMA = "activevision_bundle_v1"
MANIFEST = "manifest.json"
RECOGNISER_ARRAYS = ("feature", "threshold", "left", "right", "leaf", "value", "roots", "cls", "baseline")
SCOPE = ("3CAD parts in the listed categories, captured at 512 px or more, under clean, low-light or blurred "
         "conditions (the confirmed population: severities 3 to 5). Other parts, datasets and degradations are "
         "outside the measured claim.")


@dataclass(frozen=True)
class Bundle:
    root: Path
    manifest: dict
    sha256: str  # of manifest.json: the bundle's identity in audit logs

    def path(self, name):
        return self.root / name

    def samples(self, category):
        folder = self.root / "samples" / category
        return sorted(folder.iterdir()) if folder.is_dir() else []


def recogniser_arrays(fast):
    """A ``FastRecogniser``'s trees as plain arrays, so the bundle needs neither pickle nor scikit-learn."""
    arrays = {name: np.asarray(getattr(fast, name)) for name in RECOGNISER_ARRAYS}
    arrays.update(depth=np.int64(fast.depth), k=np.int64(fast.k), classes=np.array([str(c) for c in fast.classes]))
    return arrays


def write(output, *, looks, restorer, recogniser, manifest, samples=None):
    """Write a bundle: ``looks`` maps (category, px) to a network file (``.pt`` or ``.onnx``, kept as named);
    ``manifest`` holds the policy fields."""
    from activevision.artifacts import atomic_write_json
    output = Path(output)
    if output.exists():
        raise FileExistsError("a bundle is written once, to a new directory")
    (output / "looks").mkdir(parents=True)
    for (category, size), source in looks.items():
        shutil.copyfile(source, output / "looks" / f"{category}_{size}{Path(source).suffix}")
    shutil.copyfile(restorer, output / f"restorer{Path(restorer).suffix}")
    np.savez(output / "recogniser.npz", **recogniser)
    for category, paths in (samples or {}).items():
        (output / "samples" / category).mkdir(parents=True)
        for name, source in paths.items():
            shutil.copyfile(source, output / "samples" / category / name)
    files = {p.relative_to(output).as_posix(): sha256_file(p) for p in sorted(output.rglob("*")) if p.is_file()}
    atomic_write_json(output / MANIFEST, {"schema": SCHEMA, **manifest, "files": files})
    return load(output)


def load(root):
    """Read a bundle: every file must match the manifest, and no file may be unlisted."""
    root = Path(root)
    if not (root / MANIFEST).is_file():
        raise FileNotFoundError(f"no deployment bundle at {root}")
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA:
        raise ValueError("not an ActiveVision deployment bundle")
    if not manifest.get("authorization", {}).get("deployment_authorized"):
        raise ValueError("the bundle's policy was not authorised for deployment")
    present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} - {MANIFEST}
    if present != set(manifest["files"]):
        raise ValueError(f"bundle files differ from the manifest: {sorted(present ^ set(manifest['files']))[:4]}")
    for name, digest in manifest["files"].items():
        if sha256_file(root / name) != digest:
            raise ValueError(f"bundle file changed: {name}")
    return Bundle(root, manifest, sha256_file(root / MANIFEST))


def _holdout_samples(seal, per_class):
    """The first ``per_class`` normal and anomalous hold-out sources of each category, by hash order (not chosen by
    outcome). The hold-out was read once by the confirmation; these images were never used to fit anything."""
    import pandas as pd
    manifest = pd.read_csv(seal["files"]["manifest"]["path"])
    labels = pd.read_csv(seal["files"]["labels"]["path"]).set_index("source_sha256").label
    rows = manifest.assign(label=manifest.source_sha256.map(labels)).sort_values("source_sha256")
    samples = {}
    for category, part in rows.groupby("category"):
        picked = pd.concat([part[part.label == y].head(per_class) for y in (0, 1)])
        samples[category] = {f"{'anomalous' if r.label else 'normal'}_{r.source_sha256[:8]}{Path(r.path).suffix.lower()}":
                             Path(r.path) for r in picked.itertuples()}
    return samples


def scope_envelope(table, margin=.10):
    """Each gate statistic's range over the recogniser's training states, widened by ``margin`` of that range. A
    capture outside it is unlike anything the policy was built from, so the inspector sends it to a person. The
    check is coarse: it catches captures that are grossly different (heavy noise, for one), not subtle shifts."""
    from activevision.experiments import cad3_g3_gate as gate
    x = gate.matrix(table)
    low, high = x.min(axis=0), x.max(axis=0)
    pad = margin * (high - low)
    return {name: [float(a - p), float(b + p)] for name, a, b, p in zip(gate.STATISTICS, low, high, pad)}


def require_authorisation(result, seal_sha256):
    """A confirmation result may be exported only if it ran under this seal and the gate authorised deployment."""
    if result.get("seal_sha256") != seal_sha256:
        raise ValueError("the recorded confirmation ran under a different seal")
    if not (result.get("deployment_authorized") and result.get("research_authorized")
            and all(c["passed"] for c in result["checks"])):
        raise ValueError("the confirmation did not authorise deployment; nothing is exported")


def export_g5(output, samples_per_class=2):
    """Export 3CAD g5 for deployment. Run from the repository root, where the sealed artifacts are."""
    from activevision import __version__
    from activevision.experiments import cad3_g3 as g3
    from activevision.experiments import cad3_g3_gate as gate
    from activevision.experiments import cad3_g5 as g5
    from activevision.rl.config import load_rl_config
    import pandas as pd

    seal = g5.load_seal(g5.ROOT / g5.SEAL)  # every sealed file and module hash still matches
    seal_sha256 = sha256_file(g5.ROOT / g5.SEAL)
    result_path = g5.ROOT / "artifacts/cad3_g5_confirmation_result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    require_authorisation(result, seal_sha256)
    policy, fitted, maps, shifts = g5.load_policy(Path(seal["files"]["policy"]["path"]).parent)
    config, _, _ = load_rl_config(Path(seal["files"]["config"]["path"]))
    looks = {(c, s): g5.ROOT / g3.look_path(c, s) for c in g5.CATEGORIES for s in g5.SIZES}
    for (c, s), path in looks.items():
        if sha256_file(path) != seal["files"][f"g4_look_{c}_{s}"]["sha256"]:
            raise ValueError(f"look {c}@{s} is not the sealed one")
    if sha256_file(g5.ROOT / g3.RESTORER) != seal["files"]["g4_restorer"]["sha256"]:
        raise ValueError("the restorer is not the sealed one")
    metrics, risk = result["metrics"], result["risk"]
    manifest = {
        "name": g5.VARIANT, "package_version": __version__, "created_at": datetime.now(timezone.utc).isoformat(),
        "authorization": {
            "status": result["status"], "deployment_authorized": True, "seal_sha256": seal_sha256,
            "result_sha256": sha256_file(result_path), "protocol_sha256": seal["files"]["protocol"]["sha256"],
            "checks": [{k: c[k] for k in ("name", "actual", "required", "passed")} for c in result["checks"]],
            "holdout": {"sources": metrics["sources"], "states": metrics["states"]}, "scope": SCOPE},
        "operating_point": {"automated_coverage": risk["evaluation_coverage"],
                            "automated_error_rate": risk["evaluation_selective_risk"],
                            "accuracy": metrics["accuracy"], "restoration_rate": metrics["restoration_rate"]},
        "categories": list(g5.CATEGORIES), "backbone": config.backbone, "look_px": g5.LOOK, "second_px": g5.SECOND,
        "table": seal["table"], "unseen": list(g5.UNSEEN),
        "learned": {"name": g5.LEARNED, "restorer": g5.SOURCE_LEARNED, "fusion_weight": g5.FUSION_WEIGHT,
                    "kappa": g5.KAPPA, "extra_pass_units": g5.EXTRA_PASS},
        "recalibration": maps, "fusion_shifts": shifts, "review_threshold": seal["review_threshold"],
        "scope_envelope": scope_envelope(pd.read_csv(seal["files"]["g4_recogniser_table"]["path"])),
        "prices": policy["costs"], "cost_weight": g5.COST_WEIGHT}
    return write(output, looks=looks, restorer=g5.ROOT / g3.RESTORER,
                 recogniser=recogniser_arrays(gate.FastRecogniser(fitted["policy"].model)), manifest=manifest,
                 samples=_holdout_samples(seal, samples_per_class) if samples_per_class else None)
