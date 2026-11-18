"""Convert a verified PyTorch bundle into an ONNX bundle, for an application that runs without PyTorch.

Nothing about the policy changes: the manifest's policy fields are copied as they are, the authorisation is the source
bundle's, and the source bundle's hash is recorded. Each look is exported as the function ``ClassifierRunner.predict``
computes (softmax of the head's logits, the anomaly column) for one ImageNet-normalised image; the learned restorer as
its forward pass on one [0, 1] capture. The looks' clean calibrations move from the checkpoints into the manifest.

Before anything is written, every exported network is run against its PyTorch original on the CPU, on the bundle's
sample images as captured and as simulated in low light and blur, and on one random image per look. The export refuses
if a probability differs by more than ``MAX_PROBABILITY_GAP`` or a restored pixel by more than one level. That proves
the conversion, not the policy: ``scripts/deploy/parity.py`` checks the ONNX inspector against the confirmed outcomes.

    activevision export-onnx outputs/deploy/cad3_g5 outputs/deploy/cad3_g5_onnx
"""

import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from activevision.deploy import bundle as bundles
from activevision.deploy import mirror

OPSET = 18
MAX_PROBABILITY_GAP = 1e-4
MAX_PIXEL_GAP = 1


def _probability_module(model):
    import torch

    class Probability(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, image):
            logits = self.model.head(self.model.embed(image))
            return torch.softmax(logits.float(), dim=1)[:, 1]
    return Probability().eval()


def _export(module, example, path, input_name, output_name):
    """The TorchScript exporter: torch 2.10's dynamo exporter (with onnxscript 0.6) converts ``pixel_unshuffle`` with
    the wrong channel order, which the restorer's check caught; this one converts every op the networks use exactly."""
    import warnings
    import torch
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(module, (example,), str(path), input_names=[input_name], output_names=[output_name],
                          opset_version=OPSET, dynamo=False)
    if sorted(p.name for p in path.parent.iterdir() if p.name.startswith(path.stem)) != [path.name]:
        raise RuntimeError(f"{path.name} was exported with external data; the bundle holds single files")


def _check_images(source):
    """The bundle's samples as captured and under both simulated faults; one random capture when there are none."""
    images = []
    for category in source.manifest["categories"]:
        for path in source.samples(category):
            capture, digest = mirror.source_image(path), mirror.sha256_file(path)
            images += [capture, mirror.degraded(capture, digest, "lowlight", 4), mirror.degraded(capture, digest, "blur", 4)]
    if not images:
        images.append(np.random.default_rng(0).integers(0, 256, (mirror.SOURCE, mirror.SOURCE, 3), dtype=np.uint8))
    return images


def export_onnx(source_root, output):
    import onnxruntime
    import torch
    from types import SimpleNamespace
    from activevision.data.mvtec import to_tensor
    from activevision.experiments import cad3_g3 as g3
    from activevision.experiments import cad3_g3_restorer as restorer

    source = bundles.load(source_root)
    m = source.manifest
    if m.get("runtime", "torch") != "torch":
        raise ValueError("the source must be a PyTorch bundle")
    output = Path(output)
    if output.exists():
        raise FileExistsError("a bundle is written once, to a new directory")
    images = _check_images(source)
    rng = np.random.default_rng(0)
    config = SimpleNamespace(backbone=m["backbone"], device="cpu")
    session = lambda path: onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])  # noqa: E731
    probability_gap, calibrations, looks = 0., {}, {}
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        for category in m["categories"]:
            for size in (m["look_px"], m["second_px"]):
                name = f"{category}_{size}"
                runner, calibration = g3.load_look(source.path(f"looks/{name}.pt"), config)
                calibrations[name] = {"temperature": calibration.temperature, "threshold": calibration.threshold}
                (work / name).mkdir()
                looks[category, size] = work / name / f"{name}.onnx"
                module = _probability_module(runner.model)
                _export(module, torch.zeros(1, 3, size, size), looks[category, size], "image", "probability")
                exported = session(looks[category, size])
                views = [mirror.view(image, size) for image in images]
                views.append(rng.integers(0, 256, (size, size, 3), dtype=np.uint8))
                for view in views:
                    theirs = runner.predict(torch.stack([to_tensor(view)])).prob[0]
                    ours = exported.run(None, {"image": mirror.normalised(view)[None]})[0][0]
                    probability_gap = max(probability_gap, abs(float(theirs) - float(ours)))
        net, _ = restorer.load(source.path("restorer.pt"), "cpu")
        restorer_path = work / "restorer.onnx"
        _export(net, torch.zeros(1, 3, m["second_px"], m["second_px"]), restorer_path, "capture", "restored")
        exported = session(restorer_path)
        pixel_gap = 0
        for capture in images[:6]:
            theirs = restorer.restore_one(net, capture, "cpu").astype(int)
            y = exported.run(None, {"capture": (capture.astype(np.float32) / 255.).transpose(2, 0, 1)[None].copy()})[0]
            ours = np.clip(np.round(y[0] * np.float32(255.)), 0, 255).astype(np.uint8).transpose(1, 2, 0).astype(int)
            pixel_gap = max(pixel_gap, int(np.abs(theirs - ours).max()))
        if probability_gap > MAX_PROBABILITY_GAP or pixel_gap > MAX_PIXEL_GAP:
            raise ValueError(f"the ONNX networks differ from the PyTorch ones (probability gap {probability_gap:.2e}, "
                             f"pixel gap {pixel_gap}); nothing is written")
        with np.load(source.path("recogniser.npz")) as saved:
            recogniser = {k: saved[k] for k in saved.files}
        manifest = {k: v for k, v in m.items() if k not in ("files", "schema")}
        manifest.update(
            runtime="onnx", created_at=datetime.now(timezone.utc).isoformat(), look_calibration=calibrations,
            derived_from={"bundle_sha256": source.sha256, "runtime": "torch", "created_at": m.get("created_at")},
            conversion_check={"device": "cpu", "images": len(images), "max_probability_gap": probability_gap,
                              "max_restored_pixel_gap": pixel_gap, "allowed_probability_gap": MAX_PROBABILITY_GAP,
                              "allowed_pixel_gap": MAX_PIXEL_GAP, "opset": OPSET, "torch": torch.__version__,
                              "onnxruntime": onnxruntime.__version__})
        samples = {c: {p.name: p for p in source.samples(c)} for c in m["categories"] if source.samples(c)}
        return bundles.write(output, looks=looks, restorer=restorer_path, recogniser=recogniser, manifest=manifest,
                             samples=samples or None)
