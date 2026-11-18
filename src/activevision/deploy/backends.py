"""The two neural steps of a bundled policy, a look's probability and the learned restoration, on either runtime.

``TorchBackend`` runs the bundle's PyTorch checkpoints through the research modules' own loaders and predict calls:
the path the confirmation measured. ``OnnxBackend`` runs the same networks exported to ONNX
(:mod:`activevision.deploy.onnx_export`) on ONNX Runtime, so an application built on it needs no PyTorch. Both return a
look's clean-calibrated probability of an anomaly and the restored uint8 capture; the inspector does the rest.
"""

import numpy as np

from activevision.deploy import mirror


def backend_for(bundle, device=None):
    runtime = bundle.manifest.get("runtime", "torch")
    if runtime == "torch":
        return TorchBackend(bundle, device)
    if runtime == "onnx":
        return OnnxBackend(bundle, device)
    raise ValueError(f"unknown bundle runtime {runtime!r}")


class TorchBackend:
    def __init__(self, bundle, device=None):
        import torch
        self.bundle = bundle
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._looks, self._net = {}, None

    def _look(self, category, size):
        from types import SimpleNamespace
        from activevision.experiments import cad3_g3 as g3
        if (category, size) not in self._looks:
            config = SimpleNamespace(backbone=self.bundle.manifest["backbone"], device=self.device)
            self._looks[category, size] = g3.load_look(self.bundle.path(f"looks/{category}_{size}.pt"), config)
        return self._looks[category, size]

    def _restorer(self):
        from activevision.experiments import cad3_g3_restorer as restorer
        if self._net is None:
            self._net, _ = restorer.load(self.bundle.path("restorer.pt"), self.device)
        return self._net

    def probability(self, category, size, view):
        import torch
        from activevision.data.mvtec import to_tensor
        runner, calibration = self._look(category, size)
        return float(calibration.apply(runner.predict(torch.stack([to_tensor(np.ascontiguousarray(view))])).prob)[0])

    def restore(self, capture):
        from activevision.experiments import cad3_g3_restorer as restorer
        return restorer.restore_one(self._restorer(), capture, self.device)

    def warm_up(self):
        """One throwaway pass, so the first real inspection is not timed with CUDA start-up."""
        import torch
        m = self.bundle.manifest
        with torch.inference_mode():
            self._restorer()(torch.zeros(1, 3, m["second_px"], m["second_px"], device=self.device))
        for size in (m["look_px"], m["second_px"]):
            self.probability(m["categories"][0], size, np.zeros((size, size, 3), dtype=np.uint8))


# ONNX Runtime's providers, best first, and the name each is reported by.
PROVIDERS = {"CUDAExecutionProvider": "cuda", "DmlExecutionProvider": "directml", "CPUExecutionProvider": "cpu"}


class OnnxBackend:
    def __init__(self, bundle, device=None):
        import onnxruntime
        available = [p for p in PROVIDERS if p in onnxruntime.get_available_providers()]
        wanted = {None: available, "cpu": ["CPUExecutionProvider"],
                  "cuda": [p for p in available if p == "CUDAExecutionProvider"]}[device]
        if not wanted:
            raise ValueError("ONNX Runtime here has no CUDA provider; use --device cpu")
        self.bundle, self.providers = bundle, wanted
        self.device = f"onnx-{PROVIDERS[wanted[0]]}"
        self._sessions = {}

    def _session(self, name):
        import onnxruntime
        if name not in self._sessions:
            self._sessions[name] = onnxruntime.InferenceSession(str(self.bundle.path(name)), providers=self.providers)
        return self._sessions[name]

    def probability(self, category, size, view):
        from activevision.calibration import Calibration
        raw = self._session(f"looks/{category}_{size}.onnx").run(None, {"image": mirror.normalised(view)[None]})[0]
        calibration = Calibration(**self.bundle.manifest["look_calibration"][f"{category}_{size}"])
        return float(calibration.apply(np.asarray(raw, dtype=np.float32))[0])

    def restore(self, capture):
        x = (capture.astype(np.float32) / 255.).transpose(2, 0, 1)[None]
        y = self._session("restorer.onnx").run(None, {"capture": np.ascontiguousarray(x)})[0]
        # cad3_g3_restorer.restore_one: scale, round half to even, clamp, as uint8
        return np.clip(np.round(y[0] * np.float32(255.)), 0, 255).astype(np.uint8).transpose(1, 2, 0).copy()

    def warm_up(self):
        m = self.bundle.manifest
        self.restore(np.zeros((m["second_px"], m["second_px"], 3), dtype=np.uint8))
        for size in (m["look_px"], m["second_px"]):
            self.probability(m["categories"][0], size, np.zeros((size, size, 3), dtype=np.uint8))
