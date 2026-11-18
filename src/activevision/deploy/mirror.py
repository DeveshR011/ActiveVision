"""Torch-free copies of the few research helpers the inspector needs, so the ONNX application can leave PyTorch out.

The research modules that hold these helpers import torch when they load (``cad3_g1`` through ``restore_first``,
``cad3_g3``, ``data.mvtec``, ``artifacts``). Each copy below is the same arithmetic on the same library calls, and
``tests/test_deploy.py`` checks each against its research original for exact equality. Modules that are already
torch-free (the gate statistics, the tree walk, the degradations, the classical restorers, the calibration) are used
directly, not copied.
"""

import hashlib
from pathlib import Path

import numpy as np

SOURCE = 512  # cad3_g1.SOURCE: the capture size the looks were trained on
G1_REINSPECT = 256  # cad3_g1.REINSPECT: the degradation strength is scaled for this working size, as in g1
EPS = 1e-6  # cad3_g3.EPS
IMAGENET_MEAN = (0.485, 0.456, 0.406)  # data.mvtec.IMAGENET_MEAN
IMAGENET_STD = (0.229, 0.224, 0.225)  # data.mvtec.IMAGENET_STD
CLASSICAL = {"classical:clahe": ("clahe",), "classical:unsharp": ("unsharp",),  # restoration_r1.CLASSICAL
             "classical:bilateral": ("bilateral",), "classical:default": ("clahe", "unsharp", "bilateral")}


def sha256_file(path):
    """artifacts.sha256_file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_image(path):
    """cad3_g1.source_image: the file as RGB uint8 (data.mvtec.load_image), area-resized to 512 px; never enlarged."""
    import cv2
    from PIL import Image
    image = np.array(Image.open(Path(path)).convert("RGB"), dtype=np.uint8)
    if min(image.shape[:2]) < SOURCE:
        raise ValueError("g1 sources are never enlarged")
    return cv2.resize(image, (SOURCE, SOURCE), interpolation=cv2.INTER_AREA)


def view(image, size):
    """cad3_g1.view."""
    import cv2
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def degradation_seed(source_sha256, axis, severity):
    """cad3_g1.degradation_seed."""
    return int(hashlib.sha256(f"g1:{source_sha256}:{axis}:{severity}".encode()).hexdigest()[:8], 16)


def degraded(source, source_sha256, axis, severity):
    """cad3_g1.degraded, with the seed it derives from the source's hash."""
    from activevision.data.degrade import degrade, resolution_scale
    if not severity:
        return source
    return degrade(source, axis, severity, degradation_seed(source_sha256, axis, severity),
                   scale=resolution_scale(SOURCE, G1_REINSPECT))


def logit(p):
    """cad3_g3.logit."""
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def normalised(image):
    """data.mvtec.to_tensor as a NumPy array: uint8 H x W x 3 to ImageNet-normalised float32 3 x H x W."""
    array = image.astype(np.float32) / 255.0
    array = (array - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
    return np.ascontiguousarray(array.transpose(2, 0, 1))


class Restorers:
    """cad3_g1.Restorers: the classical restorations by name, on restoration.classical's own restorer."""

    def __init__(self):
        from activevision.restoration.classical import ClassicalRestorer
        self.classical = {key: ClassicalRestorer(operations=ops) for key, ops in CLASSICAL.items()}

    def restore(self, image, restoration):
        return image if restoration == "none" else self.classical[restoration].restore(image).image
