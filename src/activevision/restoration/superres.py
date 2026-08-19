"""Tier 2: dedicated feed-forward restoration (spec section 3).

Loaded through ``spandrel`` rather than the PyPI ``realesrgan``/``basicsr``
packages. Those are unusable here on two counts, both verified: ``basicsr``
fails its wheel build on Python 3.14, and its source imports
``torchvision.transforms.functional_tensor``, removed in torchvision 0.17+
(this project runs 0.25). spandrel is maintained, installs clean with zero
extra dependencies, and auto-detects the architecture from the state dict.

That last property is worth more than the compatibility fix: it turns "which
Tier 2 restorer" into a config string. Real-ESRGAN, ESRGAN, SwinIR, HAT, DAT,
SCUNet, NAFNet and others all load through the same call, so spec section 7.6's
hardware-aware table gains a whole row family nearly for free.

**Tier 2 is deliberately feed-forward** -- a single forward pass, no sampling
loop. That is what makes it cheap, and the price gap against Tier 3 is what the
cost-aware agent economises against. Putting a latent diffusion model here
would collapse the ladder to one rung and make the RL problem degenerate.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from activevision.restoration.base import (
    RestorationResult,
    Tier,
    TierUnavailable,
    validate_image,
)


class SuperResolutionRestorer:
    """Feed-forward restoration via a spandrel-loaded model.

    Args:
        weights_path: Path to a ``.pth``/``.safetensors`` state dict. Any
            architecture spandrel recognises works; nothing else changes.
        device: ``"cuda"`` or ``"cpu"``.
        half: Run in fp16. Roughly halves VRAM on the 6 GB budget.
        max_side: Downscale inputs whose longest side exceeds this before
            restoring, so a large image cannot blow the VRAM budget mid-episode.

    Raises:
        TierUnavailable: If spandrel is missing or the weights cannot be loaded.
    """

    def __init__(
        self,
        weights_path: Path,
        device: str = "cuda",
        half: bool = True,
        max_side: int = 512,
    ) -> None:
        try:
            from spandrel import ImageModelDescriptor, ModelLoader
        except ImportError as error:
            raise TierUnavailable(
                "spandrel is not installed. Install it with "
                "'py -3.14 -m pip install spandrel'. Do NOT install "
                "'realesrgan'/'basicsr': basicsr fails its wheel build on "
                "Python 3.14 and imports torchvision.transforms.functional_tensor, "
                "removed in torchvision 0.17+."
            ) from error

        weights_path = Path(weights_path)
        if not weights_path.is_file():
            raise TierUnavailable(
                f"no Tier 2 weights at {weights_path}. Download a Real-ESRGAN "
                f"(or SwinIR/HAT/NAFNet) .pth and point the config at it."
            )

        try:
            descriptor = ModelLoader().load_from_file(str(weights_path))
        except Exception as error:  # noqa: BLE001 - spandrel raises library-specific types
            raise TierUnavailable(f"spandrel could not load {weights_path}: {error}") from error

        if not isinstance(descriptor, ImageModelDescriptor):
            raise TierUnavailable(
                f"{weights_path} is not a single-image model "
                f"(spandrel returned {type(descriptor).__name__})"
            )

        self.device = torch.device(
            device if device != "cuda" or torch.cuda.is_available() else "cpu"
        )
        self.half = half and self.device.type == "cuda"
        self.max_side = max_side
        self.descriptor = descriptor.to(self.device)
        if self.half:
            self.descriptor.model.half()
        self.descriptor.eval()
        self.architecture = descriptor.architecture.name
        self.scale = int(descriptor.scale)

    @property
    def tier(self) -> Tier:
        return Tier.SUPER_RESOLUTION

    @torch.no_grad()
    def restore(self, image: np.ndarray, seed: int = 0) -> RestorationResult:
        """Restore one image and resize the result back to the input size.

        The output is returned at the *input* resolution deliberately: the
        classifier's input size is fixed, so a 4x upscale that is immediately
        downsampled would only inflate cost. The gain here is detail recovery,
        not output size.

        ``seed`` is accepted for protocol compatibility and ignored -- Tier 2 is
        deterministic, which is exactly what distinguishes it from Tier 3 and
        why the consistency signal applies only to the generative tier.
        """
        import cv2

        validate_image(image)
        height, width = image.shape[:2]

        working = image
        if max(height, width) > self.max_side:
            scale = self.max_side / max(height, width)
            working = cv2.resize(
                image,
                (max(1, int(width * scale)), max(1, int(height * scale))),
                interpolation=cv2.INTER_AREA,
            )

        started = time.perf_counter()
        tensor = torch.from_numpy(working.astype(np.float32) / 255.0)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)
        if self.half:
            tensor = tensor.half()
        output = self.descriptor(tensor)
        array = output.float().clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
        restored = (array * 255.0).round().astype(np.uint8)
        if restored.shape[:2] != (height, width):
            restored = cv2.resize(restored, (width, height), interpolation=cv2.INTER_AREA)
        elapsed = time.perf_counter() - started

        return RestorationResult(
            image=restored,
            tier=Tier.SUPER_RESOLUTION,
            seconds=elapsed,
            seed=None,
            metadata={"architecture": self.architecture, "scale": self.scale},
        )
