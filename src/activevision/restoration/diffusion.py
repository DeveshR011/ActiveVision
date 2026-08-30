"""Tier 3: distilled latent diffusion restoration (spec section 3).

Uses a **distilled** model (SD-Turbo, SDXL-Turbo, or an LCM/Hyper-SD LoRA
variant) at 1-4 steps, never base SD1.5/SDXL at 25-50 steps. That distinction
is the difference between "feasible on 6 GB with sub-second latency" and "blows
the VRAM budget and turns every restoration call into a multi-second stall".

Two things here are load-bearing for the thesis:

**Load/unload accounting.** The pipeline is loaded on demand and unloaded after,
because it cannot co-reside with the classifier and Tier 2 inside 6 GB. The
load-swap latency is measured and returned in ``RestorationResult.load_seconds``
-- spec section 4 requires it to be reported as part of the cost metric, since
it feeds the hardware-aware-agent result directly.

**Multi-seed candidates.** :meth:`restore_multi` generates several candidates in
one batched call, which is what the consistency signal in
``activevision.restoration.consistency`` consumes. Batching is attempted first
and falls back to sequential generation on OOM, because spec section 10.2 is
right that diffusion VRAM grows with batch size and that this must be measured
rather than assumed.

A caveat worth stating in the writeup: SD-Turbo is a *text-to-image* model, not
a restoration model. Running img2img at low strength on a degraded inspection
image applies a generative prior that was never trained on this degradation
distribution -- which is precisely where hallucination lives, and precisely
what the consistency signal exists to detect. A purpose-built diffusion
restorer (ResShift, StableSR, DiffBIR) is the stronger scientific choice where
VRAM allows; comparing the two is a legitimate experiment.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import torch

from activevision.restoration.base import (
    RestorationResult,
    Tier,
    TierUnavailable,
    validate_image,
)
from activevision.vram import empty_cache, snapshot

# Distilled models only. Step counts are what these were distilled for.
KNOWN_MODELS: dict[str, dict[str, Any]] = {
    "stabilityai/sd-turbo": {"steps": 2, "guidance": 0.0, "vram_mb": 2600},
    "stabilityai/sdxl-turbo": {"steps": 1, "guidance": 0.0, "vram_mb": 7000},
    "SimianLuo/LCM_Dreamshaper_v7": {"steps": 4, "guidance": 1.0, "vram_mb": 2400},
}
DEFAULT_MODEL = "stabilityai/sd-turbo"
# Exact snapshot verified by the pre-training MVP.  Keeping this separate from
# the model id preserves the broader research path while preventing a mutable
# Hub branch from changing the measured intervention underneath an experiment.
DEFAULT_REVISION = "b261bac6fd2cf515557d5d0707481eafa0485ec2"


@dataclass
class DiffusionConfig:
    """Tier 3 settings.

    Args:
        model_id: A distilled diffusion checkpoint. See :data:`KNOWN_MODELS`.
        num_inference_steps: 1-4 for distilled models. Higher defeats the point.
        strength: img2img strength. Low values stay close to the input; high
            values let the prior invent. This is the hallucination knob.
        guidance_scale: 0.0 for Turbo models, which are distilled without CFG.
        prompt: Kept deliberately neutral and restoration-flavoured.
        resolution: Working resolution. SD-family models expect multiples of 8.
        keep_resident: Skip unloading between calls. Only safe if Tier 2 and the
            classifier together leave ~4 GB free, which on 6 GB they usually do
            not.
        device: ``"cuda"`` or ``"cpu"``.
    """

    model_id: str = DEFAULT_MODEL
    revision: str | None = None
    num_inference_steps: int = 4
    strength: float = 0.35
    guidance_scale: float = 0.0
    prompt: str = "a sharp, clear, high-detail photograph of an industrial surface"
    resolution: int = 512
    keep_resident: bool = False
    device: str = "cuda"
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 1 <= self.num_inference_steps <= 8:
            raise ValueError(
                f"num_inference_steps must be 1-8 for a distilled model, got "
                f"{self.num_inference_steps}. Higher counts mean the model is "
                f"not distilled, which breaks the 6 GB latency budget."
            )
        if not 0.0 < self.strength <= 1.0:
            raise ValueError(f"strength must lie in (0, 1], got {self.strength}")
        if self.resolution % 8 != 0:
            raise ValueError(
                f"resolution must be a multiple of 8 for the SD VAE, got {self.resolution}"
            )
        # img2img runs int(steps * strength) denoising steps. Distilled models use
        # so few steps that a modest strength rounds that product down to ZERO,
        # and the pipeline then crashes deep inside the scheduler with an
        # unhelpful tensor-shape error rather than saying what is wrong.
        effective = int(self.num_inference_steps * self.strength)
        if effective < 1:
            raise ValueError(
                f"num_inference_steps={self.num_inference_steps} at "
                f"strength={self.strength} gives int({self.num_inference_steps} * "
                f"{self.strength}) = 0 denoising steps, so the pipeline would do "
                f"nothing and crash in the scheduler. Raise num_inference_steps to "
                f"at least {int(1 / self.strength) + 1}, or raise strength to at "
                f"least {1 / self.num_inference_steps:.2f}."
            )


def _reraise_if_not_out_of_memory(error: BaseException) -> None:
    """Let genuine failures through; only memory pressure earns the fallback.

    CPU pipelines raise ``MemoryError`` or a plain ``RuntimeError`` rather than
    ``torch.cuda.OutOfMemoryError``, so catching only the CUDA type would skip
    the sequential fallback exactly when it is most needed.
    """
    if isinstance(error, torch.cuda.OutOfMemoryError | MemoryError):
        return
    if "out of memory" not in str(error).lower():
        raise error


class DiffusionRestorer:
    """On-demand distilled latent diffusion restoration.

    Raises:
        TierUnavailable: If ``diffusers`` is missing or weights cannot be
            fetched. Deliberately fatal: a restoration action that silently
            returns its input would still be charged full cost and would appear
            in results as "restoration did not help".
    """

    def __init__(self, config: DiffusionConfig | None = None) -> None:
        self.config = config or DiffusionConfig()
        self._pipe = None
        self._last_load_seconds = 0.0
        self.device = torch.device(
            self.config.device
            if self.config.device != "cuda" or torch.cuda.is_available()
            else "cpu"
        )

    @property
    def tier(self) -> Tier:
        return Tier.GENERATIVE

    @property
    def model_revision(self) -> str | None:
        """Resolve the pinned default without applying it to other models."""
        if self.config.revision is not None:
            return self.config.revision
        return DEFAULT_REVISION if self.config.model_id == DEFAULT_MODEL else None

    @property
    def is_loaded(self) -> bool:
        return self._pipe is not None

    # -- lifecycle ------------------------------------------------------------

    def load(self) -> float:
        """Load the pipeline. Returns seconds spent, 0.0 if already resident."""
        if self._pipe is not None:
            return 0.0
        try:
            from diffusers import AutoPipelineForImage2Image
        except ImportError as error:
            raise TierUnavailable(
                "diffusers is not installed; install with "
                "'py -3.14 -m pip install diffusers'"
            ) from error

        started = time.perf_counter()
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        kwargs = {
            "torch_dtype": dtype,
            "safety_checker": None,
            "requires_safety_checker": False,
        }
        if dtype is torch.float16:
            # Only the fp16 shards are worth downloading on a 6 GB card, so ask
            # for that variant explicitly rather than the fp32 defaults.
            kwargs["variant"] = "fp16"

        # Try the cache first. A model already on disk must not need the network:
        # requiring a hub round-trip turns a transient socket error into a fatal
        # TierUnavailable even though every weight is present locally.
        errors: list[Exception] = []
        pipe = None
        for local_only in (True, False):
            try:
                pipe = AutoPipelineForImage2Image.from_pretrained(
                    self.config.model_id,
                    revision=self.model_revision,
                    local_files_only=local_only,
                    **kwargs,
                )
                break
            except Exception as error:  # noqa: BLE001 - hub/network errors vary widely
                errors.append(error)

        if pipe is None:
            error = errors[-1]
            raise TierUnavailable(
                f"could not load {self.config.model_id!r}: {error}\n"
                f"  Weights come from huggingface.co. Fix by restoring network "
                f"access, or pre-download the model and set HF_HOME to a local "
                f"cache. Not falling back to a no-op: a restoration action that "
                f"silently does nothing is still charged full cost and would be "
                f"recorded as 'restoration did not help'."
            ) from error

        pipe = pipe.to(self.device)
        pipe.set_progress_bar_config(disable=True)
        if self.device.type == "cuda":
            # Trades a little speed for a lot of VRAM headroom on a 6 GB card.
            pipe.enable_attention_slicing()
            if hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
        self._pipe = pipe
        self._last_load_seconds = time.perf_counter() - started
        return self._last_load_seconds

    def unload(self) -> None:
        """Release the pipeline and return VRAM to the driver.

        Spec section 11.2 flags silent leaks here as the most likely cause of a
        training run OOMing hours in for no obvious reason.
        """
        if self._pipe is None:
            return
        del self._pipe
        self._pipe = None
        empty_cache()

    def __enter__(self) -> DiffusionRestorer:
        self.load()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.unload()

    # -- generation -----------------------------------------------------------

    def _prepare(self, image: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        validate_image(image)
        height, width = image.shape[:2]
        size = self.config.resolution
        return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA), (height, width)

    def _restore_to_original_size(
        self, array: np.ndarray, original: tuple[int, int]
    ) -> np.ndarray:
        height, width = original
        return cv2.resize(array, (width, height), interpolation=cv2.INTER_AREA)

    def restore(self, image: np.ndarray, seed: int = 0) -> RestorationResult:
        """Generate one restored candidate."""
        results = self.restore_multi(image, seeds=(seed,))
        return results[0]

    def restore_multi(
        self, image: np.ndarray, seeds: tuple[int, ...] = (0, 1, 2)
    ) -> list[RestorationResult]:
        """Generate several candidates, one per seed, for the consistency check.

        Batches the seeds into a single call and falls back to sequential
        generation on CUDA OOM. Spec section 10.2 asks for exactly this: budget
        for batch VRAM explicitly, test whether it fits, and degrade gracefully
        rather than assuming.
        """
        if not seeds:
            raise ValueError("need at least one seed")

        load_seconds = self.load()
        resized, original_size = self._prepare(image)
        from PIL import Image

        pil = Image.fromarray(resized)
        vram_before = snapshot().allocated_mb

        started = time.perf_counter()
        try:
            arrays = self._generate(pil, seeds)
            batched = True
        except (torch.cuda.OutOfMemoryError, MemoryError) as error:
            _reraise_if_not_out_of_memory(error)
            empty_cache()
            arrays = []
            for seed in seeds:
                arrays.extend(self._generate(pil, (seed,)))
            batched = False
        elapsed = time.perf_counter() - started
        vram_peak = snapshot().allocated_mb

        if not self.config.keep_resident:
            self.unload()

        per_call = elapsed / len(seeds)
        return [
            RestorationResult(
                image=self._restore_to_original_size(array, original_size),
                tier=Tier.GENERATIVE,
                seconds=per_call,
                # Charge the load swap once, to the first candidate, so summing
                # the batch gives the true wall-clock rather than N times it.
                load_seconds=load_seconds if index == 0 else 0.0,
                seed=seed,
                metadata={
                    "model_id": self.config.model_id,
                    "steps": self.config.num_inference_steps,
                    "strength": self.config.strength,
                    "batched": batched,
                    "vram_before_mb": vram_before,
                    "vram_peak_mb": vram_peak,
                },
            )
            for index, (seed, array) in enumerate(zip(seeds, arrays))
        ]

    def _generate(self, pil_image, seeds: tuple[int, ...]) -> list[np.ndarray]:
        """Run the pipeline for one batch of seeds."""
        assert self._pipe is not None, "_generate called before load()"
        generators = [
            torch.Generator(device=self.device.type).manual_seed(int(seed)) for seed in seeds
        ]
        output = self._pipe(
            prompt=[self.config.prompt] * len(seeds),
            image=[pil_image] * len(seeds),
            num_inference_steps=self.config.num_inference_steps,
            strength=self.config.strength,
            guidance_scale=self.config.guidance_scale,
            generator=generators,
        )
        return [np.asarray(item, dtype=np.uint8) for item in output.images]
