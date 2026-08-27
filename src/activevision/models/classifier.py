"""The binary defect classifier and its batched inference entry point.

:meth:`ClassifierRunner.predict` returns ``(logits, prob, confidence,
embedding)``. That tuple is exactly the observation the Step 2 RL environment
consumes -- the environment will be a stateful wrapper over this call, never a
reimplementation of it.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from activevision.calibration import Calibration
from activevision.metrics import ClassificationReport, evaluate
from activevision.models.backbone import DEFAULT_BACKBONE, create_backbone


class BinaryClassifier(nn.Module):
    """An ImageNet-pretrained backbone plus a two-class head."""

    def __init__(
        self,
        backbone_name: str = DEFAULT_BACKBONE,
        pretrained: bool = True,
        dropout: float = 0.2,
        allow_random_fallback: bool = False,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone, self.embedding_dim, self.weights_source = create_backbone(
            backbone_name, pretrained, allow_random_fallback
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.embedding_dim, 2),
        )

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``(N, embedding_dim)`` features."""
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``(N, 2)`` logits."""
        return self.head(self.backbone(x))


@dataclass(frozen=True)
class Prediction:
    """One batched forward pass, as numpy arrays ready for metrics."""

    logits: np.ndarray
    prob: np.ndarray
    confidence: np.ndarray
    embedding: np.ndarray

    def __len__(self) -> int:
        return int(self.prob.shape[0])


class ClassifierRunner:
    """Batched, mixed-precision inference over a :class:`BinaryClassifier`."""

    def __init__(
        self,
        model: BinaryClassifier,
        device: torch.device | str = "cuda",
        amp: bool = True,
    ) -> None:
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            self.device = torch.device("cpu")
        self.model = model.to(self.device).eval()
        self.amp = amp and self.device.type == "cuda"

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> Prediction:
        """Run one batched forward pass.

        Args:
            images: ``(N, 3, H, W)`` float tensor, ImageNet-normalised.

        Returns:
            A :class:`Prediction`. ``prob`` is P(label = 1); ``confidence`` is
            the max class probability.
        """
        images = images.to(self.device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            embedding = self.model.embed(images)
            logits = self.model.head(embedding)
        probabilities = F.softmax(logits.float(), dim=1)
        return Prediction(
            logits=logits.float().cpu().numpy(),
            prob=probabilities[:, 1].cpu().numpy(),
            confidence=probabilities.max(dim=1).values.cpu().numpy(),
            embedding=embedding.float().cpu().numpy(),
        )

    def warmup(self, image_size: int, batch_size: int = 1) -> None:
        """Run one throwaway forward pass so timings exclude CUDA lazy init.

        Without this the first timed call absorbs context creation and kernel
        autotuning, which made the first measured cost look several times
        cheaper than later identical work -- and cost is the denominator of
        every matched-budget comparison in this project.
        """
        self.predict(torch.zeros(batch_size, 3, image_size, image_size))
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    @torch.no_grad()
    def predict_loader(
        self, loader: DataLoader
    ) -> tuple[np.ndarray, Prediction, float]:
        """Run over a DataLoader.

        Returns:
            ``(labels, prediction, seconds_per_image)``. Call :meth:`warmup`
            first if the timing matters.
        """
        labels: list[np.ndarray] = []
        chunks: list[Prediction] = []
        started = time.perf_counter()
        count = 0
        for batch in loader:
            chunks.append(self.predict(batch["image"]))
            labels.append(np.asarray(batch["label"]))
            count += int(batch["image"].shape[0])
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        if not chunks:
            raise ValueError(
                "DataLoader produced no batches. Check that the split is "
                "non-empty and that drop_last is not discarding the only batch."
            )
        merged = Prediction(
            logits=np.concatenate([c.logits for c in chunks]),
            prob=np.concatenate([c.prob for c in chunks]),
            confidence=np.concatenate([c.confidence for c in chunks]),
            embedding=np.concatenate([c.embedding for c in chunks]),
        )
        return np.concatenate(labels), merged, elapsed / max(1, count)


def train_classifier(
    model: BinaryClassifier,
    train_loader: DataLoader,
    val_loader: DataLoader | None = None,
    epochs: int = 10,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-4,
    device: torch.device | str = "cuda",
    class_weights: torch.Tensor | None = None,
    verbose: bool = True,
    resolution_choices: tuple[int, ...] | None = None,
) -> dict[str, list[float]]:
    """Fine-tune the classifier and return the training history.

    Args:
        model: The classifier to train, modified in place.
        train_loader: Yields ``{"image", "label"}`` batches.
        val_loader: Optional; when given, validation AUROC is tracked and the
            best threshold-independent weights are restored at the end.
        epochs: Number of passes over ``train_loader``.
        learning_rate: AdamW learning rate.
        weight_decay: AdamW weight decay.
        device: ``"cuda"`` or ``"cpu"``. Falls back to CPU when CUDA is absent.
        class_weights: Optional ``(2,)`` tensor for imbalanced splits.
        verbose: Print per-epoch progress.
        resolution_choices: If given, the training input size is redrawn from
            this tuple each epoch, making the model robust to the resolutions
            the cascade and the RL agent actually feed it. Validation always
            runs at the loader's original size.

    Returns:
        ``{"train_loss": [...], "val_accuracy": [...], "val_auroc": [...]}``.
    """
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")
    model = model.to(device)

    optimiser = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=max(1, epochs)
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = nn.CrossEntropyLoss(
        weight=None if class_weights is None else class_weights.to(device)
    )

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_accuracy": [],
        "val_auroc": [],
    }
    best_score = -float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    base_resolution = getattr(train_loader.dataset, "image_size", None)
    epoch_rng = random.Random(0)

    for epoch in range(epochs):
        model.train()
        if hasattr(train_loader.dataset, "set_epoch"):
            train_loader.dataset.set_epoch(epoch)
        if resolution_choices and hasattr(train_loader.dataset, "set_resolution"):
            train_loader.dataset.set_resolution(
                epoch_rng.choice(list(resolution_choices))
            )
        running = 0.0
        seen = 0
        for batch in train_loader:
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["label"].to(device, non_blocking=True).long()
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = criterion(model(images), targets)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            running += float(loss.detach()) * images.shape[0]
            seen += images.shape[0]
        scheduler.step()

        train_loss = running / max(1, seen)
        history["train_loss"].append(train_loss)

        # Validation is always scored at the native size, so the reported
        # number is comparable across epochs.
        if resolution_choices and base_resolution is not None:
            train_loader.dataset.set_resolution(base_resolution)

        if val_loader is not None:
            runner = ClassifierRunner(model, device=device, amp=use_amp)
            labels, prediction, _ = runner.predict_loader(val_loader)
            report = evaluate(labels, prediction.prob)
            history["val_accuracy"].append(report.accuracy)
            history["val_auroc"].append(report.auroc)
            # AUROC does not depend on the as-yet-unfitted decision threshold.
            # A single-class validation split has undefined AUROC; negative
            # cross-entropy remains threshold-independent and finite.
            if np.isfinite(report.auroc):
                selection_score = report.auroc
            else:
                clipped = np.clip(prediction.prob, 1e-7, 1.0 - 1e-7)
                selection_score = -float(
                    np.mean(
                        -(labels * np.log(clipped) + (1 - labels) * np.log(1 - clipped))
                    )
                )
            if selection_score > best_score:
                best_score = selection_score
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
            model.train()
            if verbose:
                print(
                    f"epoch {epoch + 1:3d}/{epochs}  loss {train_loss:.4f}  "
                    f"val_acc {report.accuracy:.4f}  val_auroc {report.auroc:.4f}"
                )
        elif verbose:
            print(f"epoch {epoch + 1:3d}/{epochs}  loss {train_loss:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def evaluate_loader(
    model: BinaryClassifier,
    loader: DataLoader,
    device: torch.device | str = "cuda",
    calibration: "Calibration | None" = None,
) -> tuple[ClassificationReport, float]:
    """Score a model on a loader.

    Returns:
        ``(report, seconds_per_image)``.
    """
    runner = ClassifierRunner(model, device=device)
    runner.warmup(int(next(iter(loader))["image"].shape[-1]))
    labels, prediction, seconds_per_image = runner.predict_loader(loader)
    return evaluate(labels, prediction.prob, calibration=calibration), seconds_per_image
