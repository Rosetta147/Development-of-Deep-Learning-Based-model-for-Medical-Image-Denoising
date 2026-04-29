from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch.utils.data import DataLoader

from training.losses import DenoiseLoss, LossOutput


@dataclass
class EpochMetrics:
    """
    Stores averaged metrics for one epoch.
    """
    total: float
    clean: float
    noise: float


class Trainer:
    """
    Handles model training and evaluation.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        loss_fn: DenoiseLoss,
        device: torch.device,
        grad_clip: Optional[float] = 1.0,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.grad_clip = grad_clip

    def train_one_epoch(
        self,
        dataloader: DataLoader,
        epoch: int,
        num_epochs: int,
        log_every: int = 10,
    ) -> EpochMetrics:
        """
        Train the model for one epoch and print batch-level progress.
        """
        self.model.train()

        running_total = 0.0
        running_clean = 0.0
        running_noise = 0.0

        for i, batch in enumerate(dataloader, start=1):
            noisy = batch.noisy.to(self.device)
            clean = batch.clean.to(self.device)
            noise = batch.noise.to(self.device)

            self.optimizer.zero_grad()

            prediction = self.model(noisy)
            losses: LossOutput = self.loss_fn(
                prediction=prediction,
                target_clean=clean,
                target_noise=noise,
            )

            losses.total.backward()

            if self.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip)

            self.optimizer.step()

            running_total += losses.total.item()
            running_clean += losses.clean.item()
            running_noise += losses.noise.item()

            if i % log_every == 0 or i == len(dataloader):
                print(
                    f"Epoch {epoch:03d}/{num_epochs:03d} | "
                    f"Batch {i:04d}/{len(dataloader):04d} | "
                    f"total {losses.total.item():.4f} | "
                    f"clean {losses.clean.item():.4f} | "
                    f"noise {losses.noise.item():.4f}"
                )

        num_batches = len(dataloader)

        avg_total = running_total / num_batches
        avg_clean = running_clean / num_batches
        avg_noise = running_noise / num_batches

        print(
            f"\nEpoch {epoch:03d} summary | "
            f"train total={avg_total:.4f} | "
            f"train clean={avg_clean:.4f} | "
            f"train noise={avg_noise:.4f}"
        )

        return EpochMetrics(
            total=avg_total,
            clean=avg_clean,
            noise=avg_noise,
        )

    @torch.no_grad()
    def validate_one_epoch(self, dataloader: DataLoader) -> EpochMetrics:
        """
        Evaluate the model for one epoch without gradient updates.
        """
        self.model.eval()

        running_total = 0.0
        running_clean = 0.0
        running_noise = 0.0

        for batch in dataloader:
            noisy = batch.noisy.to(self.device)
            clean = batch.clean.to(self.device)
            noise = batch.noise.to(self.device)

            prediction = self.model(noisy)
            losses: LossOutput = self.loss_fn(
                prediction=prediction,
                target_clean=clean,
                target_noise=noise,
            )

            running_total += losses.total.item()
            running_clean += losses.clean.item()
            running_noise += losses.noise.item()

        num_batches = len(dataloader)

        return EpochMetrics(
            total=running_total / num_batches,
            clean=running_clean / num_batches,
            noise=running_noise / num_batches,
        )