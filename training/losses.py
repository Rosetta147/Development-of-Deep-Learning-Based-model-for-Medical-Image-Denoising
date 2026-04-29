from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from data.schemas import DenoiseOutput


@dataclass
class LossOutput:
    """
    Stores the different loss terms used during training.

    This keeps the training loop clean and makes logging easier.
    """
    total: torch.Tensor
    clean: torch.Tensor
    noise: torch.Tensor


class DenoiseLoss(nn.Module):
    """
    Compute reconstruction losses for clean image prediction and noise prediction.
    """

    def __init__(
        self,
        clean_weight: float = 1.0,
        noise_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.clean_weight = clean_weight
        self.noise_weight = noise_weight
        self.l1 = nn.L1Loss()

    def forward(
        self,
        prediction: DenoiseOutput,
        target_clean: torch.Tensor,
        target_noise: torch.Tensor,
    ) -> LossOutput:
        """
        Compute clean, noise, and total loss.

        Args:
            prediction: Model output with predicted clean and noise tensors.
            target_clean: Ground-truth clean tensor of shape [B, 1, H, W].
            target_noise: Ground-truth noise tensor of shape [B, 1, H, W].

        Returns:
            LossOutput containing all loss terms.
        """
        loss_clean = self.l1(prediction.clean, target_clean)
        loss_noise = self.l1(prediction.noise, target_noise)
        loss_total = self.clean_weight * loss_clean + self.noise_weight * loss_noise

        return LossOutput(
            total=loss_total,
            clean=loss_clean,
            noise=loss_noise,
        )