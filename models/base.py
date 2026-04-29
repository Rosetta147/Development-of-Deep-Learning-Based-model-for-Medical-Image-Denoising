from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from data.schemas import DenoiseOutput


class BaseDenoiser(nn.Module, ABC):
    """
    Common interface for all denoising models.

    Each model should accept a noisy image batch and return named outputs
    instead of packing predictions into anonymous tensor channels.
    """

    @abstractmethod
    def forward(self, x: torch.Tensor) -> DenoiseOutput:
        """
        Run a forward pass on a noisy input batch.

        Args:
            x: Input tensor of shape [B, 1, H, W].

        Returns:
            DenoiseOutput containing:
                - clean: predicted clean image
                - noise: predicted noise
        """
        raise NotImplementedError