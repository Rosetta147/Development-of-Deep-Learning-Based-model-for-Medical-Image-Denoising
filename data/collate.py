from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch

from data.schemas import DenoiseSample, NormalizationStats, SampleMeta


@dataclass
class DenoiseBatch:
    """
    Batched version of DenoiseSample.

    Tensors are stacked across the batch dimension, while metadata is kept
    as a list so each sample can still be traced back for debugging or plotting.
    """
    noisy: torch.Tensor          # [B, 1, H, W]
    clean: torch.Tensor          # [B, 1, H, W]
    noise: torch.Tensor          # [B, 1, H, W]
    means: torch.Tensor          # [B]
    stds: torch.Tensor           # [B]
    meta: List[SampleMeta]


def collate_denoise_samples(samples: list[DenoiseSample]) -> DenoiseBatch:
    """
    Convert a list of DenoiseSample objects into one batched object.

    This keeps the training loop clean and avoids relying on PyTorch's
    default collation for custom dataclasses.
    """
    noisy = torch.stack([sample.noisy for sample in samples], dim=0)
    clean = torch.stack([sample.clean for sample in samples], dim=0)
    noise = torch.stack([sample.noise for sample in samples], dim=0)

    means = torch.tensor([sample.norm_stats.mean for sample in samples], dtype=torch.float32)
    stds = torch.tensor([sample.norm_stats.std for sample in samples], dtype=torch.float32)

    meta = [sample.meta for sample in samples]

    return DenoiseBatch(
        noisy=noisy,
        clean=clean,
        noise=noise,
        means=means,
        stds=stds,
        meta=meta,
    )