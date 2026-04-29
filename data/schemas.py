from dataclasses import dataclass
from typing import Optional
import torch


@dataclass(frozen=True)
class NormalizationStats:
    """
    Stores the mean and standard deviation used to normalize one sample.

    Used so tensors can be converted back to their original HU scale
    during visualization or post-processing.
    """
    mean: float
    std: float


@dataclass(frozen=True)
class SampleMeta:
    """
    Stores non-tensor information about a paired CT sample.

    Used for traceability, debugging, and visualization without mixing
    metadata into the model inputs.
    """
    qd_path: str
    fd_path: str
    patient_id: Optional[str] = None
    thickness: Optional[float] = None
    instance_number: Optional[int] = None
    qd_shape: Optional[tuple[int, int]] = None
    fd_shape: Optional[tuple[int, int]] = None


@dataclass
class DenoiseSample:
    """
    Represents one dataset sample for CT denoising.

    Contains the noisy input, clean target, estimated noise target,
    normalization statistics, and metadata.
    Returned by the dataset and consumed by training/visualization code.
    """
    noisy: torch.Tensor
    clean: torch.Tensor
    noise: torch.Tensor
    norm_stats: NormalizationStats
    meta: SampleMeta


@dataclass
class DenoiseOutput:
    """
    Represents the model prediction for one batch.

    Keeps predicted clean content and predicted noise as named outputs
    instead of storing them in anonymous tensor channels.
    """
    clean: torch.Tensor
    noise: torch.Tensor