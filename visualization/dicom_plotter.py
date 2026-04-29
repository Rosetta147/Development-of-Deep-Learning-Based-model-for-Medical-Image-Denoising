from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pydicom
import torch

from data.collate import DenoiseBatch
from data.schemas import DenoiseOutput


def get_dicom_window(
    ds: pydicom.dataset.FileDataset,
    index: int = 0,
    default_center: float = 40.0,
    default_width: float = 400.0,
) -> tuple[float, float, float, float]:
    """
    Read window center/width from a DICOM header.

    If the DICOM does not provide window information, fallback defaults are used.

    Args:
        ds: DICOM dataset.
        index: Which window to use if multiple values exist.
        default_center: Fallback window center.
        default_width: Fallback window width.

    Returns:
        Tuple of (window_center, window_width, vmin, vmax).
    """
    wc = ds.get("WindowCenter", default_center)
    ww = ds.get("WindowWidth", default_width)

    if not isinstance(wc, (int, float)):
        wc = float(wc[index])
    else:
        wc = float(wc)

    if not isinstance(ww, (int, float)):
        ww = float(ww[index])
    else:
        ww = float(ww)

    vmin = wc - ww / 2
    vmax = wc + ww / 2
    return wc, ww, vmin, vmax


def denormalize_image(
    image: np.ndarray,
    mean: float,
    std: float,
) -> np.ndarray:
    """
    Convert a normalized image back to its HU-like scale.
    """
    return image * std + mean


def denormalize_noise(
    noise: np.ndarray,
    std: float,
) -> np.ndarray:
    """
    Convert a normalized noise map back to its original scale.

    Noise is not shifted by the mean because it represents a difference term.
    """
    return noise * std


def _to_numpy_2d(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert a tensor image to a 2D NumPy array.
    """
    return tensor.detach().cpu().numpy()


def show_batch_example(
    batch: DenoiseBatch,
    pred: Optional[DenoiseOutput] = None,
    index: int = 0,
    window_index: int = 0,
    use_fd_window: bool = True,
) -> None:
    """
    Visualize one sample from a batch.

    Displays:
    - noisy input
    - target clean
    - target noise
    - optionally predicted clean
    - optionally predicted noise

    Args:
        batch: Batched denoising data.
        pred: Optional model prediction.
        index: Sample index within the batch.
        window_index: Which DICOM window to use if multiple are stored.
        use_fd_window: If True, use the FD DICOM window for display.
    """
    noisy_norm = _to_numpy_2d(batch.noisy[index, 0])
    target_clean_norm = _to_numpy_2d(batch.clean[index, 0])
    target_noise_norm = _to_numpy_2d(batch.noise[index, 0])

    mean_i = float(batch.means[index])
    std_i = float(batch.stds[index])

    noisy_hu = denormalize_image(noisy_norm, mean_i, std_i)
    target_clean_hu = denormalize_image(target_clean_norm, mean_i, std_i)
    target_noise_hu = denormalize_noise(target_noise_norm, std_i)

    meta = batch.meta[index]
    qd_path = Path(meta.qd_path)
    fd_path = Path(meta.fd_path)

    display_ds = pydicom.dcmread(str(fd_path if use_fd_window else qd_path), stop_before_pixels=True)
    wc, ww, vmin, vmax = get_dicom_window(display_ds, index=window_index)

    patient_id = meta.patient_id
    instance_number = meta.instance_number

    cols = 3 if pred is None else 5
    fig, axes = plt.subplots(1, cols, figsize=(4 * cols, 4))

    if pred is not None:
        pred_clean_norm = _to_numpy_2d(pred.clean[index, 0])
        pred_noise_norm = _to_numpy_2d(pred.noise[index, 0])

        pred_clean_hu = denormalize_image(pred_clean_norm, mean_i, std_i)
        pred_noise_hu = denormalize_noise(pred_noise_norm, std_i)

        noise_lim = max(
            abs(target_noise_hu.min()), abs(target_noise_hu.max()),
            abs(pred_noise_hu.min()), abs(pred_noise_hu.max()),
        )
    else:
        noise_lim = max(abs(target_noise_hu.min()), abs(target_noise_hu.max()))

    axes[0].imshow(noisy_hu, cmap="gray", vmin=vmin, vmax=vmax)
    axes[0].set_title(f"Noisy (QD)\n{patient_id} | {instance_number}")
    axes[0].axis("off")

    axes[1].imshow(target_clean_hu, cmap="gray", vmin=vmin, vmax=vmax)
    axes[1].set_title(f"Target clean (FD)\nWC={wc:.1f}, WW={ww:.1f}")
    axes[1].axis("off")

    axes[2].imshow(target_noise_hu, cmap="gray", vmin=-noise_lim, vmax=noise_lim)
    axes[2].set_title("Target noise")
    axes[2].axis("off")

    if pred is not None:
        axes[3].imshow(pred_clean_hu, cmap="gray", vmin=vmin, vmax=vmax)
        axes[3].set_title("Pred clean")
        axes[3].axis("off")

        axes[4].imshow(pred_noise_hu, cmap="gray", vmin=-noise_lim, vmax=noise_lim)
        axes[4].set_title("Pred noise")
        axes[4].axis("off")

    plt.tight_layout()
    plt.show()