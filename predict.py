from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from config import ExperimentConfig
from data.collate import collate_denoise_samples, DenoiseBatch
from data.datasets import MayoPairedDataset
from data.schemas import DenoiseOutput, SampleMeta
from models.factory import build_model
from utils.device import describe_device, get_device
from visualization.dicom_plotter import get_dicom_window


def select_predict_csv(config: ExperimentConfig, split: str = "test") -> str:
    """
    Select which CSV split to use for prediction.

    Priority:
    - if split == "test", use test_csv if available
    - if split == "val", use val_csv if available
    - if split == "train", use train_csv
    - otherwise fall back to whichever exists
    """
    split = split.lower()

    if split == "test" and config.data.test_csv is not None:
        return config.data.test_csv

    if split == "val" and config.data.val_csv is not None:
        return config.data.val_csv

    if split == "train":
        return config.data.train_csv

    if config.data.test_csv is not None:
        return config.data.test_csv

    if config.data.val_csv is not None:
        return config.data.val_csv

    return config.data.train_csv


def build_predict_dataloader(
    csv_file: str,
    config: ExperimentConfig,
) -> DataLoader:
    """
    Build a dataloader for prediction.

    Prediction is always done without shuffling.
    """
    dataset = MayoPairedDataset(
        csv_file=csv_file,
        clip_hu=config.data.clip_hu,
        check_files=config.data.check_files,
    )

    return DataLoader(
        dataset,
        batch_size=config.train.batch_size,
        shuffle=False,
        num_workers=config.train.num_workers,
        pin_memory=config.train.pin_memory,
        collate_fn=collate_denoise_samples,
    )


def load_model_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
    device: torch.device,
) -> dict[str, Any]:
    """
    Load model weights from a checkpoint file.

    Supports:
    - full checkpoints with "model_state_dict"
    - raw state_dict files saved directly with torch.save(model.state_dict(), ...)
    """
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        return {
            "epoch": checkpoint.get("epoch"),
            "history": checkpoint.get("history"),
            "config": checkpoint.get("config"),
            "extra": checkpoint.get("extra", {}),
            "checkpoint_type": "full_checkpoint",
        }

    if isinstance(checkpoint, dict):
        model.load_state_dict(checkpoint)
        return {
            "epoch": None,
            "history": None,
            "config": None,
            "extra": {},
            "checkpoint_type": "raw_state_dict",
        }

    raise ValueError(f"Unsupported checkpoint format in: {checkpoint_path}")


def sanitize_name(value: str) -> str:
    """
    Convert an arbitrary string into a filesystem-safe name.
    """
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("_")


def build_sample_name(meta: SampleMeta, fallback_index: int) -> str:
    """
    Build a readable filename stem for one prediction.
    """
    patient = sanitize_name(str(meta.patient_id)) if meta.patient_id is not None else "unknown_patient"
    instance = str(meta.instance_number) if meta.instance_number is not None else str(fallback_index)
    instance = sanitize_name(instance)
    return f"{patient}_instance_{instance}"


def denormalize_clean(image: np.ndarray, mean: float, std: float) -> np.ndarray:
    """
    Convert a normalized clean image back to HU-like scale.
    """
    return image * std + mean


def denormalize_noise(noise: np.ndarray, std: float) -> np.ndarray:
    """
    Convert a normalized noise map back to its original scale.
    """
    return noise * std


def save_array(path: Path, array: np.ndarray) -> None:
    """
    Save a NumPy array to disk.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array)


def save_metadata_json(path: Path, payload: dict[str, Any]) -> None:
    """
    Save sample metadata as JSON.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def save_prediction_preview(
    preview_path: Path,
    noisy_hu: np.ndarray,
    pred_clean_hu: np.ndarray,
    pred_noise_hu: np.ndarray,
    target_clean_hu: np.ndarray | None,
    target_noise_hu: np.ndarray | None,
    meta: SampleMeta,
) -> None:
    """
    Save a preview image showing input, predictions, and optional targets.
    """
    import pydicom

    fd_path = Path(meta.fd_path)
    ds = pydicom.dcmread(str(fd_path), stop_before_pixels=True)
    wc, ww, vmin, vmax = get_dicom_window(ds, index=0)

    if target_clean_hu is not None and target_noise_hu is not None:
        cols = 5
        fig, axes = plt.subplots(1, cols, figsize=(4 * cols, 4))

        noise_lim = max(
            abs(pred_noise_hu.min()),
            abs(pred_noise_hu.max()),
            abs(target_noise_hu.min()),
            abs(target_noise_hu.max()),
        )

        axes[0].imshow(noisy_hu, cmap="gray", vmin=vmin, vmax=vmax)
        axes[0].set_title("Noisy input")
        axes[0].axis("off")

        axes[1].imshow(target_clean_hu, cmap="gray", vmin=vmin, vmax=vmax)
        axes[1].set_title("Target clean")
        axes[1].axis("off")

        axes[2].imshow(target_noise_hu, cmap="gray", vmin=-noise_lim, vmax=noise_lim)
        axes[2].set_title("Target noise")
        axes[2].axis("off")

        axes[3].imshow(pred_clean_hu, cmap="gray", vmin=vmin, vmax=vmax)
        axes[3].set_title("Pred clean")
        axes[3].axis("off")

        axes[4].imshow(pred_noise_hu, cmap="gray", vmin=-noise_lim, vmax=noise_lim)
        axes[4].set_title("Pred noise")
        axes[4].axis("off")
    else:
        cols = 3
        fig, axes = plt.subplots(1, cols, figsize=(4 * cols, 4))

        noise_lim = max(abs(pred_noise_hu.min()), abs(pred_noise_hu.max()))

        axes[0].imshow(noisy_hu, cmap="gray", vmin=vmin, vmax=vmax)
        axes[0].set_title("Noisy input")
        axes[0].axis("off")

        axes[1].imshow(pred_clean_hu, cmap="gray", vmin=vmin, vmax=vmax)
        axes[1].set_title("Pred clean")
        axes[1].axis("off")

        axes[2].imshow(pred_noise_hu, cmap="gray", vmin=-noise_lim, vmax=noise_lim)
        axes[2].set_title("Pred noise")
        axes[2].axis("off")

    fig.suptitle(f"patient={meta.patient_id} | instance={meta.instance_number}", fontsize=10)
    plt.tight_layout()
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(preview_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_batch_predictions(
    batch: DenoiseBatch,
    prediction: DenoiseOutput,
    output_dir: Path,
    save_targets: bool = True,
    save_preview: bool = True,
    start_index: int = 0,
) -> int:
    """
    Save all predictions from one batch.

    Returns:
        Number of saved samples.
    """
    batch_size = batch.noisy.shape[0]

    pred_clean_np = prediction.clean.detach().cpu().numpy()
    pred_noise_np = prediction.noise.detach().cpu().numpy()
    noisy_np = batch.noisy.detach().cpu().numpy()
    clean_np = batch.clean.detach().cpu().numpy()
    noise_np = batch.noise.detach().cpu().numpy()
    means_np = batch.means.detach().cpu().numpy()
    stds_np = batch.stds.detach().cpu().numpy()

    for i in range(batch_size):
        meta = batch.meta[i]
        sample_name = build_sample_name(meta, fallback_index=start_index + i)
        sample_dir = output_dir / sample_name
        sample_dir.mkdir(parents=True, exist_ok=True)

        mean_i = float(means_np[i])
        std_i = float(stds_np[i])

        noisy_hu = denormalize_clean(noisy_np[i, 0], mean_i, std_i)
        pred_clean_hu = denormalize_clean(pred_clean_np[i, 0], mean_i, std_i)
        pred_noise_hu = denormalize_noise(pred_noise_np[i, 0], std_i)

        save_array(sample_dir / "noisy_hu.npy", noisy_hu.astype(np.float32))
        save_array(sample_dir / "pred_clean_hu.npy", pred_clean_hu.astype(np.float32))
        save_array(sample_dir / "pred_noise_hu.npy", pred_noise_hu.astype(np.float32))

        target_clean_hu = None
        target_noise_hu = None

        if save_targets:
            target_clean_hu = denormalize_clean(clean_np[i, 0], mean_i, std_i)
            target_noise_hu = denormalize_noise(noise_np[i, 0], std_i)

            save_array(sample_dir / "target_clean_hu.npy", target_clean_hu.astype(np.float32))
            save_array(sample_dir / "target_noise_hu.npy", target_noise_hu.astype(np.float32))

        metadata = {
            "patient_id": meta.patient_id,
            "instance_number": meta.instance_number,
            "thickness": meta.thickness,
            "qd_path": meta.qd_path,
            "fd_path": meta.fd_path,
            "qd_shape": meta.qd_shape,
            "fd_shape": meta.fd_shape,
            "normalization_mean": mean_i,
            "normalization_std": std_i,
        }
        save_metadata_json(sample_dir / "meta.json", metadata)

        if save_preview:
            save_prediction_preview(
                preview_path=sample_dir / "preview.png",
                noisy_hu=noisy_hu,
                pred_clean_hu=pred_clean_hu,
                pred_noise_hu=pred_noise_hu,
                target_clean_hu=target_clean_hu,
                target_noise_hu=target_noise_hu,
                meta=meta,
            )

    return batch_size


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    output_dir: Path,
    save_targets: bool = True,
    save_preview: bool = True,
) -> int:
    """
    Run prediction on a dataloader and save outputs to disk.

    Returns:
        Number of processed samples.
    """
    model.eval()
    output_dir.mkdir(parents=True, exist_ok=True)

    total_saved = 0

    for batch in dataloader:
        prediction = model(batch.noisy.to(device))

        saved = save_batch_predictions(
            batch=batch,
            prediction=prediction,
            output_dir=output_dir,
            save_targets=save_targets,
            save_preview=save_preview,
            start_index=total_saved,
        )
        total_saved += saved

    return total_saved


def main() -> None:
    """
    Main prediction entry point.
    """
    config = ExperimentConfig()

    device = get_device()
    describe_device(device)

    # Change these when needed
    split = "test"  # "train", "val", or "test"
    checkpoint_name = "checkpoint_best.pth"
    output_subdir = "predictions"
    save_targets = True
    save_preview = True

    csv_file = select_predict_csv(config, split=split)
    checkpoint_path = Path(config.save_dir) / checkpoint_name
    output_dir = Path(config.save_dir) / output_subdir / split

    dataloader = build_predict_dataloader(csv_file=csv_file, config=config)
    model = build_model(config).to(device)

    checkpoint_info = load_model_checkpoint(
        model=model,
        checkpoint_path=checkpoint_path,
        device=device,
    )

    num_saved = predict(
        model=model,
        dataloader=dataloader,
        device=device,
        output_dir=output_dir,
        save_targets=save_targets,
        save_preview=save_preview,
    )

    print("\nPrediction finished.")
    print(f"Split: {split}")
    print(f"CSV: {csv_file}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Checkpoint type: {checkpoint_info['checkpoint_type']}")
    if checkpoint_info["epoch"] is not None:
        print(f"Checkpoint epoch: {checkpoint_info['epoch']}")
    print(f"Saved samples: {num_saved}")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()