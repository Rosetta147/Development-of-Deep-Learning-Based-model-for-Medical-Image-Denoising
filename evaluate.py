from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from config import ExperimentConfig
from data.collate import collate_denoise_samples
from data.datasets import MayoPairedDataset
from models.factory import build_model
from training.losses import DenoiseLoss
from training.metrics import mae, psnr, ssim
from utils.device import describe_device, get_device
from visualization.dicom_plotter import show_batch_example


def select_eval_csv(config: ExperimentConfig, split: str = "test") -> str:
    """
    Select which CSV split to evaluate.

    Priority:
    - if split == "test", use test_csv if available
    - if split == "val", use val_csv if available
    - otherwise fall back to whichever exists
    """
    split = split.lower()

    if split == "test" and config.data.test_csv is not None:
        return config.data.test_csv

    if split == "val" and config.data.val_csv is not None:
        return config.data.val_csv

    if config.data.test_csv is not None:
        return config.data.test_csv

    if config.data.val_csv is not None:
        return config.data.val_csv

    raise ValueError("No evaluation CSV found. Set config.data.test_csv or config.data.val_csv.")


def build_eval_dataloader(
    csv_file: str,
    config: ExperimentConfig,
) -> DataLoader:
    """
    Build a dataloader for evaluation.

    Evaluation is always done without shuffling.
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

    Returns:
        A metadata dictionary for logging/debugging.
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


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    loss_fn: DenoiseLoss,
    device: torch.device,
) -> dict[str, float]:
    """
    Run evaluation on a full dataloader and return averaged losses and metrics.
    """
    model.eval()

    running_total = 0.0
    running_clean = 0.0
    running_noise = 0.0
    running_clean_mae = 0.0
    running_clean_psnr = 0.0
    running_clean_ssim = 0.0

    for batch in dataloader:
        noisy = batch.noisy.to(device)
        clean = batch.clean.to(device)
        noise = batch.noise.to(device)

        prediction = model(noisy)
        losses = loss_fn(
            prediction=prediction,
            target_clean=clean,
            target_noise=noise,
        )

        clean_mae = mae(prediction.clean, clean)
        clean_psnr = psnr(prediction.clean, clean, data_range=1.0)
        clean_ssim = ssim(prediction.clean, clean, data_range=1.0)

        running_total += losses.total.item()
        running_clean += losses.clean.item()
        running_noise += losses.noise.item()
        running_clean_mae += clean_mae.item()
        running_clean_psnr += clean_psnr.item()
        running_clean_ssim += clean_ssim.item()

    num_batches = len(dataloader)

    return {
        "total": running_total / num_batches,
        "clean": running_clean / num_batches,
        "noise": running_noise / num_batches,
        "clean_mae": running_clean_mae / num_batches,
        "clean_psnr": running_clean_psnr / num_batches,
        "clean_ssim": running_clean_ssim / num_batches,
    }


@torch.no_grad()
def visualize_predictions(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_examples: int = 1,
) -> None:
    """
    Visualize a few predictions from the evaluation set.
    """
    model.eval()

    batch = next(iter(dataloader))
    prediction = model(batch.noisy.to(device))

    max_examples = min(num_examples, batch.noisy.shape[0])

    for i in range(max_examples):
        show_batch_example(
            batch=batch,
            pred=prediction,
            index=i,
            window_index=0,
        )


def main() -> None:
    """
    Main evaluation entry point.
    """
    config = ExperimentConfig()

    device = get_device()
    describe_device(device)

    # Change these when needed
    split = "test"  # or "val"
    checkpoint_name = "checkpoint_best.pth"
    num_visualizations = 1

    csv_file = select_eval_csv(config, split=split)
    checkpoint_path = Path(config.save_dir) / checkpoint_name

    dataloader = build_eval_dataloader(csv_file=csv_file, config=config)

    model = build_model(config).to(device)

    checkpoint_info = load_model_checkpoint(
        model=model,
        checkpoint_path=checkpoint_path,
        device=device,
    )

    loss_fn = DenoiseLoss(
        clean_weight=config.loss.clean_weight,
        noise_weight=config.loss.noise_weight,
    ).to(device)

    metrics = evaluate(
        model=model,
        dataloader=dataloader,
        loss_fn=loss_fn,
        device=device,
    )

    print("\nEvaluation finished.")
    print(f"Split: {split}")
    print(f"CSV: {csv_file}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Checkpoint type: {checkpoint_info['checkpoint_type']}")

    if checkpoint_info["epoch"] is not None:
        print(f"Checkpoint epoch: {checkpoint_info['epoch']}")

    print(
        f"Losses | total={metrics['total']:.4f} | "
        f"clean={metrics['clean']:.4f} | "
        f"noise={metrics['noise']:.4f}"
    )
    print(
        f"Metrics | clean_mae={metrics['clean_mae']:.4f} | "
        f"clean_psnr={metrics['clean_psnr']:.4f} dB | "
        f"clean_ssim={metrics['clean_ssim']:.4f}"
    )

    if num_visualizations > 0:
        visualize_predictions(
            model=model,
            dataloader=dataloader,
            device=device,
            num_examples=num_visualizations,
        )


if __name__ == "__main__":
    main()