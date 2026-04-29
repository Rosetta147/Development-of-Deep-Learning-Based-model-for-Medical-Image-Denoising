from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from config import ExperimentConfig
from data.collate import collate_denoise_samples
from data.datasets import MayoPairedDataset
from models.factory import build_model
from training.checkpointing import CheckpointManager
from training.losses import DenoiseLoss
from training.trainer import Trainer
from utils.device import describe_device, get_device
from utils.seed import create_generator, seed_everything, seed_worker
from visualization.dicom_plotter import show_batch_example


def build_dataloader(
    csv_file: str,
    config: ExperimentConfig,
    shuffle: bool,
) -> DataLoader:
    """
    Build a dataloader for one dataset split.

    Args:
        csv_file: Path to the split CSV file.
        config: Full experiment configuration.
        shuffle: Whether to shuffle samples.

    Returns:
        Configured DataLoader.
    """
    dataset = MayoPairedDataset(
        csv_file=csv_file,
        clip_hu=config.data.clip_hu,
        check_files=config.data.check_files,
    )

    generator = create_generator(config.train.seed)

    return DataLoader(
        dataset,
        batch_size=config.train.batch_size,
        shuffle=shuffle,
        num_workers=config.train.num_workers,
        pin_memory=config.train.pin_memory,
        worker_init_fn=seed_worker if config.train.num_workers > 0 else None,
        generator=generator,
        collate_fn=collate_denoise_samples,
    )


def main() -> None:
    """
    Main training entry point.
    """
    config = ExperimentConfig()

    # Reproducibility
    seed_everything(config.train.seed)

    # Device
    device = get_device()
    describe_device(device)

    # Data
    train_loader = build_dataloader(
        csv_file=config.data.train_csv,
        config=config,
        shuffle=config.train.shuffle,
    )

    val_loader = None
    if config.data.val_csv is not None:
        val_loader = build_dataloader(
            csv_file=config.data.val_csv,
            config=config,
            shuffle=False,
        )

    # Model
    model = build_model(config).to(device)

    # Loss
    loss_fn = DenoiseLoss(
        clean_weight=config.loss.clean_weight,
        noise_weight=config.loss.noise_weight,
    ).to(device)

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.train.lr,
        betas=config.train.betas,
    )

    # Trainer
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        grad_clip=config.train.grad_clip,
    )

    # Checkpoint manager
    checkpoint_manager = CheckpointManager(config.save_dir)

    # History
    history = {
        "train_total": [],
        "train_clean": [],
        "train_noise": [],
        "val_total": [],
        "val_clean": [],
        "val_noise": [],
    }

    best_metric = float("inf")

    for epoch in range(1, config.train.num_epochs + 1):

        train_metrics = trainer.train_one_epoch(
            dataloader=train_loader,
            epoch=epoch,
            num_epochs=config.train.num_epochs,
            log_every=10,
        )

        history["train_total"].append(train_metrics.total)
        history["train_clean"].append(train_metrics.clean)
        history["train_noise"].append(train_metrics.noise)

        if val_loader is not None:
            val_metrics = trainer.validate_one_epoch(val_loader)

            history["val_total"].append(val_metrics.total)
            history["val_clean"].append(val_metrics.clean)
            history["val_noise"].append(val_metrics.noise)

            monitor_metric = val_metrics.total

            print(
                f"Epoch {epoch:03d}/{config.train.num_epochs:03d} | "
                f"train total={train_metrics.total:.4f} | "
                f"train clean={train_metrics.clean:.4f} | "
                f"train noise={train_metrics.noise:.4f} | "
                f"val total={val_metrics.total:.4f} | "
                f"val clean={val_metrics.clean:.4f} | "
                f"val noise={val_metrics.noise:.4f}"
            )
        else:
            monitor_metric = train_metrics.total

            print(
                f"Epoch {epoch:03d}/{config.train.num_epochs:03d} | "
                f"train total={train_metrics.total:.4f} | "
                f"train clean={train_metrics.clean:.4f} | "
                f"train noise={train_metrics.noise:.4f}"
            )

        extra_info = {
            "seed": config.train.seed,
            "best_metric_so_far": best_metric,
            "train_csv": config.data.train_csv,
            "val_csv": config.data.val_csv,
            "model_name": config.model.name,
        }

        checkpoint_manager.save_last(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            history=history,
            config=config,
            extra=extra_info,
        )

        checkpoint_manager.save_epoch(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            history=history,
            config=config,
            extra=extra_info,
        )

        if monitor_metric < best_metric:
            best_metric = monitor_metric

            checkpoint_manager.save_best(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                history=history,
                config=config,
                extra={
                    "seed": config.train.seed,
                    "best_metric_so_far": best_metric,
                    "train_csv": config.data.train_csv,
                    "val_csv": config.data.val_csv,
                    "model_name": config.model.name,
                },
            )

        checkpoint_manager.save_history_json(history)

        model.eval()
        batch_vis = next(iter(train_loader))
        with torch.no_grad():
            pred_vis = model(batch_vis.noisy.to(device))

        show_batch_example(batch_vis, pred=pred_vis, index=0, window_index=0)

    print("Training finished.")


if __name__ == "__main__":
    main()