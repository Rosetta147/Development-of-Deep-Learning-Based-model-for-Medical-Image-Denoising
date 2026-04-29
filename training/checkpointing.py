from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import torch


class CheckpointManager:
    """
    Handles saving training checkpoints and experiment metadata.

    This keeps checkpoint logic outside the trainer and makes it easier
    to resume training or compare experiments later.
    """

    def __init__(self, save_dir: str | Path) -> None:
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(
        self,
        filename: str,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        history: dict[str, Any],
        config: Any | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """
        Save a full training checkpoint.

        Args:
            filename: Output checkpoint filename.
            model: Model whose weights should be saved.
            optimizer: Optimizer state to save.
            epoch: Current epoch number.
            history: Training/validation history dictionary.
            config: Optional experiment config object.
            extra: Optional extra metadata.

        Returns:
            Path to the saved checkpoint.
        """
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
            "config": self._serialize_config(config),
            "extra": extra or {},
        }

        path = self.save_dir / filename
        torch.save(checkpoint, path)
        return path

    def save_last(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        history: dict[str, Any],
        config: Any | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """
        Save the latest checkpoint.
        """
        return self.save_checkpoint(
            filename="checkpoint_last.pth",
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            history=history,
            config=config,
            extra=extra,
        )

    def save_best(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        history: dict[str, Any],
        config: Any | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """
        Save the best-performing checkpoint.
        """
        return self.save_checkpoint(
            filename="checkpoint_best.pth",
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            history=history,
            config=config,
            extra=extra,
        )

    def save_epoch(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        history: dict[str, Any],
        config: Any | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """
        Save a checkpoint for a specific epoch.
        """
        return self.save_checkpoint(
            filename=f"checkpoint_epoch_{epoch:03d}.pth",
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            history=history,
            config=config,
            extra=extra,
        )

    def save_history_json(self, history: dict[str, Any], filename: str = "history.json") -> Path:
        """
        Save training history in JSON format for quick inspection.
        """
        path = self.save_dir / filename
        with open(path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        return path

    @staticmethod
    def _serialize_config(config: Any | None) -> Any:
        """
        Convert config objects into JSON-friendly data.
        """
        if config is None:
            return None
        if is_dataclass(config):
            return asdict(config)
        return config