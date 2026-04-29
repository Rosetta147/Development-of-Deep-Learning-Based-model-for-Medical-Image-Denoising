from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class DataConfig:
    """
    Configuration for dataset loading and preprocessing.
    """
    train_csv: str = "train_split.csv"
    val_csv: Optional[str] = None
    test_csv: Optional[str] = "test_split.csv"
    clip_hu: tuple[float, float] = (-1024.0, 1024.0)
    check_files: bool = False


@dataclass
class ModelConfig:
    """
    Configuration for the denoising model architecture.
    """
    name: str = "nafnet_cncl"
    img_channel: int = 1
    width: int = 16
    enc_blk_nums: tuple[int, ...] = (1, 3, 3)
    middle_blk_num: int = 6
    dec_blk_nums: tuple[int, ...] = (3, 3, 1)
    dropout_rate: float = 0.0


@dataclass
class LossConfig:
    """
    Configuration for training loss weights.
    """
    clean_weight: float = 1.0
    noise_weight: float = 1.0


@dataclass
class TrainConfig:
    """
    Configuration for optimization and dataloader behavior.
    """
    num_epochs: int = 20
    batch_size: int = 2
    lr: float = 2e-5
    betas: tuple[float, float] = (0.5, 0.999)
    num_workers: int = 0
    pin_memory: bool = True
    grad_clip: float = 1.0
    seed: int = 0
    shuffle: bool = True


@dataclass
class ExperimentConfig:
    """
    Top-level experiment configuration.

    This gathers all project settings in one object so they can be
    reused, logged, and saved with checkpoints.
    """
    save_dir: str = "NAF_without_GAN_exp_6_1"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @property
    def save_path(self) -> Path:
        """
        Return the experiment save directory as a Path object.
        """
        return Path(self.save_dir)