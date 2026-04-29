from __future__ import annotations

import torch.nn as nn

from config import ExperimentConfig
from models.base import BaseDenoiser
from models.nafnet_cncl import GeneratorNAFNetCNCL


def build_model(config: ExperimentConfig) -> BaseDenoiser:
    """
    Build the model selected in the experiment configuration.

    This keeps model-selection logic out of train.py so the training script
    does not need to change when a new architecture is added.
    """
    model_name = config.model.name.lower()

    if model_name == "nafnet_cncl":
        return GeneratorNAFNetCNCL(
            img_channel=config.model.img_channel,
            width=config.model.width,
            enc_blk_nums=config.model.enc_blk_nums,
            middle_blk_num=config.model.middle_blk_num,
            dec_blk_nums=config.model.dec_blk_nums,
            dropout_rate=config.model.dropout_rate,
        )

    raise ValueError(f"Unknown model name: {config.model.name}")