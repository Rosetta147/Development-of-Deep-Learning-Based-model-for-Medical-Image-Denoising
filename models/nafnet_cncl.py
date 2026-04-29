from __future__ import annotations

import torch
import torch.nn as nn

from data.schemas import DenoiseOutput
from models.base import BaseDenoiser


class LayerNorm2d(nn.Module):
    """
    Channel-wise layer normalization for 2D feature maps.
    """

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight + self.bias


class SimpleGate(nn.Module):
    """
    Split channels into two halves and multiply them elementwise.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    """
    Main NAFNet-style processing block.
    """

    def __init__(
        self,
        channels: int,
        dw_expand: int = 2,
        ffn_expand: int = 2,
        dropout_rate: float = 0.0,
    ) -> None:
        super().__init__()

        dw_channels = channels * dw_expand
        ffn_channels = channels * ffn_expand

        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, dw_channels, kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv2d(
            dw_channels,
            dw_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=dw_channels,
        )
        self.sg = SimpleGate()
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_channels // 2, dw_channels // 2, kernel_size=1, stride=1, padding=0),
        )
        self.conv3 = nn.Conv2d(dw_channels // 2, channels, kernel_size=1, stride=1, padding=0)
        self.dropout1 = nn.Dropout(dropout_rate) if dropout_rate > 0.0 else nn.Identity()
        self.beta = nn.Parameter(torch.zeros((1, channels, 1, 1)))

        self.norm2 = LayerNorm2d(channels)
        self.conv4 = nn.Conv2d(channels, ffn_channels, kernel_size=1, stride=1, padding=0)
        self.conv5 = nn.Conv2d(ffn_channels // 2, channels, kernel_size=1, stride=1, padding=0)
        self.dropout2 = nn.Dropout(dropout_rate) if dropout_rate > 0.0 else nn.Identity()
        self.gamma = nn.Parameter(torch.zeros((1, channels, 1, 1)))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        x = self.dropout1(x)
        y = inp + x * self.beta

        x = self.norm2(y)
        x = self.conv4(x)
        x = self.sg(x)
        x = self.conv5(x)
        x = self.dropout2(x)

        return y + x * self.gamma


class Downsample(nn.Module):
    """
    Reduce spatial resolution by 2 and increase channels by 2.
    """

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.body = nn.Conv2d(
            in_channels,
            in_channels * 2,
            kernel_size=2,
            stride=2,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class Upsample(nn.Module):
    """
    Increase spatial resolution by 2 and reduce channels by 2.
    """

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * 2, kernel_size=1, stride=1, padding=0),
            nn.PixelShuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class NAFBranch(nn.Module):
    """
    One U-shaped NAFNet-style branch.

    This branch predicts a single image component from a noisy input.
    It can be reused for clean-content prediction or noise prediction.
    """

    def __init__(
        self,
        img_channel: int = 1,
        width: int = 32,
        enc_blk_nums: tuple[int, ...] = (2, 2, 4),
        middle_blk_num: int = 6,
        dec_blk_nums: tuple[int, ...] = (2, 2, 2),
        dropout_rate: float = 0.0,
    ) -> None:
        super().__init__()

        if len(enc_blk_nums) != len(dec_blk_nums):
            raise ValueError("enc_blk_nums and dec_blk_nums must have the same length.")

        self.intro = nn.Conv2d(img_channel, width, kernel_size=3, stride=1, padding=1)
        self.ending = nn.Conv2d(width, 1, kernel_size=3, stride=1, padding=1)

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.middle_blks = nn.Sequential()
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()

        chan = width

        # Encoder
        for num_blocks in enc_blk_nums:
            self.encoders.append(
                nn.Sequential(*[NAFBlock(chan, dropout_rate=dropout_rate) for _ in range(num_blocks)])
            )
            self.downs.append(Downsample(chan))
            chan *= 2

        # Bottleneck
        self.middle_blks = nn.Sequential(
            *[NAFBlock(chan, dropout_rate=dropout_rate) for _ in range(middle_blk_num)]
        )

        # Decoder
        for num_blocks in dec_blk_nums:
            self.ups.append(Upsample(chan))
            chan //= 2
            self.decoders.append(
                nn.Sequential(*[NAFBlock(chan, dropout_rate=dropout_rate) for _ in range(num_blocks)])
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.intro(x)

        encoder_features: list[torch.Tensor] = []

        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            encoder_features.append(x)
            x = down(x)

        x = self.middle_blks(x)

        for up, decoder, skip in zip(self.ups, self.decoders, reversed(encoder_features)):
            x = up(x)
            x = x + skip
            x = decoder(x)

        x = self.ending(x)
        return x


class GeneratorNAFNetCNCL(BaseDenoiser):
    """
    Dual-branch NAF-based denoising model.

    Branch 1 predicts clean content directly.
    Branch 2 predicts noise.
    A fused clean estimate is built from:
        - direct clean prediction
        - residual clean estimate from input - predicted noise

    Final output is returned as a DenoiseOutput object.
    """

    def __init__(
        self,
        img_channel: int = 1,
        width: int = 32,
        enc_blk_nums: tuple[int, ...] = (2, 2, 4),
        middle_blk_num: int = 6,
        dec_blk_nums: tuple[int, ...] = (2, 2, 2),
        dropout_rate: float = 0.0,
    ) -> None:
        super().__init__()

        self.content_branch = NAFBranch(
            img_channel=img_channel,
            width=width,
            enc_blk_nums=enc_blk_nums,
            middle_blk_num=middle_blk_num,
            dec_blk_nums=dec_blk_nums,
            dropout_rate=dropout_rate,
        )

        self.noise_branch = NAFBranch(
            img_channel=img_channel,
            width=width,
            enc_blk_nums=enc_blk_nums,
            middle_blk_num=middle_blk_num,
            dec_blk_nums=dec_blk_nums,
            dropout_rate=dropout_rate,
        )

        self.final_conv = nn.Conv2d(2, 1, kernel_size=1, stride=1, padding=0)

    def forward(self, x0: torch.Tensor) -> DenoiseOutput:
        """
        Predict clean image and noise from a noisy input batch.

        Args:
            x0: Noisy input tensor of shape [B, 1, H, W].

        Returns:
            DenoiseOutput with:
                - clean: fused clean prediction
                - noise: predicted noise
        """
        clean_direct = self.content_branch(x0)
        noise = self.noise_branch(x0)

        clean_from_residual = x0 - noise
        clean = self.final_conv(torch.cat((clean_direct, clean_from_residual), dim=1))

        return DenoiseOutput(clean=clean, noise=noise)