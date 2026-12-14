"""Modality-specific spatial–spectral encoding and DFIM (Section 3.1.2–3.1.3)."""

import torch
from torch import Tensor, nn


class FrameEmbedding(nn.Module):
    """Map each input frame to the common feature width."""

    def __init__(self, in_channels: int, kernel_size: int):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size, padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

    def forward(self, frames: Tensor) -> Tensor:
        batch, steps, height, width, channels = frames.shape
        frames = frames.permute(0, 1, 4, 2, 3).reshape(batch * steps, channels, height, width)
        return self.projection(frames).unflatten(0, (batch, steps))


class ResidualConvBlock(nn.Module):
    """Downsample each frame with a strided residual block."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride=2, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, features: Tensor) -> Tensor:
        return self.activation(self.convolutions(features) + self.shortcut(features))


class SpectralBlock(nn.Module):
    """Apply residual channel projections and a pixel-wise channel MLP."""

    def __init__(self, channels: int):
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, 1, groups=channels)
        self.projection = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )
        self.mlp = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, 4 * channels),
            nn.GELU(),
            nn.Linear(4 * channels, channels),
        )

    def forward(self, features: Tensor) -> Tensor:
        features = features + self.depthwise(features)
        features = features + self.projection(features)
        pixels = features.permute(0, 2, 3, 1)
        return (pixels + self.mlp(pixels)).permute(0, 3, 1, 2)


class DifferenceGuidedInteraction(nn.Module):
    """Exchange modality features through a shared difference gate (Eqs. 7–8)."""

    def forward(self, msi: Tensor, sar: Tensor) -> tuple[Tensor, Tensor]:
        difference = (msi - sar).abs()
        spatial_gate = difference.mean(dim=2, keepdim=True).sigmoid()
        channel_gate = difference.mean(dim=(-2, -1), keepdim=True).sigmoid()
        gate = spatial_gate * channel_gate
        return msi + gate * sar, sar + gate * msi


class SpatialSpectralEncoder(nn.Module):
    """Return three pairs of interaction features at strides 2, 4, and 8."""

    widths = (64, 128, 256)

    def __init__(self, use_dfim: bool):
        super().__init__()
        self.use_dfim = use_dfim
        self.interaction = DifferenceGuidedInteraction()
        self.msi_stages = self._make_stages()
        self.sar_stages = self._make_stages()

    @classmethod
    def _make_stages(cls) -> nn.ModuleList:
        inputs = (32, *cls.widths[:-1])
        return nn.ModuleList(
            nn.Sequential(ResidualConvBlock(in_width, width), SpectralBlock(width))
            for in_width, width in zip(inputs, cls.widths)
        )

    def forward(self, msi: Tensor, sar: Tensor) -> list[tuple[Tensor, Tensor]]:
        batch, steps = msi.shape[:2]
        outputs = []
        for msi_stage, sar_stage in zip(self.msi_stages, self.sar_stages):
            msi = msi_stage(msi.flatten(0, 1)).unflatten(0, (batch, steps))
            sar = sar_stage(sar.flatten(0, 1)).unflatten(0, (batch, steps))
            if self.use_dfim:
                msi, sar = self.interaction(msi, sar)
            outputs.append((msi, sar))
        return outputs
