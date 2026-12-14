"""DOY-based temporal alignment (TAM) and temporal encoding (TEM)."""

import math

import torch
from torch import Tensor, nn


def encode_days(days: Tensor, width: int) -> Tensor:
    """Encode acquisition days with the sine/cosine pairs in Eq. (1)."""
    frequencies = torch.arange(0, width, 2, device=days.device, dtype=days.dtype)
    angles = (2 * math.pi / 365) * days[:, None] * 365 ** (-frequencies / width)
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)[:, :width]


class TemporalAlignment(nn.Module):
    """Align projected SAR values to the MSI acquisition days (Eqs. 1–3)."""

    def __init__(
        self, msi_steps: int, sar_steps: int, width: int = 32, heads: int = 4, head_dim: int = 4
    ):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.query = nn.Linear(width, heads * head_dim, bias=False)
        self.key = nn.Linear(width, heads * head_dim, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.target_residual = nn.Linear(width, msi_steps)
        self.source_residual = nn.Linear(width, sar_steps)

    def forward(self, sar: Tensor, msi_days: Tensor, sar_days: Tensor) -> Tensor:
        width = sar.size(2)
        query = self.query(encode_days(msi_days, width))
        key = self.key(encode_days(sar_days, width))
        query = query.unflatten(-1, (self.heads, self.head_dim)).transpose(0, 1)
        key = key.unflatten(-1, (self.heads, self.head_dim)).transpose(0, 1)
        date_scores = (query @ key.transpose(-2, -1)).mean(dim=0) / math.sqrt(self.head_dim)

        # The same projected SAR values are used for coarse and refined alignment.
        values = self.value(sar.permute(0, 3, 4, 1, 2))
        coarse = torch.einsum("ms,bhwsc->bhwmc", date_scores.softmax(dim=-1), values)
        context = coarse.mean(dim=-2)
        target_offset = self.target_residual(context).unsqueeze(-1)
        source_offset = self.source_residual(context).unsqueeze(-2)

        # The target offset is constant along the softmax axis (the SAR dates).
        weights = (date_scores + target_offset + source_offset).softmax(dim=-1)
        aligned = torch.einsum("bhwms,bhwsc->bhwmc", weights, values)
        return aligned.permute(0, 3, 4, 1, 2)


class TemporalProjection(nn.Module):
    """Pointwise temporal convolution for the TAM ablation."""

    def __init__(self, msi_steps: int, sar_steps: int):
        super().__init__()
        self.projection = nn.Conv1d(sar_steps, msi_steps, 1)

    def forward(self, sar: Tensor, msi_days: Tensor, sar_days: Tensor) -> Tensor:
        return self.projection(sar.flatten(2)).reshape(sar.size(0), -1, *sar.shape[2:])


class TemporalEncoding(nn.Module):
    """Model per-pixel temporal context at the deepest encoder scale (Eqs. 5–6)."""

    def __init__(self, channels: int, width: int = 32, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.short = self._conv(channels, width // 2, 3)
        self.long = self._conv(channels, width // 2, 5)
        self.local_fusion = self._conv(width, width, 3)
        self.absolute_projection = nn.Linear(width, width)
        self.qkv = nn.Linear(width, 3 * width)
        self.relative_bias = nn.Sequential(
            nn.Linear(1, heads * 4), nn.ReLU(), nn.Linear(heads * 4, heads)
        )
        self.output_projection = self._conv(width, channels, 3)

    @staticmethod
    def _conv(in_channels: int, out_channels: int, kernel_size: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, features: Tensor, msi_days: Tensor) -> Tensor:
        batch, steps, channels, height, width = features.shape
        pixels = features.permute(0, 3, 4, 2, 1).reshape(-1, channels, steps)
        local = self.local_fusion(torch.cat((self.short(pixels), self.long(pixels)), dim=1))
        date_encoding = self.absolute_projection(encode_days(msi_days, local.size(1)))
        sequence = local.transpose(1, 2) + date_encoding
        query, key, value = (
            part.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
            for part in self.qkv(sequence).chunk(3, dim=-1)
        )
        intervals = (msi_days[:, None] - msi_days[None, :]).abs() / 365
        bias = self.relative_bias(intervals.unsqueeze(-1)).permute(2, 0, 1)
        scores = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_dim) + bias
        response = (scores.softmax(dim=-1) @ value).transpose(1, 2).flatten(2)
        response = self.output_projection(response.transpose(1, 2))
        response = response.reshape(batch, height, width, channels, steps).permute(0, 4, 3, 1, 2)
        return features + response
