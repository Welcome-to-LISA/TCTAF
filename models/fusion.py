"""Local bidirectional window cross-attention (WCFM, Eqs. 9–10 and Fig. 8)."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _partition(features: Tensor, window: tuple[int, int]) -> Tensor:
    batch, channels, height, width = features.shape
    rows, cols = window
    features = features.reshape(batch, channels, height // rows, rows, width // cols, cols)
    return features.permute(0, 2, 4, 3, 5, 1).reshape(-1, rows * cols, channels)


def _restore(
    tokens: Tensor, window: tuple[int, int], batch: int, height: int, width: int
) -> Tensor:
    rows, cols = window
    tokens = tokens.reshape(batch, height // rows, width // cols, rows, cols, -1)
    return tokens.permute(0, 5, 1, 3, 2, 4).reshape(batch, -1, height, width)


class _WindowProjection(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.linear = nn.Conv2d(channels, 3 * channels, 1)

    def forward(self, features: Tensor) -> Tensor:
        return self.linear(self.depthwise(features))


class WindowCrossModalFusion(nn.Module):
    """Use each modality's queries to attend to the other modality's values."""

    def __init__(self, channels: int, window_size: int = 8, heads: int = 4):
        super().__init__()
        self.window_size = window_size
        self.heads = heads
        self.head_dim = channels // heads
        self.msi_projection = _WindowProjection(channels)
        self.sar_projection = _WindowProjection(channels)
        self.fusion = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.shortcut = nn.Conv2d(2 * channels, channels, 1, bias=False)

    def _attend(self, query: Tensor, key: Tensor, value: Tensor, valid: Tensor | None) -> Tensor:
        query, key, value = (
            tensor.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
            for tensor in (query, key, value)
        )
        scores = (query @ key.transpose(-2, -1)) * self.head_dim ** -0.5
        if valid is not None:
            scores = scores.masked_fill(~valid, float("-inf"))
        return (scores.softmax(dim=-1) @ value).transpose(1, 2).flatten(2)

    def forward(self, msi: Tensor, sar: Tensor) -> Tensor:
        batch, _, height, width = msi.shape
        rows, cols = min(self.window_size, height), min(self.window_size, width)
        window = rows, cols
        pad_height, pad_width = (-height) % rows, (-width) % cols
        padding = (0, pad_width, 0, pad_height)
        padded_height, padded_width = height + pad_height, width + pad_width

        # Pad the projected features so padded pixels never affect the depthwise convolutions.
        msi_tokens = _partition(F.pad(self.msi_projection(msi), padding), window)
        sar_tokens = _partition(F.pad(self.sar_projection(sar), padding), window)
        msi_query, msi_key, msi_value = msi_tokens.chunk(3, dim=-1)
        sar_query, sar_key, sar_value = sar_tokens.chunk(3, dim=-1)

        valid = None
        if pad_height or pad_width:
            mask = torch.ones((batch, 1, height, width), dtype=torch.bool, device=msi.device)
            valid = _partition(F.pad(mask, padding), window).squeeze(-1)[:, None, None, :]

        # Eq. (9) yields a response from SAR values, and Eq. (10) from MSI values.
        sar_response = self._attend(msi_query, sar_key, sar_value, valid)
        msi_response = self._attend(sar_query, msi_key, msi_value, valid)
        msi_response = _restore(msi_response, window, batch, padded_height, padded_width)
        sar_response = _restore(sar_response, window, batch, padded_height, padded_width)
        joined = torch.cat(
            (msi + msi_response[..., :height, :width], sar + sar_response[..., :height, :width]),
            dim=1,
        )
        return self.fusion(joined) + self.shortcut(joined)


class ConcatenationFusion(nn.Module):
    """Channel concatenation followed by a pointwise convolution for the WCFM ablation."""

    def __init__(self, channels: int):
        super().__init__()
        self.projection = nn.Conv2d(2 * channels, channels, 1)

    def forward(self, msi: Tensor, sar: Tensor) -> Tensor:
        return self.projection(torch.cat((msi, sar), dim=1))
