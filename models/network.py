"""TCTAF for dense classification of asynchronous MSI and SAR time series."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .encoder import FrameEmbedding, SpatialSpectralEncoder
from .fusion import ConcatenationFusion, WindowCrossModalFusion
from .temporal import TemporalAlignment, TemporalEncoding, TemporalProjection
from .tide import SENTINEL2_BANDS, TideAwareBranch


class TCTAF(nn.Module):
    """Map aligned spatial grids to per-pixel logits.

    Inputs are channel-last tensors of shape (B, T, H, W, C). MSI and SAR may
    have different acquisition days and time lengths. All patches in a batch
    share the acquisition days used to construct the model.
    """

    def __init__(
        self,
        num_classes: int,
        msi_days: Sequence[float],
        sar_days: Sequence[float],
        *,
        msi_bands: Sequence[str] = SENTINEL2_BANDS,
        sar_channels: int = 2,
        window_size: int = 8,
        use_tam: bool = True,
        use_tem: bool = True,
        use_dfim: bool = True,
        use_wcfm: bool = True,
        use_tab: bool = True,
    ):
        super().__init__()
        if num_classes < 1 or sar_channels < 1 or window_size < 1 or not len(msi_bands):
            raise ValueError("Class count, channel counts, and window size must be positive.")
        self.msi_channels = len(msi_bands)
        self.sar_channels = sar_channels
        self.register_buffer("msi_days", self._days(msi_days), persistent=False)
        self.register_buffer("sar_days", self._days(sar_days), persistent=False)
        self.msi_embedding = FrameEmbedding(self.msi_channels, kernel_size=1)
        self.sar_embedding = FrameEmbedding(sar_channels, kernel_size=3)
        alignment = TemporalAlignment if use_tam else TemporalProjection
        self.alignment = alignment(len(self.msi_days), len(self.sar_days))
        self.encoder = SpatialSpectralEncoder(use_dfim)
        if use_tem:
            self.temporal_msi = TemporalEncoding(256)
            self.temporal_sar = TemporalEncoding(256)
        else:
            self.temporal_msi = self.temporal_sar = None

        widths = self.encoder.widths
        self.window_fusion = nn.ModuleList(
            WindowCrossModalFusion(width, window_size) if use_wcfm else ConcatenationFusion(width)
            for width in widths
        )
        self.temporal_projection = nn.ModuleList(
            self._conv(len(self.msi_days) * width, 128, kernel_size=1) for width in widths
        )
        self.tide_branch = TideAwareBranch(tuple(msi_bands)) if use_tab else None
        if use_tab:
            self.tide_fusion = nn.ModuleList(self._conv(256, 128) for _ in widths)

        self.upsample = nn.ModuleList(self._conv(128, 128) for _ in widths)
        self.skip_fusion = nn.ModuleList(self._conv(256, 128) for _ in widths[1:])
        self.classifier = nn.Conv2d(128, num_classes, 1)

    @staticmethod
    def _days(days: Sequence[float]) -> Tensor:
        values = torch.as_tensor(days, dtype=torch.float32)
        if values.ndim != 1 or values.numel() == 0 or not torch.isfinite(values).all():
            raise ValueError("Each sensor needs a nonempty, finite sequence of acquisition days.")
        return values.clone()

    @staticmethod
    def _conv(in_channels: int, out_channels: int, kernel_size: int = 3) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    @staticmethod
    def _resize(features: Tensor, size: tuple[int, int]) -> Tensor:
        return F.interpolate(features, size=size, mode="bilinear", align_corners=True)

    def forward(self, msi: Tensor, sar: Tensor) -> Tensor:
        if msi.ndim != 5 or sar.ndim != 5:
            raise ValueError("MSI and SAR must have shape (B, T, H, W, C).")
        if msi.shape[0] != sar.shape[0] or msi.shape[2:4] != sar.shape[2:4]:
            raise ValueError("MSI and SAR must share the batch size and spatial grid.")
        if msi.shape[1] != len(self.msi_days) or sar.shape[1] != len(self.sar_days):
            raise ValueError("Time dimensions must match the acquisition-day sequences.")
        if msi.shape[-1] != self.msi_channels or sar.shape[-1] != self.sar_channels:
            raise ValueError("Input channel counts must match the model configuration.")

        msi_features = self.msi_embedding(msi)
        sar_features = self.alignment(self.sar_embedding(sar), self.msi_days, self.sar_days)
        scales = self.encoder(msi_features, sar_features)
        if self.temporal_msi is not None:
            msi_deep, sar_deep = scales[-1]
            scales[-1] = (
                self.temporal_msi(msi_deep, self.msi_days),
                self.temporal_sar(sar_deep, self.msi_days),
            )

        decoder_inputs = []
        for (msi_scale, sar_scale), fusion, projection in zip(
            scales, self.window_fusion, self.temporal_projection
        ):
            batch = msi_scale.size(0)
            fused = fusion(msi_scale.flatten(0, 1), sar_scale.flatten(0, 1))
            decoder_inputs.append(projection(fused.reshape(batch, -1, *fused.shape[-2:])))

        if self.tide_branch is not None:
            tides = self.tide_branch(msi)
            decoder_inputs = [
                fuse(torch.cat((features, tide), dim=1))
                for fuse, features, tide in zip(self.tide_fusion, decoder_inputs, tides)
            ]

        shallow, middle, deep = decoder_inputs
        decoded = self.upsample[0](self._resize(deep, middle.shape[-2:]))
        decoded = self.skip_fusion[0](torch.cat((decoded, middle), dim=1))
        decoded = self.upsample[1](self._resize(decoded, shallow.shape[-2:]))
        decoded = self.skip_fusion[1](torch.cat((decoded, shallow), dim=1))
        decoded = self.upsample[2](self._resize(decoded, msi.shape[2:4]))
        return self.classifier(decoded)
