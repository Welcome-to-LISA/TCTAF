"""Tide-aware composites and multiscale tidal features (Section 3.1.4)."""

import torch
from torch import Tensor, nn

from .encoder import ResidualConvBlock

SENTINEL2_BANDS = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")


class TideIndices(nn.Module):
    """Compute LTideI and mNDWI from surface reflectance (Eqs. 11–12)."""

    def __init__(self, bands: tuple[str, ...] = SENTINEL2_BANDS):
        super().__init__()
        required = {"B2", "B3", "B4", "B8", "B11", "B12"}
        missing = required.difference(bands)
        if missing or len(set(bands)) != len(bands):
            names = ", ".join(sorted(required))
            raise ValueError(f"Band names must be unique and include {names}.")
        self.blue, self.green, self.red, self.nir, self.swir1, self.swir2 = (
            bands.index(band) for band in ("B2", "B3", "B4", "B8", "B11", "B12")
        )

    @staticmethod
    def _ratio(numerator: Tensor, denominator: Tensor) -> Tensor:
        valid = denominator != 0
        quotient = numerator / torch.where(valid, denominator, 1.0)
        return torch.where(valid, quotient, 0.0)

    def forward(self, reflectance: Tensor) -> tuple[Tensor, Tensor]:
        blue = reflectance[..., self.blue]
        green = reflectance[..., self.green]
        red = reflectance[..., self.red]
        nir = reflectance[..., self.nir]
        swir1 = reflectance[..., self.swir1]
        swir2 = reflectance[..., self.swir2]

        maximum = torch.stack((blue, green, red, swir2), dim=-1).amax(dim=-1)
        adjustment = 0.1
        low = (1 + adjustment) * self._ratio(nir - maximum, nir + maximum + adjustment)
        high = self._ratio(green - swir1, green + swir1)
        return low, high


def tidal_composites(
    reflectance: Tensor, low_index: Tensor, high_index: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Select full spectra at the per-pixel maxima, then compute high minus low."""
    low_day = low_index.argmax(dim=1, keepdim=True).unsqueeze(-1)
    high_day = high_index.argmax(dim=1, keepdim=True).unsqueeze(-1)
    bands = reflectance.size(-1)
    low = reflectance.gather(1, low_day.expand(-1, -1, -1, -1, bands)).squeeze(1)
    high = reflectance.gather(1, high_day.expand(-1, -1, -1, -1, bands)).squeeze(1)
    return low, high, high - low


class TideAwareBranch(nn.Module):
    """Encode the low-tide, high-tide, and spectral-difference composites."""

    def __init__(self, bands: tuple[str, ...]):
        super().__init__()
        self.indices = TideIndices(bands)
        self.stem = nn.Sequential(
            nn.Conv2d(3 * len(bands), 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stages = nn.ModuleList(
            [ResidualConvBlock(32, 64), ResidualConvBlock(64, 128), ResidualConvBlock(128, 128)]
        )
        self.shallow_projection = nn.Sequential(
            nn.Conv2d(64, 128, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True)
        )

    def forward(self, reflectance: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        composites = tidal_composites(reflectance, *self.indices(reflectance))
        features = self.stem(torch.cat(composites, dim=-1).permute(0, 3, 1, 2))
        shallow = self.stages[0](features)
        middle = self.stages[1](shallow)
        deep = self.stages[2](middle)
        return self.shallow_projection(shallow), middle, deep
