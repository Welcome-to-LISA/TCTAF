"""Readers, sample splits, and spatial patches for co-registered time series."""

import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.io import loadmat
from scipy.ndimage import uniform_filter
from torch.utils.data import Dataset

from .models.tide import SENTINEL2_BANDS


@dataclass(frozen=True)
class Scene:
    """A pair of co-registered sequences and an optional pixel label map."""

    msi: np.ndarray
    sar: np.ndarray
    msi_dates: tuple[str, ...]
    sar_dates: tuple[str, ...]
    msi_bands: tuple[str, ...]
    labels: np.ndarray | None

    @property
    def acquisition_days(self) -> tuple[list[int], list[int]]:
        msi_dates = tuple(map(date.fromisoformat, self.msi_dates))
        sar_dates = tuple(map(date.fromisoformat, self.sar_dates))
        origin = date(msi_dates[0].year, 1, 1)
        return (
            [(day - origin).days + 1 for day in msi_dates],
            [(day - origin).days + 1 for day in sar_dates],
        )


def _dates_from_npz(values: np.ndarray) -> tuple[str, ...]:
    if values.ndim != 1 or values.dtype.kind not in "US":
        raise ValueError("Acquisition dates must be 1-D arrays of YYYY-MM-DD strings.")
    try:
        return tuple(date.fromisoformat(value).isoformat() for value in values.astype(str))
    except ValueError as error:
        raise ValueError("Use YYYY-MM-DD for each acquisition date.") from error


def _date_from_filename(path: Path) -> str:
    for token in reversed(re.findall(r"(?<!\d)\d{8}(?!\d)", path.stem)):
        try:
            return datetime.strptime(token, "%Y%m%d").date().isoformat()
        except ValueError:
            continue
    raise ValueError(f"No acquisition date (YYYYMMDD) in {path.name}.")


def _hdf5_array(path: Path, keys: tuple[str, ...]) -> np.ndarray:
    with h5py.File(path, "r") as source:
        for key in keys:
            if isinstance(source.get(key), h5py.Dataset) and source[key].ndim >= 2:
                return source[key][()]
    raise ValueError(f"{path.name} must contain a dataset named one of {keys}.")


def _label_map(array: np.ndarray) -> np.ndarray:
    if array.ndim == 3 and 1 in (array.shape[0], array.shape[-1]):
        array = array[..., 0] if array.shape[-1] == 1 else array[0]
    if array.ndim != 2 or array.dtype.kind not in "biuf" or not np.isfinite(array).all():
        raise ValueError("Labels must be a 2-D array of finite, nonnegative integer IDs.")
    if (array < 0).any() or (array >= 2**63).any() or (array != np.floor(array)).any():
        raise ValueError("Labels must be nonnegative integer IDs representable as int64.")
    return array.astype(np.int64)


def _channel_last(frame: np.ndarray, grid: tuple[int, int], channels: int) -> np.ndarray:
    if frame.shape == (*grid, channels):
        return frame
    if frame.shape == (channels, *grid):
        return np.moveaxis(frame, 0, -1)
    raise ValueError(
        f"Expected HWC or CHW with grid {grid} and {channels} bands, got {frame.shape}."
    )


def _files(directory: Path, suffixes: tuple[str, ...]) -> list[Path]:
    files = sorted(
        path for path in directory.iterdir()
        if path.is_file() and not path.name.startswith(".") and path.suffix.lower() in suffixes
    )
    if not files:
        raise ValueError(f"No supported files found in {directory}.")
    return files


def _load_legacy(
    root: Path,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], tuple[str, ...], tuple[str, ...], np.ndarray]:
    msi_files = sorted(_files(root / "opt_img", (".mat",)), key=_date_from_filename)
    sar_files = sorted(_files(root / "sar_img", (".mat", ".h5", ".hdf5")), key=_date_from_filename)
    gt_files = _files(root / "gt", (".mat", ".h5", ".hdf5"))
    if len(gt_files) != 1:
        raise ValueError("The legacy gt directory must contain exactly one label file.")
    gt = _label_map(_hdf5_array(gt_files[0], ("gt", "label", "labels", "mask")))
    msi = []
    for path in msi_files:
        if h5py.is_hdf5(path):
            frame = _hdf5_array(path, ("data",))
        else:
            frame = loadmat(path, variable_names=["data"]).get("data")
            if frame is None:
                raise ValueError(f"Missing data array in {path.name}.")
        msi.append(_channel_last(frame, gt.shape, len(SENTINEL2_BANDS)))
    sar = [
        _channel_last(_hdf5_array(path, ("gt", "data", "sar", "img", "image")), gt.shape, 2)
        for path in sar_files
    ]
    return (
        np.stack(msi),
        np.stack(sar),
        tuple(map(_date_from_filename, msi_files)),
        tuple(map(_date_from_filename, sar_files)),
        SENTINEL2_BANDS,
        gt,
    )


def _fill_nonfinite(sequence: np.ndarray) -> np.ndarray:
    """Fill isolated invalid values using each frame's finite band median."""
    sequence = np.asarray(sequence, dtype=np.float32)
    if np.isfinite(sequence).all():
        return sequence
    sequence = sequence.copy()
    for frame in sequence:
        for band in np.moveaxis(frame, -1, 0):
            valid = np.isfinite(band)
            band[~valid] = np.median(band[valid]) if valid.any() else 0.0
    return sequence


def _legacy_sar_preprocess(sar: np.ndarray, units: str) -> np.ndarray:
    """Apply the archive's adaptive local filter and per-frame, per-band min–max scaling."""
    filtered = np.empty_like(sar)
    for frame, target in zip(sar, filtered):
        is_db = units == "db" or (units == "auto" and frame.min() < 0)
        for index in range(frame.shape[-1]):
            band = frame[..., index]
            power = np.power(10.0, band / 10.0) if is_db else band
            mean = uniform_filter(power, size=7, mode="nearest")
            variance = np.maximum(uniform_filter(power**2, size=7, mode="nearest") - mean**2, 1e-10)
            weight = variance / (variance + variance.mean())
            result = np.maximum(mean + weight * (power - mean), 0.0)
            if is_db:
                result = 10.0 * np.log10(np.maximum(result, 1e-10))
            minimum = result.min()
            spread = result.max() - minimum
            target[..., index] = (result - minimum) / spread if spread >= 1e-6 else 0
    return filtered


def load_scene(
    path: str | Path, *, reflectance_scale: float = 1.0, legacy_sar_units: str | None = None
) -> Scene:
    """Load a portable .npz scene or the archive's opt_img/sar_img/gt layout."""
    if not np.isfinite(reflectance_scale) or reflectance_scale <= 0:
        raise ValueError("Reflectance scale must be finite and positive.")
    path = Path(path)
    if path.is_dir():
        msi, sar, msi_dates, sar_dates, bands, labels = _load_legacy(path)
    else:
        with np.load(path, allow_pickle=False) as source:
            msi, sar = source["msi"], source["sar"]
            msi_dates = _dates_from_npz(source["msi_dates"])
            sar_dates = _dates_from_npz(source["sar_dates"])
            bands = SENTINEL2_BANDS
            if "msi_bands" in source:
                band_names = source["msi_bands"]
                if band_names.ndim != 1 or band_names.dtype.kind not in "US":
                    raise ValueError("MSI band names must be a one-dimensional string array.")
                bands = tuple(band_names.astype(str))
            labels = _label_map(source["labels"]) if "labels" in source else None

    for name, frames, dates in (("MSI", msi, msi_dates), ("SAR", sar, sar_dates)):
        if frames.ndim != 4 or not all(frames.shape) or frames.shape[0] != len(dates):
            raise ValueError(f"{name} must have shape (T, H, W, C) and one date per frame.")
    if msi.shape[1:3] != sar.shape[1:3] or (labels is not None and labels.shape != msi.shape[1:3]):
        raise ValueError("MSI, SAR, and labels must share the same spatial grid.")
    if msi.shape[-1] != len(bands):
        raise ValueError("Supply one MSI band name per channel, in input order.")

    msi_order = np.argsort(msi_dates, kind="stable")
    sar_order = np.argsort(sar_dates, kind="stable")
    msi = _fill_nonfinite(msi[msi_order]) / np.float32(reflectance_scale)
    sar = _fill_nonfinite(sar[sar_order])
    if legacy_sar_units is not None:
        sar = _legacy_sar_preprocess(sar, legacy_sar_units)
    return Scene(
        msi, sar,
        tuple(msi_dates[i] for i in msi_order),
        tuple(sar_dates[i] for i in sar_order),
        bands, labels,
    )


def stratified_split(
    labels: np.ndarray, development_fraction: float, train_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split the positive label IDs into mutually exclusive train, validation, and test masks."""
    if not (0 < development_fraction < 1 and 0 < train_fraction < 1):
        raise ValueError("Both split fractions must be between zero and one.")
    train, validation, test = (np.zeros_like(labels) for _ in range(3))
    classes = np.unique(labels[labels > 0])
    rng = np.random.default_rng(seed)
    for class_id in classes:
        pixels = rng.permutation(np.flatnonzero(labels == class_id))
        count = len(pixels)
        development = int(np.floor(count * development_fraction))
        if count >= 3:
            development = min(max(development, 2), count - 1)
            training = min(max(int(np.floor(development * train_fraction)), 1), development - 1)
        else:
            development = training = 1
        train.flat[pixels[:training]] = class_id
        validation.flat[pixels[training:development]] = class_id
        test.flat[pixels[development:]] = class_id
    return train, validation, test


SPLIT_KEYS = ("train_gt", "val_gt", "test_gt")


def load_splits(path: Path, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read supplied split masks and check their labels, coverage, and exclusivity."""
    if path.suffix.lower() == ".mat":
        source = loadmat(path, variable_names=SPLIT_KEYS)
        splits = tuple(_label_map(source[key]) for key in SPLIT_KEYS)
    else:
        with np.load(path, allow_pickle=False) as source:
            splits = tuple(_label_map(source[key]) for key in SPLIT_KEYS)
    occupied = np.zeros(labels.shape, dtype=bool)
    for split in splits:
        if split.shape != labels.shape or not np.array_equal(split[split > 0], labels[split > 0]):
            raise ValueError("Each split must use the label map's shape and class IDs.")
        active = split > 0
        if np.any(occupied & active):
            raise ValueError("Train, validation, and test masks must be mutually exclusive.")
        occupied |= active
    if not np.array_equal(occupied, labels > 0):
        raise ValueError("The three supplied masks must cover all positive labels in the scene.")
    return splits


class PatchDataset(Dataset):
    """Sample image patches and expose only the labels for the current split."""

    def __init__(
        self, scene: Scene, split: np.ndarray, class_ids: np.ndarray, patch_size: int,
        *, center_only: bool = False,
    ):
        self.patch_size = patch_size
        height, width = scene.msi.shape[1:3]
        self.msi, self.sar = scene.msi, scene.sar
        if min(height, width) < patch_size:
            pad_height = max(0, patch_size - height)
            pad_width = max(0, patch_size - width)
            padding = ((0, 0), (0, pad_height), (0, pad_width), (0, 0))
            self.msi = np.pad(self.msi, padding, mode="edge")
            self.sar = np.pad(self.sar, padding, mode="edge")
        self.labels = np.full(self.msi.shape[1:3], -100, dtype=np.int64)
        valid = split > 0
        self.labels[:height, :width][valid] = np.searchsorted(class_ids, split[valid])

        pixels = np.argwhere(valid)
        origins = (pixels - patch_size // 2).clip(0, np.array(self.labels.shape) - patch_size)
        self.offsets = pixels - origins if center_only else None
        self.origins = origins if center_only else np.unique(origins, axis=0)

    def __len__(self) -> int:
        return len(self.origins)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row, column = self.origins[index]
        area = np.s_[row : row + self.patch_size, column : column + self.patch_size]
        labels = self.labels[area]
        if self.offsets is not None:
            center = tuple(self.offsets[index])
            selected = np.full_like(labels, -100)
            selected[center] = labels[center]
            labels = selected
        return (
            torch.from_numpy(self.msi[(slice(None), *area)]),
            torch.from_numpy(self.sar[(slice(None), *area)]),
            torch.from_numpy(labels),
        )
