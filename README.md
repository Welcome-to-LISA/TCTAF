# TCTAF

PyTorch implementation accompanying **Tide-aware fusion of asynchronous optical and SAR time series for coastal wetland mapping and interannual change analysis**.

Jia Jia, Haoyang Yu, Lianru Gao, Mengqiu Wang, Jiaochan Hu, and Bing Zhang. Correspondence: `yuhy@dlmu.edu.cn` and `hujc@dlmu.edu.cn`.

## Overview

TCTAF (Tide-aware Cross-modal Temporal Alignment and Fusion) performs pixel-wise coastal wetland classification from co-registered Sentinel-2 multispectral imagery (MSI) and Sentinel-1 synthetic aperture radar (SAR) time series. The two sensors may have different acquisition dates and numbers of observations.

- **Temporal alignment module (TAM)** first matches SAR features to MSI acquisition dates using day-of-year information, then refines the alignment using pixel-level features.
- **Spatio-temporal-spectral encoder** extracts multiscale features from both modalities. The difference-guided feature interaction module (DFIM) exchanges complementary information, and temporal encoding (TEM) models changes across the MSI dates.
- **Window-based cross-modal fusion module (WCFM)** combines the aligned MSI and SAR features within local windows.
- **Tide-aware branch (TAB)** selects low- and high-tide MSI observations using LTideI and mNDWI, encodes their composites and spectral difference, and supplies tidal features to the decoder.

![TCTAF architecture](../assets/tctaf_architecture.png)

*Figure 1. TCTAF architecture: (a) temporal alignment, (b) spatio-temporal-spectral encoder and cross-modal fusion, (c) tide-aware feature extraction, and (d) multiscale decoder.*

## Installation

Use Python 3.10 or later. From the repository root (the directory containing `pyproject.toml`), install the package and its PyTorch, NumPy, SciPy, and h5py dependencies:

```bash
python -m pip install -e .
python -m TCTAF --help
```

## Input contract

The preferred input is a `.npz` scene with co-registered, channel-last arrays:

| Key | Shape / format | Meaning |
| --- | --- | --- |
| `msi` | `(T_m, H, W, C_m)` | Sentinel-2 time series |
| `sar` | `(T_s, H, W, C_s)` | Sentinel-1 time series |
| `msi_dates` | `(T_m,)` strings | MSI acquisition dates in `YYYY-MM-DD` format |
| `sar_dates` | `(T_s,)` strings | SAR acquisition dates in `YYYY-MM-DD` format |
| `labels` | `(H, W)` integer IDs | Required for training; `0` denotes unlabeled pixels |
| `msi_bands` | `(C_m,)` strings | Optional MSI band names in channel order |

`msi` and `sar` must share the same spatial grid, but `T_m` and `T_s` can differ. The loader sorts each sequence by date and replaces isolated nonfinite values with the median of the corresponding frame and band. If `msi_bands` is omitted, the expected order is `B1, B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12`. The tide-aware branch requires `B2, B3, B4, B8, B11, B12` to be present. Use `--reflectance-scale 10000` when stored MSI values must be divided by 10,000 to obtain reflectance; the default is `1`.

The loader also supports a legacy directory containing `opt_img/`, `sar_img/`, and `gt/`. The optical frames must be `.mat` files with a `data` array; SAR and ground-truth files can use the supported MAT/HDF5 layouts. Acquisition dates are read from `YYYYMMDD` tokens in the image filenames. See [`TCTAF/data.py`](../TCTAF/data.py) for the accepted dataset keys and validation rules. Optional legacy SAR filtering and normalization can be selected with `--legacy-sar-units auto`, `db`, or `linear`.

## Training and prediction

Run these commands from the repository root:

```bash
python -m TCTAF train --data path/to/scene.npz --output runs/tctaf --device auto
python -m TCTAF predict --data path/to/scene.npz --checkpoint runs/tctaf/best.pt --output runs/prediction --device auto
```

Training uses 100 epochs, 16 × 16 patches, a batch size of 30, an initial learning rate of 0.001, and an inference stride of 4 by default. It selects 3% of labeled pixels per class for development, splits those pixels 60:40 between training and validation, and holds the remaining labeled pixels out for testing. To reuse an existing split, pass `--splits path/to/splits.npz` with `train_gt`, `val_gt`, and `test_gt` masks (or a compatible `.mat` file). The saved `prediction.npy` uses the original class IDs.

The training directory contains `best.pt`, `splits.npz`, `config.json`, `history.json`, `metrics.json`, and `prediction.npy`. `metrics.json` reports held-out overall accuracy (OA), kappa, mean intersection over union (mIoU), per-class F1, and the confusion matrix. Prediction requires a checkpoint produced by this package and a scene with matching acquisition dates, MSI band order, and SAR channel count; labels are optional for prediction. Run `python -m TCTAF train --help` or `python -m TCTAF predict --help` for all options.

For a small synthetic input that checks the data format and command-line workflow:

```bash
python examples/make_demo.py --output data/demo.npz
python -m TCTAF train --data data/demo.npz --output runs/demo --epochs 1 --device cpu
```

The synthetic scene is for a workflow check, not a reproduction of the paper's accuracy results.

## Reported results

The accompanying manuscript reports the following results for 2024 coastal wetland classification. These are **manuscript results**, not values generated by the synthetic demo or bundled checkpoints.

| Study area | OA (%) ↑ | mIoU (%) ↑ | Kappa ↑ |
| --- | ---: | ---: | ---: |
| Liao River Delta (LRD) | 98.82 | 97.97 | 0.987 |
| Yalu River Estuary (YRE) | 98.99 | 97.21 | 0.988 |

The study also used TCTAF to produce annual 10 m land-cover maps of the LRD for 2016–2025 and to analyse interannual wetland transitions. Reproducing the reported results requires the study's preprocessed MSI and SAR observations, reference labels, data splits, and experiment setup; those assets are not part of this code directory.

## Files

| Path | Contents |
| --- | --- |
| [`TCTAF/models/network.py`](../TCTAF/models/network.py) | Main model, multiscale fusion, and decoder |
| [`TCTAF/models/temporal.py`](../TCTAF/models/temporal.py) | TAM and temporal encoding |
| [`TCTAF/models/encoder.py`](../TCTAF/models/encoder.py) | Spatial-spectral encoder and DFIM |
| [`TCTAF/models/fusion.py`](../TCTAF/models/fusion.py) | WCFM and fusion alternative |
| [`TCTAF/models/tide.py`](../TCTAF/models/tide.py) | LTideI, mNDWI, tidal composites, and TAB |
| [`TCTAF/data.py`](../TCTAF/data.py) | Scene readers, split handling, and patch dataset |
| [`TCTAF/engine.py`](../TCTAF/engine.py) | Training, scene prediction, and metrics |
| [`TCTAF/cli.py`](../TCTAF/cli.py) | `train` and `predict` command-line interfaces |
| [`examples/make_demo.py`](../examples/make_demo.py) | Synthetic scene generator |
| [`pyproject.toml`](../pyproject.toml) | Package metadata and dependencies |

## Citation

If you use this code, please cite the accompanying manuscript:

```bibtex
@unpublished{jia2026tctaf,
  author = {Jia, Jia and Yu, Haoyang and Gao, Lianru and Wang, Mengqiu and Hu, Jiaochan and Zhang, Bing},
  title  = {Tide-aware fusion of asynchronous optical and SAR time series for coastal wetland mapping and interannual change analysis},
  year   = {2026},
  note   = {Manuscript submitted to ISPRS Journal of Photogrammetry and Remote Sensing}
}
```

## License

No license file is included in this code directory. Contact the authors for reuse terms.
