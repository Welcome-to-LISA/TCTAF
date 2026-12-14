"""Command-line training and scene prediction."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import PatchDataset, SPLIT_KEYS, load_scene, load_splits, stratified_split
from .engine import classification_metrics, fit, predict_scene, seed_everything
from .models import TCTAF


ABLATIONS = ("tam", "tem", "dfim", "wcfm", "tab")


def _positive_integer(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return result


def _common_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data", type=Path, required=True, help="Scene .npz or legacy data directory."
    )
    parser.add_argument("--output", type=Path, required=True, help="Directory for the run outputs.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:<index>.")
    parser.add_argument("--batch-size", type=_positive_integer, default=30)
    parser.add_argument(
        "--reflectance-scale", type=float,
        help="Divide stored MSI values by this factor before computing tidal indices.",
    )
    parser.add_argument(
        "--legacy-sar-units", choices=("auto", "db", "linear"),
        help="Enable the archive's optional SAR filter and normalization.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tctaf", description="TCTAF coastal wetland mapping.")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Fit, evaluate, and save a TCTAF checkpoint.")
    _common_parser(train)
    train.add_argument("--epochs", type=_positive_integer, default=100)
    train.add_argument("--patch-size", type=_positive_integer, default=16)
    train.add_argument("--stride", type=_positive_integer, default=4)
    train.add_argument("--window-size", type=_positive_integer, default=8)
    train.add_argument("--learning-rate", type=float, default=0.001)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--development-fraction", type=float, default=0.03)
    train.add_argument("--train-fraction", type=float, default=0.60)
    train.add_argument("--splits", type=Path, help="Existing .npz or .mat split masks.")
    for module in ABLATIONS:
        train.add_argument(f"--no-{module}", action="store_true")

    predict = commands.add_parser("predict", help="Generate a new map with a saved model.")
    _common_parser(predict)
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--patch-size", type=_positive_integer)
    predict.add_argument("--stride", type=_positive_integer)
    return parser


def _device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        device = torch.device(name)
    except RuntimeError as error:
        raise ValueError("Choose auto, cpu, cuda, or cuda:<index>.") from error
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Choose auto, cpu, cuda, or cuda:<index>.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Use --device cpu or a CUDA-enabled PyTorch build.")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {device.index} is unavailable.")
    return device


def _write_json(path: Path, data: dict | list) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _train(args: argparse.Namespace, device: torch.device) -> None:
    if args.patch_size < 9:
        raise ValueError("Use a training patch size of at least 9 for batch normalization.")
    if args.stride > args.patch_size:
        raise ValueError("Inference stride must be at most the patch size.")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("Learning rate must be positive and finite.")
    if not 0 <= args.seed < 2**32:
        raise ValueError("Seed must be a nonnegative 32-bit integer.")
    scale = args.reflectance_scale if args.reflectance_scale is not None else 1.0
    scene = load_scene(args.data, reflectance_scale=scale, legacy_sar_units=args.legacy_sar_units)
    if scene.labels is None:
        raise ValueError("Training requires a scene with a labels array.")
    if args.splits:
        splits = load_splits(args.splits, scene.labels)
    else:
        splits = stratified_split(
            scene.labels, args.development_fraction, args.train_fraction, args.seed
        )
    train_labels, val_labels, test_labels = splits
    counts = [int(np.count_nonzero(split)) for split in splits]
    if min(counts) == 0:
        raise ValueError("Each train/validation/test split must contain labeled pixels.")
    class_ids = np.unique(scene.labels[scene.labels > 0])
    if not np.array_equal(class_ids, np.unique(train_labels[train_labels > 0])):
        raise ValueError("Every labeled class must appear in the training split.")

    msi_days, sar_days = scene.acquisition_days
    config = {
        "num_classes": len(class_ids),
        "msi_days": msi_days,
        "sar_days": sar_days,
        "msi_bands": list(scene.msi_bands),
        "sar_channels": scene.sar.shape[-1],
        "window_size": args.window_size,
        **{f"use_{module}": not getattr(args, f"no_{module}") for module in ABLATIONS},
    }
    metadata = {
        "format_version": 1,
        "model_config": config,
        "class_ids": class_ids.tolist(),
        "msi_dates": list(scene.msi_dates),
        "sar_dates": list(scene.sar_dates),
        "reflectance_scale": scale,
        "legacy_sar_units": args.legacy_sar_units,
        "patch_size": args.patch_size,
        "stride": args.stride,
    }
    train_data = PatchDataset(scene, train_labels, class_ids, args.patch_size)
    val_data = PatchDataset(scene, val_labels, class_ids, args.patch_size, center_only=True)
    seed_everything(args.seed)
    model = TCTAF(**config)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "splits.npz", **dict(zip(SPLIT_KEYS, splits)))
    run_config = {
        **metadata,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "development_fraction": args.development_fraction if args.splits is None else None,
        "train_fraction": args.train_fraction if args.splits is None else None,
        "split_counts": dict(zip(SPLIT_KEYS, counts)),
        "device": str(device),
    }
    _write_json(args.output / "config.json", run_config)
    print(f"Labeled pixels   train {counts[0]}   validation {counts[1]}   test {counts[2]}")
    history = fit(
        model, train_data, val_data,
        device=device, epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.learning_rate, seed=args.seed,
        checkpoint_path=args.output / "best.pt", metadata=metadata,
    )
    _write_json(args.output / "history.json", history)
    prediction = predict_scene(
        model, scene, class_ids, device=device,
        patch_size=args.patch_size, stride=args.stride, batch_size=args.batch_size,
    )
    np.save(args.output / "prediction.npy", prediction)
    metrics = classification_metrics(prediction, test_labels, class_ids)
    _write_json(args.output / "metrics.json", metrics)
    print(f"Held-out OA {metrics['oa']:.2%}   mIoU {metrics['miou']:.2%}")
    print(f"Saved outputs to {args.output}")


def _predict(args: argparse.Namespace, device: torch.device) -> None:
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Expected a TCTAF checkpoint produced by this release.")
    scale = (
        checkpoint["reflectance_scale"] if args.reflectance_scale is None else args.reflectance_scale
    )
    sar_units = args.legacy_sar_units or checkpoint["legacy_sar_units"]
    scene = load_scene(args.data, reflectance_scale=scale, legacy_sar_units=sar_units)
    if (list(scene.msi_dates), list(scene.sar_dates)) != (
        checkpoint["msi_dates"], checkpoint["sar_dates"]
    ):
        raise ValueError("The scene must match the checkpoint's acquisition dates for both sensors.")
    config = checkpoint["model_config"]
    bands = list(scene.msi_bands)
    if bands != config["msi_bands"] or scene.sar.shape[-1] != config["sar_channels"]:
        raise ValueError("Use the checkpoint's MSI band order and SAR channel count.")
    model = TCTAF(**config)
    model.load_state_dict(checkpoint["state_dict"])
    patch_size = args.patch_size or checkpoint["patch_size"]
    stride = args.stride or min(checkpoint["stride"], patch_size)
    prediction = predict_scene(
        model, scene, np.asarray(checkpoint["class_ids"]), device=device,
        patch_size=patch_size, stride=stride, batch_size=args.batch_size,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "prediction.npy", prediction)
    print(f"Saved prediction to {args.output / 'prediction.npy'}")


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        device = _device(args.device)
        if args.command == "train":
            _train(args, device)
        else:
            _predict(args, device)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
