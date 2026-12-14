"""Training, sliding-window inference, and held-out accuracy metrics."""

import os
import random
from itertools import islice, product
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import PatchDataset, Scene
from .models import TCTAF


def seed_everything(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _save_checkpoint(path: Path, payload: dict) -> None:
    with NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as stream:
        temporary_path = Path(stream.name)
    try:
        torch.save(payload, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


@torch.inference_mode()
def _validation_accuracy(model: TCTAF, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    count = 0
    for msi, sar, labels in loader:
        labels = labels.to(device)
        predictions = model(msi.to(device), sar.to(device)).argmax(dim=1)
        valid = labels != -100
        correct += (predictions[valid] == labels[valid]).sum().item()
        count += valid.sum().item()
    return correct / count


def fit(
    model: TCTAF,
    train_data: PatchDataset,
    val_data: PatchDataset,
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    checkpoint_path: Path,
    metadata: dict,
) -> list[dict]:
    """Train with Adam and retain the checkpoint with the highest validation OA."""
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_data, batch_size=batch_size)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.1, patience=epochs // 4
    )
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    best_accuracy = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, labeled_pixels = 0.0, 0
        for msi, sar, labels in train_loader:
            count = (labels != -100).sum().item()
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(msi.to(device), sar.to(device)), labels)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}.")
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * count
            labeled_pixels += count

        accuracy = _validation_accuracy(model, val_loader, device)
        scheduler.step(accuracy)
        train_loss = loss_sum / labeled_pixels
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_oa": accuracy})
        print(f"Epoch {epoch:03d}/{epochs:03d}  loss {train_loss:.5f}  val OA {accuracy:.2%}")
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            _save_checkpoint(
                checkpoint_path, {**metadata, "epoch": epoch, "state_dict": model.state_dict()}
            )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    return history


def _starts(length: int, patch_size: int, stride: int) -> list[int]:
    last = max(0, length - patch_size)
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


@torch.inference_mode()
def predict_scene(
    model: TCTAF,
    scene: Scene,
    class_ids: np.ndarray,
    *,
    device: torch.device,
    patch_size: int,
    stride: int,
    batch_size: int,
) -> np.ndarray:
    """Predict every pixel by averaging class probabilities over overlapping patches."""
    if not (1 <= stride <= patch_size and batch_size >= 1):
        raise ValueError("Use 1 <= stride <= patch size and batch size >= 1.")
    model.to(device).eval()
    height, width = scene.msi.shape[1:3]
    rows, columns = min(height, patch_size), min(width, patch_size)
    probabilities = np.zeros((height, width, len(class_ids)), dtype=np.float32)
    coverage = np.zeros((height, width), dtype=np.int32)
    origins = product(_starts(height, rows, stride), _starts(width, columns, stride))

    while batch := list(islice(origins, batch_size)):
        areas = [np.s_[row : row + rows, column : column + columns] for row, column in batch]
        msi = torch.from_numpy(np.stack([scene.msi[(slice(None), *area)] for area in areas]))
        sar = torch.from_numpy(np.stack([scene.sar[(slice(None), *area)] for area in areas]))
        scores = model(msi.to(device), sar.to(device)).softmax(dim=1).permute(0, 2, 3, 1)
        for area, patch in zip(areas, scores.cpu().numpy()):
            probabilities[area] += patch
            coverage[area] += 1

    probabilities /= coverage[..., None]
    return class_ids[probabilities.argmax(axis=-1)]


def classification_metrics(
    prediction: np.ndarray, test_labels: np.ndarray, class_ids: np.ndarray
) -> dict:
    """Compute OA, kappa, mIoU, per-class F1, and the held-out confusion matrix."""
    valid = test_labels > 0
    count = int(valid.sum())
    if not count:
        raise ValueError("At least one labeled test pixel is required.")
    classes = len(class_ids)
    actual = np.searchsorted(class_ids, test_labels[valid])
    predicted = np.searchsorted(class_ids, prediction[valid])
    confusion = np.bincount(classes * actual + predicted, minlength=classes**2)
    confusion = confusion.reshape(classes, classes)
    true_positive = confusion.diagonal()
    actual_counts = confusion.sum(axis=1)
    predicted_counts = confusion.sum(axis=0)
    total_count = actual_counts + predicted_counts
    union = total_count - true_positive
    accuracy = float(true_positive.sum() / count)
    chance = float(np.dot(actual_counts / count, predicted_counts / count))
    return {
        "oa": accuracy,
        "kappa": (accuracy - chance) / (1 - chance) if chance < 1 else None,
        "miou": float((true_positive[union > 0] / union[union > 0]).mean()),
        "f1": {
            str(key): float(2 * tp / total) if total else None
            for key, tp, total in zip(class_ids, true_positive, total_count)
        },
        "class_ids": class_ids.tolist(),
        "test_pixels": count,
        "confusion_matrix": confusion.tolist(),
    }
