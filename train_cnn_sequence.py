"""
train_cnn_sequence.py

Modern follow-up to the BiLSTM baseline: instead of flattening each
frame's (10, 32, 32) voxel grid into a 10240-dim vector (which throws
away spatial structure), this extracts features with a small CNN
applied to every frame (a "TimeDistributed CNN", similar in spirit to
the original RadHAR TD-CNN-LSTM classifier), then models the 60-frame
sequence with either an LSTM or a Transformer encoder.

Same memmap-based lazy loading and file-level stratified group split as
train_baseline_lstm.py (see that file's comments for why -- the short
version: the ~28GB dataset doesn't fit in 16GB RAM, and splitting by
individual sliding window leaks information between train/val).

USAGE
-----
    python train_cnn_sequence.py --model cnn_lstm \
        --train-dir ..\\extracted\\train --test-dir ..\\extracted\\test \
        --epochs 30 --batch-size 16 --workers 4

    python train_cnn_sequence.py --model cnn_transformer \
        --train-dir ..\\extracted\\train --test-dir ..\\extracted\\test \
        --epochs 30 --batch-size 16 --workers 4
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("cnn_sequence")

CLASSES = ["boxing", "jack", "jump", "squats", "walk"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


# --------------------------------------------------------------------------
# Dataset: same lazy-memmap approach as train_baseline_lstm.py, but keeps
# each frame's (10, 32, 32) voxel grid intact instead of flattening it.
# --------------------------------------------------------------------------

class RadarWindowDataset(Dataset):
    def __init__(self, data_dir: Path):
        self.features_path = data_dir / "combined_features.npy"
        self.labels_path = data_dir / "combined_labels.npy"
        if not self.features_path.exists():
            raise FileNotFoundError(f"{self.features_path} not found -- run merge_class_npz.py first")

        tmp = np.load(self.features_path, mmap_mode="r")
        self.n_windows = tmp.shape[0]
        # Detect whether this is the occupancy-only dataset
        # (n_windows, 60, 10, 32, 32) or the multi-channel
        # occupancy+velocity+intensity dataset
        # (n_windows, 60, 3, 10, 32, 32) from build_voxel_dataset_multi.py,
        # and record how many CNN input channels that implies (depth
        # folded into channels, times however many feature channels
        # there are). shape[1:] still includes the 60-frame time axis.
        window_shape = tmp.shape[1:]
        if len(window_shape) == 4:  # (seq, depth, H, W) -- occupancy-only
            self.in_channels = window_shape[1]
        elif len(window_shape) == 5:  # (seq, n_features, depth, H, W) -- multi-channel
            self.in_channels = window_shape[1] * window_shape[2]
        else:
            raise ValueError(f"Unexpected feature shape {window_shape}")
        del tmp

        labels = np.load(self.labels_path)
        self.labels = np.array([CLASS_TO_IDX[str(l)] for l in labels], dtype=np.int64)

        groups_path = data_dir / "combined_groups.npy"
        self.groups = np.load(groups_path) if groups_path.exists() else None

        self._features = None  # opened lazily per-process (see train_baseline_lstm.py
                                # for why this must NOT be opened eagerly here on Windows)

    def _ensure_features(self):
        if self._features is None:
            self._features = np.load(self.features_path, mmap_mode="r")

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, idx: int):
        self._ensure_features()
        window = np.array(self._features[idx])  # (60, 10, 32, 32) or (60, 3, 10, 32, 32)
        if window.ndim == 5:
            # (seq, n_features, depth, H, W) -> (seq, n_features*depth, H, W)
            seq, nf, d, h, w = window.shape
            window = window.reshape(seq, nf * d, h, w)
        label = self.labels[idx]
        return torch.from_numpy(window).float(), label


def group_aware_split(groups: np.ndarray, val_fraction: float, seed: int = 42):
    """Stratified-by-class, split-by-file. See train_baseline_lstm.py for full rationale."""
    rng = np.random.RandomState(seed)
    unique_groups = np.unique(groups)
    by_class: dict[str, list[str]] = {}
    for g in unique_groups:
        cls = g.split("__", 1)[0]
        by_class.setdefault(cls, []).append(g)

    val_groups: set[str] = set()
    for cls, cls_groups in by_class.items():
        cls_groups = np.array(cls_groups)
        rng.shuffle(cls_groups)
        n_val = max(1, int(len(cls_groups) * val_fraction))
        val_groups.update(cls_groups[:n_val].tolist())

    val_mask = np.array([g in val_groups for g in groups])
    return np.where(~val_mask)[0], np.where(val_mask)[0]


# --------------------------------------------------------------------------
# Per-frame CNN feature extractor ("TimeDistributed CNN")
# --------------------------------------------------------------------------

class FrameCNN(nn.Module):
    """
    Treats each frame's (10, 32, 32) occupancy grid as a 10-channel 32x32
    image (depth axis -> channels) and extracts a feature vector with a
    small 2D CNN. Applied independently to all 60 frames of a window by
    folding the time dimension into the batch dimension.
    """

    def __init__(self, in_channels: int = 10, out_features: int = 128, dropout: float = 0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32x32 -> 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16x16 -> 8x8
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),  # -> (64, 1, 1)
        )
        self.proj = nn.Sequential(nn.Flatten(), nn.Linear(64, out_features), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq, depth=10, H=32, W=32)
        b, t, c, h, w = x.shape
        x = x.reshape(b * t, c, h, w)
        x = self.conv(x)
        x = self.proj(x)
        return x.reshape(b, t, -1)  # (batch, seq, out_features)


# --------------------------------------------------------------------------
# Sequence heads: LSTM or Transformer, on top of the per-frame CNN features
# --------------------------------------------------------------------------

class CNNLSTM(nn.Module):
    def __init__(self, num_classes: int = 5, in_channels: int = 10, cnn_features: int = 128, hidden_size: int = 64, dropout: float = 0.4):
        super().__init__()
        self.frame_cnn = FrameCNN(in_channels=in_channels, out_features=cnn_features, dropout=dropout)
        self.lstm = nn.LSTM(
            input_size=cnn_features, hidden_size=hidden_size, num_layers=2,
            batch_first=True, bidirectional=True, dropout=dropout,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.frame_cnn(x)  # (batch, seq, cnn_features)
        _out, (h_n, _c_n) = self.lstm(feats)
        combined = torch.cat([h_n[-2], h_n[-1]], dim=1)
        return self.classifier(combined)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 128):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class CNNTransformer(nn.Module):
    def __init__(self, num_classes: int = 5, in_channels: int = 10, cnn_features: int = 128, nhead: int = 4, num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.frame_cnn = FrameCNN(in_channels=in_channels, out_features=cnn_features, dropout=dropout)
        self.pos_encoding = PositionalEncoding(cnn_features)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cnn_features, nhead=nhead, dim_feedforward=cnn_features * 2,
            dropout=dropout, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Sequential(
            nn.Linear(cnn_features, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.frame_cnn(x)  # (batch, seq, cnn_features)
        feats = self.pos_encoding(feats)
        encoded = self.transformer(feats)  # (batch, seq, cnn_features)
        pooled = encoded.mean(dim=1)  # global average pool over time
        return self.classifier(pooled)


MODELS = {"cnn_lstm": CNNLSTM, "cnn_transformer": CNNTransformer}


# --------------------------------------------------------------------------
# Train / eval loop (identical structure to train_baseline_lstm.py)
# --------------------------------------------------------------------------

def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total_loss, total_correct, total_n = 0.0, 0, 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for x, y in tqdm(loader, desc="train" if train else "eval", leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if train:
                optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * x.size(0)
            total_correct += (logits.argmax(dim=1) == y).sum().item()
            total_n += x.size(0)

    return total_loss / total_n, total_correct / total_n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(MODELS.keys()), default="cnn_lstm")
    p.add_argument("--train-dir", type=Path, required=True)
    p.add_argument("--test-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--checkpoint", type=Path, default=None)
    args = p.parse_args()

    if args.checkpoint is None:
        args.checkpoint = Path(f"../checkpoints/{args.model}_best.pt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Using device: %s, model: %s", device, args.model)

    full_train = RadarWindowDataset(args.train_dir)
    test_ds = RadarWindowDataset(args.test_dir)

    if full_train.groups is not None:
        train_idx, val_idx = group_aware_split(full_train.groups, args.val_fraction, seed=42)
        train_ds = Subset(full_train, train_idx)
        val_ds = Subset(full_train, val_idx)
        log.info(
            "Split by source file (leakage-safe, stratified): %d train windows / %d files, %d val windows / %d files",
            len(train_idx), len(set(full_train.groups[train_idx])),
            len(val_idx), len(set(full_train.groups[val_idx])),
        )
    else:
        log.warning("No 'groups' array -- falling back to a leaky random per-window split.")
        n_val = int(len(full_train) * args.val_fraction)
        n_train = len(full_train) - n_val
        train_ds, val_ds = random_split(full_train, [n_train, n_val], generator=torch.Generator().manual_seed(42))

    log.info("Train: %d, Val: %d, Test: %d windows", len(train_ds), len(val_ds), len(test_ds))

    common_loader_kwargs = dict(
        batch_size=args.batch_size, num_workers=args.workers,
        pin_memory=(device.type == "cuda"), persistent_workers=args.workers > 0,
    )
    train_loader = DataLoader(train_ds, shuffle=True, **common_loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **common_loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **common_loader_kwargs)

    model = MODELS[args.model](num_classes=len(CLASSES), in_channels=full_train.in_channels).to(device)
    log.info("Detected input channels (depth * n_feature_channels): %d", full_train.in_channels)
    n_params = sum(p.numel() for p in model.parameters())
    log.info("Model parameters: %s", f"{n_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best_val_acc = 0.0
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        elapsed = time.time() - t0

        log.info(
            "Epoch %d/%d - train_loss=%.4f train_acc=%.4f val_loss=%.4f val_acc=%.4f (%.1fs)",
            epoch, args.epochs, train_loss, train_acc, val_loss, val_acc, elapsed,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_without_improvement = 0
            torch.save({"model_state": model.state_dict(), "val_acc": val_acc, "epoch": epoch}, args.checkpoint)
            log.info("  -> new best val_acc=%.4f, saved to %s", val_acc, args.checkpoint)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                log.info("No val_acc improvement for %d epochs -- stopping early at epoch %d", args.patience, epoch)
                break

    log.info("Loading best checkpoint for final test evaluation...")
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    test_loss, test_acc = run_epoch(model, test_loader, criterion, optimizer, device, train=False)
    log.info(
        "FINAL TEST (%s): loss=%.4f acc=%.4f (best val_acc was %.4f at epoch %d)",
        args.model, test_loss, test_acc, ckpt["val_acc"], ckpt["epoch"],
    )


if __name__ == "__main__":
    main()
