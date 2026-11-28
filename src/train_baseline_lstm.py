"""
train_baseline_lstm.py

Baseline classifier for the RadHAR voxel dataset, reproducing the
"Bi-directional LSTM Classifier" described in the original RadHAR paper
(~90% reported accuracy), rewritten in PyTorch for Python 3.11 / CUDA 12.4.

WHY THIS IS WRITTEN THE WAY IT IS
----------------------------------
combined_features.npy is ~28GB (Train) / ~8GB (Test) -- far bigger than
your 16GB of RAM. This script NEVER loads the full array into memory:
- It opens the .npy file with mmap_mode="r" (data stays on disk).
- A PyTorch Dataset reads one window at a time (60, 10, 32, 32) on
  demand; the DataLoader's worker processes each hold their own memmap
  handle, so RAM usage stays proportional to (batch_size x workers),
  not to the dataset size.

MODEL
-----
Each frame's (10, 32, 32) occupancy grid is flattened to a 10240-dim
vector. A 2-layer bidirectional LSTM processes the sequence of 60
frames, and the final hidden state goes through a small classifier
head. This matches the original paper's LSTM baseline (as opposed to
the Time-Distributed CNN + LSTM variant, which adds a small CNN before
the LSTM -- that can be a fast follow-up once this baseline works).

USAGE
-----
    python train_baseline_lstm.py \
        --train-dir ..\\extracted\\train \
        --test-dir  ..\\extracted\\test \
        --epochs 30 --batch-size 16 --workers 4
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("baseline_lstm")

CLASSES = ["boxing", "jack", "jump", "squats", "walk"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


# --------------------------------------------------------------------------
# Dataset: reads directly off the memmapped .npy files, one window at a time
# --------------------------------------------------------------------------

class RadarWindowDataset(Dataset):
    def __init__(self, data_dir: Path):
        self.features_path = data_dir / "combined_features.npy"
        self.labels_path = data_dir / "combined_labels.npy"
        if not self.features_path.exists():
            raise FileNotFoundError(f"{self.features_path} not found -- run merge_class_npz.py first")

        # Peek at the shape via a throwaway memmap, then drop the reference.
        # IMPORTANT: we do NOT keep the opened memmap as self.features here.
        # Windows spawns DataLoader workers by pickling the Dataset object,
        # and numpy's default array pickling serializes the FULL underlying
        # buffer (not just a file reference) even for memmaps. Keeping an
        # opened memmap as an attribute would mean every worker spawn tries
        # to pickle the entire ~28GB array, which is what caused the
        # "OSError: [Errno 22] Invalid argument" / truncated pickle crash.
        # Instead each worker (and the main process, if workers=0) opens its
        # own memmap lazily on first __getitem__ call.
        tmp = np.load(self.features_path, mmap_mode="r")
        self.n_windows = tmp.shape[0]
        self.window_shape = tmp.shape[1:]
        del tmp

        labels = np.load(self.labels_path)
        self.labels = np.array([CLASS_TO_IDX[str(l)] for l in labels], dtype=np.int64)
        assert self.n_windows == self.labels.shape[0], "features/labels length mismatch"

        groups_path = data_dir / "combined_groups.npy"
        self.groups = np.load(groups_path) if groups_path.exists() else None

        self._features = None  # opened lazily per-process, see _ensure_features()

    def _ensure_features(self):
        if self._features is None:
            self._features = np.load(self.features_path, mmap_mode="r")

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, idx: int):
        self._ensure_features()
        # Reading a slice off a memmap only pulls that window's bytes off disk.
        window = np.array(self._features[idx])  # (60, 10, 32, 32) -- copy, not a memmap view
        window = window.reshape(window.shape[0], -1)  # (60, 10*32*32)
        label = self.labels[idx]
        return torch.from_numpy(window).float(), label


# --------------------------------------------------------------------------
# Model: 2-layer BiLSTM over flattened per-frame voxel grids
# --------------------------------------------------------------------------

class BiLSTMClassifier(nn.Module):
    def __init__(self, input_size: int = 10 * 32 * 32, hidden_size: int = 64, num_layers: int = 2, num_classes: int = 5, dropout: float = 0.5):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 60, 10240)
        out, (h_n, _c_n) = self.lstm(x)
        # h_n: (num_layers*2, batch, hidden) -- take the last layer's fwd+bwd states
        last_fwd = h_n[-2]
        last_bwd = h_n[-1]
        combined = torch.cat([last_fwd, last_bwd], dim=1)  # (batch, hidden*2)
        return self.classifier(combined)


# --------------------------------------------------------------------------
# Train / eval loops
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


def group_aware_split(groups: np.ndarray, val_fraction: float, seed: int = 42):
    """
    Split window indices into train/val by SOURCE FILE, not by individual
    window. Sliding windows from the same recording overlap heavily (a
    stride-10 window shares 50 of its 60 frames with its neighbor), so
    splitting by window lets near-duplicate sequences leak between train
    and val, inflating val accuracy. Splitting by file guarantees no
    recording appears in both sets.

    The split is done PER CLASS (stratified), not by shuffling all files
    together. With ~142 total files, an unstratified split can easily put
    a disproportionate share of one class into val by chance, making
    val_acc noisy and an unreliable signal for checkpoint selection --
    this is exactly what happened in the first leakage-safe run. Group
    names are expected in "{class}__{file_stem}" form (as produced by
    build_voxel_dataset.py), so the class prefix is recovered from each
    group name.
    """
    rng = np.random.RandomState(seed)
    unique_groups = np.unique(groups)

    # bucket unique file-groups by their class prefix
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
    val_idx = np.where(val_mask)[0]
    train_idx = np.where(~val_mask)[0]
    return train_idx, val_idx


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-dir", type=Path, required=True)
    p.add_argument("--test-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4, help="L2 regularization to fight overfitting")
    p.add_argument("--patience", type=int, default=8, help="Stop if val_acc doesn't improve for this many epochs")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--checkpoint", type=Path, default=Path("../checkpoints/baseline_lstm_best.pt"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Using device: %s", device)

    full_train = RadarWindowDataset(args.train_dir)
    test_ds = RadarWindowDataset(args.test_dir)

    if full_train.groups is not None:
        train_idx, val_idx = group_aware_split(full_train.groups, args.val_fraction, seed=42)
        train_ds = torch.utils.data.Subset(full_train, train_idx)
        val_ds = torch.utils.data.Subset(full_train, val_idx)
        log.info(
            "Split by source file (leakage-safe): %d train windows from %d files, "
            "%d val windows from %d files",
            len(train_idx), len(set(full_train.groups[train_idx])),
            len(val_idx), len(set(full_train.groups[val_idx])),
        )
    else:
        log.warning(
            "No 'groups' array found -- falling back to a random per-window split. "
            "This LEAKS overlapping sliding windows between train/val and inflates "
            "val accuracy. Rebuild your dataset with the current "
            "build_voxel_dataset.py + merge_class_npz.py to get proper group tracking."
        )
        n_val = int(len(full_train) * args.val_fraction)
        n_train = len(full_train) - n_val
        train_ds, val_ds = random_split(full_train, [n_train, n_val], generator=torch.Generator().manual_seed(42))

    log.info("Train: %d, Val: %d, Test: %d windows", len(train_ds), len(val_ds), len(test_ds))

    common_loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=args.workers > 0,
    )
    train_loader = DataLoader(train_ds, shuffle=True, **common_loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **common_loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **common_loader_kwargs)

    model = BiLSTMClassifier(num_classes=len(CLASSES)).to(device)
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
                log.info(
                    "No val_acc improvement for %d epochs -- stopping early at epoch %d",
                    args.patience, epoch,
                )
                break

    # Final test evaluation using the best checkpoint
    log.info("Loading best checkpoint for final test evaluation...")
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    test_loss, test_acc = run_epoch(model, test_loader, criterion, optimizer, device, train=False)
    log.info("FINAL TEST: loss=%.4f acc=%.4f (best val_acc was %.4f at epoch %d)", test_loss, test_acc, ckpt["val_acc"], ckpt["epoch"])


if __name__ == "__main__":
    main()
