"""
run_revision.py  --  DSP revision, step 2 (GPU)
===============================================

Runs every deep-learning experiment the handling editor asked for, as one
resumable queue. Each run = one full training with early stopping, then
evaluation of the selected checkpoint on the official Test set. Every run
writes one CSV row plus its test predictions, so the analysis can use
paired tests, McNemar and recording-level bootstrap.

Experiments (all on the official Test set, which is never touched in training):
  E1  defect     cnn_lstm   legacy vs corrected ("fast") voxels, file-level split
  E2  leakage    cnn_lstm   corrected voxels, file-level vs random per-window
                            validation split (checkpoint selection quality);
                            test accuracy is logged EVERY epoch for these runs
  E3  archit.    baseline flattened BiLSTM and cnn_transformer, file-level split,
                            same seeds as cnn_lstm (equal n for every model)

Pairing: within a seed, all conditions share the model initialisation seed and
the validation-split seed (split seed = 100 + seed). Legacy and corrected
datasets contain the same recordings, so the file-level split selects the same
validation recordings for both.

Queue order (so whatever finishes first is the most important):
  tier 1: seeds 0-4 of  cnn_lstm/fast/file, cnn_lstm/legacy/file, cnn_lstm/fast/window
  tier 2: seeds 0-4 of  baseline/fast/file, cnn_transformer/fast/file
  tier 3: seeds 5-9 of  all five conditions above
Already-finished runs are skipped, so you can stop (Ctrl+C) and restart any time;
only the run in progress is lost.

USAGE (from the RadHAR folder, Windows cmd):
    python src\\revision\\run_revision.py --dry-run          # show the queue
    python src\\revision\\run_revision.py --tier 1           # first night
    python src\\revision\\run_revision.py --tier 2
    python src\\revision\\run_revision.py --tier 3
    python src\\revision\\run_revision.py --tier all
Outputs: results\\revision_v2\\runs.csv, preds\\<run>.npz, curves\\<run>.json
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]          # .../RadHAR
sys.path.insert(0, str(ROOT / "src"))
from train_cnn_sequence import RadarWindowDataset, MODELS, CLASSES, group_aware_split  # noqa: E402
from train_baseline_lstm import BiLSTMClassifier  # noqa: E402

DATA_DIRS = {
    "fast":   (ROOT / "extracted" / "train",        ROOT / "extracted" / "test"),
    "legacy": (ROOT / "extracted" / "train_legacy", ROOT / "extracted" / "test_legacy"),
}
OUT = ROOT / "results" / "revision_v3"   # v3 = v2 + cosine LR decay
FIELDS = ["run_id", "exp", "model", "data", "split", "seed", "split_seed",
          "n_train_win", "n_val_win", "n_train_files", "n_val_files",
          "best_epoch", "epochs_ran", "val_acc", "test_acc", "test_macro_f1",
          "best_test_acc_any_epoch", "test_acc_final", "test_acc_last5", "val_acc_final", "n_params", "minutes", "device", "finished_at"]


class FlattenBiLSTM(nn.Module):
    """Original-style baseline: each (10,32,32) frame flattened to 10240 values."""
    def __init__(self, num_classes: int = 5, in_channels: int = 10):
        super().__init__()
        self.net = BiLSTMClassifier(input_size=in_channels * 32 * 32, num_classes=num_classes)

    def forward(self, x):
        b, t = x.shape[:2]
        return self.net(x.reshape(b, t, -1))


def build_model(name: str, in_channels: int) -> nn.Module:
    if name == "baseline_lstm":
        return FlattenBiLSTM(len(CLASSES), in_channels)
    return MODELS[name](num_classes=len(CLASSES), in_channels=in_channels)


# ---------------------------------------------------------------------------
# Queue
# ---------------------------------------------------------------------------

def make_queue() -> list[dict]:
    # v2: fixed 30 epochs (no early stopping). E2 (window vs file validation split, with
    # early stopping) was run in v1 -> results/revision; it is kept as an optional tier 3.
    conds = [("E1E3", "cnn_lstm", "fast", "file"),
             ("E1", "cnn_lstm", "legacy", "file"),
             ("E3", "baseline_lstm", "fast", "file"),
             ("E3", "cnn_transformer", "fast", "file")]
    q = []
    # tier 2 is a superset (seeds 0-9): the v2 batch file calls "--tier 1 && --tier 2", and the
    # tier-1 call of that batch ran with the pre-cosine code, so tier 2 must cover every seed.
    for tier, cs, seeds in ((1, conds, range(5)), (2, conds, range(10)),
                            (3, [("E2", "cnn_lstm", "fast", "window")], range(10))):
        for s in seeds:                       # seed-major order keeps conditions paired
            for exp, model, data, split in cs:
                q.append(dict(tier=tier, exp=exp, model=model, data=data, split=split, seed=s,
                              run_id=f"{model}__{data}__{split}__s{s}"))
    return q


def done_runs(csv_path: Path) -> set[str]:
    if not csv_path.exists():
        return set()
    with open(csv_path, newline="") as fh:
        return {r["run_id"] for r in csv.DictReader(fh)}


# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def window_split(n: int, val_fraction: float, seed: int):
    """LEAKY on purpose: random split of individual (overlapping) windows."""
    perm = np.random.RandomState(seed).permutation(n)
    n_val = int(n * val_fraction)
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / total


@torch.no_grad()
def predict(model, loader, device) -> np.ndarray:
    model.eval()
    out = []
    for x, _y in loader:
        out.append(model(x.to(device, non_blocking=True)).argmax(1).cpu().numpy())
    return np.concatenate(out)


def macro_f1(y: np.ndarray, p: np.ndarray, k: int) -> float:
    f = []
    for c in range(k):
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def within_group_index(groups: np.ndarray) -> np.ndarray:
    idx = np.zeros(len(groups), dtype=np.int32)
    seen: dict[str, int] = {}
    for i, g in enumerate(groups):
        idx[i] = seen.get(g, 0)
        seen[g] = idx[i] + 1
    return idx


def run_one(job: dict, args, device) -> dict:
    t0 = time.time()
    seed, split_seed = job["seed"], 100 + job["seed"]
    set_seed(seed)
    tr_dir, te_dir = DATA_DIRS[job["data"]]
    full = RadarWindowDataset(tr_dir)
    test = RadarWindowDataset(te_dir)

    if job["split"] == "file":
        tr_idx, va_idx = group_aware_split(full.groups, args.val_fraction, seed=split_seed)
    else:
        tr_idx, va_idx = window_split(len(full), args.val_fraction, split_seed)

    kw = dict(batch_size=args.batch_size, num_workers=args.workers,
              pin_memory=(device.type == "cuda"), persistent_workers=args.workers > 0)
    g = torch.Generator().manual_seed(seed)
    tr_loader = DataLoader(Subset(full, tr_idx), shuffle=True, generator=g, **kw)
    va_loader = DataLoader(Subset(full, va_idx), shuffle=False, **kw)
    te_loader = DataLoader(test, shuffle=False, **kw)
    y_val = full.labels[va_idx]
    y_test = test.labels

    model = build_model(job["model"], full.in_channels).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # v2: cosine decay of the learning rate to ~0 over the fixed epoch budget, so that the
    # final-epoch model is stable and can be evaluated without any checkpoint selection.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs) if args.cosine else None
    test_curve = True     # per-epoch test accuracy: analysis only, never used for selection

    best_val, best_ep, best_state, no_imp, curve = -1.0, 0, None, 0, []
    for ep in range(1, args.epochs + 1):
        tr_acc = train_epoch(model, tr_loader, criterion, opt, device)
        if sched is not None:
            sched.step()
        val_acc = float(np.mean(predict(model, va_loader, device) == y_val))
        rec = {"epoch": ep, "train_acc": tr_acc, "val_acc": val_acc}
        if test_curve:
            rec["test_acc"] = float(np.mean(predict(model, te_loader, device) == y_test))
        curve.append(rec)
        print(f"  ep {ep:2d}  train {tr_acc*100:5.1f}  val {val_acc*100:5.1f}"
              + (f"  (test {rec['test_acc']*100:5.1f})" if test_curve else ""), flush=True)
        if val_acc > best_val:
            best_val, best_ep, no_imp = val_acc, ep, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            no_imp += 1
            if no_imp >= args.patience:
                break

    pred_final = predict(model, te_loader, device)          # model after the last epoch (no selection)
    test_acc_final = float(np.mean(pred_final == y_test))
    model.load_state_dict(best_state)
    pred = predict(model, te_loader, device)                 # checkpoint selected on validation accuracy
    test_acc = float(np.mean(pred == y_test))

    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    (OUT / "curves").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "preds" / f"{job['run_id']}.npz", pred=pred.astype(np.int8), pred_final=pred_final.astype(np.int8), y=y_test.astype(np.int8),
                        groups=test.groups, gidx=within_group_index(test.groups))
    (OUT / "curves" / f"{job['run_id']}.json").write_text(json.dumps(curve))

    return dict(run_id=job["run_id"], exp=job["exp"], model=job["model"], data=job["data"],
                split=job["split"], seed=seed, split_seed=split_seed,
                n_train_win=len(tr_idx), n_val_win=len(va_idx),
                n_train_files=len(set(full.groups[tr_idx])), n_val_files=len(set(full.groups[va_idx])),
                best_epoch=best_ep, epochs_ran=len(curve), val_acc=round(best_val * 100, 3),
                test_acc=round(test_acc * 100, 3), test_macro_f1=round(macro_f1(y_test, pred, len(CLASSES)) * 100, 3),
                best_test_acc_any_epoch=round(max(c["test_acc"] for c in curve) * 100, 3),
                test_acc_final=round(test_acc_final * 100, 3),
                test_acc_last5=round(float(np.mean([c["test_acc"] for c in curve[-5:]])) * 100, 3),
                val_acc_final=round(curve[-1]["val_acc"] * 100, 3),
                n_params=n_params, minutes=round((time.time() - t0) / 60, 1), device=str(device),
                finished_at=time.strftime("%Y-%m-%d %H:%M"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="1", help="1, 2, 3 or all")
    ap.add_argument("--only", default=None, help="substring filter on run_id, e.g. 'legacy'")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-runs", type=int, default=None, help="stop after this many runs")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=30, help="30 = no early stopping (default since v2)")
    ap.add_argument("--no-cosine", dest="cosine", action="store_false", help="disable cosine LR decay (v1 behaviour)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "runs.csv"
    finished = done_runs(csv_path)
    queue = [j for j in make_queue() if args.tier == "all" or str(j["tier"]) == str(args.tier)]
    if args.only:
        queue = [j for j in queue if args.only in j["run_id"]]

    missing = [d for d, (a, b) in DATA_DIRS.items() if not (a / "combined_features.npy").exists() or not (b / "combined_features.npy").exists()]
    todo = [j for j in queue if j["run_id"] not in finished and j["data"] not in missing]
    print(f"queue: {len(queue)} runs | already done: {sum(j['run_id'] in finished for j in queue)} | to do now: {len(todo)}")
    if missing:
        print(f"WARNING: dataset(s) {missing} not found -> their runs are skipped. Run build_legacy_dataset.py first.")
    if args.dry_run:
        for j in queue:
            st = "done" if j["run_id"] in finished else ("NO DATA" if j["data"] in missing else "todo")
            print(f"  tier {j['tier']}  {j['run_id']:<40} {st}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    times = []
    for n, job in enumerate(todo, 1):
        if args.max_runs and n > args.max_runs:
            break
        eta = f" | ETA ~{np.mean(times) * (len(todo) - n + 1) / 60:.1f} h" if times else ""
        print(f"\n[{n}/{len(todo)}] {job['run_id']}{eta}", flush=True)
        row = run_one(job, args, device)
        times.append(row["minutes"])
        new = not csv_path.exists()
        with open(csv_path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"  -> final-epoch TEST {row['test_acc_final']:.2f} | selected ckpt: val {row['val_acc']:.2f} TEST {row['test_acc']:.2f} (epoch {row['best_epoch']}, {row['minutes']} min)", flush=True)
    print("\nAll requested runs finished.")


if __name__ == "__main__":
    main()
