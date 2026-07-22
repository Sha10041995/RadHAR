"""
evaluate.py  —  RadHAR2: test-to'plamda bashorat qilib, maqola uchun
                 confusion matrix (Figure 3) va per-class jadval (Table 2) chiqaradi.

Bu skript sizning `train_cnn_sequence.py` faylingizga to'g'ridan-to'g'ri ulanadi
(model, dataset va checkpoint formatini o'sha yerdan oladi). Uni `src/` papkaga,
`train_cnn_sequence.py` yoniga qo'ying va shu papkadan ishga tushiring.

ISHLATISH
---------
  # Eng yaxshi model (occupancy CNN+BiLSTM):
  python evaluate.py --model cnn_lstm ^
      --test-dir ..\\extracted\\test ^
      --checkpoint ..\\checkpoints\\cnn_lstm_best.pt

  # CNN+Transformer:
  python evaluate.py --model cnn_transformer ^
      --test-dir ..\\extracted\\test ^
      --checkpoint ..\\checkpoints\\cnn_transformer_best.pt

  # Ko'p kanalli (occupancy+velocity+intensity) model:
  python evaluate.py --model cnn_lstm ^
      --test-dir ..\\extracted\\test_multi ^
      --checkpoint ..\\checkpoints\\cnn_lstm_multi_best.pt --tag cnn_lstm_multi

CHIQADIGAN FAYLLAR (results/ papkada):
  <tag>_confusion_counts.png   -> raqamli confusion matrix (maqola uchun tavsiya)
  <tag>_confusion_norm.png     -> qatorlar bo'yicha normalizatsiyalangan (recall)
  <tag>_per_class_metrics.csv  -> Table 2 uchun precision/recall/F1/support
  <tag>_summary.txt            -> umumiy accuracy + to'liq classification_report
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support,
)

# Sizning train_cnn_sequence.py faylingizdan aynan o'sha model/dataset/sinflar:
from train_cnn_sequence import RadarWindowDataset, MODELS, CLASSES

# Ichki sinf nomlarini maqola uchun chiroyli ko'rinishga o'giramiz.
# TARTIB train_cnn_sequence.CLASSES bilan bir xil bo'lishi SHART (yorliq indekslari shunga bog'liq).
DISPLAY = {
    "boxing": "Boxing",
    "jack":   "Jumping jacks",
    "jump":   "Jumping",
    "squats": "Squats",
    "walk":   "Walking",
}


def get_predictions(model, loader, device):
    """Test to'plamida haqiqiy va bashorat qilingan yorliqlarni qaytaradi."""
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in tqdm(loader, desc="evaluating", leave=False):
            logits = model(x.to(device, non_blocking=True))
            y_pred.extend(logits.argmax(dim=1).cpu().numpy().tolist())
            y_true.extend(y.numpy().tolist())
    return np.asarray(y_true), np.asarray(y_pred)


def save_confusion(cm, labels, out_path, title, normalize=False):
    """Confusion matrix rasmini saqlaydi (raqamli yoki qatorlar bo'yicha normalizatsiya)."""
    data = cm.astype(float)
    if normalize:
        data = data / data.sum(axis=1, keepdims=True).clip(min=1)

    n = len(labels)
    fig, ax = plt.subplots(figsize=(6.2, 5.4), dpi=200)
    im = ax.imshow(data, cmap="Blues", vmin=0, vmax=data.max() if data.max() > 0 else 1)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)

    thresh = data.max() / 2.0 if data.max() > 0 else 0.5
    for i in range(n):
        for j in range(n):
            txt = f"{data[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            ax.text(j, i, txt, ha="center", va="center",
                    color="white" if data[i, j] > thresh else "black", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[saqlandi] {out_path}")


def main():
    ap = argparse.ArgumentParser(description="RadHAR2 test evaluation -> confusion matrix + per-class metrics")
    ap.add_argument("--model", choices=list(MODELS.keys()), default="cnn_lstm")
    ap.add_argument("--test-dir", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=0,
                    help="Windows'da bir martalik baholash uchun 0 xavfsiz; tezlik kerak bo'lsa oshiring")
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    ap.add_argument("--tag", default=None, help="Chiqish fayllari nomi uchun belgi (masalan cnn_lstm_multi)")
    args = ap.parse_args()

    if args.checkpoint is None:
        args.checkpoint = Path(f"../checkpoints/{args.model}_best.pt")
    tag = args.tag or args.model
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | model: {args.model} | checkpoint: {args.checkpoint}")

    # --- Test to'plami (sizning RadarWindowDataset'ingiz) ---
    test_ds = RadarWindowDataset(args.test_dir)
    print(f"Test windows: {len(test_ds)} | detected in_channels: {test_ds.in_channels}")
    loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
    )

    # --- Model + checkpoint ---
    model = MODELS[args.model](num_classes=len(CLASSES), in_channels=test_ds.in_channels).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state)
    if isinstance(ckpt, dict) and "val_acc" in ckpt:
        print(f"Checkpoint val_acc={ckpt.get('val_acc'):.4f} (epoch {ckpt.get('epoch')})")

    # --- Bashorat ---
    y_true, y_pred = get_predictions(model, loader, device)

    labels_idx = list(range(len(CLASSES)))
    display_labels = [DISPLAY.get(c, c) for c in CLASSES]

    acc = accuracy_score(y_true, y_pred)
    report_txt = classification_report(y_true, y_pred, labels=labels_idx,
                                       target_names=display_labels, digits=4, zero_division=0)
    print(f"\nOverall test accuracy: {acc*100:.2f}%\n")
    print(report_txt)

    # --- Table 2: per-class CSV ---
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_idx, zero_division=0)
    mp, mr, mf1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_idx, average="macro", zero_division=0)
    import csv
    csv_path = args.out_dir / f"{tag}_per_class_metrics.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["activity", "precision_%", "recall_%", "f1_%", "support"])
        for i, name in enumerate(display_labels):
            w.writerow([name, round(p[i]*100, 2), round(r[i]*100, 2), round(f1[i]*100, 2), int(sup[i])])
        w.writerow(["Macro avg.", round(mp*100, 2), round(mr*100, 2), round(mf1*100, 2), int(sup.sum())])
    print(f"[saqlandi] {csv_path}")

    # --- Figure 3: confusion matrix (ikki variant) ---
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    title = f"{tag} — test set (acc={acc*100:.1f}%)"
    save_confusion(cm, display_labels, args.out_dir / f"{tag}_confusion_counts.png", title, normalize=False)
    save_confusion(cm, display_labels, args.out_dir / f"{tag}_confusion_norm.png", title, normalize=True)

    # --- Summary ---
    summary_path = args.out_dir / f"{tag}_summary.txt"
    with open(summary_path, "w") as fh:
        fh.write(f"Model: {args.model}   Checkpoint: {args.checkpoint}\n")
        fh.write(f"Test windows: {len(test_ds)}   in_channels: {test_ds.in_channels}\n")
        fh.write(f"Overall test accuracy: {acc*100:.2f}%\n\n")
        fh.write(report_txt + "\n")
        fh.write("Confusion matrix (rows=true, cols=pred), class order: "
                 + ", ".join(display_labels) + "\n")
        fh.write(np.array2string(cm))
        fh.write("\n")
    print(f"[saqlandi] {summary_path}")
    print("\nBajarildi. results/ papkasini tekshiring.")


if __name__ == "__main__":
    main()
