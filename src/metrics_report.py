"""
metrics_report.py  —  RadHAR2 loyihasi uchun natija metrikalari

Bu fayl MODELDAN MUSTAQIL. Siz modeldan test to'plami uchun
haqiqiy (y_true) va bashorat qilingan (y_pred) yorliqlarni olsangiz,
bu skript quyidagilarni chiqaradi:
  1) confusion_matrix.png   -> maqoladagi Figure 3
  2) per_class_metrics.csv  -> Table 2 uchun raqamlar
  3) terminalda to'liq classification_report

Ishlatish (ikki yo'l):

A) Agar sizda allaqachon y_true/y_pred bo'lsa:
   from metrics_report import report
   report(y_true, y_pred)

B) Pastdagi __main__ blokidagi INFERENCE qismini to'ldiring
   (modelni yuklab, test'da bashorat qilib, y_true/y_pred hosil qiling),
   keyin:  python metrics_report.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    precision_recall_fscore_support, accuracy_score,
)

# RadHAR sinflari — o'qitishdagi yorliq tartibiga MOS bo'lishi shart!
# (Agar sizning yorliqlaringiz boshqa tartibda bo'lsa, shu ro'yxatni to'g'rilang.)
CLASS_NAMES = ["boxing", "jumping_jacks", "jumping", "squats", "walking"]


def report(y_true, y_pred, class_names=CLASS_NAMES, out_dir="results", title=None):
    os.makedirs(out_dir, exist_ok=True)
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    acc = accuracy_score(y_true, y_pred)
    print(f"\nOverall test accuracy: {acc*100:.2f}%\n")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

    # --- per-class CSV (Table 2 uchun) ---
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(class_names)), zero_division=0
    )
    macro = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    rows = []
    for i, name in enumerate(class_names):
        rows.append([name, round(p[i]*100, 2), round(r[i]*100, 2),
                     round(f1[i]*100, 2), int(sup[i])])
    rows.append(["macro_avg", round(macro[0]*100, 2), round(macro[1]*100, 2),
                 round(macro[2]*100, 2), int(sup.sum())])
    df = pd.DataFrame(rows, columns=["activity", "precision", "recall",
                                     "f1_score", "support"])
    csv_path = os.path.join(out_dir, "per_class_metrics.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n[saqlandi] {csv_path}")
    print(df.to_string(index=False))

    # --- confusion matrix rasm (Figure 3 uchun) ---
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(6, 5.2), dpi=200)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_norm,
                                  display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format=".2f")
    ax.set_title(title or "CNN+BiLSTM (occupancy) — test set")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    png_path = os.path.join(out_dir, "confusion_matrix.png")
    fig.savefig(png_path, bbox_inches="tight")
    print(f"[saqlandi] {png_path}")
    return df, cm


if __name__ == "__main__":
    # =====================================================================
    # INFERENCE QISMI — SHU YERNI TO'LDIRING (yoki menga train_cnn_sequence.py
    # ni yuboring, men aynan sizning kodingizga moslab yozib beraman).
    #
    # Maqsad: test to'plamidan y_true va y_pred (numpy massivlari) hosil qilish.
    # Taxminiy shakl (o'zingizning model/loader nomlaringizga moslang):
    #
    # import torch
    # from train_cnn_sequence import build_model, TestDataset   # <- haqiqiy nomlar
    # from torch.utils.data import DataLoader
    #
    # device = "cuda" if torch.cuda.is_available() else "cpu"
    # model = build_model("cnn_lstm", in_ch=10, n_classes=5).to(device)
    # model.load_state_dict(torch.load("checkpoints/cnn_lstm_best.pt",
    #                                  map_location=device))
    # model.eval()
    #
    # ds = TestDataset("extracted/test")          # <- sizning test loader'ingiz
    # dl = DataLoader(ds, batch_size=16, num_workers=2)
    #
    # y_true, y_pred = [], []
    # with torch.no_grad():
    #     for x, y in dl:
    #         out = model(x.to(device))
    #         y_pred.extend(out.argmax(1).cpu().numpy())
    #         y_true.extend(y.numpy())
    # =====================================================================

    raise SystemExit(
        "INFERENCE qismini to'ldiring (yoki train_cnn_sequence.py ni yuboring). "
        "y_true/y_pred tayyor bo'lgach: report(y_true, y_pred)"
    )
