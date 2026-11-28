"""
run_seeds.py  —  RadHAR2: bitta model konfiguratsiyasini bir necha SEED bilan
                  qayta o'qitib, test aniqligining O'RTACHA ± STANDART OG'ISHini beradi.

Nega kerak: Table 1'dagi raqamlar hozir bitta yugurishdan. Retsenzentlar
"bu farqlar shovqin emasmi?" deb so'raydi. Bir necha seed bo'yicha
mean ± std berish — bu savolni yopadi va topilmalaringizni mustahkamlaydi.

Bu skript sizning train_cnn_sequence.py faylingizga ulanadi (model, dataset,
run_epoch, group_aware_split — hammasi o'sha yerdan). Uni `src/` papkaga qo'ying.

ISHLATISH
---------
  # CNN+BiLSTM (occupancy) — asosiy model, 5 seed:
  python run_seeds.py --model cnn_lstm ^
      --train-dir ..\\extracted\\train --test-dir ..\\extracted\\test ^
      --seeds 0 1 2 3 4

  # CNN+Transformer:
  python run_seeds.py --model cnn_transformer ^
      --train-dir ..\\extracted\\train --test-dir ..\\extracted\\test ^
      --seeds 0 1 2 3 4

  # Ko'p kanalli CNN+BiLSTM (occupancy+velocity+intensity):
  python run_seeds.py --model cnn_lstm ^
      --train-dir ..\\extracted\\train_multi --test-dir ..\\extracted\\test_multi ^
      --seeds 0 1 2 3 4 --tag cnn_lstm_multi

VAQT HAQIDA
-----------
Har bir seed = bitta to'liq o'qitish. 5 seed = 5 marta o'qitish. Vaqt kam
bo'lsa: --seeds 0 1 2 (3 ta) yoki --epochs kamaytiring. Kompyuter qizishi
(throttling) uchun tanaffuslar qo'yish yaxshi — bir modeldan keyin dam bering.

CHIQADIGAN FAYLLAR (results/ papkada):
  seeds_<tag>.csv       -> har seed uchun: val_acc, best_epoch, test_acc
  seeds_<tag>_summary.txt -> mean ± std (maqolaga tayyor satr)
"""

from __future__ import annotations

import argparse
import csv
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

# Aynan sizning kodingizdan — qayta yozilmagan:
from train_cnn_sequence import (
    RadarWindowDataset, MODELS, CLASSES, group_aware_split, run_epoch,
)


def set_seed(seed: int):
    """Barcha RNG'larni bir xil seed bilan sozlaydi (takrorlanuvchanlik uchun)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_run(args, seed: int, device) -> tuple[float, float, int]:
    """
    Bitta seed bilan to'liq o'qitish + test. Sizning train_cnn_sequence.main()
    bilan bir xil mantiq, lekin seed parametrlangan.
    Qaytaradi: (best_val_acc, test_acc, best_epoch)
    """
    set_seed(seed)

    full_train = RadarWindowDataset(args.train_dir)
    test_ds = RadarWindowDataset(args.test_dir)

    # Split seed: default'da har run uchun seed bilan o'zgaradi (to'liq
    # o'zgaruvchanlikni halol o'lchash uchun); --fixed-split bo'lsa doim 42.
    split_seed = 42 if args.fixed_split else seed
    if full_train.groups is not None:
        train_idx, val_idx = group_aware_split(full_train.groups, args.val_fraction, seed=split_seed)
        train_ds = Subset(full_train, train_idx)
        val_ds = Subset(full_train, val_idx)
    else:
        raise SystemExit("combined_groups.npy topilmadi — leakage-safe split uchun kerak.")

    loader_kwargs = dict(
        batch_size=args.batch_size, num_workers=args.workers,
        pin_memory=(device.type == "cuda"), persistent_workers=(args.workers > 0),
    )
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, shuffle=True, generator=g, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)

    model = MODELS[args.model](num_classes=len(CLASSES), in_channels=full_train.in_channels).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    ckpt_path = args.checkpoint_dir / f"_seedrun_{args.tag}_seed{seed}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val, best_epoch, no_improve = 0.0, 0, 0
    for epoch in range(1, args.epochs + 1):
        _tr_loss, _tr_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        _val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        if val_acc > best_val:
            best_val, best_epoch, no_improve = val_acc, epoch, 0
            torch.save({"model_state": model.state_dict(), "val_acc": val_acc, "epoch": epoch}, ckpt_path)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                break

    # Eng yaxshi checkpoint bilan test
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    _test_loss, test_acc = run_epoch(model, test_loader, criterion, optimizer, device, train=False)

    if not args.keep_checkpoints:
        try:
            ckpt_path.unlink()
        except OSError:
            pass

    return best_val, test_acc, best_epoch


def main():
    ap = argparse.ArgumentParser(description="RadHAR2 multi-seed training -> mean ± std")
    ap.add_argument("--model", choices=list(MODELS.keys()), default="cnn_lstm")
    ap.add_argument("--train-dir", type=Path, required=True)
    ap.add_argument("--test-dir", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--fixed-split", action="store_true",
                    help="Barcha run'larda split'ni 42'da qat'iy ushlaydi (faqat init o'zgaradi)")
    ap.add_argument("--keep-checkpoints", action="store_true",
                    help="Har seed checkpoint'ini saqlaydi (default: o'chiriladi)")
    ap.add_argument("--checkpoint-dir", type=Path, default=Path("../checkpoints"))
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    ap.add_argument("--tag", default=None, help="Chiqish nomi (masalan cnn_lstm_multi)")
    args = ap.parse_args()

    args.tag = args.tag or args.model
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device} | model: {args.model} | tag: {args.tag}")
    print(f"Seeds: {args.seeds} | epochs<= {args.epochs} | fixed_split={args.fixed_split}")
    print("=" * 64)

    rows = []
    for seed in args.seeds:
        t0 = time.time()
        best_val, test_acc, best_epoch = train_one_run(args, seed, device)
        dt = time.time() - t0
        print(f"seed {seed:>3}: val_acc={best_val*100:.2f}%  test_acc={test_acc*100:.2f}%  "
              f"(best epoch {best_epoch}, {dt/60:.1f} min)")
        rows.append((seed, round(best_val*100, 2), best_epoch, round(test_acc*100, 2)))

    # --- CSV (har seed) ---
    csv_path = args.out_dir / f"seeds_{args.tag}.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seed", "val_acc_%", "best_epoch", "test_acc_%"])
        w.writerows(rows)

    # --- mean ± std ---
    val_list = [r[1] for r in rows]
    test_list = [r[3] for r in rows]

    def mstd(xs):
        m = statistics.mean(xs)
        s = statistics.stdev(xs) if len(xs) > 1 else 0.0
        return m, s

    vm, vs = mstd(val_list)
    tm, ts = mstd(test_list)

    summary = (
        f"Model: {args.model}  (tag: {args.tag})\n"
        f"Seeds: {args.seeds}  |  fixed_split={args.fixed_split}\n\n"
        f"Validation accuracy: {vm:.2f} ± {vs:.2f} %\n"
        f"Test accuracy:       {tm:.2f} ± {ts:.2f} %\n\n"
        f"Per-seed test acc: {test_list}\n"
        f"Min/Max test acc:  {min(test_list):.2f} / {max(test_list):.2f}\n\n"
        f"Maqolaga tayyor satr:\n"
        f"  {args.tag}: {tm:.1f} ± {ts:.1f}% test (mean ± std, {len(args.seeds)} seeds)\n"
    )
    summary_path = args.out_dir / f"seeds_{args.tag}_summary.txt"
    summary_path.write_text(summary)

    print("=" * 64)
    print(summary)
    print(f"[saqlandi] {csv_path}")
    print(f"[saqlandi] {summary_path}")


if __name__ == "__main__":
    main()
