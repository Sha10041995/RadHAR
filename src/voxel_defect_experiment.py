"""
voxel_defect_experiment.py
==========================

Quantifies the floating-point boundary defect in the ORIGINAL RadHAR
voxelization routine, by comparing it against the corrected
histogram-based implementation.

TAJRIBA DIZAYNI (foydalanuvchi tomonidan belgilangan):
  1. Ma'lumot: HAM sintetik nuqtalar, HAM haqiqiy RadHAR freymlari
  2. O'zgaruvchilar: nuqtalar soni VA koordinatalar tarqalishi
  3. O'lchovlar:
       (a) yo'qotilgan nuqtalar foizi
       (b) voxel to'rlari orasidagi farq
       (c) yo'qotish QAYERDA sodir bo'lishi (o'q bo'yicha bin indeksi)

ISHLATISH
---------
  # To'liq tajriba (sintetik + real):
  python voxel_defect_experiment.py --data-dir ..\\Data\\Train --out-dir results_voxel

  # Faqat sintetik (ma'lumot kerak emas, tez):
  python voxel_defect_experiment.py --skip-real --out-dir results_voxel

  # Real freymlar sonini kamaytirish (tezroq):
  python voxel_defect_experiment.py --data-dir ..\\Data\\Train --n-real-frames 100

CHIQADIGAN FAYLLAR (out-dir ichida)
-----------------------------------
  synthetic_sweep.csv        - har konfiguratsiya uchun natijalar
  real_frames.csv            - har real freym uchun natijalar
  summary.txt                - maqolaga tayyor xulosa raqamlari
  fig_loss_vs_npoints.png    - yo'qotish vs nuqtalar soni
  fig_loss_distribution.png  - real freymlarda yo'qotish taqsimoti
  fig_where_lost.png         - yo'qotish qaysi bin indekslarida sodir bo'ladi

ESLATMA: legacy voxelizer sekin (sof Python sikli). Katta N va ko'p
freym uzoq davom etadi. Boshlash uchun kichik qiymatlar tavsiya etiladi.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Foydalanuvchining o'z voxelizerlari — qayta yozilmagan
from build_voxel_dataset import (
    voxelize_frame_fast,
    voxelize_frame_legacy,
    parse_radar_file,
    frame_points_to_arrays,
    VOXEL_DIMS,
    DEFAULT_CLASSES,
)


# ---------------------------------------------------------------------------
# Asosiy o'lchov funksiyasi
# ---------------------------------------------------------------------------

def compare_voxelizers(x, y, z, dims=VOXEL_DIMS):
    """
    Bitta freym uchun legacy va fast voxelizerlarni solishtiradi.

    Qaytaradi dict:
      n_points        - kiruvchi nuqtalar soni
      n_binned_fast   - fast tomonidan joylashtirilgan nuqtalar
      n_binned_legacy - legacy tomonidan joylashtirilgan nuqtalar
      lost_frac       - yo'qotilgan ulush (0..1)
      voxel_l1        - |fast - legacy| yig'indisi (nechta nuqta noto'g'ri joyda)
      cells_differing - farq qiladigan voxel kataklari soni
      last_bin_frac_x/y/z - yo'qolgan massaning oxirgi bin indeksidagi ulushi
    """
    n = len(x)
    if n == 0:
        return None

    vf = voxelize_frame_fast(x, y, z, dims)
    vl = voxelize_frame_legacy(x, y, z, dims)

    n_fast = float(vf.sum())
    n_legacy = float(vl.sum())
    lost = n - n_legacy

    diff = vf - vl                      # yo'qolgan (va siljigan) massa
    missing = np.clip(diff, 0, None)    # faqat fast'da bor, legacy'da yo'q

    res = {
        "n_points": n,
        "n_binned_fast": n_fast,
        "n_binned_legacy": n_legacy,
        "lost_frac": lost / n if n else 0.0,
        "voxel_l1": float(np.abs(diff).sum()),
        "cells_differing": int((diff != 0).sum()),
    }

    # (c) QAYERDA yo'qoladi: har o'q bo'yicha marginal taqsimot,
    # va oxirgi bin indeksiga to'g'ri keladigan ulush.
    total_missing = missing.sum()
    for axis, name in zip((0, 1, 2), ("x", "y", "z")):
        other = tuple(a for a in (0, 1, 2) if a != axis)
        marg = missing.sum(axis=other)               # (dims[axis],)
        last = marg[-1]
        res[f"last_bin_frac_{name}"] = float(last / total_missing) if total_missing > 0 else 0.0
        res[f"marg_{name}"] = marg                   # figura uchun
    return res


# ---------------------------------------------------------------------------
# A qism: sintetik sweep (nuqtalar soni x tarqalish)
# ---------------------------------------------------------------------------

def synthetic_sweep(n_points_list, spread_list, n_trials, dims, seed=0):
    rng = np.random.RandomState(seed)
    rows = []
    marg_accum = {"x": np.zeros(dims[0]), "y": np.zeros(dims[1]), "z": np.zeros(dims[2])}

    total = len(n_points_list) * len(spread_list) * n_trials
    done = 0
    t0 = time.time()

    for n in n_points_list:
        for spread in spread_list:
            for t in range(n_trials):
                x = rng.uniform(-spread, spread, n)
                y = rng.uniform(-spread, spread, n)
                z = rng.uniform(-spread, spread, n)
                r = compare_voxelizers(x, y, z, dims)
                if r is None:
                    continue
                rows.append({
                    "n_points": n, "spread": spread, "trial": t,
                    "lost_frac": r["lost_frac"],
                    "voxel_l1": r["voxel_l1"],
                    "cells_differing": r["cells_differing"],
                    "last_bin_frac_x": r["last_bin_frac_x"],
                    "last_bin_frac_y": r["last_bin_frac_y"],
                    "last_bin_frac_z": r["last_bin_frac_z"],
                })
                for k in marg_accum:
                    marg_accum[k] += r[f"marg_{k}"]
                done += 1
                if done % 10 == 0 or done == total:
                    el = time.time() - t0
                    print(f"  sintetik {done}/{total}  ({el:.0f}s)", end="\r")
    print()
    return rows, marg_accum


# ---------------------------------------------------------------------------
# B qism: haqiqiy RadHAR freymlari
# ---------------------------------------------------------------------------

def real_frames_test(data_dir: Path, classes, n_frames, dims, seed=0):
    rng = np.random.RandomState(seed)
    rows = []
    marg_accum = {"x": np.zeros(dims[0]), "y": np.zeros(dims[1]), "z": np.zeros(dims[2])}

    # Har sinfdan fayllarni yig'amiz
    all_files = []
    for c in classes:
        d = data_dir / c
        if d.exists():
            fs = sorted(d.glob("*.txt"))
            all_files += [(c, f) for f in fs]
    if not all_files:
        print(f"  OGOHLANTIRISH: {data_dir} ichida fayl topilmadi")
        return rows, marg_accum

    print(f"  {len(all_files)} ta fayl topildi, {n_frames} ta freym tanlanadi")
    per_class_target = max(1, n_frames // max(1, len(classes)))
    collected = 0

    by_class = {}
    for c, f in all_files:
        by_class.setdefault(c, []).append(f)

    for c, files in by_class.items():
        got = 0
        rng.shuffle(files)
        for fpath in files:
            if got >= per_class_target:
                break
            frames = parse_radar_file(fpath)
            if not frames:
                continue
            keys = sorted(frames.keys())
            rng.shuffle(keys)
            for k in keys:
                if got >= per_class_target:
                    break
                pts = frames[k]
                if len(pts) < 5:      # juda kichik freymlarni o'tkazamiz
                    continue
                x, y, z, _v, _i = frame_points_to_arrays(pts)
                r = compare_voxelizers(x, y, z, dims)
                if r is None:
                    continue
                rows.append({
                    "activity": c, "file": fpath.stem, "frame": k,
                    "n_points": r["n_points"],
                    "lost_frac": r["lost_frac"],
                    "voxel_l1": r["voxel_l1"],
                    "cells_differing": r["cells_differing"],
                    "last_bin_frac_x": r["last_bin_frac_x"],
                    "last_bin_frac_y": r["last_bin_frac_y"],
                    "last_bin_frac_z": r["last_bin_frac_z"],
                })
                for kk in marg_accum:
                    marg_accum[kk] += r[f"marg_{kk}"]
                got += 1
                collected += 1
                if collected % 10 == 0:
                    print(f"  real {collected}", end="\r")
    print()
    return rows, marg_accum


def verify_offbyone(dims, n_trials=20, seed=0):
    """
    Gipotezani rasmiy tekshiradi: legacy voxelizer = fast voxelizer,
    (+1,+1,+1) ga siljigan, va har o'qning eng yuqori bini tushirilgan.

    Agar bu har safar to'g'ri chiqsa, nuqson floating-point drift emas,
    balki determinstik off-by-one indekslash xatosi ekani isbotlanadi.
    """
    rng = np.random.RandomState(seed)
    exact = 0
    predicted_loss = 1.0 - np.prod([(d - 1) / d for d in dims])
    losses = []
    for _ in range(n_trials):
        n = int(rng.randint(50, 500))
        spread = float(10 ** rng.uniform(-1, 1))
        x = rng.uniform(-spread, spread, n)
        y = rng.uniform(-spread, spread, n)
        z = rng.uniform(-spread, spread, n)
        vf = voxelize_frame_fast(x, y, z, dims)
        vl = voxelize_frame_legacy(x, y, z, dims)
        shifted = np.zeros_like(vf)
        shifted[1:, 1:, 1:] = vf[:-1, :-1, :-1]
        if np.array_equal(vl, shifted):
            exact += 1
        losses.append((n - vl.sum()) / n)
    return {
        "trials": n_trials,
        "exact_matches": exact,
        "match_rate": exact / n_trials,
        "predicted_loss_uniform": predicted_loss,
        "observed_loss_mean": float(np.mean(losses)),
        "observed_loss_sd": float(np.std(losses)),
    }


# ---------------------------------------------------------------------------
# Figuralar
# ---------------------------------------------------------------------------

def fig_loss_vs_npoints(rows, out_path):
    if not rows:
        return
    ns = sorted({r["n_points"] for r in rows})
    spreads = sorted({r["spread"] for r in rows})
    fig, ax = plt.subplots(figsize=(6, 4), dpi=200)
    for s in spreads:
        means, stds = [], []
        for n in ns:
            vals = [100 * r["lost_frac"] for r in rows if r["n_points"] == n and r["spread"] == s]
            means.append(np.mean(vals) if vals else np.nan)
            stds.append(np.std(vals) if vals else 0)
        ax.errorbar(ns, means, yerr=stds, marker="o", capsize=3, label=f"spread = {s}")
    ax.set_xscale("log")
    ax.set_xlabel("Points per frame")
    ax.set_ylabel("Points discarded by original algorithm (%)")
    ax.set_title("Point loss vs. point count (synthetic)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout(); fig.savefig(out_path, bbox_inches="tight"); plt.close(fig)
    print(f"[saqlandi] {out_path}")


def fig_loss_distribution(rows, out_path):
    if not rows:
        return
    vals = [100 * r["lost_frac"] for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4), dpi=200)
    ax.hist(vals, bins=30, color="#4C72B0", edgecolor="white")
    ax.axvline(np.mean(vals), color="crimson", ls="--",
               label=f"mean = {np.mean(vals):.1f}%")
    ax.set_xlabel("Points discarded per frame (%)")
    ax.set_ylabel("Number of frames")
    ax.set_title("Point loss on real RadHAR frames")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); fig.savefig(out_path, bbox_inches="tight"); plt.close(fig)
    print(f"[saqlandi] {out_path}")


def fig_where_lost(marg, dims, out_path, title):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), dpi=200)
    for ax, name, nbin in zip(axes, ("x", "y", "z"), dims):
        m = marg[name]
        tot = m.sum()
        frac = 100 * m / tot if tot > 0 else m
        ax.bar(range(nbin), frac, color="#4C72B0")
        if nbin > 0:
            ax.bar([nbin - 1], [frac[-1]], color="crimson")
        ax.set_xlabel(f"{name}-axis bin index")
        ax.set_ylabel("% of lost points" if name == "x" else "")
        ax.set_title(f"{name}: last bin = {frac[-1]:.1f}%")
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle(title)
    plt.tight_layout(); fig.savefig(out_path, bbox_inches="tight"); plt.close(fig)
    print(f"[saqlandi] {out_path}")


# ---------------------------------------------------------------------------

def write_csv(rows, path, fields):
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"[saqlandi] {path}")


def main():
    ap = argparse.ArgumentParser(description="Quantify the RadHAR voxelization defect")
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="Data/Train yoki Data/Test papkasi (real freymlar uchun)")
    ap.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    ap.add_argument("--n-real-frames", type=int, default=250)
    ap.add_argument("--n-points", type=int, nargs="+", default=[25, 50, 100, 200, 400, 800])
    ap.add_argument("--spreads", type=float, nargs="+", default=[0.1, 1.0, 10.0])
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--skip-real", action="store_true")
    ap.add_argument("--skip-synthetic", action="store_true")
    ap.add_argument("--offbyone-trials", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=Path("results_voxel"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dims = VOXEL_DIMS
    summary = []

    print("=" * 64)
    print("VOXELIZATION DEFECT EXPERIMENT")
    print("=" * 64)

    # --- Mexanizmni rasmiy tekshirish ---
    print("\n[0] Nuqson mexanizmini tekshirish (off-by-one gipotezasi)...")
    ob = verify_offbyone(dims, n_trials=args.offbyone_trials, seed=args.seed)
    summary.append("DEFECT MECHANISM")
    summary.append(f"  Hypothesis: legacy grid == fast grid shifted by (+1,+1,+1),")
    summary.append(f"              with the top bin of each axis dropped entirely.")
    summary.append(f"  Exact match in {ob['exact_matches']}/{ob['trials']} random trials "
                   f"({100*ob['match_rate']:.0f}%)")
    summary.append(f"  Predicted loss for uniform data: {100*ob['predicted_loss_uniform']:.1f}%")
    summary.append(f"  Observed loss (uniform):         {100*ob['observed_loss_mean']:.1f}% "
                   f"± {100*ob['observed_loss_sd']:.1f}")
    summary.append("")
    print(f"  exact match: {ob['exact_matches']}/{ob['trials']}   "
          f"predicted loss {100*ob['predicted_loss_uniform']:.1f}%  "
          f"observed {100*ob['observed_loss_mean']:.1f}%")

    syn_rows, syn_marg = [], None
    if not args.skip_synthetic:
        print("\n[A] Sintetik sweep...")
        syn_rows, syn_marg = synthetic_sweep(args.n_points, args.spreads,
                                             args.trials, dims, args.seed)
        write_csv(syn_rows, args.out_dir / "synthetic_sweep.csv",
                  ["n_points", "spread", "trial", "lost_frac", "voxel_l1",
                   "cells_differing", "last_bin_frac_x", "last_bin_frac_y", "last_bin_frac_z"])
        if syn_rows:
            v = [100 * r["lost_frac"] for r in syn_rows]
            summary.append(f"SYNTHETIC ({len(syn_rows)} configs)")
            summary.append(f"  Point loss: mean {np.mean(v):.1f}%, "
                           f"min {np.min(v):.1f}%, max {np.max(v):.1f}%, sd {np.std(v):.1f}")
            for n in sorted({r['n_points'] for r in syn_rows}):
                vv = [100 * r["lost_frac"] for r in syn_rows if r["n_points"] == n]
                summary.append(f"    N={n:5d}: {np.mean(vv):5.1f}% ± {np.std(vv):.1f}")
            lb = [r["last_bin_frac_x"] for r in syn_rows]
            summary.append(f"  Lost points in LAST x-bin: {100*np.mean(lb):.1f}% of all lost")
            fig_loss_vs_npoints(syn_rows, args.out_dir / "fig_loss_vs_npoints.png")
            fig_where_lost(syn_marg, dims, args.out_dir / "fig_where_lost_synthetic.png",
                           "Where points are lost (synthetic)")

    real_rows, real_marg = [], None
    if not args.skip_real:
        if args.data_dir is None:
            print("\n[B] --data-dir berilmagan, real freymlar o'tkazib yuborildi.")
        else:
            print("\n[B] Haqiqiy RadHAR freymlari...")
            real_rows, real_marg = real_frames_test(args.data_dir, args.classes,
                                                    args.n_real_frames, dims, args.seed)
            write_csv(real_rows, args.out_dir / "real_frames.csv",
                      ["activity", "file", "frame", "n_points", "lost_frac", "voxel_l1",
                       "cells_differing", "last_bin_frac_x", "last_bin_frac_y", "last_bin_frac_z"])
            if real_rows:
                v = [100 * r["lost_frac"] for r in real_rows]
                summary.append("")
                summary.append(f"REAL RADHAR FRAMES ({len(real_rows)} frames)")
                summary.append(f"  Point loss: mean {np.mean(v):.1f}%, median {np.median(v):.1f}%, "
                               f"min {np.min(v):.1f}%, max {np.max(v):.1f}%, sd {np.std(v):.1f}")
                summary.append(f"  Frames losing >10%: {100*np.mean([a>10 for a in v]):.1f}%")
                summary.append(f"  Frames losing >25%: {100*np.mean([a>25 for a in v]):.1f}%")
                for c in sorted({r["activity"] for r in real_rows}):
                    vv = [100 * r["lost_frac"] for r in real_rows if r["activity"] == c]
                    summary.append(f"    {c:8s}: {np.mean(vv):5.1f}% ± {np.std(vv):.1f}  (n={len(vv)})")
                cd = [r["cells_differing"] for r in real_rows]
                summary.append(f"  Voxel cells differing per frame: mean {np.mean(cd):.1f}")
                lb = [r["last_bin_frac_x"] for r in real_rows]
                summary.append(f"  Lost points in LAST x-bin: {100*np.mean(lb):.1f}% of all lost")
                fig_loss_distribution(real_rows, args.out_dir / "fig_loss_distribution.png")
                fig_where_lost(real_marg, dims, args.out_dir / "fig_where_lost_real.png",
                               "Where points are lost (real RadHAR frames)")

    txt = "\n".join(summary) if summary else "(natija yo'q)"
    (args.out_dir / "summary.txt").write_text(txt)
    print("\n" + "=" * 64)
    print(txt)
    print("=" * 64)
    print(f"\n[saqlandi] {args.out_dir / 'summary.txt'}")


if __name__ == "__main__":
    main()
