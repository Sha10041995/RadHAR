"""
build_legacy_dataset.py  --  DSP revision, step 1
=================================================

Builds the RadHAR voxel dataset with the ORIGINAL (defective) voxelization,
so that deep models can be trained on legacy and corrected voxels under
identical conditions (handling editor's comment (i)).

Why a new script?  The verbatim legacy routine in build_voxel_dataset.py
(`voxelize_frame_legacy`) is a pure-Python triple loop -- far too slow for
~170k frames. This script reproduces it EXACTLY but vectorised:

  The original loop walks each axis with an accumulated float edge
      e_0 = min,  e_j = e_{j-1} + res,   res = (max - min) / n_bins
  and at loop counter k (1 <= k <= n_bins-1, while e_k <= max) tests
      e_{k-1} <= x < e_k   ->  writes to cell index k.
  Counter k = 0 tests the empty interval [min, min), and the loop stops at
  k = n_bins, so the top bin's range is never tested (those points are
  dropped) and every other point is shifted by +1 cell.
  We compute the same accumulated edges with the same float64 operations,
  so the result is bit-identical -- checked with --verify against the
  original loop (expect "N/N exact").

Output (directly usable by train_cnn_sequence.RadarWindowDataset):
    <out-dir>/combined_features.npy   (n_windows, 60, 10, 32, 32) float32, memmap-written
    <out-dir>/combined_labels.npy
    <out-dir>/combined_groups.npy     "<class>__<file stem>"
    <out-dir>/build_info.json         retention statistics + verification result

Window order is deterministic (class order, then sorted file name, then
time), so it may differ from the existing extracted/train set, whose order
followed multiprocessing completion. Pairing of test predictions across
datasets is therefore done by (group, index-within-group), never by row.

USAGE (from the RadHAR folder, Windows cmd):
    python src\\revision\\build_legacy_dataset.py --split Train --verify 200
    python src\\revision\\build_legacy_dataset.py --split Test  --verify 200
  -> writes extracted\\train_legacy and extracted\\test_legacy
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]          # .../RadHAR
sys.path.insert(0, str(ROOT / "src"))
from build_voxel_dataset import (  # noqa: E402  (reuse the exact parser + reference voxelizers)
    parse_radar_file, frame_points_to_arrays, voxelize_frame_legacy, voxelize_frame_fast,
)

CLASSES = ["boxing", "jack", "jump", "squats", "walk"]
DIMS = (10, 32, 32)
WIN, STRIDE = 60, 10


# ---------------------------------------------------------------------------
# Vectorised voxelizers (all frames of one recording at once)
# ---------------------------------------------------------------------------

def _frames_to_points(frames: dict) -> tuple[np.ndarray, np.ndarray, int]:
    keys = sorted(frames.keys())
    arrs = [np.array([[p["x"], p["y"], p["z"]] for p in frames[k]], dtype=np.float64) for k in keys]
    counts = np.array([len(a) for a in arrs])
    P = np.concatenate(arrs, axis=0)
    fid = np.repeat(np.arange(len(arrs)), counts)
    return P, fid, len(arrs)


def legacy_indices(P: np.ndarray, fid: np.ndarray, F: int, dims=DIMS):
    """Exact emulation of the original voxalize() binning. Returns (idx (N,3), keep (N,))."""
    starts = np.concatenate([[0], np.flatnonzero(np.diff(fid)) + 1])
    idx = np.zeros((len(P), 3), dtype=np.int64)
    keep = np.ones(len(P), dtype=bool)
    for a, n in enumerate(dims):
        mn = np.minimum.reduceat(P[:, a], starts)
        mx = np.maximum.reduceat(P[:, a], starts)
        res = (mx - mn) / n                       # same float op as the original
        E = np.empty((F, n), dtype=np.float64)    # accumulated edges, same op order
        E[:, 0] = mn
        for j in range(1, n):
            E[:, j] = E[:, j - 1] + res
        x = P[:, a]
        k = (E[fid] <= x[:, None]).sum(axis=1)    # point lies in [e_{k-1}, e_k)
        ok = (k >= 1) & (k <= n - 1)
        kk = np.clip(k, 0, n - 1)
        ok &= E[fid, kk] <= mx[fid]               # loop iteration k actually ran
        idx[:, a] = kk
        keep &= ok
    return idx, keep


def voxelize_file(frames: dict, mode: str) -> tuple[np.ndarray, int, int]:
    """Returns (grids (F,10,32,32) float32, points_kept, points_total)."""
    if mode == "fast":   # identical to the corrected voxelizer used for extracted/train
        grids = []
        for k in sorted(frames.keys()):
            x, y, z, _v, _i = frame_points_to_arrays(frames[k])
            grids.append(voxelize_frame_fast(x, y, z, DIMS))
        g = np.stack(grids).astype(np.float32)
        return g, int(g.sum()), int(g.sum())
    P, fid, F = _frames_to_points(frames)
    idx, keep = legacy_indices(P, fid, F)
    g = np.zeros((F, *DIMS), dtype=np.float32)
    np.add.at(g, (fid[keep], idx[keep, 0], idx[keep, 1], idx[keep, 2]), 1.0)
    return g, int(keep.sum()), len(P)


# ---------------------------------------------------------------------------
# Verification against the verbatim original loop
# ---------------------------------------------------------------------------

def verify(files: list[Path], n_frames: int, seed: int = 0) -> dict:
    rs = np.random.RandomState(seed)
    exact = tested = 0
    t0 = time.time()
    while tested < n_frames:
        fr = parse_radar_file(files[rs.randint(len(files))])
        if not fr:
            continue
        keys = sorted(fr.keys())
        k = keys[rs.randint(len(keys))]
        x, y, z, _v, _i = frame_points_to_arrays(fr[k])
        ref = voxelize_frame_legacy(x, y, z, DIMS)
        mine, _, _ = voxelize_file({0: fr[k]}, "legacy")
        exact += int(np.array_equal(ref, mine[0]))
        tested += 1
    return {"frames_tested": tested, "bit_exact": exact, "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def _pass1(task):
    cls, fp, tmp_dir, mode = task
    frames = parse_radar_file(fp)
    if not frames:
        return cls, fp.stem, 0, 0, 0
    g, kept, total = voxelize_file(frames, mode)
    np.save(tmp_dir / f"{cls}__{fp.stem}.npy", g)
    return cls, fp.stem, g.shape[0], kept, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["Train", "Test"], required=True)
    ap.add_argument("--data-root", type=Path, default=ROOT / "Data")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: extracted/<split>_<mode>")
    ap.add_argument("--mode", choices=["legacy", "fast"], default="legacy")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--verify", type=int, default=200, help="frames to check against the original loop (0 = skip)")
    ap.add_argument("--keep-tmp", action="store_true")
    args = ap.parse_args()

    out = args.out_dir or ROOT / "extracted" / f"{args.split.lower()}_{args.mode}"
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_tmp_frames"
    tmp.mkdir(exist_ok=True)
    files = [(c, fp) for c in CLASSES for fp in sorted((args.data_root / args.split / c).glob("*.txt"))]
    print(f"{args.split}: {len(files)} recordings -> {out}  (mode={args.mode})", flush=True)

    info = {"split": args.split, "mode": args.mode, "dims": DIMS, "window": WIN, "stride": STRIDE}
    if args.verify and args.mode == "legacy":
        v = verify([fp for _, fp in files], args.verify)
        info["verification"] = v
        print(f"VERIFY vs original loop: {v['bit_exact']}/{v['frames_tested']} frames bit-exact ({v['seconds']} s)", flush=True)
        if v["bit_exact"] != v["frames_tested"]:
            raise SystemExit("Verification FAILED -- do not use this dataset; send build_info to Claude.")

    # ---- pass 1: voxelize every recording to a temp per-file array ----
    t0 = time.time()
    tasks = [(c, fp, tmp, args.mode) for c, fp in files]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        meta = list(pool.map(_pass1, tasks))          # map() keeps the deterministic order
    print(f"pass 1 done in {time.time() - t0:.0f} s", flush=True)

    # ---- pass 2: sliding windows into one memmapped array ----
    nwin = [max(0, (F - WIN) // STRIDE + 1) if F >= WIN else 0 for _, _, F, _, _ in meta]
    total = int(sum(nwin))
    print(f"total windows: {total}  (~{total * WIN * np.prod(DIMS) * 4 / 1024**3:.1f} GB)", flush=True)
    feats = np.lib.format.open_memmap(out / "combined_features.npy", mode="w+",
                                      dtype=np.float32, shape=(total, WIN, *DIMS))
    labels, groups, row = [], [], 0
    for (cls, stem, F, _, _), n in zip(meta, nwin):
        if n == 0:
            continue
        g = np.load(tmp / f"{cls}__{stem}.npy", mmap_mode="r")
        for w in range(n):
            feats[row] = g[w * STRIDE: w * STRIDE + WIN]
            row += 1
        labels += [cls] * n
        groups += [f"{cls}__{stem}"] * n
        del g
    feats.flush()
    del feats
    np.save(out / "combined_labels.npy", np.array(labels))
    np.save(out / "combined_groups.npy", np.array(groups))

    # ---- statistics ----
    per_cls = {}
    for (cls, _, _, kept, tot) in meta:
        a = per_cls.setdefault(cls, [0, 0])
        a[0] += kept
        a[1] += tot
    info["point_retention_per_class"] = {c: round(k / t, 4) for c, (k, t) in per_cls.items() if t}
    allk = sum(k for k, _ in per_cls.values())
    allt = sum(t for _, t in per_cls.values())
    info["point_retention_overall"] = round(allk / allt, 4)
    info["n_windows"] = total
    info["n_recordings"] = len(files)
    info["seconds"] = round(time.time() - t0, 1)
    (out / "build_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2), flush=True)

    if not args.keep_tmp:
        for f in tmp.glob("*.npy"):
            f.unlink()
        tmp.rmdir()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
