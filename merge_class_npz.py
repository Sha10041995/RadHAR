"""
merge_class_npz.py

Merges already-built per-class data into one combined dataset, WITHOUT
ever holding a full class's array in RAM at once. This matters because
the multi-channel (occupancy+velocity+intensity) dataset can put a
SINGLE class over 15-20GB -- more than a 16GB machine has, so even
loading one class fully (as the old .npz-based approach did) can OOM.

Supports two per-class formats:
  1. NEW (preferred): {class}_features.npy / {class}_labels.npy /
     {class}_groups.npy -- as produced by build_voxel_dataset_multi.py
     (and future versions of build_voxel_dataset.py). Copied in small
     chunks via memmap, so peak RAM usage is one chunk (~a few hundred
     MB), never a whole class.
  2. OLD: {class}.npz with "features"/"labels"/"groups" keys -- as
     produced by earlier versions of build_voxel_dataset.py. This
     format requires materializing the whole class array in RAM when
     read (a limitation of .npz), so it's only safe for smaller
     (occupancy-only) datasets.

The "groups" array records which source recording file each window came
from (e.g. "boxing__boxing_20_1"). Use it to split train/validation by
FILE rather than by individual window -- sliding windows from the same
recording overlap heavily (up to ~83% of frames shared between
neighbors), so a random per-window split leaks information between
train and validation and inflates validation accuracy.

OUTPUT:
    <out-name>_features.npy   -- shape (total_windows, ...), float32
    <out-name>_labels.npy     -- shape (total_windows,), string labels
    <out-name>_groups.npy     -- shape (total_windows,), string source-file ids

Load later with:
    features = np.load("combined_features.npy", mmap_mode="r")   # doesn't load into RAM
    labels   = np.load("combined_labels.npy")
    groups   = np.load("combined_groups.npy")

USAGE:
    python merge_class_npz.py --dir ..\\extracted\\train --classes boxing jack jump squats walk
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

CHUNK_WINDOWS = 50  # how many windows to copy at a time from the new .npy format


def _class_info_new_format(data_dir: Path, class_name: str):
    """Returns (n_windows, sample_shape) for the new {class}_features.npy format, or None if not found."""
    path = data_dir / f"{class_name}_features.npy"
    if not path.exists():
        return None
    arr = np.load(path, mmap_mode="r")
    return arr.shape[0], arr.shape[1:]


def _copy_new_format(data_dir: Path, class_name: str, combined_features, offset: int, n: int):
    features_path = data_dir / f"{class_name}_features.npy"
    src = np.load(features_path, mmap_mode="r")
    i = 0
    while i < n:
        chunk = min(CHUNK_WINDOWS, n - i)
        combined_features[offset + i : offset + i + chunk] = src[i : i + chunk]
        i += chunk
    labels = np.load(data_dir / f"{class_name}_labels.npy")
    groups = np.load(data_dir / f"{class_name}_groups.npy", allow_pickle=True)
    return labels, groups


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True, help="Folder containing the per-class data")
    p.add_argument("--classes", nargs="+", required=True, help="Class names, e.g. boxing jack jump squats walk")
    p.add_argument("--out-name", default="combined")
    args = p.parse_args()

    # --- First pass: figure out per-class window counts and shape, and
    # which format each class is in, without loading any real data yet. ---
    class_info = []  # (name, format, n_windows)
    sample_shape = None
    for class_name in args.classes:
        new_info = _class_info_new_format(args.dir, class_name)
        if new_info is not None:
            n, shape = new_info
            class_info.append((class_name, "new", n))
            if sample_shape is None:
                sample_shape = shape
            print(f"{class_name}: {n} windows (new .npy format)")
            continue

        old_path = args.dir / f"{class_name}.npz"
        if old_path.exists():
            with np.load(old_path, allow_pickle=True) as data:
                n = data["features"].shape[0]
                if sample_shape is None:
                    sample_shape = data["features"].shape[1:]
            class_info.append((class_name, "old", n))
            print(f"{class_name}: {n} windows (old .npz format)")
            continue

        print(f"WARNING: no data found for class '{class_name}' (looked for {class_name}_features.npy and {class_name}.npz), skipping")

    if not class_info:
        raise SystemExit("No class data found -- nothing to merge.")

    total = sum(n for _, _, n in class_info)
    features_path = args.dir / f"{args.out_name}_features.npy"
    labels_path = args.dir / f"{args.out_name}_labels.npy"
    groups_path = args.dir / f"{args.out_name}_groups.npy"

    print(f"\nTotal windows: {total}, per-window shape: {sample_shape}")
    est_gb = total * np.prod(sample_shape) * 4 / (1024 ** 3)
    print(f"Combined features file will be ~{est_gb:.1f} GB on disk (float32)")

    combined_features = np.lib.format.open_memmap(
        features_path, mode="w+", dtype=np.float32, shape=(total, *sample_shape)
    )
    all_labels = []
    all_groups = []

    offset = 0
    for class_name, fmt, n in class_info:
        if fmt == "new":
            labels, groups = _copy_new_format(args.dir, class_name, combined_features, offset, n)
            all_labels.append(labels)
            all_groups.append(groups)
        else:
            old_path = args.dir / f"{class_name}.npz"
            with np.load(old_path, allow_pickle=True) as data:
                feats = data["features"].astype(np.float32, copy=False)
                combined_features[offset : offset + n] = feats
                all_labels.append(data["labels"])
                if "groups" in data:
                    all_groups.append(data["groups"])
                else:
                    print(f"  WARNING: {old_path} has no 'groups' array -- rerun build_voxel_dataset.py")
                    all_groups.append(np.full(n, f"{class_name}__unknown"))
        offset += n
        print(f"  wrote {class_name} -> rows [{offset - n}:{offset}]")

    combined_features.flush()
    del combined_features  # release the memmap handle

    labels_arr = np.concatenate(all_labels, axis=0)
    groups_arr = np.concatenate(all_groups, axis=0)
    np.save(labels_path, labels_arr)
    np.save(groups_path, groups_arr)

    print(f"\nSaved {features_path} (shape ({total}, *{sample_shape}))")
    print(f"Saved {labels_path} (shape {labels_arr.shape})")
    print(f"Saved {groups_path} (shape {groups_arr.shape}, {len(np.unique(groups_arr))} unique source files)")


if __name__ == "__main__":
    main()
