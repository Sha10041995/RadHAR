"""
build_voxel_dataset_multi.py

New preprocessing method (per the research plan): instead of an
occupancy-only voxel grid (just point counts), each voxel cell now
carries THREE channels:
    1. occupancy   -- point count in that cell (same as before)
    2. velocity    -- mean Doppler velocity of points in that cell
    3. intensity   -- mean radar reflection intensity of points in that cell

This is strictly more informative than occupancy alone: two cells with
the same point count can represent very different motion (e.g. a fast
punch vs. a slow arm raise) or reflectivity (a torso vs. a limb), and
occupancy-only voxelization throws that away.

OUTPUT SHAPE
------------
Each window is now (60, 3, 10, 32, 32) instead of (60, 10, 32, 32) --
an extra "channel" axis for occupancy/velocity/intensity. Everything
else (parsing, frame boundary detection, sliding window scheme) is
identical to build_voxel_dataset.py -- see that file's docstring for
background on the original algorithm's floating-point bug, which this
also avoids via the same np.histogramdd-based approach.

USAGE
-----
    python build_voxel_dataset_multi.py \
        --data-dir ..\\Data\\Train --out-dir ..\\extracted\\train_multi \
        --workers 3
"""

from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tqdm import tqdm

# Reuse the already-validated parsing logic -- do not reimplement it.
from build_voxel_dataset import (
    DEFAULT_CLASSES,
    VOXEL_DIMS,
    WINDOW_FRAMES,
    WINDOW_STRIDE,
    parse_radar_file,
    frame_points_to_arrays,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("radhar_prep_multi")


# --------------------------------------------------------------------------
# Multi-channel voxelization: occupancy + mean velocity + mean intensity
# --------------------------------------------------------------------------

def voxelize_frame_multi(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, velocity: np.ndarray, intensity: np.ndarray,
    dims: tuple[int, int, int] = VOXEL_DIMS,
) -> np.ndarray:
    """
    Returns an array of shape (3, *dims):
        [0] occupancy  -- point count per voxel
        [1] velocity   -- mean velocity of points in that voxel (0 if empty)
        [2] intensity  -- mean intensity of points in that voxel (0 if empty)
    """
    x_points, y_points, z_points = dims
    out = np.zeros((3, x_points, y_points, z_points), dtype=np.float32)
    if len(x) == 0:
        return out

    ranges = [(x.min(), x.max()), (y.min(), y.max()), (z.min(), z.max())]
    ranges = [(lo, hi) if hi > lo else (lo - 1e-6, hi + 1e-6) for lo, hi in ranges]
    coords = np.stack([x, y, z], axis=1)
    bins = [x_points, y_points, z_points]

    occupancy, _ = np.histogramdd(coords, bins=bins, range=ranges)
    vel_sum, _ = np.histogramdd(coords, bins=bins, range=ranges, weights=velocity)
    intensity_sum, _ = np.histogramdd(coords, bins=bins, range=ranges, weights=intensity)

    with np.errstate(invalid="ignore", divide="ignore"):
        mean_vel = np.where(occupancy > 0, vel_sum / occupancy, 0.0)
        mean_intensity = np.where(occupancy > 0, intensity_sum / occupancy, 0.0)

    out[0] = occupancy.astype(np.float32)
    out[1] = mean_vel.astype(np.float32)
    out[2] = mean_intensity.astype(np.float32)
    return out


def file_to_windows_multi(
    file_path: Path,
    dims: tuple[int, int, int] = VOXEL_DIMS,
    window_frames: int = WINDOW_FRAMES,
    stride: int = WINDOW_STRIDE,
) -> np.ndarray:
    """Returns array of shape (n_windows, window_frames, 3, *dims)."""
    frames = parse_radar_file(file_path)
    if not frames:
        return np.empty((0, window_frames, 3, *dims), dtype=np.float32)

    frame_indices = sorted(frames.keys())
    voxel_grids = []
    for idx in frame_indices:
        x, y, z, vel, intensity = frame_points_to_arrays(frames[idx])
        voxel_grids.append(voxelize_frame_multi(x, y, z, vel, intensity, dims))
    voxel_grids = np.stack(voxel_grids, axis=0)  # (n_frames, 3, *dims)

    n_frames = voxel_grids.shape[0]
    windows = []
    i = 0
    while i + window_frames <= n_frames:
        windows.append(voxel_grids[i : i + window_frames])
        i += stride

    if not windows:
        return np.empty((0, window_frames, 3, *dims), dtype=np.float32)
    return np.stack(windows, axis=0)


# --------------------------------------------------------------------------
# Dataset building across classes, with multiprocessing (same pattern as
# build_voxel_dataset.py, including file-level group tracking)
# --------------------------------------------------------------------------

@dataclass
class BuildConfig:
    data_dir: Path
    out_dir: Path
    classes: list[str]
    dims: tuple[int, int, int] = VOXEL_DIMS
    window_frames: int = WINDOW_FRAMES
    stride: int = WINDOW_STRIDE
    workers: int = 3
    file_ext: str = "*.txt"


def count_windows_in_file(file_path: Path, window_frames: int, stride: int) -> int:
    """
    Cheaply compute how many sliding windows a file will produce WITHOUT
    voxelizing anything -- window count only depends on frame count, and
    parsing (no voxelization) is fast. Used to preallocate the class-level
    memmap before actually processing files.
    """
    frames = parse_radar_file(file_path)
    n_frames = len(frames)
    if n_frames < window_frames:
        return 0
    return (n_frames - window_frames) // stride + 1


def _process_and_write_file(
    args: tuple[Path, tuple[int, int, int], int, int, Path, int],
) -> tuple[str, int]:
    """
    Runs in a worker process. Voxelizes one file AND writes the result
    directly into its slice of the shared on-disk memmap, all within this
    process. Returns only (file_stem, n_windows) -- never the actual
    voxel data -- so multiprocessing IPC only ever has to pickle a tiny
    tuple, not a potentially multi-gigabyte array. A single long
    recording (e.g. a 191-second file) can produce 500+ windows, which
    at 3-channel float32 is several GB -- returning that through
    ProcessPoolExecutor's pickle-over-a-pipe mechanism is what crashed
    with MemoryError even after the per-class streaming fix.
    """
    file_path, dims, window_frames, stride, features_path, offset = args
    windows = file_to_windows_multi(file_path, dims, window_frames, stride)
    n = windows.shape[0]
    if n > 0:
        # Each worker opens its own handle to the same file; writes land
        # in disjoint offset ranges so there's no cross-process conflict.
        memmap = np.load(features_path, mmap_mode="r+")
        memmap[offset : offset + n] = windows
        memmap.flush()
        del memmap
    return file_path.stem, n


def build_class_dataset(cfg: BuildConfig, class_name: str, out_dir: Path) -> tuple[Path, np.ndarray, int]:
    """
    Builds one class's dataset by streaming DIRECTLY to disk. Never holds
    the full class array (which can be tens of GB for the multi-channel
    dataset) in RAM, AND never pickles a full file's voxel data through
    multiprocessing IPC (a single long recording's result can itself be
    several GB) -- each worker writes its own slice of the on-disk array
    directly and returns only a tiny (stem, n) tuple.

    Returns (features_path, groups_array, n_windows).
    """
    class_dir = cfg.data_dir / class_name
    files = sorted(class_dir.glob(cfg.file_ext))
    if not files:
        log.warning("No files found for class '%s' in %s", class_name, class_dir)
        return out_dir / f"{class_name}_features.npy", np.array([]), 0

    # --- Pass 1: count windows per file (cheap -- parsing only, no voxelize) ---
    log.info("Class '%s': counting windows in %d files...", class_name, len(files))
    counts = [count_windows_in_file(fp, cfg.window_frames, cfg.stride) for fp in tqdm(files, desc=f"{class_name} (count)")]
    total_windows = sum(counts)
    offsets = {}
    running = 0
    for fp, n in zip(files, counts):
        offsets[fp.stem] = running
        running += n

    features_path = out_dir / f"{class_name}_features.npy"
    if total_windows == 0:
        np.save(features_path, np.empty((0, cfg.window_frames, 3, *cfg.dims), dtype=np.float32))
        return features_path, np.array([]), 0

    # --- Allocate the on-disk array up front, then release our handle to
    # it so worker processes can open their own r+ handles without
    # conflict. ---
    features_memmap = np.lib.format.open_memmap(
        features_path, mode="w+", dtype=np.float32, shape=(total_windows, cfg.window_frames, 3, *cfg.dims)
    )
    features_memmap.flush()
    del features_memmap

    groups = np.empty(total_windows, dtype=object)

    log.info("Class '%s': voxelizing %d files, workers=%d", class_name, len(files), cfg.workers)
    if cfg.workers <= 1:
        for fp in tqdm(files, desc=class_name):
            stem, n = _process_and_write_file((fp, cfg.dims, cfg.window_frames, cfg.stride, features_path, offsets[fp.stem]))
            groups[offsets[stem] : offsets[stem] + n] = f"{class_name}__{stem}"
    else:
        tasks = [(fp, cfg.dims, cfg.window_frames, cfg.stride, features_path, offsets[fp.stem]) for fp in files]
        with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
            futures = {pool.submit(_process_and_write_file, t): t[0] for t in tasks}
            for fut in tqdm(as_completed(futures), total=len(futures), desc=class_name):
                stem, n = fut.result()
                groups[offsets[stem] : offsets[stem] + n] = f"{class_name}__{stem}"

    return features_path, groups.astype(str), total_windows


def build_dataset(cfg: BuildConfig) -> None:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    for class_name in cfg.classes:
        t0 = time.time()
        features_path, groups, n_windows = build_class_dataset(cfg, class_name, cfg.out_dir)
        elapsed = time.time() - t0
        log.info("Class '%s' done: %d windows in %.1fs -> %s", class_name, n_windows, elapsed, features_path)

        labels = np.array([class_name] * n_windows)
        np.save(cfg.out_dir / f"{class_name}_labels.npy", labels)
        np.save(cfg.out_dir / f"{class_name}_groups.npy", groups)
        log.info("Saved %s_labels.npy and %s_groups.npy", class_name, class_name)

    log.info(
        "Per-class *_features.npy / *_labels.npy / *_groups.npy saved. "
        "Run merge_class_npz.py next (it auto-detects this per-class .npy format)."
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build multi-channel (occupancy+velocity+intensity) RadHAR voxel dataset")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--window-frames", type=int, default=WINDOW_FRAMES)
    p.add_argument("--stride", type=int, default=WINDOW_STRIDE)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = BuildConfig(
        data_dir=args.data_dir, out_dir=args.out_dir, classes=args.classes,
        window_frames=args.window_frames, stride=args.stride, workers=args.workers,
    )
    log.info("Config: %s", cfg)
    build_dataset(cfg)


if __name__ == "__main__":
    main()
