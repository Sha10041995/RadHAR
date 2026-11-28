"""Figures for the revised manuscript that depend only on raw data and CPU results."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "revision"))
from build_voxel_dataset import parse_radar_file  # noqa: E402
from build_legacy_dataset import _frames_to_points, legacy_indices  # noqa: E402

OUT = ROOT / "paper" / "figs"
OUT.mkdir(parents=True, exist_ok=True)
CL = ["boxing", "jack", "jump", "squats", "walk"]
CLN = {"boxing": "Boxing", "jack": "Jumping jacks", "jump": "Jumping", "squats": "Squats", "walk": "Walking"}
# Okabe-Ito (colour-blind safe)
C = {"legacy": "#D55E00", "fast": "#0072B2", "pts_xyz": "#999999", "pts_all": "#009E73"}
RN = {"legacy": "Legacy voxels", "fast": "Corrected voxels", "pts_xyz": "Point stats (geometry)", "pts_all": "Point stats (+Doppler, intensity)"}
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": 600})


def per_frame_loss():
    cache = ROOT / "results" / "revision_cpu" / "per_frame_loss.npz"
    if cache.exists():
        z = np.load(cache)
        return z["loss"], z["cls"], z["npts"]
    loss, cls, npts = [], [], []
    for split in ("Train", "Test"):
        for c in CL:
            for f in sorted((ROOT / "Data" / split / c).glob("*.txt")):
                fr = parse_radar_file(f)
                P, fid, F = _frames_to_points(fr)
                _, keep = legacy_indices(P, fid, F)
                n = np.bincount(fid, minlength=F)
                k = np.bincount(fid[keep], minlength=F)
                loss.append(1 - k / n)
                cls += [CL.index(c)] * F
                npts.append(n)
    loss, cls, npts = np.concatenate(loss) * 100, np.array(cls), np.concatenate(npts)
    np.savez(cache, loss=loss, cls=cls, npts=npts)
    return loss, cls, npts


def fig_mechanism():
    n = 8
    fig, ax = plt.subplots(figsize=(3.5, 1.7))
    for k in range(n):
        ax.add_patch(plt.Rectangle((k, 1.1), 1, 0.5, fc="#cfe3f3", ec="k", lw=0.6))
        ax.text(k + 0.5, 1.35, str(k), ha="center", va="center", fontsize=7)
        fc, hatch = ("white", "////") if k == 0 else ("#f6d3bf", None)
        ax.add_patch(plt.Rectangle((k, 0.0), 1, 0.5, fc=fc, ec="k", lw=0.6, hatch=hatch))
        if k > 0:
            ax.text(k + 0.5, 0.25, str(k), ha="center", va="center", fontsize=7)
    for k in range(n - 1):
        ax.annotate("", xy=(k + 1.45, 0.53), xytext=(k + 0.55, 1.07),
                    arrowprops=dict(arrowstyle="->", lw=0.6, color="#555555"))
    ax.annotate("", xy=(n + 0.55, 0.30), xytext=(n - 0.45, 1.07),
                arrowprops=dict(arrowstyle="->", lw=0.7, color="#D55E00", ls="--"))
    ax.text(n + 0.62, 0.25, "discarded", ha="left", va="center", fontsize=7, color="#D55E00")
    ax.text(-0.15, 1.35, "points in\nbin range $k$", ha="right", va="center", fontsize=7)
    ax.text(-0.15, 0.25, "grid cell\nwritten (legacy)", ha="right", va="center", fontsize=7)
    ax.text(0.5, -0.12, "never\nwritten", ha="center", va="top", fontsize=6)
    ax.set_xlim(-2.4, n + 2.3)
    ax.set_ylim(-0.55, 1.7)
    ax.axis("off")
    fig.savefig(OUT / "fig1_mechanism.pdf")
    fig.savefig(OUT / "fig1_mechanism.png", dpi=200)
    plt.close(fig)


def fig_loss(loss, cls, npts):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axs[0]
    ax.hist(loss, bins=np.arange(0, 90, 2), color="#0072B2", alpha=0.85, edgecolor="white", lw=0.3)
    ax.axvline(loss.mean(), color="#D55E00", ls="--", lw=1, label=f"mean {loss.mean():.1f} %")
    ax.axvline(15.5, color="k", ls=":", lw=1, label="uniform-data prediction 15.5 %")
    ax.set_xlabel("Detections discarded per frame (%)")
    ax.set_ylabel("Frames")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title(f"(a) All {len(loss):,} frames".replace(",", " "), loc="left")
    ax = axs[1]
    data = [loss[cls == i] for i in range(5)]
    bp = ax.boxplot(data, widths=0.55, showfliers=False, patch_artist=True, medianprops=dict(color="k", lw=0.8))
    for p in bp["boxes"]:
        p.set(facecolor="#cfe3f3", lw=0.6)
    ax.set_xticks(range(1, 6), [CLN[c] for c in CL], rotation=20)
    ax.set_ylabel("Detections discarded per frame (%)")
    ax.set_title("(b) By activity", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_loss.pdf")
    fig.savefig(OUT / "fig2_loss.png", dpi=200)
    plt.close(fig)


def fig_accuracy(R):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=False)
    reps = ["legacy", "fast", "pts_xyz", "pts_all"]
    w = 0.2
    A = R[R.stage == "A"]
    models = ["HGB", "RF", "MLP", "LR"]
    for i, r in enumerate(reps):
        mu = [A[(A.model == m) & (A.rep == r)].acc.mean() for m in models]
        sd = [A[(A.model == m) & (A.rep == r)].acc.std(ddof=1) if (A[(A.model == m) & (A.rep == r)].acc.std(ddof=1) or 0) > 0 else 0 for m in models]
        axs[0].bar(np.arange(4) + (i - 1.5) * w, mu, w, yerr=sd, capsize=1.5, color=C[r], label=RN[r], error_kw=dict(lw=0.6))
    axs[0].set_xticks(range(4), models)
    axs[0].set_ylim(80, 100)
    axs[0].set_ylabel("Test accuracy (%)")
    axs[0].set_title("(a) Official Train/Test split", loc="left")
    B = R[R.stage == "B"]
    for j, m in enumerate(["HGB", "LR"]):
        for i, r in enumerate(reps):
            x = B[(B.model == m) & (B.rep == r)].acc.values
            pos = j * 1.2 + (i - 1.5) * 0.25
            axs[1].scatter(np.full(len(x), pos) + np.random.RandomState(i).uniform(-0.06, 0.06, len(x)), x, s=4, color=C[r], alpha=0.6, lw=0)
            axs[1].plot([pos - 0.09, pos + 0.09], [x.mean()] * 2, color="k", lw=1.2)
    D = R[R.stage == "D"]
    axs[1].axhline(D[D.rep == "fast"].acc.mean(), color="#CC79A7", ls="--", lw=0.9, label="window-level CV (leaky)")
    axs[1].set_xticks([0, 1.2], ["HGB", "LR"])
    axs[1].set_ylim(60, 101)
    axs[1].set_ylabel("Fold accuracy (%)")
    axs[1].set_title("(b) Recording-level 5-fold CV, 5 repetitions", loc="left")
    axs[1].legend(frameon=False, loc="lower right")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "fig3_accuracy.pdf")
    fig.savefig(OUT / "fig3_accuracy.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    loss, cls, npts = per_frame_loss()
    print("frames", len(loss), "mean", loss.mean(), "sd", loss.std())
    for i, c in enumerate(CL):
        print(c, round(loss[cls == i].mean(), 1), round(loss[cls == i].std(), 1))
    print("corr(loss, n points) =", np.corrcoef(loss, npts)[0, 1], "median n pts", np.median(npts))
    fig_mechanism()
    fig_loss(loss, cls, npts)
    fig_accuracy(pd.read_csv(ROOT / "results" / "revision_cpu" / "cpu_runs.csv"))
    print("figures ->", OUT)
