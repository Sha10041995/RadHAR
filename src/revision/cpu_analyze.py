"""cpu_analyze.py -- statistics for cpu_experiments.py results (writes <out>/cpu_analysis.md)."""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
REPN = {"legacy": "legacy voxels", "fast": "corrected voxels", "pts_xyz": "point stats (geometry)", "pts_all": "point stats (+Doppler, intensity)"}


def p_(p):
    return "n/a" if p is None or np.isnan(p) else (f"{p:.2g}" if p >= 1e-3 else f"{p:.1e}")


def paired(a, b):
    d = np.asarray(b) - np.asarray(a)
    t = stats.ttest_rel(b, a).pvalue if len(d) > 1 and d.std() > 0 else np.nan
    w = stats.wilcoxon(d).pvalue if len(d) >= 5 and np.any(d != 0) else np.nan
    ci = stats.t.interval(0.95, len(d) - 1, d.mean(), stats.sem(d)) if len(d) > 1 and d.std() > 0 else (d.mean(), d.mean())
    return d, t, w, ci


def nadeau_bengio(d, test_train_ratio):
    """Corrected resampled t-test for repeated k-fold CV (Nadeau & Bengio 2003)."""
    d = np.asarray(d)
    J = len(d)
    v = d.var(ddof=1)
    if v == 0:
        return np.nan
    t = d.mean() / np.sqrt((1 / J + test_train_ratio) * v)
    return 2 * stats.t.sf(abs(t), J - 1)


def cluster_boot(ca, cb, g, B=5000, seed=0):
    rs = np.random.RandomState(seed)
    ug = np.unique(g)
    idx = [np.flatnonzero(g == u) for u in ug]
    d = np.empty(B)
    for i in range(B):
        s = np.concatenate([idx[j] for j in rs.randint(len(ug), size=len(ug))])
        d[i] = (cb[s].mean() - ca[s].mean()) * 100
    return np.percentile(d, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "revision_cpu")
    a = ap.parse_args()
    R = pd.read_csv(a.out / "cpu_runs.csv")
    L = ["# CPU experiments -- analysis", ""]
    info = json.loads((a.out / "retention_and_shapes.json").read_text())
    m = info["all_frames_loss_mean_sd_median_min_max"]
    L += ["## Defect at the sensor-data level (all frames)", "",
          f"{info['n_frames']} frames: points discarded per frame {m[0]:.1f} ± {m[1]:.1f} % (median {m[2]:.1f}, range {m[3]:.1f}–{m[4]:.1f}); "
          f"{info['frames_losing_gt10pct']:.1f} % of frames lose >10 %, {info['frames_losing_gt25pct']:.1f} % lose >25 %. "
          f"Overall {100 - info['points_retained_overall'] * 100:.1f} % of all detections are discarded.", "",
          "| class | loss per frame (mean ± SD, %) |", "|---|---|"]
    for c, (mu, sd) in info["per_frame_loss_mean_sd"].items():
        L.append(f"| {c} | {mu:.1f} ± {sd:.1f} |")
    L.append("")

    # ---- A ----
    A = R[R.stage == "A"]
    if len(A):
        L += ["## A -- official Train/Test split", "", "| model | " + " | ".join(REPN[r] for r in REPN) + " |", "|---|" + "---|" * len(REPN)]
        for mdl in ("HGB", "RF", "MLP", "LR"):
            cells = []
            for r in REPN:
                x = A[(A.model == mdl) & (A.rep == r)].acc
                det = len(x) > 1 and x.std(ddof=1) == 0
                cells.append("–" if len(x) == 0 else (f"{x.mean():.2f} (deterministic)" if det else
                             (f"{x.mean():.2f} ± {x.std(ddof=1):.2f} (n={len(x)})" if len(x) > 1 else f"{x.mean():.2f} (n=1)")))
            L.append(f"| {mdl} | " + " | ".join(cells) + " |")
        L.append("")
        P = pickle.load(open(a.out / "preds_A.pkl", "rb")) if (a.out / "preds_A.pkl").exists() else {}
        for ra, rb in (("legacy", "fast"), ("fast", "pts_all"), ("pts_xyz", "pts_all"), ("pts_xyz", "fast")):
            L.append(f"**{REPN[rb]} − {REPN[ra]}**")
            for mdl in ("HGB", "RF", "MLP"):
                xa = A[(A.model == mdl) & (A.rep == ra)].sort_values("key")
                xb = A[(A.model == mdl) & (A.rep == rb)].sort_values("key")
                s = sorted(set(xa.key) & set(xb.key))
                if len(s) < 2:
                    continue
                d, t, w, ci = paired(xa.set_index("key").acc.loc[s].values, xb.set_index("key").acc.loc[s].values)
                va = xa.acc.std(ddof=1) + xb.acc.std(ddof=1)
                if va == 0:   # deterministic learner: seeds are identical, use McNemar / cluster bootstrap below
                    line = f"- {mdl} (deterministic, identical across seeds): {d.mean():+.2f} pp"
                    s = s[:1]
                else:
                    line = (f"- {mdl}: {d.mean():+.2f} pp (95% CI {ci[0]:+.2f} to {ci[1]:+.2f}), better in {(d > 0).sum()}/{len(d)} seeds, "
                            f"paired t p = {p_(t)}, Wilcoxon p = {p_(w)}")
                if "y" in P and all(f"{mdl}|{ra}|{k}" in P and f"{mdl}|{rb}|{k}" in P for k in s):
                    y, g = P["y"], P["g"]
                    ca = np.mean([P[f"{mdl}|{ra}|{k}"] == y for k in s], 0)
                    cb = np.mean([P[f"{mdl}|{rb}|{k}"] == y for k in s], 0)
                    lo, hi = cluster_boot(ca, cb, g)
                    c0a, c0b = P[f"{mdl}|{ra}|{s[0]}"] == y, P[f"{mdl}|{rb}|{s[0]}"] == y
                    n01, n10 = int((c0a & ~c0b).sum()), int((~c0a & c0b).sum())
                    mc = stats.binomtest(n01, n01 + n10, .5).pvalue if n01 + n10 else 1
                    line += f"; recording-level bootstrap CI [{lo:+.2f}, {hi:+.2f}]; McNemar seed {s[0]}: {n01} vs {n10}, p = {p_(mc)}"
                L.append(line + ".")
            L.append("")

    # ---- B ----
    B = R[R.stage == "B"]
    if len(B):
        L += ["## B -- grouped 5-fold CV over all 200 recordings, repeated 5× (25 folds)", "",
              "| model | representation | mean ± SD over folds | SD of repetition means | min–max fold |", "|---|---|---|---|---|"]
        for mdl in ("HGB", "LR"):
            for r in REPN:
                x = B[(B.model == mdl) & (B.rep == r)]
                if len(x):
                    rm = x.groupby(x.key.str.split("-").str[0]).acc.mean()
                    L.append(f"| {mdl} | {REPN[r]} | {x.acc.mean():.2f} ± {x.acc.std(ddof=1):.2f} (n={len(x)}) | {rm.std(ddof=1):.2f} | {x.acc.min():.1f}–{x.acc.max():.1f} |")
        L.append("")
        for ra, rb in (("legacy", "fast"), ("fast", "pts_all")):
            for mdl in ("HGB", "LR"):
                xa = B[(B.model == mdl) & (B.rep == ra)].set_index("key").acc
                xb = B[(B.model == mdl) & (B.rep == rb)].set_index("key").acc
                s = sorted(set(xa.index) & set(xb.index))
                if len(s) >= 5:
                    d = xb.loc[s].values - xa.loc[s].values
                    L.append(f"- {mdl}, {REPN[rb]} − {REPN[ra]}: {d.mean():+.2f} pp, better in {(d > 0).sum()}/{len(d)} folds, "
                             f"corrected resampled t-test (Nadeau–Bengio) p = {p_(nadeau_bengio(d, 0.25))}.")
        L.append("")

    # ---- C ----
    C = R[R.stage == "C"]
    if len(C):
        L += ["## C -- iteration count selected on a file-level vs per-window (leaky) validation split (HGB, max 300 iterations)", "",
              "| representation | split | val acc at selection | test acc at selection | selected iteration | regret | Spearman(val, test) |", "|---|---|---|---|---|---|---|"]
        for r in ("fast", "pts_all"):
            for sp in ("file", "window"):
                x = C[(C.rep == r) & (C.split == sp)]
                if len(x):
                    L.append(f"| {REPN[r]} | {sp} | {x.val_acc.mean():.2f} ± {x.val_acc.std(ddof=1):.2f} | {x.acc.mean():.2f} ± {x.acc.std(ddof=1):.2f} | "
                             f"{x.sel_iter.mean():.0f} ({x.sel_iter.min()}–{x.sel_iter.max()}) | {x.regret.mean():.2f} | {x.spearman.mean():.2f} |")
            xf = C[(C.rep == r) & (C.split == "file")].set_index("seed")
            xw = C[(C.rep == r) & (C.split == "window")].set_index("seed")
            s = sorted(set(xf.index) & set(xw.index))
            if len(s) >= 3:
                d, t, w, ci = paired(xw.acc.loc[s].values, xf.acc.loc[s].values)
                L.append(f"| {REPN[r]} | file − window | | {d.mean():+.2f} (CI {ci[0]:+.2f} to {ci[1]:+.2f}); t p={p_(t)}, W p={p_(w)} | | | |")
        L.append("")

    # ---- D ----
    D = R[R.stage == "D"]
    if len(D):
        L += ["## D -- random per-window 5-fold CV (leaky)", ""]
        for r in REPN:
            x = D[D.rep == r].acc
            if len(x):
                L.append(f"- HGB, {REPN[r]}: {x.mean():.2f} ± {x.std(ddof=1):.2f}")
        L.append("")
    (a.out / "cpu_analysis.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
