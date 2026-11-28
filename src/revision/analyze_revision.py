"""
analyze_revision.py  --  DSP revision, step 3 (CPU)
===================================================

Turns results/revision/{runs.csv, preds/, curves/} into the statistics the
handling editor asked for. Works with whatever runs exist so far (partial
results are fine; every number states its n).

  E1  legacy vs corrected voxels (cnn_lstm): per-seed paired differences,
      paired t-test + exact Wilcoxon, per-seed McNemar on aligned test
      windows, and a recording-level (cluster) bootstrap CI of the
      accuracy difference that respects window overlap.
  E2  file-level vs per-window validation split (cnn_lstm, corrected):
      paired test accuracy of the selected checkpoint, validation-test gap,
      selection regret (best test over epochs minus test at selected epoch),
      and how well validation tracks test across epochs (Spearman).
  E3  architectures (baseline / cnn_lstm / cnn_transformer, equal seeds):
      paired differences and a Brown-Forsythe test for equal variance.

USAGE:  python src/revision/analyze_revision.py   [--res results/revision]
Writes: <res>/analysis.md, <res>/table_conditions.csv, <res>/fig_*.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
COND = {
    "fast_file":   ("cnn_lstm", "fast", "file"),
    "legacy_file": ("cnn_lstm", "legacy", "file"),
    "fast_window": ("cnn_lstm", "fast", "window"),
    "baseline":    ("baseline_lstm", "fast", "file"),
    "transformer": ("cnn_transformer", "fast", "file"),
}
LABEL = {"fast_file": "CNN+BiLSTM, corrected, file split", "legacy_file": "CNN+BiLSTM, legacy voxels, file split",
         "fast_window": "CNN+BiLSTM, corrected, window split (leaky)", "baseline": "Flattened BiLSTM, corrected, file split",
         "transformer": "CNN+Transformer, corrected, file split"}


def load(res: Path):
    R = pd.read_csv(res / "runs.csv")
    R["cond"] = None
    for k, (m, d, s) in COND.items():
        R.loc[(R.model == m) & (R.data == d) & (R.split == s), "cond"] = k
    return R


def preds(res: Path, run_id: str, which: str = "pred") -> pd.DataFrame:
    z = np.load(res / "preds" / f"{run_id}.npz", allow_pickle=False)
    return pd.DataFrame({"key": pd.Series(z["groups"]).astype(str) + "#" + pd.Series(z["gidx"]).astype(str),
                         "group": z["groups"].astype(str), "y": z["y"], "pred": z[which]}).set_index("key")


def paired(R: pd.DataFrame, a: str, b: str, col: str = "test_acc"):
    A = R[R.cond == a].set_index("seed")[col]
    B = R[R.cond == b].set_index("seed")[col]
    s = sorted(set(A.index) & set(B.index))
    if len(s) < 2:
        return None
    d = (B.loc[s] - A.loc[s]).values
    t = stats.ttest_rel(B.loc[s], A.loc[s])
    ci = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d)) if d.std() > 0 else (d.mean(), d.mean())
    w = stats.wilcoxon(d).pvalue if len(d) >= 5 and np.any(d != 0) else np.nan
    return dict(n=len(s), seeds=s, diff=d, mean=d.mean(), sd=d.std(ddof=1), ci=ci, t_p=t.pvalue, w_p=w,
                n_pos=int((d > 0).sum()), n_neg=int((d < 0).sum()))


def mcnemar(ca: np.ndarray, cb: np.ndarray):
    n01 = int((ca & ~cb).sum())   # only A correct
    n10 = int((~ca & cb).sum())   # only B correct
    p = stats.binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, p


def cluster_boot(ca: np.ndarray, cb: np.ndarray, groups: np.ndarray, B: int = 5000, seed: int = 0):
    """Bootstrap over test RECORDINGS (windows of one recording overlap, so they are not independent)."""
    rs = np.random.RandomState(seed)
    ug = np.unique(groups)
    idx = [np.flatnonzero(groups == g) for g in ug]
    d = np.empty(B)
    for i in range(B):
        sel = np.concatenate([idx[j] for j in rs.randint(len(ug), size=len(ug))])
        d[i] = (cb[sel].mean() - ca[sel].mean()) * 100
    return np.percentile(d, [2.5, 97.5])


def fmt_p(p):
    return "n/a" if p is None or (isinstance(p, float) and np.isnan(p)) else (f"{p:.2g}" if p >= 1e-3 else f"{p:.1e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=Path, default=ROOT / "results" / "revision_v2")
    args = ap.parse_args()
    res = args.res
    R = load(res)
    L = ["# DSP revision -- analysis of deep-learning runs", "",
         f"Runs found: {len(R)}. All accuracies in %, official RadHAR Test set (3565 windows, 58 recordings).", ""]

    # ---------------- summary table ----------------
    rows = []
    for k in COND:
        d = R[R.cond == k]
        if len(d):
            l5 = d.test_acc_last5 if "test_acc_last5" in d else d.test_acc
            fin = d.test_acc_final if "test_acc_final" in d else d.test_acc
            rows.append(dict(condition=LABEL[k], n=len(d), last5_mean=l5.mean(), last5_sd=l5.std(ddof=1),
                             final_mean=fin.mean(), final_sd=fin.std(ddof=1),
                             test_mean=d.test_acc.mean(), test_sd=d.test_acc.std(ddof=1),
                             f1_mean=d.test_macro_f1.mean(), val_mean=d.val_acc.mean(), best_epoch=d.best_epoch.mean(),
                             test_min=d.test_acc.min(), test_max=d.test_acc.max()))
    T = pd.DataFrame(rows)
    T.round(2).to_csv(res / "table_conditions.csv", index=False)
    L += ["## Summary per condition", "", "test acc = checkpoint selected on validation; last-5 = mean test accuracy over the last 5 of 30 epochs (no selection)", "",
          "| condition | n | final-epoch test acc | last-5 test acc | selected-ckpt test acc | macro-F1 | val acc | range | best epoch |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['condition']} | {r['n']} | {r['final_mean']:.2f} ± {r['final_sd']:.2f} | {r['last5_mean']:.2f} ± {r['last5_sd']:.2f} | {r['test_mean']:.2f} ± {r['test_sd']:.2f} | {r['f1_mean']:.2f} | "
                 f"{r['val_mean']:.2f} | {r['test_min']:.1f}–{r['test_max']:.1f} | {r['best_epoch']:.1f} |")
    L.append("")

    # ---------------- E1 ----------------
    L += ["## E1 -- legacy vs corrected voxelization (identical model, split and seeds)", ""]
    for col, nm in (("test_acc_last5", "last-5-epoch mean (no selection)"), ("test_acc_final", "final epoch (no selection)")):
        q = paired(R, "legacy_file", "fast_file", col) if col in R else None
        if q:
            L.append(f"- {nm}: corrected − legacy {q['mean']:+.2f} pp, 95% CI [{q['ci'][0]:+.2f}, {q['ci'][1]:+.2f}], better in {q['n_pos']}/{q['n']} seeds, "
                     f"paired t p = {fmt_p(q['t_p'])}, Wilcoxon p = {fmt_p(q['w_p'])}; per seed {np.round(q['diff'], 2).tolist()}")
    L += ["", "Checkpoint selected on validation accuracy:"]
    pr = paired(R, "legacy_file", "fast_file")
    if pr:
        L += [f"Per-seed difference corrected − legacy (pp): {np.round(pr['diff'], 2).tolist()} (seeds {pr['seeds']})",
              f"Mean difference {pr['mean']:+.2f} pp (SD {pr['sd']:.2f}), 95% CI [{pr['ci'][0]:+.2f}, {pr['ci'][1]:+.2f}]; "
              f"paired t p = {fmt_p(pr['t_p'])}; Wilcoxon p = {fmt_p(pr['w_p'])}; corrected better in {pr['n_pos']}/{pr['n']} seeds.", ""]
        L += ["| seed | legacy | corrected | only-legacy-correct | only-corrected-correct | McNemar p |", "|---|---|---|---|---|---|"]
        CA, CB, G = [], [], None
        for s in pr["seeds"]:
            a = preds(res, f"cnn_lstm__legacy__file__s{s}")
            b = preds(res, f"cnn_lstm__fast__file__s{s}")
            assert set(a.index) == set(b.index), "test windows differ between legacy and corrected sets"
            a = a.loc[b.index]
            ca, cb = (a.pred.values == a.y.values), (b.pred.values == b.y.values)
            n01, n10, p = mcnemar(ca, cb)
            L.append(f"| {s} | {ca.mean()*100:.2f} | {cb.mean()*100:.2f} | {n01} | {n10} | {fmt_p(p)} |")
            CA.append(ca)
            CB.append(cb)
            G = b.group.values
        ca_m, cb_m = np.mean(CA, 0), np.mean(CB, 0)
        lo, hi = cluster_boot(ca_m, cb_m, G)
        L += ["", f"Seed-averaged per-window correctness (selected checkpoint), recording-level bootstrap (5000×, {len(np.unique(G))} recordings): "
              f"difference {(cb_m.mean()-ca_m.mean())*100:+.2f} pp, 95% CI [{lo:+.2f}, {hi:+.2f}]."]
        try:
            FA, FB = [], []
            for s in pr["seeds"]:
                a = preds(res, f"cnn_lstm__legacy__file__s{s}", "pred_final")
                b = preds(res, f"cnn_lstm__fast__file__s{s}", "pred_final")
                a = a.loc[b.index]
                FA.append(a.pred.values == a.y.values)
                FB.append(b.pred.values == b.y.values)
            fa, fb = np.mean(FA, 0), np.mean(FB, 0)
            lo, hi = cluster_boot(fa, fb, G)
            L.append(f"Same for the final-epoch models: difference {(fb.mean()-fa.mean())*100:+.2f} pp, 95% CI [{lo:+.2f}, {hi:+.2f}].")
        except KeyError:
            pass
        L.append("")
    else:
        L += ["(not enough paired runs yet)", ""]

    # ---------------- E2 ----------------
    L += ["## E2 -- leaky per-window vs file-level validation split (checkpoint selection)", ""]
    pr = paired(R, "fast_window", "fast_file")
    if pr:
        L += [f"Test accuracy of the selected checkpoint, file − window split (pp): {np.round(pr['diff'], 2).tolist()}",
              f"Mean {pr['mean']:+.2f} pp, 95% CI [{pr['ci'][0]:+.2f}, {pr['ci'][1]:+.2f}]; paired t p = {fmt_p(pr['t_p'])}; "
              f"Wilcoxon p = {fmt_p(pr['w_p'])}; file split better in {pr['n_pos']}/{pr['n']} seeds.", ""]
        L += ["| split | val acc | test acc | val − test gap | best epoch | regret (best-any-epoch − selected) | Spearman(val, test) over epochs |",
              "|---|---|---|---|---|---|---|"]
        for k in ("fast_window", "fast_file"):
            d = R[(R.cond == k) & (R.seed.isin(pr["seeds"]))]
            rho = []
            for rid in d.run_id:
                c = json.loads((res / "curves" / f"{rid}.json").read_text())
                if len(c) >= 3:
                    rho.append(stats.spearmanr([e["val_acc"] for e in c], [e["test_acc"] for e in c]).correlation)
            reg = d.best_test_acc_any_epoch.astype(float) - d.test_acc
            L.append(f"| {k.split('_')[1]} | {d.val_acc.mean():.2f} ± {d.val_acc.std(ddof=1):.2f} | {d.test_acc.mean():.2f} ± {d.test_acc.std(ddof=1):.2f} | "
                     f"{(d.val_acc - d.test_acc).mean():+.2f} | {d.best_epoch.mean():.1f} | {reg.mean():.2f} ± {reg.std(ddof=1):.2f} | "
                     f"{np.nanmean(rho):.2f} |")
        reg_w = (R[R.cond == "fast_window"].set_index("seed").best_test_acc_any_epoch.astype(float) - R[R.cond == "fast_window"].set_index("seed").test_acc)
        reg_f = (R[R.cond == "fast_file"].set_index("seed").best_test_acc_any_epoch.astype(float) - R[R.cond == "fast_file"].set_index("seed").test_acc)
        s = sorted(set(reg_w.index) & set(reg_f.index))
        if len(s) >= 5:
            L += ["", f"Paired regret difference (window − file): Wilcoxon p = {fmt_p(stats.wilcoxon(reg_w.loc[s] - reg_f.loc[s]).pvalue if np.any(reg_w.loc[s] != reg_f.loc[s]) else np.nan)}."]
        L.append("")
    else:
        L += ["(not enough paired runs yet)", ""]

    # ---------------- E3 ----------------
    L += ["## E3 -- architectures (equal seeds, corrected voxels, file split)", ""]
    for a, b, col in [(a, b, c) for c in ("test_acc_final", "test_acc_last5", "test_acc") for a, b in (("baseline", "fast_file"), ("transformer", "fast_file"), ("baseline", "transformer"))]:
        pr = paired(R, a, b, col) if col in R else None
        if pr:
            L.append(f"- [{ {'test_acc_final': 'final epoch', 'test_acc_last5': 'last-5'}.get(col, 'selected ckpt') }] {LABEL[b]} − {LABEL[a]}: {pr['mean']:+.2f} pp, 95% CI [{pr['ci'][0]:+.2f}, {pr['ci'][1]:+.2f}], "
                     f"paired t p = {fmt_p(pr['t_p'])}, Wilcoxon p = {fmt_p(pr['w_p'])} (n = {pr['n']}).")
    sc = "test_acc_final" if "test_acc_final" in R else "test_acc"
    x, y = R[R.cond == "fast_file"][sc], R[R.cond == "transformer"][sc]
    if len(x) >= 3 and len(y) >= 3:
        bf = stats.levene(x, y, center="median")
        L.append(f"- Spread: CNN+BiLSTM SD {x.std(ddof=1):.2f} (n={len(x)}) vs CNN+Transformer SD {y.std(ddof=1):.2f} (n={len(y)}); "
                 f"Brown-Forsythe p = {fmt_p(bf.pvalue)}.")
    L.append("")

    # ---------------- figures ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        pr = paired(R, "legacy_file", "fast_file")
        if pr:
            A = R[R.cond == "legacy_file"].set_index("seed").test_acc.loc[pr["seeds"]]
            Bv = R[R.cond == "fast_file"].set_index("seed").test_acc.loc[pr["seeds"]]
            fig, ax = plt.subplots(figsize=(3.4, 3.2))
            for s in pr["seeds"]:
                ax.plot([0, 1], [A[s], Bv[s]], color="#9aa5b1", lw=1, zorder=1)
            ax.scatter([0] * len(A), A, color="#c2410c", zorder=2, label="legacy")
            ax.scatter([1] * len(Bv), Bv, color="#1d4ed8", zorder=2, label="corrected")
            ax.set_xticks([0, 1], ["Legacy voxels", "Corrected voxels"])
            ax.set_ylabel("Test accuracy (%)")
            ax.set_xlim(-0.4, 1.4)
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(res / "fig_e1_paired.png", dpi=300)
            plt.close(fig)
        curves = {}
        for k in ("fast_file", "fast_window"):
            for rid in R[R.cond == k].run_id:
                curves.setdefault(k, []).append(json.loads((res / "curves" / f"{rid}.json").read_text()))
        if curves:
            fig, axs = plt.subplots(1, len(curves), figsize=(3.4 * len(curves), 3.0), sharey=True)
            axs = np.atleast_1d(axs)
            for ax, (k, cs) in zip(axs, sorted(curves.items())):
                for c in cs:
                    ep = [e["epoch"] for e in c]
                    ax.plot(ep, [e["val_acc"] * 100 for e in c], color="#c2410c", alpha=0.5, lw=1)
                    ax.plot(ep, [e["test_acc"] * 100 for e in c], color="#1d4ed8", alpha=0.5, lw=1)
                ax.set_title("File-level split" if k == "fast_file" else "Per-window split (leaky)", fontsize=9)
                ax.set_xlabel("Epoch")
                ax.grid(alpha=0.3)
            axs[0].set_ylabel("Accuracy (%)")
            axs[0].plot([], [], color="#c2410c", label="validation")
            axs[0].plot([], [], color="#1d4ed8", label="test")
            axs[0].legend(fontsize=8, loc="lower right")
            fig.tight_layout()
            fig.savefig(res / "fig_e2_curves.png", dpi=300)
            plt.close(fig)
    except Exception as e:  # figures are optional
        L.append(f"(figures skipped: {e})")

    (res / "analysis.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
