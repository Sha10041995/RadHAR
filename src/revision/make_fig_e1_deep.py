"""Fig. 5: deep CNN+BiLSTM, legacy vs corrected voxels under the original recipe (v1) and the fixed cosine schedule (v3)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]; RES = ROOT / "results"; OUT = ROOT / "paper" / "figs"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "savefig.bbox": "tight"})
def pair(res, col):
    R = pd.read_csv(RES / res / "runs.csv"); R = R[(R.model == "cnn_lstm") & (R.split == "file")]
    P = R.pivot(index="seed", columns="data", values=col).dropna()
    return P["legacy"], P["fast"]
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.35), gridspec_kw={"width_ratios": [0.85, 0.85, 1.3]})
for ax, (res, col, title) in zip(axs[:2], (("revision", "test_acc", "(a) Original recipe:\nearly stopping, selected ckpt"),
                                          ("revision_v3", "test_acc_final", "(b) Fixed schedule:\ncosine decay, final model"))):
    l, f = pair(res, col)
    for k in l.index:
        ax.plot([0, 1], [l[k], f[k]], color="#9aa5b1", lw=0.8)
    ax.scatter([0] * len(l), l, color="#D55E00", s=12, zorder=3); ax.scatter([1] * len(f), f, color="#0072B2", s=12, zorder=3)
    ax.set_xticks([0, 1], ["Legacy", "Corrected"]); ax.set_xlim(-0.4, 1.4); ax.set_ylim(40, 95)
    ax.set_title(title, loc="left", fontsize=7.5)
axs[0].set_ylabel("Test accuracy (%)")
ax = axs[2]
for res, colr, lab in (("revision_v2", "#999999", "constant LR"), ("revision_v3", "#0072B2", "cosine decay")):
    for s in range(5):
        c = json.loads((RES / res / "curves" / f"cnn_lstm__fast__file__s{s}.json").read_text())
        ax.plot([e["epoch"] for e in c], [e["test_acc"] * 100 for e in c], color=colr, lw=0.7, alpha=0.75, label=lab if s == 0 else None)
ax.set_xlabel("Epoch"); ax.set_ylabel("Test accuracy (%)"); ax.set_ylim(20, 95)
ax.set_title("(c) Corrected voxels, 5 seeds, 30 epochs", loc="left", fontsize=7.5); ax.legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(OUT / "fig5_deep.pdf"); fig.savefig(OUT / "fig5_deep.png", dpi=200); print("ok")
