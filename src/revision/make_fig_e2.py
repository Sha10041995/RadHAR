"""Fig. 4: deep CNN+BiLSTM, file-level vs window-level (leaky) validation split, early stopping (v1 runs)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]
res = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "revision"
OUT = ROOT / "paper" / "figs"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "savefig.bbox": "tight"})
R = pd.read_csv(res / "runs.csv")
f = R[(R.model == "cnn_lstm") & (R.data == "fast") & (R.split == "file")].set_index("seed").test_acc
w = R[(R.model == "cnn_lstm") & (R.data == "fast") & (R.split == "window")].set_index("seed").test_acc
s = sorted(set(f.index) & set(w.index))
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [0.8, 1, 1]})
ax = axs[0]
for k in s:
    ax.plot([0, 1], [f[k], w[k]], color="#9aa5b1", lw=0.8)
ax.scatter([0] * len(s), f.loc[s], color="#0072B2", s=12, zorder=3)
ax.scatter([1] * len(s), w.loc[s], color="#CC79A7", s=12, zorder=3)
ax.set_xticks([0, 1], ["File-level", "Window-level\n(leaky)"])
ax.set_xlim(-0.4, 1.4); ax.set_ylabel("Test accuracy of selected\ncheckpoint (%)")
ax.set_title("(a) Paired over 10 seeds", loc="left")
for ax, sp, title in ((axs[1], "file", "(b) File-level validation"), (axs[2], "window", "(c) Window-level validation")):
    for k in s:
        c = json.loads((res / "curves" / f"cnn_lstm__fast__{sp}__s{k}.json").read_text())
        e = [r["epoch"] for r in c]
        ax.plot(e, [r["val_acc"] * 100 for r in c], color="#D55E00", lw=0.7, alpha=0.6)
        ax.plot(e, [r["test_acc"] * 100 for r in c], color="#0072B2", lw=0.7, alpha=0.6)
    ax.set_xlabel("Epoch"); ax.set_ylim(15, 101); ax.set_title(title, loc="left")
axs[1].set_ylabel("Accuracy (%)")
axs[2].plot([], [], color="#D55E00", label="validation"); axs[2].plot([], [], color="#0072B2", label="test")
axs[2].legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "fig4_selection.pdf"); fig.savefig(OUT / "fig4_selection.png", dpi=200)
print("ok", len(s))
