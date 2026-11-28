"""
cpu_experiments.py  --  DSP revision, lightweight (CPU) experiments
===================================================================

Extends paper_exp/ with equal seed counts, repeated grouped CV, a feature
ablation that separates Doppler/intensity from geometry, and a cheap analogue
of the checkpoint-selection experiment (number of boosting iterations chosen
on a leaky vs a file-level validation split).

Stages (resumable; results appended to <out>/cpu_runs.csv):
  feats   raw .txt -> per-window features for 4 representations:
            legacy   descriptors of the ORIGINAL (defective) voxel grid (exact emulation)
            fast     descriptors of the corrected voxel grid (np.histogramdd)
            pts_xyz  per-frame point statistics, geometry only (count, mean/std/min/max of x,y,z)
            pts_all  pts_xyz + Doppler velocity and intensity statistics
          window feature = mean, std, max and mean |first difference| over the 60 frames
          also: point retention of the legacy voxelizer over ALL frames, per class
  A       official Train/Test split; HGB, RF, MLP x 10 seeds, LR x 1 (deterministic)
  B       StratifiedGroupKFold(5) over all 200 recordings, repeated 5x; HGB, LR
  C       HGB iteration count selected on a 20 % validation split: file-level vs
          random per-window (leaky), 10 split seeds; test accuracy at the selected
          iteration, selection regret, val-test Spearman across iterations
  D       random per-window 5-fold CV (leaky) on all windows, HGB

USAGE: python -I src/revision/cpu_experiments.py --data Data --out results/revision_cpu --stage all
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "revision"))
from build_voxel_dataset import parse_radar_file  # noqa: E402
from build_legacy_dataset import voxelize_file  # noqa: E402

warnings.filterwarnings("ignore")
CLASSES = ["boxing", "jack", "jump", "squats", "walk"]
WIN, STRIDE = 60, 10
REPS = ("legacy", "fast", "pts_xyz", "pts_all")


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def grid_descriptors(g: np.ndarray) -> np.ndarray:
    """g (F,10,32,32) -> (F,219): count, 3 axis profiles, 3 coarse 2-D projections."""
    F = len(g)
    n = g.sum((1, 2, 3))[:, None]
    px, py, pz = g.sum((2, 3)), g.sum((1, 3)), g.sum((1, 2))
    xy = g.sum(3).reshape(F, 5, 2, 8, 4).sum((2, 4)).reshape(F, 40)
    xz = g.sum(2).reshape(F, 5, 2, 8, 4).sum((2, 4)).reshape(F, 40)
    yz = g.sum(1).reshape(F, 8, 4, 8, 4).sum((2, 4)).reshape(F, 64)
    return np.concatenate([n, px, py, pz, xy, xz, yz], 1).astype(np.float32)


def point_stats(frames: dict, with_motion: bool) -> np.ndarray:
    out = []
    for k in sorted(frames):
        a = np.array([[p["x"], p["y"], p["z"], p.get("velocity", 0.0), p.get("intensity", 0.0)] for p in frames[k]])
        xyz = a[:, :3]
        r = [len(a), *xyz.mean(0), *xyz.std(0), *xyz.min(0), *xyz.max(0)]
        if with_motion:
            r += [a[:, 3].mean(), np.abs(a[:, 3]).mean(), a[:, 3].std(), a[:, 4].mean(), a[:, 4].std()]
        out.append(r)
    return np.array(out, dtype=np.float32)


def window_features(D: np.ndarray) -> np.ndarray:
    F = len(D)
    if F < WIN:
        return np.empty((0, D.shape[1] * 4), np.float32)
    starts = range(0, F - WIN + 1, STRIDE)
    W = np.stack([D[s:s + WIN] for s in starts])           # (nw, 60, d)
    dif = np.abs(np.diff(W, axis=1)).mean(1)
    return np.concatenate([W.mean(1), W.std(1), W.max(1), dif], 1).astype(np.float32)


def stage_feats(data: Path, out: Path):
    fp = out / "features.pkl"
    if fp.exists():
        return
    t0 = time.time()
    store = {s: {r: [] for r in REPS} | {"y": [], "g": []} for s in ("Train", "Test")}
    ret = {c: [0, 0] for c in CLASSES}
    frame_ret = {c: [] for c in CLASSES}
    for split in ("Train", "Test"):
        for c in CLASSES:
            for f in sorted((data / split / c).glob("*.txt")):
                frames = parse_radar_file(f)
                gl, kept, tot = voxelize_file(frames, "legacy")
                gf, _, _ = voxelize_file(frames, "fast")
                ret[c][0] += kept
                ret[c][1] += tot
                nf = np.array([len(frames[k]) for k in sorted(frames)])
                frame_ret[c].append(gl.sum((1, 2, 3)) / nf)
                feats = {"legacy": window_features(grid_descriptors(gl)), "fast": window_features(grid_descriptors(gf)),
                         "pts_xyz": window_features(point_stats(frames, False)), "pts_all": window_features(point_stats(frames, True))}
                nw = len(feats["fast"])
                for r in REPS:
                    store[split][r].append(feats[r])
                store[split]["y"] += [CLASSES.index(c)] * nw
                store[split]["g"] += [f"{c}__{f.stem}"] * nw
            print(f"  {split}/{c} done ({time.time() - t0:.0f} s)", flush=True)
    for s in store:
        for r in REPS:
            store[s][r] = np.concatenate(store[s][r])
        store[s]["y"] = np.array(store[s]["y"])
        store[s]["g"] = np.array(store[s]["g"])
    pickle.dump(store, open(fp, "wb"))
    fr = {c: np.concatenate(v) for c, v in frame_ret.items()}
    allf = np.concatenate(list(fr.values()))
    info = {"points_retained_overall": sum(k for k, _ in ret.values()) / sum(t for _, t in ret.values()),
            "per_class_points_retained": {c: k / t for c, (k, t) in ret.items()},
            "per_frame_loss_mean_sd": {c: [float((1 - v).mean() * 100), float((1 - v).std() * 100)] for c, v in fr.items()},
            "all_frames_loss_mean_sd_median_min_max": [float((1 - allf).mean() * 100), float((1 - allf).std() * 100),
                                                     float(np.median(1 - allf) * 100), float((1 - allf).min() * 100), float((1 - allf).max() * 100)],
            "frames_losing_gt10pct": float(np.mean(1 - allf > 0.10) * 100), "frames_losing_gt25pct": float(np.mean(1 - allf > 0.25) * 100),
            "n_frames": int(len(allf)),
            "n_windows": {s: int(len(store[s]["y"])) for s in store}, "n_features": {r: int(store["Train"][r].shape[1]) for r in REPS}}
    (out / "retention_and_shapes.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def mk(name: str, seed: int, max_iter: int = 100):
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB, RandomForestClassifier as RF
    from sklearn.linear_model import LogisticRegression as LR
    from sklearn.neural_network import MLPClassifier as MLP
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if name == "HGB":
        return HGB(max_iter=max_iter, max_leaf_nodes=15, learning_rate=0.1, early_stopping=False, random_state=seed)
    if name == "RF":
        return RF(n_estimators=150, n_jobs=2, random_state=seed)
    if name == "LR":
        return make_pipeline(StandardScaler(), LR(max_iter=1000, C=1.0))
    if name == "MLP":   # no early stopping: sklearn's would use a leaky random window split
        return make_pipeline(StandardScaler(), MLP((256, 128), max_iter=60, early_stopping=False, random_state=seed))
    raise ValueError(name)


class Log:
    def __init__(self, out: Path):
        self.p = out / "cpu_runs.csv"
        self.rows = pd.read_csv(self.p).to_dict("records") if self.p.exists() else []
        self.done = {(r["stage"], r["model"], r["rep"], str(r["key"])) for r in self.rows}

    def has(self, *k):
        return tuple(map(str, k)) in {tuple(map(str, d)) for d in self.done}

    def add(self, **row):
        self.rows.append(row)
        self.done.add((row["stage"], row["model"], row["rep"], str(row["key"])))
        pd.DataFrame(self.rows).to_csv(self.p, index=False)


def acc_f1(y, p):
    from sklearn.metrics import accuracy_score, f1_score
    return accuracy_score(y, p) * 100, f1_score(y, p, average="macro") * 100


def stage_A(S, log: Log, out: Path):
    tr, te = S["Train"], S["Test"]
    pp = out / "preds_A.pkl"
    preds = pickle.load(open(pp, "rb")) if pp.exists() else {}
    plan = [("HGB", range(10)), ("RF", range(10)), ("MLP", range(10)), ("LR", [0])]
    for m, seeds in plan:
        for s in seeds:
            for r in REPS:
                if log.has("A", m, r, s):
                    continue
                t = time.time()
                clf = mk(m, s).fit(tr[r], tr["y"])
                p = clf.predict(te[r])
                a, f = acc_f1(te["y"], p)
                preds[f"{m}|{r}|{s}"] = p.astype(np.int8)
                pickle.dump(preds, open(pp, "wb"))
                log.add(stage="A", model=m, rep=r, key=s, acc=a, macro_f1=f, fit_s=time.time() - t)
                print(f"A {m} {r} s{s}: {a:.2f}", flush=True)
    if "y" not in preds:
        preds["y"], preds["g"] = te["y"], te["g"]
        pickle.dump(preds, open(pp, "wb"))


def stage_B(S, log: Log):
    from sklearn.model_selection import StratifiedGroupKFold
    X = {r: np.concatenate([S["Train"][r], S["Test"][r]]) for r in REPS}
    y = np.concatenate([S["Train"]["y"], S["Test"]["y"]])
    g = np.concatenate([S["Train"]["g"], S["Test"]["g"]])
    for rep_i in range(5):
        for k, (a_, b_) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=rep_i).split(X["fast"], y, g)):
            for m in ("HGB", "LR"):
                for r in REPS:
                    key = f"{rep_i}-{k}"
                    if log.has("B", m, r, key):
                        continue
                    p = mk(m, rep_i).fit(X[r][a_], y[a_]).predict(X[r][b_])
                    a, f = acc_f1(y[b_], p)
                    log.add(stage="B", model=m, rep=r, key=key, acc=a, macro_f1=f, n_test_rec=len(set(g[b_])))
            print(f"B rep {rep_i} fold {k} done", flush=True)


def stage_C(S, log: Log, out: Path):
    from scipy.stats import spearmanr
    tr, te = S["Train"], S["Test"]
    n = len(tr["y"])
    for s in range(10):
        rs = np.random.RandomState(100 + s)
        # file-level, class-stratified (same rule as the deep-learning split)
        val_files = []
        for c in range(5):
            f = np.unique(tr["g"][tr["y"] == c])
            rs.shuffle(f)
            val_files += list(f[:max(1, int(len(f) * 0.2))])
        file_val = np.isin(tr["g"], val_files)
        win_val = np.zeros(n, bool)
        win_val[np.random.RandomState(100 + s).permutation(n)[:int(n * 0.2)]] = True
        for r in ("fast", "pts_all"):
            for name, vm in (("file", file_val), ("window", win_val)):
                if log.has("C", "HGB", r, f"{name}-{s}"):
                    continue
                clf = mk("HGB", s, max_iter=300).fit(tr[r][~vm], tr["y"][~vm])
                va = np.array([np.mean(p == tr["y"][vm]) for p in clf.staged_predict(tr[r][vm])]) * 100
                ta = np.array([np.mean(p == te["y"]) for p in clf.staged_predict(te[r])]) * 100
                i = int(np.argmax(va))              # first iteration with best validation accuracy
                log.add(stage="C", model="HGB", rep=r, key=f"{name}-{s}", acc=ta[i], val_acc=va[i], sel_iter=i + 1,
                        best_test_any=ta.max(), regret=ta.max() - ta[i], spearman=spearmanr(va, ta).correlation,
                        split=name, seed=s)
                print(f"C {r} {name} s{s}: sel iter {i+1} val {va[i]:.2f} test {ta[i]:.2f}", flush=True)


def stage_D(S, log: Log):
    from sklearn.model_selection import StratifiedKFold
    X = {r: np.concatenate([S["Train"][r], S["Test"][r]]) for r in REPS}
    y = np.concatenate([S["Train"]["y"], S["Test"]["y"]])
    for k, (a_, b_) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(X["fast"], y)):
        for r in REPS:
            if log.has("D", "HGB", r, k):
                continue
            p = mk("HGB", 0).fit(X[r][a_], y[a_]).predict(X[r][b_])
            a, f = acc_f1(y[b_], p)
            log.add(stage="D", model="HGB", rep=r, key=k, acc=a, macro_f1=f)
        print(f"D fold {k} done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "Data")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "revision_cpu")
    ap.add_argument("--stage", default="all", help="feats, A, B, C, D or all (comma list ok)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    st = ["feats", "A", "C", "B", "D"] if args.stage == "all" else args.stage.split(",")
    if "feats" in st:
        stage_feats(args.data, args.out)
    S = pickle.load(open(args.out / "features.pkl", "rb"))
    log = Log(args.out)
    for s in st:
        t = time.time()
        if s == "A":
            stage_A(S, log, args.out)
        elif s == "B":
            stage_B(S, log)
        elif s == "C":
            stage_C(S, log, args.out)
        elif s == "D":
            stage_D(S, log)
        if s != "feats":
            print(f"stage {s} finished in {(time.time() - t) / 60:.1f} min", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
