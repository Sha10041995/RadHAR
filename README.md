# Auditing the RadHAR mmWave radar HAR benchmark

Code and results for the paper **"Auditing the RadHAR mmWave radar benchmark: a voxelization defect, discarded Doppler information, and recording-level evaluation."**

The repository re-implements the [RadHAR / MMActivity](https://github.com/nesl/RadHAR) processing chain and audits it stage by stage. Each finding is backed by a controlled, paired and repeated experiment.

## Main findings

| Finding | Evidence |
|---|---|
| The reference voxelizer has an **off-by-one binning defect**. Every detection is written one cell too high on all three axes, and every detection in the top bin of any axis is discarded. | Over all 167,632 frames it discards **39.3 ± 11.9 %** of detections per frame, from 33.5 % (jumping jacks) to 44.0 % (walking). A vectorized emulation is bit-exact with the original loop on 400/400 random frames. |
| The defect **lowers** accuracy. It does not inflate it. | Corrected − legacy voxels on the official split: +2.8 (HGB), +3.0 (RF, 10 seeds), +1.6 (MLP, 10 seeds) and +2.6 points (LR). For a CNN+BiLSTM the gain is **+2.0 points**, better in 9 of 10 paired seeds (p = 0.011). |
| Voxel occupancy **discards Doppler**. | Simple per-frame point statistics that keep Doppler and intensity beat corrected voxels by **+10.5 points** under recording-level CV (25/25 folds). On the official split they reach 97.25 % with gradient boosting. |
| **Evaluation protocol** dominates the reported numbers. | Window-level CV gives 99.9 %. Recording-level CV over all 200 recordings gives 78–89 %, with fold accuracies ranging from 64 % to 98 %. |
| **Early stopping** on a few validation recordings makes deep-model comparisons unreliable. | With early stopping, CNN+BiLSTM varies by SD 10.8 points across seeds. With a fixed 30-epoch cosine schedule the SD drops to 2.2 points, and the test accuracy changes by 0.9 points between epochs instead of 10.1. |

## Repository structure

```
.
├── src/
│   ├── build_voxel_dataset.py        # raw .txt -> occupancy voxels (corrected "fast" / verbatim "legacy" loop)
│   ├── build_voxel_dataset_multi.py  # occupancy + velocity + intensity voxels
│   ├── merge_class_npz.py            # per-class arrays -> one memory-mapped dataset
│   ├── train_baseline_lstm.py        # flattened BiLSTM baseline
│   ├── train_cnn_sequence.py         # CNN+BiLSTM and CNN+Transformer
│   ├── evaluate.py, metrics_report.py, run_seeds.py, voxel_defect_experiment.py
│   └── revision/                     # the audit experiments
│       ├── build_legacy_dataset.py   # bit-exact vectorized emulation of the original voxelizer (with --verify)
│       ├── run_revision.py           # resumable GPU queue: legacy vs corrected, validation split, architectures
│       ├── analyze_revision.py       # paired t / Wilcoxon, McNemar, recording-level bootstrap, Brown-Forsythe
│       ├── cpu_experiments.py        # lightweight learners: official split, grouped CV, selection, leaky CV
│       ├── cpu_analyze.py            # statistics for the CPU experiments (incl. Nadeau-Bengio corrected t-test)
│       └── make_figures_cpu.py, make_fig_e2.py, make_fig_e1_deep.py
├── results/
│   ├── summary/                      # run tables (CSV) and analysis reports (Markdown)
│   └── raw_runs.zip                  # per-run test predictions, per-epoch curves and logs
├── run_gpu_revision.bat              # Windows: build legacy datasets + run the GPU queue
├── run_gpu_revision_v2.bat
├── requirements.txt
└── LICENSE
```

The files at the repository root are an earlier flat upload of the same scripts and results. The maintained versions are in `src/` and `results/`.

Large artifacts are not tracked: the raw data, the voxelized `.npy` datasets (about 28 GB each) and the checkpoints. The commands below regenerate them.

## Setup

Tested with Python 3.11, PyTorch 2.6 (CUDA 12.4) on an NVIDIA RTX 3060 Laptop GPU.

```bash
conda create -n radhar2 python=3.11 -y
conda activate radhar2
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Data

The dataset is not redistributed here. Download the raw RadHAR / MMActivity point clouds from <https://github.com/nesl/RadHAR> and place them as:

```
Data/Train/{boxing,jack,jump,squats,walk}/*.txt
Data/Test/{boxing,jack,jump,squats,walk}/*.txt
```

Please cite Singh et al. (2019) if you use the data.

## Reproducing the audit

Run all commands from the repository root.

**1. Voxel datasets** (corrected and legacy):

```bash
python src/build_voxel_dataset.py --data-dir Data/Train --out-dir extracted/train --mode fast --workers 6
python src/build_voxel_dataset.py --data-dir Data/Test  --out-dir extracted/test  --mode fast --workers 6
python src/merge_class_npz.py --dir extracted/train --classes boxing jack jump squats walk
python src/merge_class_npz.py --dir extracted/test  --classes boxing jack jump squats walk
python src/revision/build_legacy_dataset.py --split Train --verify 200 --workers 6   # prints "200/200 frames bit-exact"
python src/revision/build_legacy_dataset.py --split Test  --verify 200 --workers 6
```

**2. Lightweight (CPU) experiments.** These take about 1 hour on 2 cores.

```bash
python src/revision/cpu_experiments.py --stage all
python src/revision/cpu_analyze.py
```

**3. Deep-learning experiments (GPU).** Each run takes about 25 minutes, and the queue resumes if interrupted.

```bash
python src/revision/run_revision.py --dry-run --tier all
python src/revision/run_revision.py --tier 2          # 40 runs: CNN+BiLSTM legacy/corrected, CNN+Transformer, flattened BiLSTM; seeds 0-9
python src/revision/analyze_revision.py --res results/revision_v3
```

`run_revision.py` uses the fixed schedule: 30 epochs, cosine learning-rate decay, and evaluation of the final model. `--no-cosine --patience 8` reproduces the original early-stopping recipe. The validation-split comparison (file-level vs window-level, early stopping) is `--tier 3`.

**4. Figures:** `src/revision/make_figures_cpu.py`, `make_fig_e2.py`, `make_fig_e1_deep.py`.

## Results

- `results/summary/cpu_analysis.md` covers the defect statistics, the official split, recording-level CV, the validation-split experiment and leaky CV.
- `results/summary/deep_v1_early_stopping_analysis.md` covers the deep models with the original early-stopping recipe and the file-level vs window-level validation comparison.
- `results/summary/deep_v3_cosine_analysis.md` covers the deep models with the fixed cosine schedule.
- `results/raw_runs.zip` holds every run's test predictions (for McNemar and the recording-level bootstrap), its per-epoch curves and its logs.

## Limitations

RadHAR contains two participants, so all estimates describe within-subject generalization across recordings, not cross-subject generalization.

## License

MIT, see `LICENSE`.
