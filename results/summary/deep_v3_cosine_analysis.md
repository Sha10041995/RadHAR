# DSP revision -- analysis of deep-learning runs

Runs found: 40. All accuracies in %, official RadHAR Test set (3565 windows, 58 recordings).

## Summary per condition

test acc = checkpoint selected on validation; last-5 = mean test accuracy over the last 5 of 30 epochs (no selection)

| condition | n | final-epoch test acc | last-5 test acc | selected-ckpt test acc | macro-F1 | val acc | range | best epoch |
|---|---|---|---|---|---|---|---|---|
| CNN+BiLSTM, corrected, file split | 10 | 86.15 ± 2.18 | 86.13 ± 2.11 | 84.69 ± 2.53 | 84.61 | 70.31 | 79.8–88.8 | 19.5 |
| CNN+BiLSTM, legacy voxels, file split | 10 | 84.12 ± 3.15 | 84.18 ± 3.11 | 82.73 ± 2.96 | 82.58 | 65.23 | 78.0–87.5 | 20.2 |
| Flattened BiLSTM, corrected, file split | 10 | 79.88 ± 4.26 | 79.92 ± 4.24 | 79.79 ± 3.24 | 79.43 | 57.49 | 73.9–83.3 | 12.2 |
| CNN+Transformer, corrected, file split | 10 | 84.86 ± 2.80 | 84.55 ± 2.58 | 79.71 ± 9.21 | 78.99 | 66.21 | 54.9–89.1 | 16.2 |

## E1 -- legacy vs corrected voxelization (identical model, split and seeds)

- last-5-epoch mean (no selection): corrected − legacy +1.94 pp, 95% CI [+0.59, +3.30], better in 9/10 seeds, paired t p = 0.01, Wilcoxon p = 0.014; per seed [0.78, 2.34, 2.84, -0.95, 2.52, 1.12, 3.85, 0.49, 0.8, 5.64]
- final epoch (no selection): corrected − legacy +2.03 pp, 95% CI [+0.59, +3.47], better in 9/10 seeds, paired t p = 0.011, Wilcoxon p = 0.02; per seed [0.93, 2.08, 3.48, -1.07, 2.78, 0.81, 3.7, 0.95, 0.65, 5.98]

Checkpoint selected on validation accuracy:
Per-seed difference corrected − legacy (pp): [10.74, -1.51, -2.69, -1.66, 3.84, 1.96, 3.98, 0.95, -1.32, 5.36] (seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
Mean difference +1.97 pp (SD 4.15), 95% CI [-1.00, +4.93]; paired t p = 0.17; Wilcoxon p = 0.23; corrected better in 6/10 seeds.

| seed | legacy | corrected | only-legacy-correct | only-corrected-correct | McNemar p |
|---|---|---|---|---|---|
| 0 | 78.01 | 88.75 | 139 | 522 | 4.8e-53 |
| 1 | 81.35 | 79.83 | 372 | 318 | 0.044 |
| 2 | 86.59 | 83.90 | 362 | 266 | 1.5e-04 |
| 3 | 87.46 | 85.81 | 188 | 129 | 0.0011 |
| 4 | 83.31 | 87.15 | 139 | 276 | 1.6e-11 |
| 5 | 82.30 | 84.26 | 161 | 231 | 4.8e-04 |
| 6 | 80.65 | 84.63 | 192 | 334 | 6.2e-10 |
| 7 | 84.68 | 85.64 | 217 | 251 | 0.13 |
| 8 | 83.11 | 81.80 | 343 | 296 | 0.069 |
| 9 | 79.80 | 85.16 | 173 | 364 | 1.2e-16 |

Seed-averaged per-window correctness (selected checkpoint), recording-level bootstrap (5000×, 58 recordings): difference +1.97 pp, 95% CI [-1.03, +4.47].
Same for the final-epoch models: difference +2.03 pp, 95% CI [-0.79, +4.34].

## E2 -- leaky per-window vs file-level validation split (checkpoint selection)

(not enough paired runs yet)

## E3 -- architectures (equal seeds, corrected voxels, file split)

- [final epoch] CNN+BiLSTM, corrected, file split − Flattened BiLSTM, corrected, file split: +6.26 pp, 95% CI [+4.17, +8.35], paired t p = 8.1e-05, Wilcoxon p = 0.002 (n = 10).
- [final epoch] CNN+BiLSTM, corrected, file split − CNN+Transformer, corrected, file split: +1.28 pp, 95% CI [+0.22, +2.34], paired t p = 0.023, Wilcoxon p = 0.027 (n = 10).
- [final epoch] CNN+Transformer, corrected, file split − Flattened BiLSTM, corrected, file split: +4.98 pp, 95% CI [+3.10, +6.86], paired t p = 2.0e-04, Wilcoxon p = 0.002 (n = 10).
- [last-5] CNN+BiLSTM, corrected, file split − Flattened BiLSTM, corrected, file split: +6.20 pp, 95% CI [+4.15, +8.26], paired t p = 7.7e-05, Wilcoxon p = 0.002 (n = 10).
- [last-5] CNN+BiLSTM, corrected, file split − CNN+Transformer, corrected, file split: +1.58 pp, 95% CI [+0.66, +2.49], paired t p = 0.0036, Wilcoxon p = 0.0059 (n = 10).
- [last-5] CNN+Transformer, corrected, file split − Flattened BiLSTM, corrected, file split: +4.63 pp, 95% CI [+2.70, +6.55], paired t p = 4.1e-04, Wilcoxon p = 0.002 (n = 10).
- [selected ckpt] CNN+BiLSTM, corrected, file split − Flattened BiLSTM, corrected, file split: +4.91 pp, 95% CI [+2.87, +6.94], paired t p = 4.1e-04, Wilcoxon p = 0.002 (n = 10).
- [selected ckpt] CNN+BiLSTM, corrected, file split − CNN+Transformer, corrected, file split: +4.98 pp, 95% CI [-2.61, +12.57], paired t p = 0.17, Wilcoxon p = 0.049 (n = 10).
- [selected ckpt] CNN+Transformer, corrected, file split − Flattened BiLSTM, corrected, file split: -0.07 pp, 95% CI [-7.31, +7.16], paired t p = 0.98, Wilcoxon p = 0.28 (n = 10).
- Spread: CNN+BiLSTM SD 2.18 (n=10) vs CNN+Transformer SD 2.80 (n=10); Brown-Forsythe p = 0.49.
