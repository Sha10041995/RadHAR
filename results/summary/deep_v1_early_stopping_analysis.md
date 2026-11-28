# DSP revision -- analysis of deep-learning runs

Runs found: 50. All accuracies in %, official RadHAR Test set (3565 windows, 58 recordings).

## Summary per condition

test acc = checkpoint selected on validation; last-5 = mean test accuracy over the last 5 of 30 epochs (no selection)

| condition | n | final-epoch test acc | last-5 test acc | selected-ckpt test acc | macro-F1 | val acc | range | best epoch |
|---|---|---|---|---|---|---|---|---|
| CNN+BiLSTM, corrected, file split | 10 | 77.24 ± 10.84 | 77.24 ± 10.84 | 77.24 ± 10.84 | 76.66 | 67.34 | 57.6–87.4 | 15.8 |
| CNN+BiLSTM, legacy voxels, file split | 10 | 74.46 ± 13.17 | 74.46 ± 13.17 | 74.46 ± 13.17 | 74.17 | 63.93 | 44.2–89.1 | 14.1 |
| CNN+BiLSTM, corrected, window split (leaky) | 10 | 88.04 ± 2.12 | 88.04 ± 2.12 | 88.04 ± 2.12 | 88.23 | 99.21 | 84.9–90.6 | 23.2 |
| Flattened BiLSTM, corrected, file split | 10 | 79.17 ± 3.50 | 79.17 ± 3.50 | 79.17 ± 3.50 | 78.97 | 56.56 | 73.9–83.5 | 8.4 |
| CNN+Transformer, corrected, file split | 10 | 78.20 ± 7.24 | 78.20 ± 7.24 | 78.20 ± 7.24 | 77.69 | 64.91 | 64.0–85.8 | 10.3 |

## E1 -- legacy vs corrected voxelization (identical model, split and seeds)


Checkpoint selected on validation accuracy:
Per-seed difference corrected − legacy (pp): [42.83, 6.51, -11.08, -3.14, 19.97, -27.43, -3.39, -16.69, 15.76, 4.43] (seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
Mean difference +2.78 pp (SD 20.12), 95% CI [-11.61, +17.17]; paired t p = 0.67; Wilcoxon p = 0.77; corrected better in 5/10 seeds.

| seed | legacy | corrected | only-legacy-correct | only-corrected-correct | McNemar p |
|---|---|---|---|---|---|
| 0 | 44.15 | 86.98 | 106 | 1633 | 0.0e+00 |
| 1 | 76.33 | 82.83 | 182 | 414 | 9.1e-22 |
| 2 | 79.58 | 68.50 | 698 | 303 | 1.6e-36 |
| 3 | 87.35 | 84.21 | 261 | 149 | 3.5e-08 |
| 4 | 67.41 | 87.38 | 108 | 820 | 3.7e-136 |
| 5 | 89.09 | 61.65 | 1013 | 35 | 1.9e-250 |
| 6 | 81.09 | 77.70 | 362 | 241 | 9.5e-07 |
| 7 | 74.25 | 57.56 | 922 | 327 | 6.0e-66 |
| 8 | 64.54 | 80.31 | 258 | 820 | 1.1e-68 |
| 9 | 80.84 | 85.27 | 225 | 383 | 1.5e-10 |

Seed-averaged per-window correctness (selected checkpoint), recording-level bootstrap (5000×, 58 recordings): difference +2.78 pp, 95% CI [-0.55, +6.52].

## E2 -- leaky per-window vs file-level validation split (checkpoint selection)

Test accuracy of the selected checkpoint, file − window split (pp): [-0.76, -7.57, -18.91, -5.75, 2.36, -23.25, -11.28, -31.47, -10.32, -1.01]
Mean -10.80 pp, 95% CI [-18.54, -3.05]; paired t p = 0.012; Wilcoxon p = 0.0098; file split better in 1/10 seeds.

| split | val acc | test acc | val − test gap | best epoch | regret (best-any-epoch − selected) | Spearman(val, test) over epochs |
|---|---|---|---|---|---|---|
| window | 99.21 ± 0.41 | 88.04 ± 2.12 | +11.18 | 23.2 | 1.69 ± 1.69 | 0.93 |
| file | 67.34 ± 12.56 | 77.24 ± 10.84 | -9.90 | 15.8 | 7.12 ± 9.51 | 0.69 |

Paired regret difference (window − file): Wilcoxon p = 0.19.

## E3 -- architectures (equal seeds, corrected voxels, file split)

- [selected ckpt] CNN+BiLSTM, corrected, file split − Flattened BiLSTM, corrected, file split: -1.93 pp, 95% CI [-9.46, +5.60], paired t p = 0.58, Wilcoxon p = 0.85 (n = 10).
- [selected ckpt] CNN+BiLSTM, corrected, file split − CNN+Transformer, corrected, file split: -0.96 pp, 95% CI [-10.42, +8.51], paired t p = 0.82, Wilcoxon p = 1 (n = 10).
- [selected ckpt] CNN+Transformer, corrected, file split − Flattened BiLSTM, corrected, file split: -0.97 pp, 95% CI [-6.35, +4.41], paired t p = 0.69, Wilcoxon p = 0.7 (n = 10).
- Spread: CNN+BiLSTM SD 10.84 (n=10) vs CNN+Transformer SD 7.24 (n=10); Brown-Forsythe p = 0.5.
