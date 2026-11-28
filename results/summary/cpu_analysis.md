# CPU experiments -- analysis

## Defect at the sensor-data level (all frames)

167632 frames: points discarded per frame 39.3 ± 11.9 % (median 37.9, range 6.2–87.0); 99.9 % of frames lose >10 %, 88.8 % lose >25 %. Overall 39.6 % of all detections are discarded.

| class | loss per frame (mean ± SD, %) |
|---|---|
| boxing | 38.7 ± 11.0 |
| jack | 33.5 ± 8.2 |
| jump | 41.9 ± 12.5 |
| squats | 37.4 ± 11.9 |
| walk | 44.0 ± 12.3 |

## A -- official Train/Test split

| model | legacy voxels | corrected voxels | point stats (geometry) | point stats (+Doppler, intensity) |
|---|---|---|---|---|
| HGB | 92.65 (deterministic) | 95.43 ± 0.00 (n=10) | 91.70 (deterministic) | 97.25 (deterministic) |
| RF | 89.80 ± 0.45 (n=10) | 92.76 ± 0.24 (n=10) | 90.85 ± 0.28 (n=10) | 96.58 ± 0.35 (n=10) |
| MLP | 93.39 ± 0.29 (n=10) | 94.93 ± 0.29 (n=10) | 93.16 ± 0.34 (n=10) | 95.77 ± 0.58 (n=10) |
| LR | 91.61 (n=1) | 94.22 (n=1) | 90.41 (n=1) | 96.75 (n=1) |

**corrected voxels − legacy voxels**
- HGB: +2.78 pp (95% CI +2.78 to +2.78), better in 10/10 seeds, paired t p = n/a, Wilcoxon p = 0.002; recording-level bootstrap CI [+1.12, +4.73]; McNemar seed 0: 45 vs 144, p = 2.8e-13.
- RF: +2.96 pp (95% CI +2.50 to +3.42), better in 10/10 seeds, paired t p = 1.5e-07, Wilcoxon p = 0.002; recording-level bootstrap CI [+0.85, +5.59]; McNemar seed 0: 58 vs 140, p = 5.2e-09.
- MLP: +1.55 pp (95% CI +1.28 to +1.81), better in 10/10 seeds, paired t p = 3.2e-07, Wilcoxon p = 0.002; recording-level bootstrap CI [-0.28, +3.57]; McNemar seed 0: 69 vs 114, p = 0.0011.

**point stats (+Doppler, intensity) − corrected voxels**
- HGB: +1.82 pp (95% CI +1.82 to +1.82), better in 10/10 seeds, paired t p = n/a, Wilcoxon p = 0.002; recording-level bootstrap CI [-1.07, +5.30]; McNemar seed 0: 78 vs 143, p = 1.5e-05.
- RF: +3.81 pp (95% CI +3.57 to +4.06), better in 10/10 seeds, paired t p = 6.3e-11, Wilcoxon p = 0.002; recording-level bootstrap CI [+0.94, +6.89]; McNemar seed 0: 73 vs 205, p = 1.1e-15.
- MLP: +0.84 pp (95% CI +0.33 to +1.34), better in 9/10 seeds, paired t p = 0.0045, Wilcoxon p = 0.014; recording-level bootstrap CI [-0.89, +2.49]; McNemar seed 0: 98 vs 134, p = 0.021.

**point stats (+Doppler, intensity) − point stats (geometry)**
- HGB (deterministic, identical across seeds): +5.55 pp; recording-level bootstrap CI [+2.60, +9.10]; McNemar seed 0: 45 vs 243, p = 5.1e-34.
- RF: +5.73 pp (95% CI +5.33 to +6.12), better in 10/10 seeds, paired t p = 1.1e-10, Wilcoxon p = 0.002; recording-level bootstrap CI [+3.10, +8.55]; McNemar seed 0: 58 vs 245, p = 1.7e-28.
- MLP: +2.61 pp (95% CI +2.03 to +3.20), better in 10/10 seeds, paired t p = 3.1e-06, Wilcoxon p = 0.002; recording-level bootstrap CI [+1.10, +4.20]; McNemar seed 0: 75 vs 149, p = 8.6e-07.

**corrected voxels − point stats (geometry)**
- HGB: +3.73 pp (95% CI +3.73 to +3.73), better in 10/10 seeds, paired t p = n/a, Wilcoxon p = 0.002; recording-level bootstrap CI [+1.21, +6.52]; McNemar seed 0: 55 vs 188, p = 3.3e-18.
- RF: +1.91 pp (95% CI +1.65 to +2.17), better in 10/10 seeds, paired t p = 4.9e-08, Wilcoxon p = 0.002; recording-level bootstrap CI [+0.48, +3.48]; McNemar seed 0: 93 vs 148, p = 4.8e-04.
- MLP: +1.78 pp (95% CI +1.46 to +2.09), better in 10/10 seeds, paired t p = 4.4e-07, Wilcoxon p = 0.002; recording-level bootstrap CI [+0.40, +3.28]; McNemar seed 0: 81 vs 119, p = 0.0087.

## B -- grouped 5-fold CV over all 200 recordings, repeated 5× (25 folds)

| model | representation | mean ± SD over folds | SD of repetition means | min–max fold |
|---|---|---|---|---|
| HGB | legacy voxels | 77.52 ± 7.49 (n=25) | 0.55 | 64.4–90.1 |
| HGB | corrected voxels | 78.54 ± 7.50 (n=25) | 0.38 | 64.8–91.8 |
| HGB | point stats (geometry) | 77.73 ± 7.66 (n=25) | 0.41 | 65.4–91.3 |
| HGB | point stats (+Doppler, intensity) | 89.08 ± 6.11 (n=25) | 0.85 | 78.1–98.1 |
| LR | legacy voxels | 78.26 ± 6.49 (n=25) | 0.39 | 65.4–90.3 |
| LR | corrected voxels | 80.95 ± 7.21 (n=25) | 0.75 | 70.9–93.8 |
| LR | point stats (geometry) | 77.60 ± 8.17 (n=25) | 0.19 | 63.7–91.0 |
| LR | point stats (+Doppler, intensity) | 87.16 ± 8.07 (n=25) | 0.39 | 75.1–97.3 |

- HGB, corrected voxels − legacy voxels: +1.02 pp, better in 21/25 folds, corrected resampled t-test (Nadeau–Bengio) p = 0.2.
- LR, corrected voxels − legacy voxels: +2.69 pp, better in 22/25 folds, corrected resampled t-test (Nadeau–Bengio) p = 0.055.
- HGB, point stats (+Doppler, intensity) − corrected voxels: +10.54 pp, better in 25/25 folds, corrected resampled t-test (Nadeau–Bengio) p = 0.014.
- LR, point stats (+Doppler, intensity) − corrected voxels: +6.21 pp, better in 25/25 folds, corrected resampled t-test (Nadeau–Bengio) p = 0.016.

## C -- iteration count selected on a file-level vs per-window (leaky) validation split (HGB, max 300 iterations)

| representation | split | val acc at selection | test acc at selection | selected iteration | regret | Spearman(val, test) |
|---|---|---|---|---|---|---|
| corrected voxels | file | 69.60 ± 13.76 | 91.39 ± 2.31 | 168 (55.0–291.0) | 0.30 | 0.62 |
| corrected voxels | window | 99.98 ± 0.03 | 95.05 ± 0.58 | 105 (58.0–290.0) | 0.74 | 0.74 |
| corrected voxels | file − window | | -3.66 (CI -5.14 to -2.19); t p=3.3e-04, W p=0.002 | | | |
| point stats (+Doppler, intensity) | file | 84.42 ± 9.99 | 94.73 ± 1.50 | 234 (163.0–290.0) | 0.08 | 0.72 |
| point stats (+Doppler, intensity) | window | 99.91 ± 0.11 | 97.20 ± 0.22 | 101 (58.0–175.0) | 0.33 | 0.74 |
| point stats (+Doppler, intensity) | file − window | | -2.47 (CI -3.58 to -1.36); t p=7.0e-04, W p=0.002 | | | |

## D -- random per-window 5-fold CV (leaky)

- HGB, legacy voxels: 99.93 ± 0.04
- HGB, corrected voxels: 99.94 ± 0.03
- HGB, point stats (geometry): 99.47 ± 0.17
- HGB, point stats (+Doppler, intensity): 99.80 ± 0.16
