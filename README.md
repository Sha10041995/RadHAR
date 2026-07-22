[README.md](https://github.com/user-attachments/files/30280423/README.md)
# Leakage-Safe Re-Evaluation of RadHAR (mmWave Radar HAR)

Code for the paper **"A Comparative Study of Deep Learning Architectures for
mmWave Radar-Based Human Activity Recognition: Reproducing and Extending RadHAR
with Leakage-Safe Evaluation."**

This repository reproduces and extends the [RadHAR / MMActivity](https://github.com/nesl/RadHAR)
benchmark under a corrected voxelization routine and a **leakage-safe, file-level
evaluation protocol**, and reports results as **mean ± standard deviation over
multiple random seeds**.

## Key points

- **Voxelization fix.** The original voxelizer drops 15–45% of points per frame
  due to a floating-point boundary error; we provide a corrected, vectorized
  `numpy.histogramdd`-based implementation (a `legacy` mode reproduces the
  original behavior for comparison).
- **Leakage-safe split.** Sliding windows overlap by up to 83%; a random
  per-window split leaks information and inflates validation accuracy above 98%.
  We split by **source recording file**, stratified per class.
- **Multi-seed reporting.** Single-run accuracies on this benchmark are unstable
  (≈10-point spread across seeds even with the split fixed), so all comparisons
  are reported as mean ± std.

## Repository structure

```
.
├── src/
│   ├── build_voxel_dataset.py        # raw .txt point clouds -> occupancy voxels (fast/legacy)
│   ├── build_voxel_dataset_multi.py  # occupancy + velocity + intensity voxels
│   ├── merge_class_npz.py            # merge per-class arrays into a memmapped dataset
│   ├── train_baseline_lstm.py        # flattened Bi-directional LSTM baseline
│   ├── train_cnn_sequence.py         # CNN+BiLSTM and CNN+Transformer
│   ├── evaluate.py                   # confusion matrix + per-class precision/recall/F1
│   └── run_seeds.py                  # multi-seed training -> mean ± std
├── results/                          # confusion matrices, per-class CSVs, seed summaries
├── requirements.txt
├── LICENSE
└── README.md
```

Large artifacts (raw data, voxelized `.npy` files, and model checkpoints) are
**not** tracked; see below for how to regenerate them.

## Setup

Tested with Python 3.11, PyTorch 2.6 (CUDA 12.4) on an NVIDIA RTX 3060.

```bash
conda create -n radhar2 python=3.11 -y
conda activate radhar2

# Install PyTorch with the CUDA build matching your machine (see pytorch.org):
pip install torch --index-url https://download.pytorch.org/whl/cu124

# Remaining dependencies:
pip install -r requirements.txt
```

## Data

This repository does **not** redistribute the dataset. Download the raw RadHAR /
MMActivity point clouds from the original release
(<https://github.com/nesl/RadHAR>) and place them as:

```
Data/
├── Train/{boxing,jack,jump,squats,walk}/*.txt
└── Test/{boxing,jack,jump,squats,walk}/*.txt
```

> The RadHAR dataset was collected by Singh et al. (2019) from two participants
> using a TI IWR1443BOOST radar. Please cite their work if you use the data.

## Reproducing the results

Run the commands below from the `src/` directory.

**1. Build voxel datasets**

```bash
# Occupancy-only
python build_voxel_dataset.py --data-dir ../Data/Train --out-dir ../extracted/train --mode fast --workers 3
python build_voxel_dataset.py --data-dir ../Data/Test  --out-dir ../extracted/test  --mode fast --workers 3

# Multi-channel (occupancy + velocity + intensity)
python build_voxel_dataset_multi.py --data-dir ../Data/Train --out-dir ../extracted/train_multi --workers 3
python build_voxel_dataset_multi.py --data-dir ../Data/Test  --out-dir ../extracted/test_multi  --workers 3
```

**2. Merge per-class arrays**

```bash
python merge_class_npz.py --dir ../extracted/train --classes boxing jack jump squats walk
python merge_class_npz.py --dir ../extracted/test  --classes boxing jack jump squats walk
python merge_class_npz.py --dir ../extracted/train_multi --classes boxing jack jump squats walk
python merge_class_npz.py --dir ../extracted/test_multi  --classes boxing jack jump squats walk
```

**3. Train**

```bash
python train_baseline_lstm.py --train-dir ../extracted/train --test-dir ../extracted/test --epochs 30 --batch-size 16 --workers 4
python train_cnn_sequence.py  --model cnn_lstm        --train-dir ../extracted/train --test-dir ../extracted/test
python train_cnn_sequence.py  --model cnn_transformer --train-dir ../extracted/train --test-dir ../extracted/test
python train_cnn_sequence.py  --model cnn_lstm        --train-dir ../extracted/train_multi --test-dir ../extracted/test_multi --checkpoint ../checkpoints/cnn_lstm_multi_best.pt
```

**4. Evaluate (confusion matrix + per-class metrics)**

```bash
python evaluate.py --model cnn_lstm        --test-dir ../extracted/test       --checkpoint ../checkpoints/cnn_lstm_best.pt
python evaluate.py --model cnn_transformer --test-dir ../extracted/test       --checkpoint ../checkpoints/cnn_transformer_best.pt
python evaluate.py --model cnn_lstm        --test-dir ../extracted/test_multi --checkpoint ../checkpoints/cnn_lstm_multi_best.pt --tag cnn_lstm_multi
```

**5. Multi-seed (mean ± std)**

```bash
python run_seeds.py --model cnn_lstm        --train-dir ../extracted/train --test-dir ../extracted/test --seeds 0 1 2 3 4 --fixed-split
python run_seeds.py --model cnn_transformer --train-dir ../extracted/train --test-dir ../extracted/test --seeds 0 1 2 --fixed-split
python run_seeds.py --model cnn_lstm        --train-dir ../extracted/train_multi --test-dir ../extracted/test_multi --seeds 0 1 2 --fixed-split --tag cnn_lstm_multi
```

## Results (test set, leakage-safe split)

| Model | Voxel | Test acc. (mean ± std) | Seeds |
|---|---|---|---|
| Bi-directional LSTM | Occupancy (flattened) | 79.6 (1 run) | 1 |
| CNN + BiLSTM | Occupancy | 85.1 ± 3.6 | 5 |
| CNN + Transformer | Occupancy | 82.8 ± 4.4 | 3 |
| CNN + BiLSTM | Occ. + Vel. + Int. | 82.1 ± 2.6 | 3 |

Best single CNN+BiLSTM run: 90.0%.

## Citation

If you use this code, please cite the paper (BibTeX to be updated on publication):

```bibtex
@article{abdukarimov2026radhar,
  title   = {A Comparative Study of Deep Learning Architectures for mmWave Radar-Based
             Human Activity Recognition: Reproducing and Extending RadHAR with
             Leakage-Safe Evaluation},
  author  = {Abdukarimov, Sherali and Gaibnazarov, Bobur and Urokov, Azimjon and
             Makhmudov, Makhmud and Kurbonov, Shakhzod and Alimova, Zulfiya and
             Yarmuhamedov, Alisher},
  journal = {(under review)},
  year    = {2026}
}
```

Please also cite the original RadHAR dataset:

```bibtex
@inproceedings{singh2019radhar,
  title     = {RadHAR: Human Activity Recognition from Point Clouds Generated
               through a Millimeter-wave Radar},
  author    = {Singh, Akash Deep and Sandha, Sandeep Singh and Garcia, Luis and
               Srivastava, Mani},
  booktitle = {Proceedings of the 3rd ACM Workshop on Millimeter-wave Networks
               and Sensing Systems (mmNets)},
  pages     = {51--56},
  year      = {2019}
}
```

## License

Code is released under the MIT License (see `LICENSE`). The RadHAR dataset is the
property of its original authors and is subject to their terms.
