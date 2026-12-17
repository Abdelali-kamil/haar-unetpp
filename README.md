# Haar U-Net++: 3D Wavelet Network for Brain Tumour Segmentation

Code and per-case results for the paper

> **Haar U-Net++: A 3D Wavelet Network for Brain Tumour Segmentation on BraTS 2021 and an Independent Glioblastoma Cohort**
> Kamil Abdelali, Ruiquan Ge, Hui Jin. Hangzhou Dianzi University.

The network is a five-level 3D U-Net++ in which every encoder downsampling step is an all-band 3D Haar discrete wavelet
transform (DWT). It is compared with eight published methods retrained on the same 1,000 BraTS 2021 cases. It is
evaluated on a 125-case internal BraTS 2021 test set, also used during model development, and on an independent cohort of 363 glioblastomas (OpenNeuro ds007045).
A matched-control ablation compares the Haar DWT with lossless space-to-depth and with max-pooling plus a learned
projection, each trained several times.

## What is included

| Folder | Contents |
|---|---|
| `brats_gbm/` | network (`model.py`), data loading and augmentation (`data/`), sliding-window inference with 8-flip TTA, post-processing, Dice/HD95 metrics and post-processing selection (`eval/`), data paths (`paths.py`) |
| `scripts/` | training (`train_brats.py`, `train_swa.py`), inference (`evaluate_brats.py`, `predict_external.py`, `predict_external_fivefold.py`), post-processing selection and scoring, Grad-CAM, efficiency, statistics (`reproduce_results.py`), figures, external-cohort download/staging/overlap screen (`data/`) |
| `configs/` | the exact commands of every experiment (single network, five-fold model, ablation, recipe comparison) |
| `splits/` | fixed case lists: BraTS 2021 train/validation/test (1,000/126/125), the five folds, and the 363 ds007045 cases |
| `results/` | per-case Dice and HD95 of every method on both test sets, ablation runs, sensitivity inputs, selected post-processing settings |
| `baselines/` | how the eight compared methods were trained, with our patches against the official code |
| `tests/` | unit tests and a test that every table value of the paper is reproduced from `results/` |
| `third_party/ranger/` | Ranger optimiser (Apache-2.0) used by the training recipe |

Not included: imaging data (obtain from the original sources below) and trained model weights.

## Installation

```bash
git clone https://github.com/Abdelali-kamil/haar-unetpp.git && cd haar-unetpp
conda create -n haar-unetpp python=3.10 -y && conda activate haar-unetpp
pip install torch                        # choose the build for your CUDA version (https://pytorch.org)
pip install -r requirements.txt
```

## Reproduce the paper's tables and statistics (CPU, no data needed)

```bash
python scripts/reproduce_results.py      # Tables 1-3, significance tests, intervals, sensitivity analyses
pytest tests/                            # checks every table value against the paper
python scripts/figures/fig3_ablation_runs.py outputs/fig3.pdf
python scripts/figures/fig4_boxplots.py outputs/fig4.pdf
python scripts/efficiency.py             # 33.96 M parameters, ~2,486 GFLOPs per 128^3 forward pass
```

Statistics: 95% percentile bootstrap intervals over patients; paired mean differences with a two-sided Wilcoxon signed-rank
test and Holm adjustment. A difference is called significant when its paired bootstrap interval for the mean excludes zero
and the (adjusted) Wilcoxon p < 0.05. The two procedures assess different properties of the paired differences, and the
intervals are not adjusted for multiple comparisons.

## Data

1. **BraTS 2021**: the 1,251 labelled cases of the RSNA-ASNR-MICCAI BraTS 2021 challenge (Task 1), obtained from the
   official challenge source under its data-use terms. Place them as `data/BraTS2021/BraTS2021_xxxxx/` or set
   `BRATS2021_DIR`. The split is fixed by the case lists in `splits/`.
2. **OpenNeuro ds007045 v2.0.1** (CC0, [doi:10.18112/openneuro.ds007045.v2.0.1](https://doi.org/10.18112/openneuro.ds007045.v2.0.1)):
   ```bash
   python scripts/data/download_ds007045.py          # -> data/ds007045_raw   ($DS007045_RAW)
   python scripts/data/stage_ds007045.py             # -> data/ds007045_staged ($DS007045_DIR): BraTS orientation, cases.csv
   python scripts/data/overlap_screen.py             # patient-overlap screen against BraTS 2021 (CPU)
   ```

## Train and evaluate

Run from the repository root (checkpoints go to `checkpoints/`, outputs to `outputs/`). Paper setting: one NVIDIA
GeForce RTX 5090 (about 30 hours for the single network).

```bash
bash configs/train_single_network.sh       # Haar U-Net++ on all 1,000 training cases
bash configs/train_five_fold.sh            # one network per fold (five-fold model)
bash configs/train_ablation.sh             # Haar DWT vs max-pooling + projection vs space-to-depth, seeds 42,1,2 (+3,4,5)
bash configs/train_recipe_comparison.sh    # training-recipe comparison on the first fold
bash configs/evaluate_single_network.sh    # validation/test/ds007045 probabilities, post-processing selection, scoring
bash configs/evaluate_five_fold.sh         # out-of-fold selection, five-network average on ds007045
bash configs/evaluate_ablation.sh          # held-out first-fold cases and ds007045 for every ablation run
```

Preprocessing (per-sequence clipping at the 1st and 99th percentiles of positive voxels, min-max scaling, one random
128^3 window per case and epoch) follows Henry et al.

Training recipe (adapted from Henry et al.): group normalisation, Ranger, batch size 1, gradient clipping 2.0, learning
rate 1e-4 with a constant-then-cosine schedule for 200 epochs, then five 30-epoch cycles (fresh Adam at 5e-5, cosine
annealing) and an equal average of 51 snapshots. Loss: focal binary cross-entropy + soft Dice on four deep-supervision
heads (weights 0.25, 0.5, 0.75, 1). The final weight-averaged weights are used (no validation-based checkpoint selection).
Inference: 128^3 windows, stride 64, Gaussian blending, 8-flip TTA, threshold 0.5. Post-processing: nesting ET within TC
within WT, removal of six-connected components smaller than 5/20/50 voxels (ET/TC/WT; the largest is kept if all are
smaller), and relabelling of small ET volumes; the setting is selected on held-out data (`scripts/select_postprocessing.py`):
validation cases for the single network (ET minimum 100 voxels), out-of-fold predictions for the five-fold model (500).

## Grad-CAM (Figure 5)

```bash
export SINGLE_NET_CKPT=checkpoints/single_network/single_network_swa_final.pth   # trained single network
export SINGLE_NET_PROBS=outputs/single_network/ds007045/probs                    # from configs/evaluate_single_network.sh
python scripts/gradcam.py                  # Grad-CAM maps for the three representative cases (CPU)
python scripts/figures/fig5_gradcam.py     # Figure 5 (re-checks every Dice against results/per_case)
```

Maps are computed on one 128^3 window per case and scaled to [0,1] separately for each map, so colours show relative
contributions within a map, not across maps.

## Compared methods

See `baselines/README.md` for the official repositories, pinned commits, licences and our changes.

## Licence

Code in this repository: MIT (`LICENSE`). Third-party components keep their licences: Ranger (Apache-2.0,
`third_party/ranger/LICENSE`) and the MONAI BRATS21 pipeline copy in `baselines/monai_brats21/` (Apache-2.0, see its
`NOTICE`). The datasets are subject to their own terms.

## Citation

The citation will be added after publication.
