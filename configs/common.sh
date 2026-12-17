# Shared settings. Run all scripts from the repository root. Paths can be overridden by environment variables
# (BRATS2021_DIR, DS007045_RAW, DS007045_DIR, SPLITS_DIR; see brats_gbm/paths.py).
set -euo pipefail
PY=${PY:-python}
CKPT=${CKPT:-checkpoints}
OUT=${OUT:-outputs}
# Adopted training recipe (adapted from Henry et al.): group normalisation, Ranger, batch size 1, lr 1e-4,
# constant-then-cosine schedule for 200 epochs, then five 30-epoch cycles with snapshot averaging (51 snapshots).
RECIPE=(--epochs 200 --split-seed 42 --deep-supervision --base-filters 24 --no-val --num-workers 8
        --batch-size 1 --accum-steps 1 --scheduler henry --optimizer ranger --lr 1e-4 --norm group
        --henry-swa --henry-swa-every 3 --henry-swa-cycles 5 --henry-swa-epochs 30)
