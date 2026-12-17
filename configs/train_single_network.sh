#!/usr/bin/env bash
# Single network: trained once on all 1,000 BraTS 2021 training cases (seed 42). Checkpoint used: *_swa_final.pth
source "$(dirname "$0")/common.sh"
$PY -u scripts/train_brats.py --tag single_network --seed 42 --downsample dwt3d "${RECIPE[@]}" --save-dir $CKPT/single_network
