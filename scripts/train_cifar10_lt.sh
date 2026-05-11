#!/usr/bin/env bash
# Reproduce the CIFAR-10 LT experiments from the paper.
#
# Usage:
#   bash scripts/train_cifar10_lt.sh <imb_ratio> <gamma> [out_dir]
#
# Example:
#   bash scripts/train_cifar10_lt.sh 100 1   results/imb100_g1
#   bash scripts/train_cifar10_lt.sh 200 2   results/imb200_g2
set -euo pipefail

IMB_RATIO="${1:-100}"
GAMMA="${2:-1.0}"
OUT_DIR="${3:-results/imb${IMB_RATIO}_g${GAMMA}}"

python train.py \
    --dataset cifar10 \
    --arch wideresnet \
    --num-labeled 4000 \
    --batch-size 64 \
    --lr 0.03 \
    --expand-labels \
    --seed 5 \
    --label_ratio 20 \
    --num_max 1000 \
    --imb_ratio "${IMB_RATIO}" \
    --imbalancetype long \
    --threshold 0.95 \
    --gamma "${GAMMA}" \
    --out "${OUT_DIR}"
