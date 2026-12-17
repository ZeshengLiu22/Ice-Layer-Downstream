#!/bin/bash
# Keep the original pretraining entry point on the Ablation1 seed 42 baseline.
exec bash "$(dirname -- "$0")/pretrain/train_Ablation1_seed42_lr0.01_pretrain.sh"
