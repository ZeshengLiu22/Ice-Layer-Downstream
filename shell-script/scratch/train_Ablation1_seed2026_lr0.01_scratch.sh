#!/bin/bash

# Define the path to your conda environment and the directory where your code resides
CONDA_ENV_NAME=/glade/work/zel/conda-envs/casper-ml
CODE_DIR=/glade/u/home/zel/scratch/JSTAR-LayerCompletion/Downstream
LR=0.01
SESSION_NAME="scratch_Ablation1_seed2026_lr${LR//./p}"

# Start a new tmux session in detached mode
tmux new-session -d -s "$SESSION_NAME" "\
# Activate the conda environment
source /glade/u/apps/opt/miniforge/default/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV_NAME && \
# Change to the directory where your code is located
cd $CODE_DIR && \
mkdir -p result && \
# Run scratch training
accelerate launch \
    --multi_gpu \
    --num_machines 1 \
    --num_processes 8 \
    --mixed_precision no \
    --dynamo_backend no \
    run_nophysics_scratch.py \
    --model Ablation1 \
    --seed 2026 \
    --batch 1 \
    --epoch 450 \
    --adaptive False \
    --ablation False \
    --lr $LR \
    --weight_decay 0.0001 \
    --scheduler step \
    --schedulerargs 75 \
    --ratio 0.5 \
    --featureablation 0000000 \
    > result/train_Ablation1_seed2026_lr${LR}_scratch_$(date +%Y%m%d-%H%M%S).log 2>&1
"
# Optional: Attach to the tmux session
tmux attach -t "$SESSION_NAME"
