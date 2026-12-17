#!/bin/bash

# Define the path to your conda environment and the directory where your code resides
CONDA_ENV_NAME=myenv
CODE_DIR=~/GenIce

# Start a new tmux session in detached mode
tmux new-session -d -s acm_experiments "\
# Activate the conda environment
source ~/anaconda3/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV_NAME && \
# Change to the directory where your code is located
cd $CODE_DIR && \
# Run the training commands serially
accelerate launch run_nophysics-pretrain.py --model Ablation1 --batch 1 --epoch 450 --adaptive False --ablation False --lr 0.01 --scheduler step --schedulerargs 75 --featureablation 0000000 --folder IceLayer_PreTrain > IceLayer_PreTrain.log 2>&1 ; \
"
# Optional: Attach to the tmux session
tmux attach -t acm_experiments

