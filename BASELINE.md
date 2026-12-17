# 下游训练基准

对同一模型和 seed，比较随机初始化与 A4 预训练初始化在 A1 上的表现。Scratch 和 Finetune 使用相同的下游训练预算。Finetune 只加载权重，重新创建 Adam 和对应模型的学习率调度器。Pretrain 的计算成本另计。

| 配置 | Scratch | Pretrain | Finetune |
|---|---|---|---|
| 训练集 | A1 | A4 训练子集 | A1 |
| Optimizer | Adam | Adam | Adam |
| Weight decay | 0.0001 | 0.0001 | 0.0001 |
| Warmup | 无 | 无 | 无 |
| Epoch | 450 | 450 | 450 |
| 初始化 | 随机 | 随机 | 同模型、同 seed 的 `model_0_epoch100.pt` |
| GPU | 8 | 8 | 8 |
| Batch per GPU | 1 | 1 | 1 |

每个模型都使用 42、123、2026 三个 seed。对应的 Shell 和 PBS 脚本在 Scratch、Pretrain 和 Finetune 三个阶段使用相同的初始学习率和调度规则。

| 模型 | 初始 LR | 调度器 | 参数 | 衰减倍数 |
|---|---|---|---|---|
| Ablation1（MB） | 0.01 | StepLR | step_size=75 | 0.5 |
| STGRIT | 0.0005 | ReduceLROnPlateau | patience=24 | 0.5 |
| GRIT | 0.001 | ReduceLROnPlateau | patience=16 | 0.5 |

STGRIT 和 GRIT 每轮按平均验证 MSE 调度。Scratch 和 Finetune 使用 A2，Pretrain 使用 A4 的验证子集。连续无改善的轮数超过 `patience` 后，下一轮学习率减半。STGRIT 和 GRIT 分别在连续第 25 和第 17 轮无改善后触发。

Shell 和 PBS 脚本通过 Accelerate 启动单节点 8 进程 DDP，全局 batch size 为 8。直接运行 Python 时，进程数由启动方式决定，默认学习率和调度器仍为 0.01 和 StepLR。若直接运行 STGRIT，请传入 `--lr 0.0005 --scheduler plateau --schedulerargs 24`，GRIT 则传入 `--lr 0.001 --scheduler plateau --schedulerargs 16`。

## 运行

在 Downstream 目录下运行。输入默认取自 `../Converted/train_<seed>/`。训练日志和各次实验目录位于 `result/`，PBS 作业日志位于 `result/pbs_logs/`。以下示例使用 STGRIT 和 seed 42。

```bash
mkdir -p result/pbs_logs
qsub pbs-script/scratch/train_STGRIT_seed42_lr0.0005_scratch.pbs
qsub pbs-script/pretrain/train_STGRIT_seed42_lr0.0005_pretrain.pbs
```

Pretrain 从 0 开始编号，完成第 101 轮后写出 `model_0_epoch100.pt`。将 `CKPT` 设为本轮 Adam 预训练对应文件的完整路径，再启动 Finetune。请用实际输出目录替换示例中的时间戳。

```bash
CKPT="$PWD/result/Pretrain-STGRIT-seed42-lr0.0005-YYYYMMDD-HHMMSS/model_0_epoch100.pt"
qsub -v "CKPT=$CKPT" pbs-script/finetune/train_STGRIT_seed42_lr0.0005_finetune.pbs
```

已在 8 卡节点上时，也可用对应的 Shell 脚本启动 tmux 会话。

```bash
bash shell-script/finetune/train_STGRIT_seed42_lr0.0005_finetune.sh "$CKPT"
```

Finetune 的 PBS 脚本将 `CKPT` 原样传给 `--ckpt`，可指定其他 epoch 或预训练 LR 的权重。上面的 tmux Shell 脚本仍会检查权重文件名，并在标准 `Pretrain-...` 目录下核对模型、seed 和预训练 LR。

## 核对与评估

Ablation1 在 epoch 75、150、225、300、375 减半。STGRIT 和 GRIT 的实际衰减轮次取决于各自的验证损失。核对日志中的启动参数、优化器和进程数，以及结果目录的 `lr.npy`。Finetune 的日志会记录加载的完整权重路径。

Scratch 和 Finetune 都按 A2 验证集最低 MSE 选择权重，再比较这些权重在 A3 上的最终 RMSE。对每个模型列出三个 seed 的配对差值（Finetune RMSE 减 Scratch RMSE）及其均值和样本标准差。负值表示预训练后误差较低。选取模型和超参数时不使用 A3 结果。
