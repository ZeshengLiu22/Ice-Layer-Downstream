# 下游训练基准

对同一模型和 seed，比较随机初始化与 A4 预训练初始化在 A1 上的表现。Scratch 和 Finetune 使用相同的下游训练预算。Finetune 只加载权重，从头创建 Adam 和 StepLR。Pretrain 的计算成本另计。

| 配置 | Scratch | Pretrain | Finetune |
|---|---|---|---|
| 训练集 | A1 | A4 训练子集 | A1 |
| Optimizer | Adam | Adam | Adam |
| Initial LR | 0.01 | 0.01 | 0.01 |
| Scheduler | StepLR | StepLR | StepLR |
| Step size | 75 | 75 | 75 |
| Gamma | 0.5 | 0.5 | 0.5 |
| Weight decay | 0.0001 | 0.0001 | 0.0001 |
| Warmup | 无 | 无 | 无 |
| Epoch | 450 | 450 | 450 |
| 初始化 | 随机 | 随机 | 同模型、同 seed 的 `model_0_epoch100.pt` |
| GPU | 8 | 8 | 8 |
| Batch per GPU | 1 | 1 | 1 |

Ablation1、STGRIT 和 GRIT 每个模型都使用 42、123、2026 三个 seed。三个 Python 入口都默认使用上表中的训练参数。Shell 和 PBS 脚本通过 Accelerate 启动单节点 8 进程 DDP，全局 batch size 为 8。直接运行 Python 时，进程数由启动方式决定。

## 运行

在 Downstream 目录下运行。输入默认取自 `../Converted/train_<seed>/`。训练日志和各次实验目录位于 `result/`，PBS 作业日志位于 `result/pbs_logs/`。以下示例使用 STGRIT 和 seed 42。

```bash
mkdir -p result/pbs_logs
qsub pbs-script/scratch/train_STGRIT_seed42_lr0.01_scratch.pbs
qsub pbs-script/pretrain/train_STGRIT_seed42_lr0.01_pretrain.pbs
```

Pretrain 从 0 开始编号，完成第 101 轮后写出 `model_0_epoch100.pt`。将 `CKPT` 设为本轮 Adam 预训练对应文件的完整路径，再启动 Finetune。请用实际输出目录替换示例中的时间戳。

```bash
CKPT="$PWD/result/Pretrain-STGRIT-seed42-lr0.01-YYYYMMDD-HHMMSS/model_0_epoch100.pt"
qsub -v "CKPT=$CKPT" pbs-script/finetune/train_STGRIT_seed42_lr0.01_finetune.pbs
```

已在 8 卡节点上时，也可用对应的 Shell 脚本启动 tmux 会话。

```bash
bash shell-script/finetune/train_STGRIT_seed42_lr0.01_finetune.sh "$CKPT"
```

基准脚本检查权重文件名，并在标准 `Pretrain-...` 目录下核对模型、seed 和预训练 LR。其他实验仍可通过 Python 入口的 `--ckpt` 参数指定其他权重文件。原有的 `shell-script/train.sh` 启动 Ablation1、seed 42 的 Pretrain。

## 核对与评估

各阶段均从 0.01 开始，在 epoch 75、150、225、300、375 减半。核对日志中的启动参数、优化器和进程数，以及结果目录的 `lr.npy`。Finetune 的日志会记录加载的完整权重路径。

Scratch 和 Finetune 都按 A2 验证集最低 MSE 选择权重，再比较这些权重在 A3 上的最终 RMSE。对每个模型列出三个 seed 的配对差值（Finetune RMSE 减 Scratch RMSE）及其均值和样本标准差。负值表示预训练后误差较低。选取模型和超参数时不使用 A3 结果。
