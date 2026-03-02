# 1DCNN 训练稳定性优化说明

本文记录对 `多模态-1DCNN-三阶段数据集-残差FiLM优化版-3到7层.py` 的稳定性参数调整。

## 背景

最近一次训练记录显示，训练损失持续下降，但验证损失和验证 MAE 波动明显，最优验证结果出现在较早 epoch，后续验证表现反复变差。主要风险点集中在学习率偏激进、weighted sampler 对尾部样本放大较强，以及 FiLM 调制层在训练初期可能过度改变地震波特征。

## 参数调整

| 项目 | 原值 | 新值 | 目的 |
| --- | ---: | ---: | --- |
| `LEARNING_RATE` | `2e-4` | `8e-5` | 降低单步更新幅度，减小验证集震荡 |
| `WEIGHT_DECAY` | `2e-5` | `8e-5` | 加强正则化，抑制过快贴合训练集 |
| `NUM_EPOCHS` | `120` | `160` | 配合更低学习率，给模型更长收敛空间 |
| `EARLY_STOPPING_PATIENCE` | `15` | `24` | 避免低学习率下过早停止 |
| `SCHEDULER_PATIENCE` | `4` | `3` | 验证集停滞后更快降学习率 |
| `MIN_LR` | `1e-6` | `5e-7` | 允许后期继续小步细调 |
| `GRAD_CLIP_NORM` | `1.0` | `0.5` | 收紧梯度裁剪，降低异常 batch 冲击 |
| `SMOOTH_L1_BETA` | 未显式设置 | `1.5` | 放宽 SmoothL1 二次区间，使回归梯度更平滑 |
| `CNN1D_DROPOUT` | `0.12` | `0.16` | 略增强时序分支正则 |
| `SCALAR_MLP_DROPOUT` | `0.10` | `0.12` | 略增强结构标量分支正则 |
| `HEAD_DROPOUT` | `0.25` | `0.30` | 降低融合头过拟合风险 |
| `SAMPLER_POWER` | `0.75` | `0.55` | 减弱少数尾部组合的采样放大 |
| `SAMPLER_MIN_WEIGHT` | `0.35` | `0.50` | 避免常见样本被压得过低 |
| `SAMPLER_MAX_WEIGHT` | `6.0` | `3.0` | 限制稀有样本最大重复强度 |

## 新增训练策略

### 学习率 warmup

新增：

```python
WARMUP_EPOCHS = 5
WARMUP_START_FACTOR = 0.25
```

前 5 个 epoch 从基础学习率的 25% 线性升到完整学习率。这样可以降低训练初期模型尚未稳定时的大幅参数更新。

### FiLM 稳定初始化

新增：

```python
FILM_IDENTITY_INIT = True
FILM_GATE_INIT_BIAS = 2.0
```

FiLM 的 `gamma` 和 `beta` 初始化为 0，使调制层初始接近恒等映射；gate 的线性层权重初始化为 0，偏置初始化为 2.0，使初始 gate 值约为 0.88。这样模型一开始更接近普通残差 1DCNN，随后再逐步学习结构条件调制，减少训练早期特征分布突变。

## Metadata 记录

训练输出的 `training_metadata.json` 已补充记录以下信息：

- `smooth_l1_beta`
- `grad_clip_norm`
- `warmup`
- `scheduler`
- `sampler_params`
- dropout 参数
- FiLM 初始化参数

这样后续对比不同训练运行时，可以直接从 metadata 判断具体训练配置。

## 建议观察指标

重新训练后重点观察前 10 到 20 个 epoch：

- `val_loss` 是否仍出现大幅来回跳动；
- `val_mae_raw` 最优值是否不再只出现在第 1 到 3 个 epoch；
- scheduler 是否在验证集停滞后正常降学习率；
- early stopping 是否有足够时间等待低学习率阶段收敛。

如果验证集仍明显震荡，下一步优先尝试：

1. 将 `LEARNING_RATE` 继续降到 `5e-5`；
2. 暂时关闭 `USE_WEIGHTED_SAMPLER` 做对照；
3. 将 `SAMPLER_MAX_WEIGHT` 进一步降到 `2.0`；
4. 将 `BATCH_SIZE` 提高到 `256`，前提是显存允许。

## 第二轮调整：降低 val loss

2026-05-24 重新训练后发现，第一轮稳定化配置虽然降低了学习率和采样波动，但验证集 MAE 从改参前同数据集的约 `0.000754` 上升到约 `0.001216`，说明参数过于保守，且尾部样本学习被削弱。第二轮调整目标是恢复对高漂移尾部样本的拟合能力，同时用 EMA 平滑验证权重。

| 项目 | 第一轮值 | 第二轮值 | 目的 |
| --- | ---: | ---: | --- |
| `LEARNING_RATE` | `8e-5` | `1.5e-4` | 提高有效学习速度，减少欠拟合 |
| `WEIGHT_DECAY` | `8e-5` | `3e-5` | 降低过强正则 |
| `SCHEDULER_PATIENCE` | `3` | `5` | 避免验证集短期波动导致过早降学习率 |
| `GRAD_CLIP_NORM` | `0.5` | `0.8` | 放宽梯度裁剪，保留有效更新 |
| `SMOOTH_L1_BETA` | `1.5` | `1.0` | 恢复对中等误差的优化强度 |
| `CNN1D_DROPOUT` | `0.16` | `0.12` | 降低时序分支欠拟合风险 |
| `SCALAR_MLP_DROPOUT` | `0.12` | `0.10` | 恢复标量分支原正则强度 |
| `HEAD_DROPOUT` | `0.30` | `0.25` | 恢复融合头原正则强度 |
| `FILM_GATE_INIT_BIAS` | `2.0` | `3.0` | 初始 gate 更接近 1，减少对时序特征的压缩 |
| `SAMPLER_POWER` | `0.55` | `0.75` | 恢复尾部组合采样强度 |
| `SAMPLER_MIN_WEIGHT` | `0.50` | `0.35` | 恢复原下限 |
| `SAMPLER_MAX_WEIGHT` | `3.0` | `6.0` | 恢复高漂移稀有组合的采样放大 |

新增：

```python
USE_EMA = True
EMA_DECAY = 0.995
```

训练时每个 step 后更新 EMA 权重；验证和 `best_1dcnn_model.pth` 保存使用 EMA 权重。这样可以降低单个 epoch 参数抖动对验证结果的影响。最终普通 last 权重仍保存为 `multimodal_1dcnn_model.pth`，额外保存最终 EMA 权重 `ema_1dcnn_model.pth`。

此外新增：

```python
UNIQUE_MODEL_RUN_DIR = True
```

每次训练都会在模型根目录下创建带训练时间戳的新目录，避免同一数据集重复训练时覆盖旧模型和测试结果。测试脚本默认会按最新 `training_metadata.json` 自动选择最新模型目录。
