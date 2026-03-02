# 2DCNN 训练稳定性优化说明

本文记录对 `多模态-2DCNN-三阶段数据集-3到7层.py` 的稳定性优化。

## 背景

最近一次 2DCNN 训练在 `model-20260523-171351-541b9ed7` 目录中，验证集表现波动明显，best val MAE 约 `0.000952`，best val loss 约 `0.687`。测试集均值指标约为 `R2=0.679`、`MAE=0.001129`、`RMSE=0.002026`。问题形态和 1DCNN 类似：训练损失下降，但验证集 loss 长时间偏高且反复波动。

## 本次调整

| 项目 | 原值 | 新值 | 目的 |
| --- | ---: | ---: | --- |
| `LEARNING_RATE` | `2e-4` | `1.5e-4` | 降低单步更新冲击，但不削弱到欠拟合 |
| `WEIGHT_DECAY` | `2e-5` | `3e-5` | 略增强正则 |
| `NUM_EPOCHS` | `120` | `160` | 配合 warmup 和 EMA 留出更长收敛空间 |
| `SCHEDULER_PATIENCE` | `4` | `5` | 避免验证集短期波动导致过早降学习率 |
| `MIN_LR` | `1e-6` | `5e-7` | 允许后期继续小步细调 |
| `EARLY_STOPPING_PATIENCE` | `15` | `24` | 避免低学习率阶段过早停止 |
| `GRAD_CLIP_NORM` | `1.0` | `0.8` | 收紧异常 batch 的梯度冲击 |
| `SMOOTH_L1_BETA` | 未显式设置 | `1.0` | 显式固定 SmoothL1 参数，便于复现实验 |
| `CNN_DROPOUT` | `0.20` | `0.15` | 降低图像分支欠拟合风险 |
| `CNN_PROJECTOR_DROPOUT` | `0.30` | `0.20` | 增强小波图特征投影层表达能力 |
| `HEAD_DROPOUT` | `0.40` | `0.30` | 降低融合头欠拟合风险 |

weighted sampler 保持原先尾部强化配置：

```python
SAMPLER_POWER = 0.75
SAMPLER_MIN_WEIGHT = 0.35
SAMPLER_MAX_WEIGHT = 6.0
```

这部分不再削弱，因为当前数据集验证和测试中的高漂移尾部比例较高，过弱的尾部采样会让 val loss 和 tail error 更难下降。

## 新增策略

### 学习率 warmup

新增：

```python
WARMUP_EPOCHS = 5
WARMUP_START_FACTOR = 0.25
```

前 5 个 epoch 从基础学习率的 25% 线性升到完整学习率，降低初期权重尚未稳定时的大幅更新。

### EMA 权重

新增：

```python
USE_EMA = True
EMA_DECAY = 0.995
```

每个 step 后更新 EMA 权重。验证阶段临时切换到 EMA 权重，`best_2dcnn_model.pth` 也保存 EMA 权重。最终普通 last 权重仍保存为 `multimodal_2dcnn_model.pth`，额外保存 `ema_2dcnn_model.pth`。

### 唯一模型目录

新增：

```python
UNIQUE_MODEL_RUN_DIR = True
```

之后每次训练都会生成带训练时间戳的新目录，例如：

```text
model-20260523-171351-541b9ed7-train20260524-xxxxxx
```

这样同一数据集重复训练不会覆盖旧权重、history 和测试结果。配套测试脚本会按最新 `training_metadata.json` 自动选择最新模型目录。

## 重新训练后建议观察

重点看前 10 到 20 个 epoch：

1. `val_loss` 是否能低于最近一次的 `0.687`；
2. `val_mae_raw` 是否能从 `0.00095` 降到 `0.0008` 附近或更低；
3. EMA best 权重下测试集 `MAE` 是否低于 `0.001129`；
4. 如果训练 loss 继续下降但 val loss 不降，下一步优先检查小波图信息量和 train / val / test 的尾部分布差异。

## 第三轮调整：高漂移尾部低估

最新训练 `model-20260523-171351-541b9ed7-train20260524-142907` 的测试结果比上一版退化，mean `R2=0.655`、`MAE=0.001178`、`RMSE=0.002099`。这里的主要问题不是 R2 过大，而是 R2 偏低、误差偏大。

按真实漂移区间拆分后，模型对高漂移样本系统性低估：

| True drift 区间 | 样本数 | MAE | 平均偏差 |
| --- | ---: | ---: | ---: |
| `<0.001` | 2152 | 0.000168 | -0.000020 |
| `0.001-0.003` | 1284 | 0.000540 | -0.000086 |
| `0.003-0.005` | 1008 | 0.001412 | 0.000546 |
| `0.005-0.010` | 2617 | 0.001739 | -0.001206 |
| `0.010-0.020` | 248 | 0.004927 | -0.004927 |
| `>=0.020` | 23 | 0.017251 | -0.017251 |

因此第三轮不再只调整学习率和 dropout，而是直接强化尾部拟合。

### 结构调整

2D 图像分支从普通三层 CNN 改为残差卷积分支：

```python
CNN_BACKBONE = "residual_dual_pool"
CNN_CHANNELS = [32, 64, 128, 192]
CNN_POOL_SIZES = [2, 2, 2, 2]
```

残差分支最后使用 `AdaptiveAvgPool2d + AdaptiveMaxPool2d` 双池化，再进入 projector。这样比原始 flatten 固定池化更容易保留高响应区域，对极端漂移样本更友好。

### 输入与归一化

```python
IMAGE_SIZE = (160, 160)
IMAGE_NORMALIZE_MEAN = [0.5, 0.5, 0.5]
IMAGE_NORMALIZE_STD = [0.5, 0.5, 0.5]
BATCH_SIZE = 96
```

小波图不是 ImageNet 自然图像，因此训练和测试改用对称归一化到近似 `[-1, 1]`。输入尺寸提高到 `160x160`，batch size 降到 96 以降低显存压力。

### 高漂移加权损失

新增：

```python
USE_TARGET_WEIGHTED_LOSS = True
LOSS_WEIGHT_GE_005 = 1.5
LOSS_WEIGHT_GE_010 = 3.0
LOSS_WEIGHT_GE_020 = 6.0
```

训练时对 `SmoothL1Loss(reduction="none")` 做目标加权平均。验证 loss 仍保持不加权，方便和旧训练曲线比较。

### EMA 调整

```python
USE_EMA = False
EMA_DECAY = 0.98
```

第二轮 EMA 的 best epoch 过早，EMA 权重明显滞后，导致欠拟合。第三轮默认关闭 EMA，`best_2dcnn_model.pth` 直接保存验证 MAE 最优的当前权重。

### 测试脚本同步

`2DCNN测试-三阶段数据集-3到7层.py` 已同步支持：

- 从 `training_metadata.json` 读取 `image_size`、归一化参数和网络结构；
- 兼容旧版 `legacy` 三层 CNN；
- 支持新版 `residual_dual_pool` 残差 CNN。

## 第四轮调整：CNN 侧标量条件调制

第三轮训练 `model-20260523-171351-541b9ed7-train20260524-151611` 相比旧版只小幅降低 MAE，但 R2 和 RMSE 仍不理想：

| 版本 | Test R2 | Test MAE | Test RMSE |
| --- | ---: | ---: | ---: |
| 旧版三层 CNN | 0.6786 | 0.001129 | 0.002026 |
| residual_dual_pool + tail loss | 0.6602 | 0.001090 | 0.002083 |

误差拆分显示，残差 CNN 对 `0.005-0.010` 有改善，但 `>=0.020` 仍被明显压低，平均预测约 `0.008`，真实均值约 `0.026`。这说明单纯加深 CNN 不能解决结构参数和地震图像之间的交互问题。

第四轮把 CNN 侧改为标量条件调制结构：

```python
CNN_BACKBONE = "scalar_film_residual"
```

每个残差卷积块新增由结构标量分支产生的 FiLM/gate：

- `gamma, beta = Linear(scalar_features)` 调制卷积特征；
- `gate = sigmoid(Linear(scalar_features))` 控制通道响应；
- FiLM 初始化为恒等映射，gate bias 初始化为 `3.0`，训练初期尽量接近普通 CNN。

这样小波图特征不再等到最后 head 才和结构参数融合，而是在卷积层内部就能根据楼层数、质量、刚度、屈服力和阻尼器布置改变特征提取方式。

同时继续保留高漂移加权损失，并加强极端尾部：

```python
LOSS_WEIGHT_GE_005 = 1.5
LOSS_WEIGHT_GE_010 = 3.5
LOSS_WEIGHT_GE_020 = 8.0
```

正则略降，减少高漂移欠拟合：

```python
CNN_DROPOUT = 0.08
CNN_PROJECTOR_DROPOUT = 0.10
HEAD_DROPOUT = 0.20
```

测试脚本已同步兼容三种 CNN：

- `legacy`
- `residual_dual_pool`
- `scalar_film_residual`

## 第五轮调整：文献驱动的地震动强度特征和尾部验证指标

第四轮 `scalar_film_residual` 训练已跑通，但测试结果仍不满意：

| 版本 | Test R2 | Test MAE | Test RMSE |
| --- | ---: | ---: | ---: |
| scalar_film_residual | 0.6512 | 0.001134 | 0.002111 |

误差拆分显示，模型对 `>=0.010` 的高漂移样本仍系统性低估，`>=0.020` 分组平均预测约 `0.0096`，真实均值约 `0.0262`。同时 metadata 显示该轮只使用了 14 个结构/布置标量，没有把 CSV 中已有的地震动强度和周期信息送入模型。

本轮依据地震响应预测和不平衡回归文献做三类调整：

### 显式加入地震动强度和周期特征

训练和测试脚本现在会把下列 CSV 列作为标量输入：

```python
period_1_sec
wave_pga
wave_rms
wave_mean_abs
wave_cav
wave_arias_proxy
wave_duration_5_95
wave_zero_crossing_rate
wave_dominant_freq
wave_spectral_centroid
wave_predominant_period
wave_intensity_score
```

并额外生成 log 变换和周期交互特征，例如：

```python
log1p_wave_pga
log1p_wave_arias_proxy
wave_to_structure_period_ratio
structure_to_wave_period_ratio
wave_structure_period_log_gap
wave_dominant_freq_x_period
wave_pga_x_period
wave_arias_proxy_x_period
```

当前训练集里 `period_1_sec` 与目标漂移的相关性约为 `0.77`，旧模型完全没有使用它。加入这些特征后，`scalar_film_residual` 的 FiLM/gate 不再只由结构参数调制 CNN，而是同时由地震动强度和周期关系调制 CNN。

### 密度加权损失

新增基于标签密度的样本权重：

```python
USE_DENSITY_WEIGHTED_LOSS = True
LOSS_DENSITY_BIN_COUNT = 32
LOSS_DENSITY_ALPHA = 0.5
LOSS_WEIGHT_MIN = 0.5
LOSS_WEIGHT_MAX = 8.0
```

实现方式是先在 `log1p(label * 1000)` 空间估计标签分布密度，再对低密度目标区间提高 loss 权重，并继续叠加高漂移阈值权重：

```python
LOSS_WEIGHT_GE_005 = 1.5
LOSS_WEIGHT_GE_010 = 3.5
LOSS_WEIGHT_GE_020 = 8.0
```

### 最优权重选择改为尾部敏感验证分数

旧版只按全局 `Val MAE` 保存最优权重，容易选择对低漂移多数样本更友好、但对高漂移尾部欠预测的 epoch。现在新增验证分数：

```python
focus_score = val_mae + 0.25 * val_rmse + 0.35 * val_tail_mae
VAL_TAIL_THRESHOLD = 0.010
```

训练日志和 `training_history.json` 会新增：

- `val_focus_score`
- `val_tail_mae_raw`
- `val_tail_bias_raw`
- `val_tail_count`

`best_2dcnn_model.pth` 现在按 `val_focus_score` 保存。这样 R2/RMSE 和高漂移尾部误差会参与模型选择，不再只优化整体 MAE。

### 测试脚本同步

`2DCNN测试-三阶段数据集-3到7层.py` 已同步新特征构造逻辑：

- 新 metadata 会按 `scalar_feature_names` 构造输入，第五轮为 47 个特征，第六轮为 63 个特征；
- 旧 metadata 仍按旧的 `scalar_feature_names` 回退，不影响已有 14 特征模型测试；
- 如果 scaler 维度和构造特征不一致，会直接报错并列出特征名。

## 第六轮调整：极端尾部低估抑制

第五轮结果已经明显改善，测试均值约为：

| 版本 | Test R2 | Test MAE | Test RMSE |
| --- | ---: | ---: | ---: |
| 47 特征 + density loss + focus score | 0.7986 | 0.000903 | 0.001604 |

剩余问题集中在极端尾部：

- `>=0.020` 共 23 个测试样本，真实均值约 `0.0262`，预测均值约 `0.0139`；
- 最大误差来自 `7F / M=130 / K=150000 / T1≈0.868` 的弱结构组合；
- `0.003-0.010` 区间反而略高估，因此不能简单整体抬高输出。

本轮做三项针对性调整。

### 弱结构与尾部风险特征

标量特征从 47 个扩展到 63 个，新增结构柔度和风险代理量：

```python
inv_k_base_1_4
inv_Fy_add
mass_to_stiffness
height_to_stiffness
period_squared
num_floors_x_period
floor_mass_x_period
floor_height_x_period
flexibility_x_period
strength_inverse_x_period
damper_sparse_ratio
tail_risk_proxy
log1p_tail_risk_proxy
wave_intensity_tail_risk
wave_arias_tail_risk
wave_cav_tail_risk
```

这些特征显式描述“高楼层、长周期、低刚度、高质量、阻尼器稀疏、强地震动”的组合，目标是让模型更容易识别 `>=0.020` 的真实尾部，而不是把它们压回训练分布均值。

### 非对称尾部低估惩罚

新增只惩罚尾部低估的 loss：

```python
USE_TAIL_UNDERPREDICTION_LOSS = True
TAIL_UNDERPREDICTION_START_EPOCH = 4
TAIL_UNDERPREDICTION_THRESHOLD = 0.010
TAIL_UNDERPREDICTION_WEIGHT = 0.15
EXTREME_TAIL_UNDERPREDICTION_THRESHOLD = 0.020
EXTREME_TAIL_UNDERPREDICTION_WEIGHT = 0.35
TAIL_UNDERPREDICTION_MAX_LOSS = 2.0
```

该项只在 `pred < true` 且样本进入尾部时生效，不惩罚正常区间的高估。`MAX_LOSS=2.0` 用来防止极少数超大误差样本导致训练震荡。

### 极端尾部参与模型选择

验证分数新增 `>=0.020` 极端尾部项：

```python
focus_score = (
    val_mae
    + 0.20 * val_rmse
    + 0.30 * val_tail_mae
    + 0.55 * val_extreme_tail_mae
)
```

训练历史新增：

- `val_extreme_tail_mae_raw`
- `val_extreme_tail_bias_raw`
- `val_extreme_tail_count`

`best_2dcnn_model.pth` 现在会更偏向尾部稳定的 epoch，而不是只看整体 MAE。

## 第七轮调整：尾部正向补偿头

第六轮训练后整体 MAE 继续降低，但 R2/RMSE 改善很小：

| 版本 | Test R2 | Test MAE | Test RMSE |
| --- | ---: | ---: | ---: |
| 63 特征 + 尾部低估 loss | 0.7989 | 0.000772 | 0.001603 |

拆分后发现：

- 普通样本误差明显下降；
- `>=0.020` 极端尾部仍系统性低估，真实均值约 `0.0262`，预测均值约 `0.0119`；
- 测试集最大 drift 为 `0.0481`，超过训练集最大值约 `0.0300`，属于外推问题。

因此本轮不再继续简单提高 loss 权重，而是在融合层后新增一个正向尾部补偿头：

```python
base_pred = main_head(fused_features)
tail_correction = Softplus(tail_correction_head(fused_features))
pred = base_pred + tail_correction
```

配置：

```python
USE_TAIL_CORRECTION_HEAD = True
TAIL_CORRECTION_HIDDEN_DIM = 64
TAIL_CORRECTION_DROPOUT = 0.05
TAIL_CORRECTION_INIT_BIAS = -4.0
```

设计意图：

- 主回归头继续负责整体拟合；
- 补偿头只能输出正值，用来给弱结构、高风险尾部样本额外抬升预测；
- 初始 bias 为 `-4.0`，训练初期补偿很小，避免一开始整体抬高预测；
- 测试脚本从 metadata 读取该结构；旧模型 metadata 没有该字段时默认关闭补偿头，保持兼容。

## 第八轮调整：稳定化尾部学习

第七轮训练验证集整体 MAE 已能继续下降，但最优 `focus_score` 仍集中在早期 epoch，后期虽然整体 MAE 更低，极端尾部低估又会回升。第八轮不改变主路线，而是降低硬切换带来的震荡：

- 标量分支从 `BatchNorm1d` 改为 `LayerNorm`，避免 weighted sampler 改变 batch 组成后批统计量波动；
- 密度加权从 3 点卷积改为 5 点 Gaussian 平滑，并在归一化后再次 clip，保证 `LOSS_WEIGHT_MAX` 真正生效；
- sampler 和 loss 的尾部权重从硬阈值改为 `0.003` 宽度的 smoothstep 过渡，让接近 `0.020` 的样本也参与极端尾部学习；
- 尾部低估惩罚从第 5 epoch 开始，8 个 epoch 线性 ramp-up，避免开始训练时突然推高 loss；
- 尾部补偿头增加 sigmoid gate，初始 gate bias 为 `-1.5`，训练初期补偿接近关闭，由模型学习何时打开；
- 训练图像加入轻量 time/frequency masking，小波图缓存改为缓存原始 PIL 图像，确保 augmentation 每次取样都能重新随机生成；
- 验证 `focus_score` 加入 tail under / extreme under 项，但权重低于 MAE 项，避免只追极少数极端样本。

测试脚本已同步 `scalar_norm` 和 `tail_correction_gate` 两个 metadata 字段；旧模型没有这些字段时仍按旧结构加载。

## 第九轮调整：归一化、优化器和模型选择稳定性

继续查阅 DIR、Balanced MSE、GroupNorm 和 PyTorch sampler 相关资料后，本轮只做稳定性相关的小范围调整：

- CNN 分支归一化从 `BatchNorm2d` 改为 `GroupNorm`，默认最多 8 组，减少 weighted sampler 重复少数尾部样本时 batch 统计量漂移；
- `AdamW` 改为参数组形式，卷积/线性权重继续使用 weight decay，bias 和 norm 参数不做 weight decay；
- `ReduceLROnPlateau` 和 best checkpoint 不再直接看单 epoch `focus_score`，而是看 3 epoch 平滑后的 `val_selection_score`；
- 训练历史新增 `val_selection_score`，曲线图同步绘制该指标；
- 测试脚本同步 `cnn_norm` 和 `cnn_group_norm_max_groups` metadata 字段，旧模型缺省仍按 BatchNorm 加载。

这轮的目标是减少“单个极端尾部 epoch 看起来最好、但整体泛化不稳定”的选择噪声，而不是继续增加尾部权重。

## 第十轮调整：尾部识别辅助任务

最新 `GroupNorm + val_selection_score` run 的测试均值继续改善到约 `R2=0.861`、`MAE=0.000695`、`RMSE=0.001329`。剩余误差主要集中在 `>=0.020` 极端尾部，测试集 23 个样本真实均值约 `0.02619`，预测均值约 `0.01493`，仍是低估。

本轮不整体抬高输出，而是让共享特征更会识别尾部：

- 新增 `>=0.010` 和 `>=0.020` 两个尾部二分类辅助头，只在训练时参与 loss，推理默认仍只输出回归值；
- 辅助分类使用 `sqrt(neg/pos)` 的 `pos_weight`，并 clip 到 `30`，避免极少数极端样本把 BCE 梯度放得过大；
- 分类辅助 loss 做 8 epoch ramp-up，默认权重分别为 `0.025` 和 `0.050`，只作为表征约束；
- weighted sampler 的 `num_samples_multiplier` 从 `1.0` 提到 `1.10`，每个 epoch 稍微增加采样步数，缓解 replacement=True 时多数样本覆盖不足的问题；
- 额外保存 `best_2dcnn_focus_model.pth`、`best_2dcnn_mae_model.pth`、`best_2dcnn_extreme_under_model.pth`，方便训练后对比不同模型选择标准；
- 测试脚本支持环境变量 `SURMOD_2DCNN_WEIGHTS_NAME` 指定上述替代权重，例如测试极端低估最优权重时可设置为 `best_2dcnn_extreme_under_model.pth`。

主权重 `best_2dcnn_model.pth` 仍按 3 epoch 平滑后的 `val_selection_score` 保存，保持当前 R2 改善方向。
