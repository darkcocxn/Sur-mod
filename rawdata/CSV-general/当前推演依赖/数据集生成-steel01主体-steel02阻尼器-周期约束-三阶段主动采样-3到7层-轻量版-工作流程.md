# 数据集生成-steel01主体-steel02阻尼器-周期约束-三阶段主动采样-3到7层-轻量版.py 工作流程说明

本文说明脚本 [`数据集生成-steel01主体-steel02阻尼器-周期约束-三阶段主动采样-3到7层-轻量版.py`](./数据集生成-steel01主体-steel02阻尼器-周期约束-三阶段主动采样-3到7层-轻量版.py) 的整体工作流程。它的目标不是“生成一个结构再跑一条波”，而是**批量构造一个带 train/val/test 划分、支持断点续跑、带主动学习补样的数据集**。

## 1. 脚本做什么

脚本面向 3 到 7 层剪切型集中参数结构，主体采用 `Steel01`，附加阻尼器采用 `Steel02`，核心任务是：

1. 从地震波目录中读取全部 `.txt` 波形；
2. 提取地震波特征并先划分 train / val / test 波池；
3. 在结构参数空间内生成满足周期约束的候选结构；
4. 用三阶段策略组织高保真 OpenSees 时程分析；
5. 将结果持续写入 CSV，并输出汇总统计。

和普通穷举脚本相比，这个版本多了 5 个关键机制：

- 先分波池，再生成样本，避免后期切分泄漏。
- 结构空间先做 LHS 覆盖，再做主动补样。
- 对裸结构先做一阶周期约束筛选，不合规的结构不进入高保真分析。
- 按 `sample_id` 去重，支持重复运行时跳过已完成样本。
- 输出文件带 schema 归一化逻辑，旧文件也能继续接着写。

## 2. 主要输入

### 2.1 脚本内直接依赖

- 主脚本：[`数据集生成-steel01主体-steel02阻尼器-周期约束-三阶段主动采样-3到7层-轻量版.py`](./数据集生成-steel01主体-steel02阻尼器-周期约束-三阶段主动采样-3到7层-轻量版.py)
- 超参数文件：[`数据集生成-steel01主体-steel02阻尼器-周期约束-三阶段主动采样-3到7层-轻量版.hyperparams.json`](./数据集生成-steel01主体-steel02阻尼器-周期约束-三阶段主动采样-3到7层-轻量版.hyperparams.json)

### 2.2 外部数据目录

脚本通过 `Config` 自动定位下列目录：

- 地震波目录：
  - 优先 `rawdata/Origin-earthquake-file/6000-uniform-scale-0.1-1.0`
  - 兜底 `rawdata/Origin-earthquake-file/6000`
- 小波图目录：
  - 优先 `rawdata/Scalogram/6000-uniform-scale-0.1-1.0`
  - 兜底 `rawdata/Scalogram/6000`
- 数据集输出目录：
  - 优先 `CSV-dataset`
  - 兜底 `数据集`

## 3. 参数装载与运行配置

脚本启动后，第一步不是直接建模，而是先从同名 `.hyperparams.json` 读取参数，并在 `Config` 中展开为常量。

这里包含 6 类参数：

- `grid`：结构离散网格，例如层数、质量、层高、主体刚度。
- `frame_model`：主体 `Steel01` 参数和周期上限。
- `damper_model`：阻尼器 `Steel02` 参数和 `Fy_add` 采样范围。
- `wave_split`：地震波聚类数、train/val/test 比例。
- `sampling_budget`：Stage A / B / C 与 holdout 的样本预算。
- `runtime`：随机种子、并行进程数、写盘批量。

其中有 3 个运行期环境变量会覆盖默认配置：

- `SURMOD_RUN_TAG`：控制输出文件名中的运行标签。
- `SURMOD_DATASET_SIZE_SCALE`：按比例放大或缩小各阶段预算。
- `SURMOD_USE_WAVE_TIME_PARAMS`：决定时程分析使用固定 `dt/steps`，还是直接使用地震波文件自带的 `dt` 和长度。

## 4. 总体流程

脚本主入口是 `main()`，顺序固定，大致可以概括为：

```text
读取配置
  -> 扫描全部地震波 txt
  -> 提取波形特征
  -> 聚类并划分 train/val/test 波池
  -> 初始化输出文件并收集已存在样本状态
  -> Stage A: 初始空间填充
  -> Stage B: 多轮主动学习补样
  -> Stage C: 尾部强化补样
  -> 生成 val holdout
  -> 生成 test holdout
  -> 汇总 summary.json
```

下面按模块展开。

## 5. 地震波预处理

### 5.1 提取波特征

`build_wave_feature_table()` 会遍历所有地震波 `.txt` 文件，对每条波调用 `extract_wave_features()`，提取：

- `wave_dt`
- `wave_length`
- `wave_pga`
- `wave_rms`
- `wave_mean_abs`
- `wave_cav`
- `wave_arias_proxy`
- `wave_duration_5_95`
- `wave_zero_crossing_rate`
- `wave_dominant_freq`
- `wave_spectral_centroid`
- `wave_predominant_period`

之后再构造一个综合强度指标：

```text
wave_intensity_score = rank_pct(log1p(PGA) + log1p(CAV) + log1p(Arias_proxy))
```

结果会保存成 `..._wave_features.csv`。如果文件已存在且 `txt_path` 集合完全一致，则直接复用缓存。

### 5.2 地震波聚类与数据集划分

`split_wave_pools()` 用标准化后的波特征做 `KMeans` 聚类，然后按簇内随机打散后的比例分配到：

- `train`
- `val`
- `test`

这样做的目的不是追求精确分类，而是让三个波池在强度和频谱统计上尽量分层均衡，避免某类波只出现在某一个 split 里。

结果写入 `..._wave_split.csv`，后续所有样本都只从各自 split 对应的波池里取波。

## 6. 结构参数空间生成

### 6.1 结构参数来源

结构候选由 `generate_structure_design()` 负责生成，参数包括：

- `num_floors`
- `floor_mass`
- `floor_height`
- `k_base_1_4`
- `Fy_add`
- `damper_layout`

其中：

- 质量、层高、主体刚度来自离散网格；
- 阻尼器安装位置不是逐层独立随机，而是把全楼层的 0/1 安装组合视为一个离散类别直接采样；
- `Fy_add` 在 `500` 到 `8000 kN` 间按几何级数离散成 5 档，再映射采样。

### 6.2 LHS 采样方式

结构空间不是纯随机抽样，而是先生成 4 维 `Latin hypercube sampling`：

- 维度 1：`floor_mass`
- 维度 2：`floor_height`
- 维度 3：`k_base_1_4`
- 维度 4：`Fy_add`

随后再离散映射到实际候选值。这样做的目的，是在有限预算下让参数空间覆盖更均匀。

### 6.3 阻尼器布置编码

阻尼器布置通过 `damper_layout` 表示，例如：

- `(0,0,0)`：3 层都不布置
- `(0,0,1)`：只在第 3 层布置
- `(1,1,1)`：每层都布置

如果某个布置下全为 `0`，`canonicalize_structure_row()` 会自动把：

- `k_add = 0.0`
- `Fy_add = 0.0`

这保证“无阻尼器结构”不会带着无意义的阻尼器参数进入后续流程。

## 7. 周期约束筛选

这是这个脚本的重要前置过滤步骤。

`evaluate_structure_period_compliance()` 会先对**裸结构**建立一个仅含主体 `Steel01` 的 1 维剪切模型，计算一阶特征值，再得到一阶周期 `T1`。若：

```text
T1 <= 0.9 s
```

则结构合规，否则直接淘汰，不进入高保真地震响应分析。

这里还有两个实现细节：

- 周期检查结果按结构参数缓存在 `STRUCTURE_PERIOD_CACHE`，避免重复算相同结构。
- 周期筛选发生在结构生成阶段，因此后续 Stage A/B/C 处理的都是已过筛结构。

## 8. 任务构造与去重

### 8.1 结构和波的配对

`build_task_records()` 会把结构样本和地震波样本组合成最终任务记录。每个任务至少包含：

- 结构参数
- 波形路径和对应小波图路径
- split
- stage
- round_idx
- 预先提取的波特征

### 8.2 sample_id

每条任务都有一个确定性的 `sample_id`，格式类似：

```text
split|F楼层|M质量|H层高|K刚度|Fy屈服力|DL阻尼器布置编码|W波文件名
```

这个 ID 的作用有两个：

- 断点续跑时跳过已写入任务；
- 避免不同阶段重复生成完全相同的样本。

### 8.3 既有状态恢复

脚本通过 `collect_existing_state()` 读取现有 `train/val/test` CSV，恢复：

- 已存在 `sample_id`
- 已使用的结构键 `structure_key`
- 各 split 已使用的 `txt_path`

这意味着脚本支持多次执行，并且会尽量在已有结果基础上继续补齐，而不是重头覆盖。

## 9. 单条任务如何做 OpenSees 分析

真正的高保真分析在 `run_peak_drift_analysis()`。

### 9.1 建模

每条任务会构造一个 1D 剪切模型：

- 节点：底部固定，楼层节点按层数依次建立。
- 质量：各层集中质量，顶层乘 `top_floor_factor`。
- 主体：每层一个 `Steel01 zeroLength`。
- 阻尼器：有安装的位置再并联一个 `Steel02 zeroLength`。

主体屈服力不是独立采样，而是按下式反推：

```text
Fy_story = K_story * h_story * theta_y
```

这里 `theta_y` 默认为 `0.01`。

### 9.2 动力参数

分析时间步来自两种模式之一：

- 固定模式：使用 `Config.DT` 和 `Config.NUM_STEPS`
- 随波模式：使用地震波自身的 `wave_dt` 和 `wave_length`

Rayleigh 阻尼则通过前两个模态计算。

### 9.3 时程积分

分析采用：

- `Newmark(0.5, 0.25)`
- `Newton`
- `NormDispIncr 1e-6, 10`
- `Transient`

积分过程中逐步跟踪：

- `max_drift_ratio_raw`
- `max_drift_ratio_q1e4`
- `peak_story_id`
- `steel01_yielded`
- `steel02_yielded`
- `peak_damper_force`
- `yield_margin`

### 9.4 失败处理

如果出现以下情况，脚本不会中断总流程，而是返回失败样本并正常写盘：

- 周期检查失败
- 特征值求解失败
- OpenSees 非收敛
- Python 异常

失败样本会记录：

- `analysis_status`
- `failure_reason`
- `failure_category`
- `analysis_return_code`
- `analysis_failed_step`
- `analysis_failed_time`
- `nonconvergence_flag`

## 10. 三阶段采样流程

### 10.1 Stage A: 初始空间填充

`stage_a_train()` 的目标是先铺开训练集的基本覆盖面。

流程是：

1. 用 `space_filling` 模式生成每个楼层数下的一批合规结构；
2. 从训练波池中为每个结构分配若干条波；
3. 直接执行全部任务；
4. 结果流式写入训练集 CSV。

这一阶段不依赖已训练模型，纯粹是给后续主动学习提供第一批真实标签。

### 10.2 Stage B: 主动学习补样

`stage_b_active_rounds()` 会循环若干轮。每一轮流程是：

1. 读取当前训练集中分析成功的样本；
2. 用这些样本训练一个 committee；
3. 新生成一批结构候选；
4. 与训练波池组合成候选任务；
5. 用 committee 预测候选任务的漂移均值、漂移分歧和阻尼器屈服不确定性；
6. 根据评分函数挑选高价值样本；
7. 执行被选中的高保真任务并写入训练集。

#### committee 的组成

- 回归器：
  - `RandomForestRegressor`
  - `ExtraTreesRegressor`
  - `RandomForestRegressor(max_features="sqrt")`
- 分类器（仅当 `steel02_yielded` 至少有两个类别时才训练）：
  - `RandomForestClassifier`
  - `ExtraTreesClassifier`

如果当前训练成功样本少于 `500` 条，则不建 committee，本轮候选的预测量默认置零。

#### Stage B 的评分逻辑

Stage B 优先关注“不确定且当前样本稀缺”的区域，评分函数是：

```text
selection_score =
    0.55 * uncertainty
  + 0.25 * scarcity
  + 0.20 * yield_uncertainty
```

其中：

- `uncertainty`：committee 回归预测标准差归一化后结果；
- `scarcity`：候选样本落入的漂移区间在现有训练集中越少，分数越高；
- `yield_uncertainty`：阻尼器屈服分类接近 0.5 时分数越高。

### 10.3 Stage C: 尾部强化补样

`stage_c_tail()` 专门补强大层间位移角区域。

和 Stage B 相比，它有 3 个区别：

1. 结构生成使用 `mode="tail"`，会对 LHS 单位样本做偏置变换，使候选更偏向可能产生大响应的区域；
2. 只保留 `wave_intensity_score` 位于前若干比例的强震记录；
3. 评分函数显式提高对尾部响应的偏好。

Stage C 评分为：

```text
selection_score =
    0.35 * uncertainty
  + 0.30 * tail_strength
  + 0.20 * scarcity
  + 0.10 * strong_wave
  + 0.05 * yield_uncertainty
```

其中 `tail_strength` 会在预测漂移高于约 `0.01` 后逐步抬升。

### 10.4 分层楼层配额

无论 Stage B 还是 Stage C，最终挑样都要经过 `select_with_floor_quota()`。

它会先按楼层数均分预算，再把余量分配给剩余高分样本。目的很直接：避免主动学习只盯着某一两个楼层数，把其余楼层数的数据面压缩掉。

## 11. 验证集与测试集生成

训练集三阶段结束后，脚本才调用 `generate_holdout_split()` 生成：

- `val`
- `test`

这两个 split 的特点是：

- 只从各自独立的波池中取波；
- 结构键不能与已存在 train/val/test 结构重复；
- 仍然执行完整的 OpenSees 高保真分析；
- 输出格式与训练集一致。

因此，`val/test` 不是从训练样本里切出来的，而是**独立生成的 holdout 高保真数据**。

## 12. 写盘与并行执行

### 12.1 并行

`execute_tasks()` 使用 `multiprocessing.Pool` 并行执行 `process_task()`，每个 worker 独立跑一条 OpenSees 任务。

### 12.2 流式写盘

结果不会等全批次做完才一次性写盘，而是累计到 `WRITE_FLUSH_EVERY` 行就追加写入。这样做有两个直接好处：

- 长任务中途结束时损失更小；
- 重跑时可以基于已有 CSV 继续补。

### 12.3 旧文件 schema 兼容

如果已有输出文件的列头与当前脚本定义不一致，`normalize_output_file_schema()` 会：

1. 先备份旧文件；
2. 按当前标准列重写；
3. 补齐新增列的默认值。

这使得脚本在输出字段迭代后仍然能继续复用旧结果。

## 13. 输出产物

每次运行最终会生成或更新以下文件：

- `..._train.csv`
- `..._val.csv`
- `..._test.csv`
- `..._wave_features.csv`
- `..._wave_split.csv`
- `..._summary.json`

其中：

- `train/val/test.csv` 是样本主表；
- `wave_features.csv` 是地震波特征缓存；
- `wave_split.csv` 是波池划分结果；
- `summary.json` 是各 split 的统计摘要。

`summary.json` 里会统计：

- 总行数、成功行数、失败行数
- 非收敛数量和比例
- 唯一地震波数量
- 唯一结构数量
- 各 stage 写入行数
- 失败类别分布
- 成功样本的漂移均值、95 分位、屈服比例、周期统计

## 14. 一句话理解这份脚本

这份脚本本质上是一个“**带周期预筛选、波池分层、主动学习补样、并行高保真分析、断点续跑和结果汇总**”的批量数据集生成器。

如果只看控制流，可以把它理解成：

```text
先把波分好池
  -> 再在结构空间里找合规结构
  -> 用 Stage A 打底
  -> 用 Stage B 找模型最不确定的点
  -> 用 Stage C 强化大响应尾部
  -> 最后独立生成 val/test
```

