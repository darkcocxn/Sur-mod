# 3 层 Steel02 临界屈服力推演

本目录用于保存 `infer_3floor_steel02_critical_yield.py` 生成的 3 层临界屈服力推演结果。

该脚本不再只输出生成脚本允许采样的 `Fy_add` 参数范围，而是对每个固定工况：

```text
结构参数 + 阻尼器安装方案 + 地震波
```

执行 OpenSees 时程分析并用二分法推演 Steel02 临界屈服力，输出：

- `critical_yielding_upper_kN`：最大仍会触发 Steel02 屈服的 Fy_add；
- `critical_nonyielding_lower_kN`：最小不会触发 Steel02 屈服的 Fy_add；
- `status`：临界区间状态。

## 当前算法

默认方法为 `bisection`。脚本先在当前结构对应的 Steel02 搜索区间内试算上下限：

```text
Fy_lower = fy_add_min_ratio_to_steel01 * Fy_story_ref
Fy_upper = fy_add_max_ratio_to_steel01 * Fy_story_ref
```

当下限屈服、上限不屈服时，在区间内二分逼近临界屈服力。

二分停止的最小绝对区间默认不是固定常数，而是当前结构 Steel02 离散屈服力序列的最小相邻步长。该序列与生成脚本一致，在 `fy_add_min_ratio_to_steel01` 和 `fy_add_max_ratio_to_steel01` 之间按几何级数生成，数量为 `fy_add_num_options=25`。

对应参数：

```powershell
--absolute-tolerance-mode fy_step
```

如需改用固定绝对阈值，可使用：

```powershell
--absolute-tolerance-mode fixed --absolute-tolerance-kN 5.0
```

## 小批量试跑

```powershell
.venv\Scripts\python.exe "Raw data file\CSV-general\infer_3floor_steel02_critical_yield.py" `
  --max-structures 1 `
  --max-waves 1 `
  --layouts 001 `
  --output-name trial_critical_yield_3floor.csv `
  --summary-name trial_critical_yield_3floor_summary.json
```

## 全量运行

全量规模约为：

```text
7904 个 3 层结构网格 * 8 种阻尼器安装方案 * 240 条地震波
```

且每个工况需要多次 OpenSees 时程分析。确认要全量运行时使用：

```powershell
.venv\Scripts\python.exe "Raw data file\CSV-general\infer_3floor_steel02_critical_yield.py" --confirm-large-run
```

脚本默认断点续跑：如果输出 CSV 已存在，会按 `case_id` 自动跳过已完成工况。

## 快速估计备用模式

脚本保留 `elastic_probe` 作为快速估计备用模式，但默认不使用：

```powershell
.venv\Scripts\python.exe "Raw data file\CSV-general\infer_3floor_steel02_critical_yield.py" --method elastic_probe
```

