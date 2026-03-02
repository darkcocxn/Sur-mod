# Steel02 Fy_add 上下限推演结果

本目录集中保存 3 到 7 层模型在所有阻尼器安装情况、240 条地震波下的
Steel02 阻尼器屈服力 `Fy_add` 上下限推演结果。

推演依据：

```text
Fy_story_ref = K_base_1_4 * floor_height * frame_yield_drift_ratio
Fy_add_min   = Fy_story_ref * fy_add_min_ratio_to_steel01
Fy_add_max   = Fy_story_ref * fy_add_max_ratio_to_steel01
```

当前使用最新高屈服副本超参数：

```text
fy_add_min_ratio_to_steel01 = 1.0
fy_add_max_ratio_to_steel01 = 4.0
fy_add_num_options = 25
period_limit_sec = 0.9 s
```

## 结果索引

| 层数 | 安装情况数 | 地震波数 | 明细行数 | Steel02 已安装布置 Fy_add 范围 |
| --- | ---: | ---: | ---: | ---: |
| 3 | 8 | 240 | 1,920 | 3,750 ~ 64,000 kN |
| 4 | 16 | 240 | 3,840 | 3,750 ~ 64,000 kN |
| 5 | 32 | 240 | 7,680 | 3,750 ~ 64,000 kN |
| 6 | 64 | 240 | 15,360 | 3,750 ~ 64,000 kN |
| 7 | 128 | 240 | 30,720 | 3,750 ~ 64,000 kN |

全 0 安装布置表示未安装 Steel02 阻尼器，对应 `Fy_add = 0`。

## 文件命名

- `floor_N_all_layouts_240waves_summary.json`：第 N 层整体汇总。
- `floor_N_all_layouts_240waves_by_layout.csv`：3 层按安装情况汇总。
- `floor_N_all_layouts_240waves_by_floor_layout.csv`：4 到 7 层按安装情况汇总。
- `floor_N_all_layouts_240waves_layout_wave_detail.csv`：3 层安装情况 x 地震波明细。
- `floor_N_all_layouts_240waves_floor_layout_wave_detail.csv`：4 到 7 层安装情况 x 地震波明细。
