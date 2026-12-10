# 数据契约与接口规范（SPEC）

## 1. 竖井遥测输入契约（WellReading）

| 字段 | 类型 | 单位 / 取值 | 说明 |
| --- | --- | --- | --- |
| `cell_id` | `string` | 非空标识 | 填埋分区编号（如 `cell-north-01`） |
| `well_id` | `string` | 非空标识 | 导气竖井编号（如 `NW-01`） |
| `sample_day` | `int` | 采样日序号 | 超过 `cutoff_day` 的记录将被因果截断 |
| `sample_seq` | `int` | 序号 | 规范化排序与去重主键组成部分 |
| `vacuum_kpa` | `float` | `kPa` | 竖井抽气负压 |
| `ch4_pct` | `float` | `%` | 甲烷体积分数 |
| `co2_pct` | `float` | `%` | 二氧化碳体积分数 |
| `o2_pct` | `float` | `%` | 氧气体积分数，用于空气侵入门控 |
| `leachate_head_m` | `float` | `m` | 井内渗滤液液位高度（`0 <= head <= 60`） |
| `gas_flow_nm3h` | `float` | `Nm3/h` | 标况填埋气流量（`>= 0`） |
| `barometric_drop_kpa` | `float` | `kPa` | 采样窗口气压降幅 |
| `waste_age_years` | `float` | `year` | 所在填埋单元堆龄（`>= 0`） |
| `is_capped` | `bool` | 默认 `false` | 封井/停用掩码，为 `true` 时零贡献隔离 |
| `is_padding` | `bool` | 默认 `false` | 填充掩码，为 `true` 时零贡献隔离 |
| `sentinel_code` | `int` | 默认 `0` | 传感器异常哨兵码（默认 `-999`、`-1` 被隔离） |

## 2. 固定尺度整数折叠契约（CellFoldState）

- 量化尺度常量：`FIXED_SCALE = 10_000_000_000`（`10^10`），采用高精度十进制银行家舍入。
- 规范主键：`(cell_id, well_id, sample_day, sample_seq)`。
- 摘要校验：`fold_digest` 对活动井数、总权重整数、四维特征和整数、四维梯度和整数、产气和整数、堆龄和整数与有序 `well_token` 列表计算 SHA-256 前 24 位十六进制串。
- 撤回不变量：对已折叠状态执行 `retract_well_tokens(state, target_tokens)` 后的 `fold_digest` 与所有整数累计和，须与直接剔除目标竖井后重新折叠的结果完全相等。

## 3. SQLite WAL 账本表结构

- `biogas_epochs`：记录 `epoch_version`、`fence_generation`、唯一 `batch_key`、`fold_digest`、`active_wells`、`quarantined_wells`、`total_weight_scaled`、`sum_grad_json`、`weights_json`、`status`、`note`、`created_at_ms`。
- `well_commits`：逐井记录提交的 `well_token`、精确整数贡献向量、`active` 活动标志与 `retract_reason`。
- `intrusion_holds`：记录被空气侵入隔离门控拦截的竖井 `well_token`、`o2_pct`、`hazard_logit`、`reason` 与 `active` 状态。

## 4. HTTP API 契约

### 4.1 `GET /healthz`

返回 `200 OK`：

```json
{
  "status": "ok",
  "service": "landfill_biogas_well",
  "epoch_version": 0,
  "fence_generation": 0,
  "journal_mode": "wal"
}
```

### 4.2 `GET /routes`

返回 `200 OK` 及全部注册路由的 `method`、`path`、`summary` 列表。

### 4.3 `POST /api/v1/wells/commit`

请求体：

```json
{
  "batch_key": "north-2026-d120",
  "cutoff_day": 120,
  "lookback_days": 30,
  "micro_batch_size": 4,
  "expected_epoch_version": 0,
  "expected_fence_generation": 0,
  "readings": [ ... ]
}
```

成功返回 `200 OK`，包含 `receipt`、`mask_audit`、`fold_state`、`gradient_update` 与 `intrusion_summary`；乐观锁或围栏代际冲突返回 `409 Conflict`；参数缺失返回 `400 Bad Request`。

### 4.4 `GET /api/v1/wells/epochs`

可选查询参数 `include_rolled_back=true|false`，返回当前头指针、活跃权重、全部历史检查点与活跃隔离记录。

### 4.5 `POST /api/v1/wells/rollback`

请求体：`{"target_epoch_version": 0, "reason": "operator_rollback"}`。回滚至目标检查点并递增 `fence_generation`。

### 4.6 `POST /api/v1/wells/retract`

请求体：`{"well_tokens": ["cell-north-01:NW-01:d118:s1"], "reason": "sensor_drift"}`。原子标记已提交竖井为撤回状态、重算精确整数摘要并递增 `fence_generation`。

### 4.7 `POST /api/v1/cells/adjudicate`

请求体：`{"readings": [...], "cutoff_day": 120, "lookback_days": 30, "include_decisions": false}`。
对因果切片与掩码隔离后的活动读数按 `cell_id` 分组执行中位数/MAD 稳健基准裁决，返回 `200 OK`：

```json
{
  "adjudication": {
    "method": "cell_median_mad_adjudication",
    "digest": "24位十六进制",
    "total_readings": 90, "accepted_count": 80, "watch_count": 2, "extreme_count": 8,
    "policy": {"mad_scale_factor": 1.4826, "extreme_z_gate": 10.0, "watch_z_gate": 3.5, "...": "..."},
    "cells": [
      {"cell_id": "cell-leak-01", "sample_count": 48, "extreme_count": 8,
       "extreme_tokens": ["..."], "digest": "...",
       "channels": [{"channel": "vacuum_kpa", "center": -2.55, "scale": 0.19,
                     "median_abs_deviation": 0.13, "classical_mean": -6.27,
                     "classical_std": 8.58, "scale_source": "mad"}]}
    ]
  },
  "mask_audit": { "...": "..." }
}
```

裁决为规范活动读数集合的纯函数：输入乱序、任意分片切分或重复上报（经规范主键去重）时，`digest`、各分区 `center/scale` 与每井裁决完全一致。

### 4.8 `POST /api/v1/cells/adjudication-replay`

请求体：`{"n_healthy": 80, "n_leak": 8, "seed": 20261210}`。运行 15 种分片/乱序形态（`full`、`micro_size_*`、`per_cell`、`roundrobin_*`、`random_*`、`arrival_shuffled_*`）与 WAL 回滚至 epoch 0 后换分片续跑，返回 `AdjudicationConsistencyReport`；全部一致时 `all_passed=true`，且各形态 `fold_digest`、`sum_grad_scaled` 与更新权重逐位/容差一致。

## 5. CLI 子命令契约

- `demo`：加载样例分区数据，执行提交、六形态一致验证与线性内存基线探测，输出结构化 JSON。
- `bench --items N --batches B`：执行合成遥测压测，输出 `throughput_items_per_sec`、`p95_ms` 与 `peak_memory_kb`。
- `adjudicate --healthy H --leaks K --items N`：执行极端漏气高氧井场景的分区裁决、15 形态分片/乱序与回滚续跑台账一致性套件，并输出万口（默认 `N=10000`）裁决 epoch 的 `elapsed_ms`、`throughput_items_per_sec`、`peak_memory_kb` 与 `bytes_per_item_peak`；校验通过退出码 `0`，否则 `1`。
- `fault-replay`：执行六形态一致验证与过期围栏/幂等重放/迟到撤回故障回放，所有校验通过时返回退出码 `0`。
- `serve --host H --port P --db PATH`：启动标准库多线程 HTTP 服务。

## 6. 二期扩展预留

1. **批量导入压缩流接口**：支持按 gzip JSONL 流式导入大规模历史竖井测点。
2. **自定义特征通道插件契约**：允许在四维基础通道之外注册硫化氢浓度或井口温度扩展通道。

## 7. 分区基准裁决契约（cell_adjudication）

- 估计量：每分区、每通道（`vacuum_kpa`、`ch4_co2_ratio`、`leachate_head_m`、`gas_flow_nm3h`）以排序中位数为中心 `center`，以 `1.4826 × median(|x-center|)` 为稳健尺度 `scale`；MAD 退化为零时回退到绕中位数的总体标准差，再退化为 `is_degenerate`（z 恒为 0）。
- 裁决状态：`baseline_accepted`（稳健 `|z| <= watch_z_gate=3.5` 且无氧/比值异常）、`baseline_watch`（中度偏离或 `o2 > 2.0` / 比值亏缺）、`extreme_leak`（`o2 > 5.0`、`ch4/co2` 崩塌伴高氧、或任意通道稳健 `|z| > extreme_z_gate=10.0`），后者 `isolation_weight=0` 并进入 `extreme_tokens`。
- 基准使用方式：裁决结果适配为每分区 `CellNormSummary`（`mean=center`、`std=scale`），`normalize_slice(reference_by_cell=...)` 按 `cell_id` 选择基准；防护衰减仍由 `intrusion_guard` 基于稳健 z 与原始氧/比值计算，最终折叠权重为 `guard_attenuation × adjudication_isolation`。
- 一致性不变量：裁决只依赖规范活动读数集合（内部按 `(cell_id, well_id, sample_day, sample_seq)` 排序、统计量基于排序值），因此任意分片切分、乱序上报、微批尺寸、填充隔离与回滚后续跑得到相同 `adjudication_digest`；该摘要随 epoch 原子写入 `cell_adjudication_checkpoints` 表（`epoch_version, batch_key, report_digest, cell_count, extreme_count, report_json, created_at_ms`），并由 `CommitReceipt.adjudication_digest` 回传。
- 性能边界：裁决为每通道 `O(N log N)` 排序 + 线性裁决，纯标准库；万口竖井全流程压测不得使 `bench`/`adjudicate --items 10000` 的耗时与 `peak_memory_kb` 显著高于既有基线（回归测试以宽松绝对上界守门：单次万口裁决 epoch `< 30s`、峰值 `< 120MB`、每井峰值 `< 32768 B`）。
