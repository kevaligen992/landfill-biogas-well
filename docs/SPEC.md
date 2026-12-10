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

## 5. CLI 子命令契约

- `demo`：加载样例分区数据，执行提交、六形态一致验证与线性内存基线探测，输出结构化 JSON。
- `bench --items N --batches B`：执行合成遥测压测，输出 `throughput_items_per_sec`、`p95_ms` 与 `peak_memory_kb`。
- `fault-replay`：执行六形态一致验证与过期围栏/幂等重放/迟到撤回故障回放，所有校验通过时返回退出码 `0`。
- `serve --host H --port P --db PATH`：启动标准库多线程 HTTP 服务。

## 6. 二期扩展预留

1. **批量导入压缩流接口**：支持按 gzip JSONL 流式导入大规模历史竖井测点。
2. **自定义特征通道插件契约**：允许在四维基础通道之外注册硫化氢浓度或井口温度扩展通道。
