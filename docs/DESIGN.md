# 系统设计文档（DESIGN）

## 1. 设计目标与约束

填埋场导气竖井群遥测存在以下工程难题：

- 不同填埋分区（如北区与南区）竖井采样到达顺序不一致，且存在停用封井与补齐填充记录；
- 抽气负压、CH4/CO2 比例及渗滤液液位在高基线偏移或单井零方差场景下容易发生有效数字抵消或除零异常；
- 极端气压骤降与空气侵入（高氧浓度尖峰）可能造成指数权重溢出或模型梯度污染；
- 微批梯度更新若按微批尺寸各自裁剪，会导致微批与全批训练结果出现漂移；
- 并发写入、迟到传感器撤回及检查点回滚若缺乏代际围栏，会使旧累加器覆盖新状态。

系统采用纯 Python 3.11 标准库实现，遵循单向依赖图（DAG）分层组织，所有跨子包交互严格通过各子包公开门面（`__init__.py`、`contracts.py`、`service.py`）进行。

## 2. 子包依赖拓扑

```text
well_cell_intake
   ├── leachate_gas_norm
   │      ├── flare_shard_fold ──► methane_grad_acc ──┐
   │      └── intrusion_guard ────────────────────────┼──► biogas_wal_ledger ──► cell_reconcile
   └──────────────────────────────────────────────────┴─────────────────────────► cell_reconcile
```

- 顶层 `pipeline.py` 负责协调各子包完成提交、回滚、撤回与诊断任务；
- `http_api.py` 将路由解析与 `ThreadingHTTPServer` 传输层解耦，便于单元测试直接校验路由行为；
- `cli.py` 暴露 `demo`、`bench`、`fault-replay`、`serve` 四个子命令。

## 3. 核心数值不变量机制

### 3.1 因果切片与掩码隔离

`well_cell_intake` 以 `cutoff_day` 与 `lookback_days` 定义采样窗口，拒绝 `sample_day > cutoff_day` 的未来记录，避免未来信息泄露。带有 `is_capped=True`、`is_padding=True`、哨兵编码或非有限数值的行在切片阶段被完全过滤并记入 `MaskAudit`，保证被屏蔽竖井对统计量与梯度贡献恒为零。

### 3.2 平移中心矩与气压稳健权重

`leachate_gas_norm` 在计算通道一阶与二阶中心矩前，先以通道最小值为锚点执行高精度平移差分，避免大偏移量相减造成的有效位损失；同时提供 `merge_channel_moments` 用于跨微批或跨分区合并，确保合并结果与单次全量计算一致。针对空分区与零方差通道，标记 `is_degenerate=True` 并返回有限零均值输出。气压骤降置信度权重通过对数域最大值平移与下界截断规避指数上溢与下溢。

### 3.3 固定尺度整数二分折叠与精确撤回

`flare_shard_fold` 将每个有效竖井的权重、特征加权和、产气梯度与堆龄量化为 `10^10` 固定尺度任意精度整数，按 `(cell_id, well_id, sample_day, sample_seq)` 规范排序后执行平衡二分树整数折叠。由于整数加法满足严格结合律与交换律，单井、微批、全批、乱序、多分区与含填充执行的折叠摘要与整数累加值保持逐位一致；迟到竖井撤回通过精确整数相减完成，不引入浮点残余误差。

### 3.4 微批梯度统一裁剪与代际围栏

`methane_grad_acc` 在单个 epoch 内以固定尺度整数累积各微批折叠梯度，直到 `finalize_epoch` 时才基于整轮累积梯度执行统一 L2 范数裁剪与堆龄衰减调度，消除微批尺寸差异引发的参数偏移。每个累加器绑定 `(epoch_version, fence_generation)`，一旦 `biogas_wal_ledger` 发生回滚或撤回并提升 `fence_generation`，旧累加器与旧门控请求均会被立即拒绝。

### 3.5 SQLite WAL 检查点与乐观并发控制

`biogas_wal_ledger` 启用 SQLite WAL 模式并使用 `BEGIN IMMEDIATE` 显式事务，持久化 `biogas_epochs`、`well_commits` 与 `intrusion_holds` 三张表：

- 相同 `batch_key` 重复提交直接返回既有回执（`idempotent_replay=True`），不重复计数；
- 提交前比对 `expected_epoch_version` 与 `expected_fence_generation`，冲突时抛出 `LedgerConflictError`；
- 回滚与撤回在事务内原子更新活动标记并递增 `fence_generation`，隔离下游失效状态。

## 4. 后续演进建议

1. **多租户填埋场目录隔离**：按场站 ID 拆分独立 WAL 数据库句柄与策略配置，支持多场站并行评估。
2. **异步抽气阀门控制反馈**：将隔离门控输出与现场抽气阀开度建议联动，形成可追踪的调阀工单接口。
3. **长周期快照归档与压缩**：针对超过数万轮的 `well_commits` 历史表引入按季度分区归档机制，控制磁盘占用。
