> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 填埋场导气竖井渗滤液产气微批梯度累积与批不变评估

面向垃圾填埋场导气竖井群与渗滤液液位遥测场景的 Python 3.11 纯标准库数值对齐引擎。系统在单井、微批、全批、乱序、多分区分片与含封井填充等执行形态下，维持产气模型梯度累积、统计标准化与 SQLite WAL 检查点账本的一致性。

## 本地运行与探测

项目仅依赖 Python 3.11 标准库，无需安装第三方包。

运行全量单元测试：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
pytest -q
```

执行 CLI 探测命令（演示、基准压测、故障回放与 HTTP 服务）：

```bash
PYTHONPATH=src python3 -m landfill_biogas_well.cli demo
PYTHONPATH=src python3 -m landfill_biogas_well.cli bench --items 400 --batches 5
PYTHONPATH=src python3 -m landfill_biogas_well.cli adjudicate --healthy 80 --leaks 8 --items 10000
PYTHONPATH=src python3 -m landfill_biogas_well.cli fault-replay
PYTHONPATH=src python3 -m landfill_biogas_well.cli serve --host 127.0.0.1 --port 8080
```

`adjudicate` 子命令在含剧烈漏气高氧井的极端样本上执行 15 种分片/乱序形态一致性校验、WAL 回滚续跑台账校验，并输出万口竖井的耗时、吞吐与 `peak_memory_kb` 压测指标；全部裁决不变量通过时退出码为 `0`。

## 系统架构与核心子包

源码位于 `src/landfill_biogas_well/`，由八个单向无环（DAG）的业务子包与顶层编排构成：

- `well_cell_intake`：导气竖井与渗滤液液位遥测切片、采样日因果截断、封井/填充/哨兵掩码零贡献隔离，以及规范化分区-竖井排序。
- `leachate_gas_norm`：抽气负压、CH4/CO2 体积比与渗滤液液位的平移中心矩标准化、零方差与空分区保护，以及极端气压骤降下的稳健置信度权重计算。
- `cell_adjudication`：面向剧烈漏气高氧井的**分区基准裁决**。以全区分组的中位数 + MAD（`1.4826` 一致性系数）稳健中心/尺度作为规范化基准（50% 崩溃点，极端井无法拉偏基准），并对每口井给出 `baseline_accepted / baseline_watch / extreme_leak` 裁决与确定性隔离权重；裁决是规范活动读数集合的纯函数，任意分片切分、乱序上报、微批尺寸与回滚续跑都得到同一 `adjudication_digest` 与折叠摘要。
- `flare_shard_fold`：基于 `10^10` 固定尺度整数的规范化二分归约折叠，保证顺序、批大小、分区拆分与填充隔离下的精确数值一致，并支持迟到竖井的精确整数撤回。
- `methane_grad_acc`：产气模型微批梯度累积、统一 L2 范数裁剪、填埋堆龄衰减调度与 epoch 代际围栏校验。
- `intrusion_guard`：空气侵入与氧浓度尖峰异常井衰减及隔离门控、极端风险分数的对数域防溢出归一化，以及过期 epoch 拒绝。
- `biogas_wal_ledger`：基于 SQLite WAL 的三表检查点账本（`biogas_epochs`、`well_commits`、`intrusion_holds`）外加 `cell_adjudication_checkpoints` 裁决快照表，实现 `BEGIN IMMEDIATE` 乐观锁、幂等批次去重、迟到竖井撤回与回滚围栏隔离。
- `cell_reconcile`：六形态（单井、微批、全批、乱序、多分区、含填充）数值一致验证器、极端偏差样本的 15 形态分片/乱序 + 回滚续跑台账一致性套件、`tracemalloc` 线性内存基线探针与故障回放套件。

## HTTP API 路由

`ThreadingHTTPServer` 默认监听 `8080` 端口，提供以下 JSON 接口：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/healthz` | 探活与 WAL 账本当前 epoch/fence 状态 |
| `GET` | `/routes` | 返回可用 HTTP 路由目录 |
| `POST` | `/api/v1/wells/commit` | 提交导气竖井微批遥测并写入检查点 |
| `GET` | `/api/v1/wells/epochs` | 查询历史检查点、模型权重与隔离井记录 |
| `POST` | `/api/v1/wells/rollback` | 回滚至指定 epoch 并提升围栏代际 |
| `POST` | `/api/v1/wells/retract` | 按 `well_tokens` 撤回已提交的迟到或故障竖井 |
| `POST` | `/api/v1/cells/adjudicate` | 对遥测执行分区中位数/MAD 稳健基准裁决（不写入账本） |
| `POST` | `/api/v1/cells/adjudication-replay` | 运行极端样本多分片/乱序/回滚续跑一致性套件 |

`POST /api/v1/wells/commit` 请求体可选 `baseline_mode`（默认 `"robust"` 启用分区稳健裁决；`"classical"` 保留旧的全区平移矩校准）与 `include_adjudication_decisions`（默认 `false`，响应仅含每分区基准、极端井令牌与摘要）。成功响应新增 `adjudication` 裁决报告，`receipt.adjudication_digest` 与账本 `cell_adjudication_checkpoints` 快照一致。

## 二期演进方向

当前版本聚焦单机可复现的微批数值对齐与检查点管理，后续可在以下方向继续扩展：

1. **多场站跨分区增量同步**：在现有固定尺度整数折叠状态之上增加场站级快照交换协议，支持离线边缘节点合并。
2. **季节性湿度与降雨联动特征**：将填埋场降雨渗滤量与覆膜压差纳入 `leachate_gas_norm` 多通道耦合校正。
3. **在线漂移告警与自动重训触发**：结合 `intrusion_holds` 频次与残差滑动窗口，自动触发回滚后的基线重标定任务。

## 容器化部署（可选）

如需以单容器方式运行 HTTP 服务，可使用根目录 `Dockerfile` 与 `docker-compose.yml`（默认将宿主机 `18434` 映射至容器 `8080`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18434/healthz
docker compose down
```
