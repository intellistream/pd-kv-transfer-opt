# EXP2-C.2 D 端跨轮状态恢复机制与完整分层缓存实测

运行标识为 `exp2-c2-20261210-r1`。对照复用 `exp2-c-20261209-r1` 的 B3 窗口。两者使用同一 32 Sessions Replay Manifest、Qwen2.5-14B-Instruct、TP2、128K YaRN 上下文、原生路由和 600 秒正式窗口。C.2 仅修改 MultiConnector 的 Decode 加载选择和完成通知，并让 OffloadingConnector 先于 MooncakeConnector 选择连续 Token 前缀。

## 结论摘要

D 端跨轮 DRAM 恢复已经实际生效。115 条完成的 measured 请求产生 5,170,816 个 D 端本地恢复 Token，对应 236 个 TP Rank H2D 任务和 **946.81 GiB** 数据量。D 端 DRAM 命中率按输入 Token 计为 **93.97%**，HBM 内部命中率为 **5.26%**。

同一批 115 条跨轮请求全部同时使用了 H2D 和 RDMA。D 端先恢复本地连续前缀，再把剩余 **130,918 Token** 从 P 端经 RDMA 取回。完成请求的 D 端 RDMA 总量从 EXP2-C B3 的 **1,761.66 GiB** 降至 **33.33 GiB**，下降 **98.11%**；两轮完成集合分别为 195 和 117 条，不能将总量降幅直接解释为单个请求的重传消除率。109 条同轨迹请求的 RDMA 总量减少 **899.79 GiB**。

跨轮恢复减少远端传输，但没有改善 B3 的整体吞吐。C.2 含排空吞吐为 **53.69 Token/s**，EXP2-C 为 **104.59 Token/s**，下降 **48.67%**。D 端 DRAM→HBM 任务的中位执行时间为 2.66–3.04 秒，单请求 D restore wait P50 为 **6.27 秒**，P restore wait P50 为 **7.22 秒**。当前主要瓶颈转向 P/D 两侧的本地状态恢复、D 分配等待和恢复后的供给链。RDMA 只有很小的后缀载荷，已经不再是主要暴露开销。

## 功能修正

补丁位于 `patches/multi_connector-exp2-c2.patch`，生成脚本为 `instrument_multi_connector.py`。实际运行通过外部模块 `exp2c2_multi_connector` 加载修正后的 MultiConnector，其他 vLLM 与 vLLM-Ascend 模块继续使用 EXP2-C 冻结包路径。

| 问题 | 修正 |
| --- | --- |
| 一个请求只能选择一个外部加载器 | 按子 Connector 顺序划分连续 Token 区间，前一个已声明区间之后的 Token 交给下一个 Connector |
| H2D 与 RDMA 目的地范围可能重叠 | 每个子 Connector 只收到自己的 Token 数，Mooncake 从 H2D 前缀结束后开始传输 |
| 任一子 Connector 完成即可解除等待 | 把该请求选中的 Connector 索引发布到 Worker 侧。所有选中项完成后才返回 `finished_recving` |
| Mooncake 零字节释放回执会解除 H2D 等待 | 未选中的 Connector 回执不满足请求加载集合，只保留其内部 P 端资源释放作用 |
| 调度器可能以 0 外部 Token 探测分配 | 0 Token 分支清空未提交的拆分计划，后续 lookup 可以重新选择 |
| TP Rank 完成语义 | 继续使用 vLLM `KVOutputAggregator` 的 world-size 计数，所有相关 Rank 返回同一请求后才向调度器发布完成 |

CPU 检查覆盖前缀拆分、目的地不重叠、子加载器 AND 完成以及释放回执隔离。结果文件为 `results/analysis/concurrent_sources.csv` 和 `results/analysis/source_summary.csv`。

## 最小正确性检查

使用冻结 Manifest 的两轮同一会话。第一轮为 29,536 Token。完成异步 D2H 后，仅清空四实例 HBM Prefix Cache，保留 DRAM。第二轮为 30,403 Token，共享 29,536 Token 历史前缀。

| 路径 | Token | 证据 |
| --- | ---: | --- |
| D HBM 命中 | 0 | `decode_cache_lookup.cache_hit_tokens=0` |
| D DRAM→HBM | 29,440 | `kv_load_planned` 中 OffloadingConnector 的 `token_count` |
| P→D RDMA | 963 | 同一请求 MooncakeConnector 的 `token_count`，偏移为 29,440 |
| 完成顺序 | H2D + RDMA | Mooncake 完成后 `remaining_connectors=1`，Offloading 完成后 `remaining_connectors=0` 才出现 `kv_load_ready` |

该检查确认 Decode-ready 依赖全部选中加载器。释放通知与数据就绪通知已分离。

## 正式实验配置

| 项目 | 实际值 |
| --- | --- |
| 软件 | EXP2-C 原有 vLLM、vLLM-Ascend、Mooncake |
| 模型 | Qwen2.5-14B-Instruct BF16 |
| 拓扑 | P0→D0、P1→D1，各实例 TP2 |
| 上下文 | 131,072，YaRN factor 4，原始位置上限 32,768 |
| P/D HBM | P 433,664 Token/实例，D 437,120 Token/实例 |
| DRAM | 256 GiB/TP2 实例，每 Rank 137,430,564,864 Byte，即 127.99 GiB、10,922 块 |
| Connector 顺序 | 两侧均为 OffloadingConnector → MooncakeConnectorV1 |
| H2D/D2H | NPUOffloadingSpec，`offload_prompt_only=false`，原生 LRU，异步 DMA |
| RDMA | MooncakeConnectorV1、Ascend Direct |
| Sessions | 32 |
| 正式窗口 | 600 秒，仅一次 |
| 输出预算 | 沿用冻结 Replay Manifest 的逐请求参考输出 Token 数 |
| P/D 配对 | 固定 P0→D0、P1→D1 |

初始启动曾遇到 CANN `PYTHONPATH` 重建错误和旧 AOT 缓存反序列化为空函数的问题。C.2 为 Decode 生成了新的编译缓存，随后 B3 使用该缓存启动。模型、编译策略、容量和通信参数没有变化。失败轮、两次正确性脚本失败和一次保留 HBM 命中的检查均记录在 `failed-initial-notes.md`。

## 样本覆盖与有效数据

| 类别 | 数量 |
| --- | ---: |
| 正式窗口提交 | 125 |
| 窗口内完成 | 93 |
| 排空完成 | 24 |
| 完成合计 | 117 |
| 未完成并在排空上限后停止 | 8 |
| 失败 | 0 |
| 窗口内完成的 Warm-up | 31 |
| 完成请求实际输出 | 38,473 Token |

正式窗口内另有 31 条 Warm-up 请求完成。本文的请求级均值、P50 和标准差只使用 117 条 complete measured 请求。8 条未完成请求的原始事件继续保留，未计入完成请求分布。正式窗口只运行一次，不提供可靠 P95/P99 推断。

## 整体性能与 EXP2-C 对照

| 指标 | EXP2-C | EXP2-C.2 | C.2 相对 C |
| --- | ---: | ---: | ---: |
| 正式提交 | 199 | 125 | −37.19% |
| 完成请求 | 195 | 117 | −40.00% |
| 未完成 | 4 | 8 | — |
| 输出 Token | 75,136 | 38,473 | −48.79% |
| 含排空吞吐 | 104.59 Token/s | 53.69 Token/s | −48.67% |
| TTFT P50 | 64.86 s | 90.72 s | +39.86% |
| TPOT P50 | 72.32 ms | 118.52 ms | +63.89% |
| E2E P50 | 87.24 s | 117.39 s | +34.56% |
| 最后完成时刻 | 718.38 s | 716.64 s | −1.74 s |

两轮完成集合不同，原始总体差异还包含完成选择变化。109 条同轨迹请求的等量敏感性分析仍显示相同方向，TTFT 差值 P50 为 **+36.16 秒**，TPOT 为 **+42.61 ms**，E2E 为 **+45.01 秒**，RDMA 载荷差值 P50 方向为下降。等量请求总 RDMA 载荷少 **899.79 GiB**。

## D 端状态来源与去重

| 角色 | 类别 | 请求 | 同请求含 H2D 和 RDMA | H2D Token | RDMA Token |
| --- | --- | ---: | ---: | ---: | ---: |
| D | 跨轮恢复 | 115 | 115 | 5,170,816 | 130,918 |
| D | 首次远端加载 | 2 | 0 | 0 | 43,786 |
| P | 跨轮恢复 | 115 | 0 | 4,953,856 | 0 |
| P | 首次远端加载 | 2 | 0 | 0 | 0 |

measured 完成请求中未观察到同一请求抢占后的 H2D 恢复。表中结果全部来自跨轮历史状态恢复或首次远端加载。H2D 与 RDMA 按逻辑 Token 范围拆分，D 端同一请求没有重复写入同一范围。

## D 端三类状态周转任务

| 实例 | 任务 | Rank 任务 | 请求 | GiB | 执行 P50 | 排队 P50 | 有效带宽 P50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D0 | H2D | 142 | 71 | 613.92 | 2,660.36 ms | 90.14 ms | 11.23 Gbps |
| D1 | H2D | 88 | 44 | 332.88 | 3,038.05 ms | 89.09 ms | 9.06 Gbps |
| D0 | RDMA | 146 | 73 | 22.03 | 8.76 ms | 2.22 ms | 87.41 Gbps |
| D1 | RDMA | 88 | 44 | 11.30 | 10.16 ms | 3.04 ms | 88.12 Gbps |
| D0 | D2H | 428 | 73 | 23.70 | 1.33 ms | 100.05 ms | 85.46 Gbps |
| D1 | D2H | 392 | 44 | 13.85 | 1.20 ms | 96.52 ms | 90.43 Gbps |

P 端 H2D 总量为 **907.08 GiB**，P/D H2D 合计 **1,853.88 GiB**。D 端三类任务合计传输 **1,017.68 GiB**。D2H 的 measured rank 任务均在被关联请求结束前完成。

RDMA 任务载荷较小，中位执行时间约 9–10 ms。H2D 单任务中位执行时间为 2.66–3.04 秒。两组载荷大小和分块方式不同，不能直接据此得出“H2D 每字节比 RDMA 慢”的结论。可以确认的是，实际完整分层路径中的本地恢复贡献了主要绝对耗时。

## 关键路径

| C.2 阶段 | P50 |
| --- | ---: |
| P queue excluding restore | 6.87 s |
| P forward | 0.378 s |
| P DRAM restore wait | 7.22 s |
| D allocation | 6.45 s |
| D DRAM restore wait | 6.27 s |
| D handoff wait | 6.28 s |
| D forward | 11.18 s |
| Proxy dispatch | 0.895 s |
| TTFT | 90.72 s |
| TPOT | 118.52 ms |
| E2E | 117.39 s |

D restore wait 和 D handoff wait 包含相互覆盖的同一等待链，不能相加。D allocation、状态准备和恢复后供给共同主导 C.2 的 TTFT。RDMA API 本身的 P50 只有毫秒级，远端传输不再是主要暴露项。

## 并发与重叠

115 条跨轮请求全部在同一请求中同时选择 H2D 和 RDMA。按同一 Rank 的 H2D 任务时长截断后，H2D 与 RDMA 的执行重叠比例均值为 **0.234%**，最大值为 **1.350%**。RDMA 后缀通常先完成，H2D 前缀继续运行，完成通知会继续等待 H2D。

D0 的 H2D 与模型 Forward 重叠均值为 **129.95 ms**，D1 为 **138.51 ms**。D2H 与模型 Forward 的重叠均值分别为 **6.81 ms** 和 **10.23 ms**。这些是时间交集，不证明资源竞争或因果减速。D2H 与 H2D 的重叠均值较低，D2H 尚未表现出明显的直接阻塞。

同一请求的 H2D 与 RDMA 虽然同时存在，但负载极不对称。把小 RDMA 后缀与大 H2D 前缀当作两个等权任务进行联合调度，不能解释当前吞吐下降。更值得验证的是 H2D 的串行化、分块提交、rank 间不均衡以及 D allocation 与恢复完成的协同。

## 两组 P/D 配对差异

| 配对 | 完成请求 | TTFT P50 | TPOT P50 | D DRAM 命中率 | D handoff wait P50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| pair0 / D0 | 73 | 73.66 s | 128.42 ms | 93.97% | 6.23 s |
| pair1 / D1 | 44 | 121.80 s | 110.68 ms | 94.97% | 7.46 s |

D0 承担 613.92 GiB H2D，D1 承担 332.88 GiB。pair1 完成数较少且 TTFT 更高，pair0 的 TPOT 更高。两条配对的工作量和请求长度不同，单次正式窗口只能把这些差异保留为观测，不能据此归因于硬件或连接器。

## 对六个问题的回答

### 1. D 端跨轮状态恢复是否真正生效

是。115 条完成请求产生 5,170,816 个本地恢复 Token、236 个 rank H2D 任务和 946.81 GiB 本地恢复载荷。最小正确性检查还在 HBM 清空后直接观察到同一请求的 29,440 Token H2D 和 963 Token RDMA。

### 2. D 端 DRAM Cache 消除了多少 RDMA 重传

两轮完成请求的 D RDMA 总量从 1,761.66 GiB 降至 33.33 GiB，减少 **1,728.33 GiB（98.11%）**；由于完成集合不同，这一比例同时受请求数量和构成影响，不能作为单请求重传消除率。109 条同轨迹请求的 RDMA 总量减少 **899.79 GiB**。本地 DRAM 命中后仍需传输 130,918 Token 的远端后缀。

### 3. 本地 H2D 与远端 RDMA 的代价

H2D 任务执行 P50 为 2.66–3.04 秒，RDMA 为 8.76–10.16 ms。H2D 有效带宽 P50 为 9.06–11.23 Gbps，RDMA 为 87.41–88.12 Gbps。两者载荷大小不同，报告只比较实测任务形态。请求级 D restore wait 为 6.27 秒，RDMA 远端 API 的暴露是毫秒级。

### 4. 三类任务是否自然并发、等待和竞争

H2D 与 RDMA 在同一请求中自然并发，115 条请求全部出现。实际执行交集很小。H2D 与模型 Forward 有几十到百余毫秒交集。D2H 与 Forward 有约 7–10 ms 平均交集。H2D 排队尾部和 D allocation 等待显示明显积压，但现有单轮观测不能把减速直接归因于某一类任务对另一类任务的资源竞争。

### 5. 完整分层缓存下当前最主要的瓶颈

主要瓶颈是 P/D 两侧 DRAM→HBM 恢复和 D 状态准备链。P queue excluding restore 为 6.87 秒，P restore wait 为 7.22 秒，D allocation 为 6.45 秒，D restore wait 为 6.27 秒。RDMA 已缩小为轻量后缀。完整分层缓存把远端传输变成了本地 DMA 与调度等待，但吞吐没有同步改善。

### 6. 是否存在值得进一步研究的三类任务协同优化空间

存在，但目标应优先放在 H2D 调度、分块和各 Rank 完成同步，而不是给三类任务加入固定优先级。需要进一步做控制变量实验，确认 H2D 任务是否被串行提交或设备队列阻塞，D allocation 是否能够提前完成，以及 D2H 是否会延迟后续 H2D。当前数据不足以证明联合调度一定带来收益。

## 图表与数据

- [Overall Performance](results/figures/figure1_overall_performance.png)，C 与 C2 的吞吐、TTFT、TPOT 和 E2E。
- [State Turnover](results/figures/figure2_state_turnover.png)，四实例三类任务的次数、载荷和执行时间。
- [Latency Breakdown](results/figures/figure3_latency_breakdown.png)，P/D 恢复、交接、Forward 和排队阶段。
- [Resource Timeline](results/figures/figure4_resource_timeline.png)，HBM、DRAM、MAC 带宽与状态容量。
- [Task Interference & Overlap](results/figures/figure5_task_interference_overlap.png)，同 Rank 计算交集、跨请求 D2H 重叠、同请求 H2D/RDMA 交叠和任务耗时。

原始节点归档、CPU 分析中间文件、Warm-up 与未完成请求、端口采样、时钟校准、未发布 Trace 和失败轮记录位于 Coder 9443 CPU 工作区：

`/root/pd-kv-transfer/runs/exp2-c2-20261210-r1/`

## 限制

本轮按探索性要求只运行一次 600 秒窗口，P50 和均值比 P95 更可靠。完成集合与 C 不同，总体吞吐和延迟差值包含负载完成选择变化。109 条同轨迹请求的敏感性分析只用于核对方向，不能替代多轮重复。H2D、D2H、RDMA 与 Forward 的交集来自时间重叠，不能单独证明资源竞争。实验停止后未进入任何优化实现或后续扫描。
