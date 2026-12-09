# EXP2-A.1 P/D 状态交接探索性实验

本次实验用于判断状态交接在 P/D 分离推理的请求关键路径上有多大，并观察其随上下文长度的变化。2026 年 12 月 8 日 21:46（北京时间），原矩阵在当前流式请求收齐 128 个输出 token 后停止接收新请求。原客户端紧接的一次连接由已关闭的代理入口拒绝，客户端原始错误保留，未计为设备或推理失败。四个 P/D 实例保温，对应代理用相同脚本及参数重新开放，仅执行覆盖缺失点的补采。

## 部署与测量口径

| 项目 | 生效配置 |
|---|---|
| 节点与设备 | 两台 Ascend 910B2。112 上 P0 用物理卡 4、5，P1 用 3、6。180 上 D0 用 0、1，D1 用 2、7 |
| 版本 | HUST vLLM `a67f6a5`，vLLM-Ascend `74f0c0a`，CANN/HCCL/HIXL 9.1.0，Mooncake NPU `0.3.13.post1`，Torch `2.13.0+cpu`，torch-npu `2.13.0rc1`，Triton Ascend `3.6.0` |
| 模型 | Qwen2.5-14B-Instruct，权重及 KV 均为 BF16，最大长度 32,768 |
| 并行与路由 | 2P2D，每实例 TP2，固定 P0→D0 和 P1→D1。全局并发 1 |
| 引擎 | Prefill Eager，Decode `FULL_DECODE_ONLY`，FCFS，块长 128，最大调度 token 8,192，最大序列数 64，显存比例 0.90，启用分块 Prefill 和前缀缓存，布局 `LBHNC` |
| 通信 | 请求级 `MooncakeConnectorV1`，Ascend Direct，P/D 物理设备之间的 KV 读取。四条 rank 路径均有独立设备内存校验、RoCE 计数和软件事件证据 |
| 输入输出 | 原实验的随机 token 生成方式和负载种子，保持 P/D 本地前缀命中为 0，每次输出 128 tokens，模型 seed 42 |

Prefill 和 Decode 的前向以 NPU 流上的事件计时，聚合时取各 rank 单请求前向累计跨度的较大值。该跨度包含流上算子、通信和空隙。两条读取 API 的最早进入至最晚返回构成请求级读取窗口，实际载荷取两个 rank 成功调用的描述符字节总和，有效带宽用总字节除以该窗口。独立探针在 8 MiB 载荷下捕获了设备侧 `HixlBatchGet`。探索样本中的读取窗口属于主机同步 API 观测，设备任务时间只在独立诊断中可见。完整版本、模型和路径证明见预检记录。[环境清单](../configs/environment_manifest.yaml) · [部署预检](EXP2_A1_REPORT.md)

在样本中，首个客户端输出来自 Decode。Decode 分配结束后等待远程状态，最晚的必要 rank 返回经调度器消费后才进入 Decode-ready。被这一串行等待包含的读取窗口记为可归因的暴露读取时间，Decode 等待远程 KV 的全段另行统计，其中还包含握手、排队和完成处理。两段有包含关系。TTFT、TTST、E2E 按客户端单调时钟计算，Decode-ready 的客户端起点使用实测节点偏移。余项保留在 Other / Unattributed。

## 原矩阵覆盖与最小补采

| Pair | 输入 token | 停止时有效 | 运行失败 | 补采目标 |
|---|---:|---:|---:|---:|
| P0→D0 | 2,048 | 0 | 0 | 20 |
| P0→D0 | 4,096 | 0 | 0 | 20 |
| P0→D0 | 8,192 | 100 | 0 | 0 |
| P0→D0 | 16,384 | 100 | 0 | 0 |
| P0→D0 | 30,720 | 0 | 0 | 20 |
| P1→D1 | 2,048 | 100 | 0 | 0 |
| P1→D1 | 4,096 | 100 | 0 | 0 |
| P1→D1 | 8,192 | 100 | 0 | 0 |
| P1→D1 | 16,384 | 100 | 0 | 0 |
| P1→D1 | 30,720 | 66 | 0 | 0 |

原矩阵有效样本共 666 条，另留存 70 条预热和 1 次停机连接拒绝。补采沿用 seed 42 在缺失配对中尚未投放的原序列，使配对差异可以用逐请求输入哈希匹配。三个新测量点各安排 3 条预热。已完成的点保留全部有效数据。

补采在 21:55 完成，实际执行 9 条预热及 60 条测量，60 条全部通过客户端与两路服务端事件关联。10 个点均达到最低覆盖，没有运行失败。P0→D0 五个长度的最终样本数为 20、20、100、100、20。P1→D1 为 100、100、100、100、66。累计 726 条有效样本。各点实际输出、含排空耗时、吞吐与配对相对变化见 CSV。全批次累计输出 92,928 tokens，从首个计时请求发出至最后一个计时 token 返回共 3,578.39 s，吞吐 25.97 tokens/s。全批次时间包含中间预热和调整计划时的停顿。[完整覆盖](../results/2026-12-08-exploratory/statistics/coverage.csv) · [分点吞吐](../results/2026-12-08-exploratory/figures/paired-throughput.csv)

## 基于已有 666 条的初步观察

8,192 输入 token 的首轮匹配点各输出 12,800 tokens。P0→D0 含排空用时 354.57 s，吞吐 36.10 tokens/s。P1→D1 用时 357.30 s，吞吐 35.82 tokens/s，相对 P0→D0 低 0.76%。16,384 输入 token 时，两组同样各输出 12,800 tokens，分别用时 493.12 s、496.21 s，吞吐 25.96、25.80 tokens/s，相对差约 −0.62%。

在覆盖五个长度的 P1→D1 上，从 2,048 到 30,720 token，Prefill 前向 P50 由 243.70 ms 增至 4,800.94 ms，读取窗口 P50 由 10.96 ms 增至 202.01 ms。跨五个点读取窗口约占 TTST 的 3.25%–5.77%。对应载荷从 384 MiB 增至 5.625 GiB。客户端与服务端关联结果保存在 CPU 归档的 `preliminary/`。

## 完整覆盖后的测量结果

表中时间和带宽均为逐请求 P50。暴露读取时间在本批次等于读取窗口。完整的均值、P50、样本标准差和各指标实际样本数见统计 CSV。

| Pair | 输入 | n | Prefill 前向 ms | 读取窗口 ms | 远程 KV 等待 ms | TTFT ms | TTST ms | Decode-ready ms | E2E ms | 有效带宽 Gbps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P0→D0 | 2,048 | 20 | 244.59 | 11.22 | 20.51 | 322.26 | 337.46 | 293.55 | 2,597.70 | 287.20 |
| P0→D0 | 4,096 | 20 | 476.37 | 20.04 | 31.42 | 577.31 | 591.98 | 545.58 | 2,887.09 | 321.45 |
| P0→D0 | 8,192 | 100 | 992.74 | 66.85 | 78.66 | 1,161.47 | 1,170.70 | 1,123.65 | 3,538.37 | 192.76 |
| P0→D0 | 16,384 | 100 | 2,193.60 | 118.93 | 138.98 | 2,463.73 | 2,466.26 | 2,415.90 | 4,923.88 | 216.92 |
| P0→D0 | 30,720 | 20 | 4,802.14 | 251.61 | 278.06 | 5,269.29 | 5,271.93 | 5,200.79 | 7,902.38 | 192.04 |
| P1→D1 | 2,048 | 100 | 243.70 | 10.96 | 20.17 | 322.29 | 336.26 | 292.26 | 2,616.10 | 293.95 |
| P1→D1 | 4,096 | 100 | 475.64 | 35.00 | 46.50 | 592.10 | 604.37 | 558.45 | 2,925.80 | 184.09 |
| P1→D1 | 8,192 | 100 | 994.96 | 67.10 | 78.82 | 1,162.96 | 1,170.75 | 1,123.14 | 3,563.85 | 192.03 |
| P1→D1 | 16,384 | 100 | 2,194.90 | 125.73 | 143.77 | 2,469.47 | 2,471.09 | 2,417.88 | 4,947.65 | 205.28 |
| P1→D1 | 30,720 | 66 | 4,800.94 | 202.01 | 225.31 | 5,225.40 | 5,228.01 | 5,153.55 | 7,933.46 | 240.03 |

[均值、P50、标准差与样本数](../results/2026-12-08-exploratory/statistics/mean-p50-stddev.csv)

| 输入 token | 每请求实际 KV 读取字节 | 两 rank 合计 |
|---:|---:|---:|
| 2,048 | 402,653,184 | 384 MiB |
| 4,096 | 805,306,368 | 768 MiB |
| 8,192 | 1,610,612,736 | 1.5 GiB |
| 16,384 | 3,221,225,472 | 3 GiB |
| 30,720 | 6,039,797,760 | 5.625 GiB |

两组实际载荷均与模型 48 层、8 个 KV 头、128 维、K/V BF16、两个 rank 合计的理论值一致。点级有效带宽 P50 在 184–321 Gbps，体现了两条读取路径同时工作的端到端载荷率。

## 关键路径与配对差异

- **绝对开销。** 各点暴露读取 P50 为 10.96–251.61 ms，完整的 Decode 远程 KV 等待为 20.17–278.06 ms。暴露读取占 TTFT 的 3.39%–5.89%，占 TTST 的 3.25%–5.77%，占客户端至 Decode-ready 的 3.69%–6.25%，占 E2E 的 0.42%–3.18%。比值先逐请求计算，再按点取 P50。
- **随长度的变化。** 输入扩大 15 倍时，Prefill 前向约增长 19.6 倍，读取时间也有明显增长。P0→D0 的 E2E 从 2.60 s 增到 7.90 s，P1→D1 从 2.62 s 增到 7.93 s。长输入的读取绝对耗时更大，读取在 TTST 中的比例在 4K–8K 一带达到本批次观察到的高点。
- **4K 配对差异。** 20 个相同输入中，P0→D0 和 P1→D1 的读取窗口 P50 分别为 20.04、34.32 ms。逐请求做差的 P50 为 12.75 ms，TTST 逐请求差的 P50 为 8.89 ms。两组 Prefill 前向 P50 约 476 ms，这个点适合继续观察传输与提交等待。
- **30K 对样本构成敏感。** 使用所有样本时，P0→D0 和 P1→D1 的读取窗口 P50 为 251.61、202.01 ms。限制到 20 个相同输入后变为 251.61、253.43 ms。两组全样本读取窗口的标准差各为 59.13、50.39 ms。当前数据支持继续观察同长度窗口的波动和 rank 完成差，配对差异的来源尚不能从这批数据确定。[逐输入匹配](../results/2026-12-08-exploratory/statistics/matched-pair-comparison.csv)

各点一次串行测量，样本数为 20–100。配对结果逐输入匹配，同长度样本总数不同时额外保留全样本描述。补采与原矩阵发生在不同时间段。配对拓扑、背景流量和测量时段均可能影响读取，因果归因需要另行控制。CPU 与 Decode 的直接往返测量给出约 ±0.06 ms 的时钟偏移半区间，节点内延迟使用单调时间。726 条有效请求均具备表中的核心计时。

## 图表与归档

1. Latency Breakdown 显示逐请求分解后的均值，误差条为总时延标准差。[PNG](../results/2026-12-08-exploratory/figures/01-latency-breakdown.png) · [PDF](../results/2026-12-08-exploratory/figures/01-latency-breakdown.pdf) · [CSV](../results/2026-12-08-exploratory/figures/01-latency-breakdown.csv)
2. Prefill Compute Time vs. State Transfer Time 显示前向设备流和读取窗口，可归因的暴露读取与原始读取窗口在本批数据重合。[PNG](../results/2026-12-08-exploratory/figures/02-transfer-vs-prefill.png) · [PDF](../results/2026-12-08-exploratory/figures/02-transfer-vs-prefill.pdf) · [CSV](../results/2026-12-08-exploratory/figures/02-transfer-vs-prefill.csv)
3. State Transfer Overhead Ratio 显示读取窗口对四个关键路径的逐请求占比。[PNG](../results/2026-12-08-exploratory/figures/03-transfer-share.png) · [PDF](../results/2026-12-08-exploratory/figures/03-transfer-share.pdf) · [CSV](../results/2026-12-08-exploratory/figures/03-transfer-share.csv)
4. Transfer Volume and Effective Bandwidth 显示合计和逐 rank 的实际载荷、读取耗时与有效带宽。[PNG](../results/2026-12-08-exploratory/figures/04-transfer-volume-bandwidth.png) · [PDF](../results/2026-12-08-exploratory/figures/04-transfer-volume-bandwidth.pdf) · [CSV](../results/2026-12-08-exploratory/figures/04-transfer-volume-bandwidth.csv)

CPU 工作区 `myc/shengxiang-cpu` 的归档位于 `/root/pd-kv-transfer/runs/exp2-a1-exploratory-20261208-r1/`。`source/` 保留原客户端数据，`supplement-client.jsonl` 保留补采原始流，`archive/` 存放完整双节点日志、Trace 和独立设备探针，`configs/` 保存冻结配置，`joined.jsonl` 与 `statistics/` 保存关联和统计，`SHA256SUMS` 用于核验。采样已经停止，推理实例继续保温，健康检查回执位于 `readback/retained-services.txt`。[绘图脚本](../scripts/plot_exp2_a1.py) · [配对统计脚本](../scripts/summarize_exploratory.py)
