# EXP1 真实 Agentic Workload 特征与回放准备

在 SWE-TaskFlow 的 100 条独立任务轨迹中，重建了 4,120 次模型调用。相邻轮输入的潜在 Prefix Reuse 中位数为 97.44%。把上一轮可观测输出纳入历史并按 128 token 块对齐后，中位数为 98.80%。32K 配置可容纳 42.55% 的记录请求和 25 条完整会话。按每个会话的观测峰值估算，16 条 32K 连续前缀的工作集达到每 rank 42.80 GiB，已经接近并超过当前约 40 GiB 的 KV 分配。负载中的高复用和容量压力为后续测量实际状态周转提供了依据。

## 数据与采样

使用 JetBrains Research 发布的 SWE-TaskFlow SWE-Bench-Pro Agent 轨迹，revision 为 `a5ec6ad8428715a689ee62cf7cef82334773c958`。任务来自 SWE-bench Pro，提示来自配套 SWE-TaskFlow 数据集的 `5d13d3f8b2bb6d44e123c4ba4962104d7d10de66`。发布版有 25,200 行，每行是一条独立评测试验的已选轨迹。源端在有限次基础设施重试后选择代表该任务的尝试。主数据源公开可读，所需历史通过实际记录确认。 [数据集固定版本](https://huggingface.co/datasets/JetBrains-Research/SWE-TaskFlow-SWE-Bench-Pro-Trajectories/tree/a5ec6ad8428715a689ee62cf7cef82334773c958) · [上游论文](https://arxiv.org/abs/2610.09633)

先检查分层样本中的 8 条，覆盖 342 次记录调用。随后按模型 × 发布提示条件分层，使用 seed 42 随机行号并轮转分配 8–9 个样本。全样本每种模型各 25 条，提示条件分别为 Single 34、Split 33、Split+QA 33。去除 5 个重复任务候选，最终 100 个 `instance_id` 各出现一次。样本中 50 个通过原验证器、50 个未解决，100 条的运行状态均为 `successful`，该字段代表有正常评分的流程状态。25,200 行里的其他运行状态没有在样本出现，结论覆盖的是这批实际抽到的正常评测流程。Split+QA 层沿用发布标签，其中可能包括原样复用的 Split 流程。

用 Parquet 镜像与固定版本源分片的对象哈希核对发布索引。90 条通过无截断的 Viewer 行接口获取，10 条针对指定的 Parquet row group 按字节范围补取。计入已完成候选读取的载荷约 380 MiB，实际 100 条原始 JSON 约 251 MiB。全部入样行都保存身份与 SHA-256。备用数据源未被用作样本。 [来源清单](../workloads/swe-bench-pro/source_manifest.json) · [样本清单](../workloads/swe-bench-pro/sample_manifest.json)

源模型为 GPT-5.6 Luna、GPT-5.6 Terra、GPT-5.4 mini 和 Gemini 3.7 Flash，均以 Responses API 形状发布。Agent 版本为 mini-swe-agent 2.4.5，归档中 79 条使用 `HybridQAIssueAgent`，21 条使用 `InteractiveAgent`。Gemini 的 25 条轨迹贡献 2,016/4,120 次调用。以下整体请求统计按请求加权，长会话贡献更多观测。论文图中跨轮共享历史与新增工具返回的分解用作方法参考，本报告数值均从本次样本计算。 [模型条件分层](../workloads/swe-bench-pro/statistics/per-stratum.csv) · [vLLM × Mooncake 研究方法](https://vllm.ai/blog/2026-05-06-mooncake-store)

## 轨迹结构与重建质量

| 能力 | 状态 | 实际字段与证据 |
|---|---|---|
| 任务和会话身份 | Available / Reconstructable | `instance_id`、`trial_name`、模型、条件和运行号直接提供。由固定 revision 和源身份生成稳定的会话、请求与父请求 ID |
| 系统提示、用户消息和顺序 | Available | `messages` 数组保留角色与顺序，含实际交付的补充任务消息。`delivered_prompt_order` 与任务清单可交叉定位 |
| 逐轮输入可见历史 | Reconstructable | 源客户端每轮把之前的响应 `output` 展开成有序输入，去除日志 `extra`。原服务商最终 token 序列和内部模板为 Unavailable |
| Assistant 回复、工具调用与工具返回 | Available | 响应 `output` 中记录 `message`、`function_call` 与可见 `reasoning`。工具返回为关联的 `function_call_output.output`，`extra.raw_output` 仅作原始证据 |
| 工具定义 | Available / Unavailable | 2,104 次 GPT 调用有定义，2,016 次 Gemini 调用的响应未回显定义。调用名、参数和工具结果仍有记录 |
| 推理内容与生成 token | Available / Unavailable | 可见推理内容单存，1,979 次存在空推理项。隐藏推理经发布清理或不可见。逐轮与会话都有原服务商 usage 字段 |
| 源缓存统计 | Available | 请求及会话的原服务商 `cached_input_tokens` 单列保留，Qwen 仅计算 token Prefix 一致性 |
| 会话及调用时间 | Available / Partial | 会话起止为 100/100。4,120 次有 `created_at` 和 Agent 响应记录时间，2,104 次有原服务商 `completed_at` |
| 工具实际起止 | Unavailable | 有 `extra.timestamp` 的观察记录。源 Agent 在收集并格式化结果后落时间戳，缺少逐命令的执行起点与终点 |
| 截断、压缩与缺失调用 | Available / Unknown | 9 条工具观察标明源端省略过内容。服务商内部上下文转换不可观测。11 个会话累计报告 4,138 次中的 18 个调用未对应到发布响应 |

`original_messages` 保存可重建的源输入历史，`reconstructed_messages` 保存 Qwen 角色映射。工具调用按原顺序保留，参数的源字符串和解析对象均有记录，工具 ID 仍可用于配对。可见 reasoning 文本保存在结构化字段和确定性的 Qwen 助手内容段。Qwen 原生模板负责最终 tool 序列化，源端工具输出只用可见 `output`。源数据中的脱敏与省略保留。回放产物是目标模型下可核验的语义历史，精确复现的是目标 tokenizer 的序列化和 ID。用 EXP2-A.1 的 tokenizer 和 tokenizer_config 哈希核验原文件，并用 Transformers 5.14.1 对普通、Unicode 和工具消息模板进行逐 ID 对照。 [重建及质量标记](../workloads/swe-bench-pro/README.md) · [源客户端实现](https://github.com/SWE-agent/mini-swe-agent/blob/v2.4.5/src/minisweagent/models/litellm_response_model.py)

## 会话和请求分布

| 指标 | n | Mean | P50 | P90 | P95 | Min–Max |
|---|---:|---:|---:|---:|---:|---:|
| 每会话记录调用 | 100 | 41.2 | 30.5 | 83.5 | 104.1 | 7–167 |
| 会话首轮输入 token | 100 | 3,201 | 3,602 | 4,291 | 4,365 | 1,347–7,526 |
| 会话峰值输入 token | 100 | 63,507 | 44,665 | 129,265 | 169,862 | 9,464–275,185 |
| 每会话工具调用 | 100 | 49.4 | 41.5 | 93.1 | 112.1 | 7–167 |
| 每请求输入 token | 4,120 | 52,486 | 37,502 | 114,042 | 150,301 | 1,347–275,185 |
| 可观测输出 token，Qwen 口径 | 4,120 | 572 | 369 | 1,276 | 1,781 | 24–11,908 |
| 每请求输入/输出 token 比 | 4,120 | 260.8 | 120.9 | 692.2 | 1,002.1 | 1.65–3,702.48 |
| 相邻输入变化后缀 token | 4,020 | 1,500 | 1,090 | 3,274 | 4,050 | 58–11,960 |
| 每轮新收到的可见工具返回 token | 4,120 | 858 | 343 | 2,539 | 3,311 | 0–9,489 |

每条会话累计输入 P50 为 895,987 token，可观测累计输出 P50 为 6,567 token。每会话末轮输入减首轮输入的 P50 为 40,993 token。观察的重建输入未出现轮间缩短，源端内部压缩次数仍无数据。原模型报告输出的 P50 为 356 token，采用各自 tokenizer 和计费口径。Qwen 可见文本本身 P50 为 64 token，369 的可观测输出预算还计入工具和存在的推理内容及其序列化。 [会话统计](../workloads/swe-bench-pro/statistics/session-summary.csv) · [请求统计](../workloads/swe-bench-pro/statistics/request-summary.csv)

## Prefix Reuse 与 KV 需求

| 相邻轮指标 | n | P50 | P90 |
|---|---:|---:|---:|
| 相邻输入 LCP | 4,020 | 37,302 token | 113,672 token |
| 相邻输入 LCP / 当前输入 | 4,020 | 97.44% | 99.45% |
| 上轮输入与可观测输出的历史 LCP / 当前输入 | 4,020 | 98.99% | 99.94% |
| 128 token 块对齐后 / 当前输入 | 4,020 | 98.80% | 99.85% |

块对齐逻辑为 `floor(min(LCP, len(input) − 1)/128) × 128`，对应目标 vLLM 对末 token 的约束。相邻轮的输入长度加权共享比例为 97.21%。16–32K 输入的块对齐 P50 为 97.64%，4–8K 组为 75.73%。对任意两条会话首轮输入做 LCP 的 4,950 个组合中，跨会话共享 P50 为 640 token，P90 为 3,282 token。源定义未在同一会话内发生变化，在目标模板下仍可看到因工具返回和对话边界带来的 token 级变化。真实命中取决于状态是否还在合适的实例与缓存层上。 [各长度组](../workloads/swe-bench-pro/statistics/prefix-by-length.csv) · [跨会话首轮 LCP](../workloads/swe-bench-pro/statistics/inter-session-initial-prefix.csv)

Qwen2.5-14B 的 BF16 KV 每 token 为 192 KiB，两张 TP rank 平分为 96 KiB。逐请求输入逻辑 KV P50 为 6.87 GiB，总会话峰值逻辑 KV 的 P50 为 8.18 GiB。相邻轮每次可潜在复用 KV P50 为 6.87 GiB，各 rank 约 3.43 GiB。块对齐后剩余变化后缀的逻辑 KV P50 为 88.31 MiB。这里的字节量是模型状态容量。实际链路流量还需观察路由、命中、驱逐、恢复和重算。

沿用 EXP2-A.1 启动存档。P0/P1 各有 433,664 个 KV token 槽、3,388 个块和每 rank 39.70 GiB 注册设备内存。D0/D1 各有 437,120 个槽、3,415 个块和每 rank 40.02 GiB。下表每档在一个 TP2 实例中对不同会话无放回抽样 5,000 次，假设各会话的峰值输入加可观测输出同时驻留，向上按块取整，忽略跨会话共享。 [启动容量证据](../workloads/swe-bench-pro/capacity_reference.json) · [工作集分位数及超额比例](../workloads/swe-bench-pro/statistics/kv-working-set.csv)

| 假定驻留会话数 | 全长轨迹 P50 GiB/rank | 32K 连续前缀 P50 GiB/rank | 32K 完整会话 P50 GiB/rank |
|---:|---:|---:|---:|
| 4 | 21.97 | 10.85 | 8.27 |
| 8 | 45.05 | 21.45 | 16.45 |
| 16 | 92.27 | 42.80 | 32.88 |
| 32 | 185.89 | 85.44 | — |
| 64 | 373.75 | 170.67 | — |

32K 连续前缀的 16 会话场景中，92.96% 的抽样组合超过 D 的已分配 KV 容量。32K 完整会话共 25 条，16 条组峰值之和的 P50 为 32.88 GiB。若历史共享、分散到两个实例或等待工具时释放状态，实际瞬时占用将随策略变化。该估算提供容量边界，实际驱逐与恢复须由系统记录验证。

## 时间信息及 32K 回放覆盖

会话时长 P50 为 635.14 s。可观测到相邻请求的 provider created 时间间隔 4,020 组，P50 为 7 s、P90 为 24 s。完成时间齐全的 GPT 子集有 2,104 次调用，服务商创建到完成时长 P50 为 2 s、P90 为 8 s，时间戳以秒为粒度。Agent 记录响应到记录最后一条工具观察的区间有 4,020 组，P50 为 0.034 s、P90 为 4.50 s，包含工具执行和记录开销。Agent 响应到下一次服务商记录创建的间隔 P50 为 0.323 s、P90 为 5.11 s，两个时钟的近零差异受采样分辨率影响。32K 连续前缀中，这一工具阶段代理区间达到 10 s 的 131 轮，上一轮的理论驻留状态 P50 为 1.96 GiB/rank。独立评测试验时间不能推出实际生产到达率和并发重叠。 [时间字段统计](../workloads/swe-bench-pro/statistics/request-summary.csv) · [按暂停时长估算前状态](../workloads/swe-bench-pro/statistics/kv-retention-by-pause.csv)

| 上下文预算 | 可逐轮容纳 | 调用账目一致且全程可回放的会话 |
|---|---:|---:|
| 32,768（当前） | 1,753 / 4,120（42.55%） | 25 / 100 |
| 65,536（长度敏感性） | 3,040 / 4,120（73.79%） | 66 / 100 |
| 131,072（长度敏感性） | 3,812 / 4,120（92.52%） | 83 / 100 |

74 条会话至少有一轮超出 32K，首次超限轮次的 P50 是第 20 轮。另有 1 条在容量内但调用账目不一致。所有 100 条都至少有 6 轮已记录且符合预算的连续前缀。25 条完整会话含 379 次调用，中位调用数 13，峰值输入 P50 为 22,852。其余 75 条的相应 P50 为 40 次和 54,592 token，只用完整会话会偏向短流程。64K 和 128K 的数值来自长度筛选。更大模型上下文的可用性和并发成本仍需单独验证。 [长度分桶](../workloads/swe-bench-pro/statistics/request-length-bins.csv) · [覆盖敏感性](../workloads/swe-bench-pro/statistics/context-coverage.csv) · [保留与超限群组对照](../workloads/swe-bench-pro/statistics/eligibility-cohorts.csv)

## 后续回放建议

1. 从 25 条完整会话开始验证回放和埋点。在固定会话亲和及原始历史反馈下，核对 P 端实际计算 token、两侧前缀命中、D2D bytes、Decode-ready、E2E 与整轮输出吞吐。先用完整会话验证输入依赖，再用 100 条 32K 连续前缀候选覆盖长历史。对 11 条调用账目不一致的会话单列质量标签。
2. 对比低于和接近已分配容量的驻留工作集。前缀候选在 8 条时 P50 为 21.45 GiB/rank，16 条时为 42.80 GiB/rank，可用于人工挑选容量对照。以实际物理块数、P/D 每侧状态归属、空闲后命中/驱逐率、重算 token、H2D 与 D2H 实传字节跟踪压力。若基线出现可重复的状态丢失与重算，再判断 D 端保存和恢复是否值得作为下一组对照。
3. 原会话时间字段可支持会话内间隔基准子组。跨会话投放与工具间隔可作为受控实验因素，分别记录假设。若下一阶段目标是覆盖大部分原始长会话，32K 覆盖不足，按报告中的 64K/128K 长度统计评估独立部署资格。

## 图件与交付

| 图 | PNG | PDF | 数据 |
|---|---|---|---|
| 会话调用次数 | [PNG](../workloads/swe-bench-pro/figures/01-session-interaction-length.png) | [PDF](../workloads/swe-bench-pro/figures/01-session-interaction-length.pdf) | [CSV](../workloads/swe-bench-pro/figures/01-session-interaction-length.csv) |
| 输入、输出及合计长度 | [PNG](../workloads/swe-bench-pro/figures/02-input-output-lengths.png) | [PDF](../workloads/swe-bench-pro/figures/02-input-output-lengths.pdf) | [CSV](../workloads/swe-bench-pro/figures/02-input-output-lengths.csv) |
| 代表会话上下文变化 | [PNG](../workloads/swe-bench-pro/figures/03-context-evolution.png) | [PDF](../workloads/swe-bench-pro/figures/03-context-evolution.pdf) | [CSV](../workloads/swe-bench-pro/figures/03-context-evolution.csv) |
| 潜在 Prefix Reuse | [PNG](../workloads/swe-bench-pro/figures/04-potential-prefix-reuse.png) | [PDF](../workloads/swe-bench-pro/figures/04-potential-prefix-reuse.pdf) | [CSV](../workloads/swe-bench-pro/figures/04-potential-prefix-reuse.csv) |
| KV Working Set 与设备容量 | [PNG](../workloads/swe-bench-pro/figures/05-kv-working-set.png) | [PDF](../workloads/swe-bench-pro/figures/05-kv-working-set.pdf) | [CSV](../workloads/swe-bench-pro/figures/05-kv-working-set.csv) |
| 已观测会话内间隔 | [PNG](../workloads/swe-bench-pro/figures/06-recorded-intervals.png) | [PDF](../workloads/swe-bench-pro/figures/06-recorded-intervals.pdf) | [CSV](../workloads/swe-bench-pro/figures/06-recorded-intervals.csv) |

运行目录为 Coder 9443 CPU 工作区 `myc/shengxiang-cpu` 的 `/root/pd-kv-transfer/runs/exp1-swe-taskflow-20261208-r1/`。`raw/trajectories/` 保存 100 条采样轨迹，`processed/requests.jsonl.zst` 保存全部重建调用，`processed/replay_eligible.jsonl.zst` 保存 1,753 条 32K 连续前缀请求，`processed/sessions.jsonl` 可按完整会话标志筛选。归档同时包含来源、抽样、Tokenizer 身份、容量、统计和校验材料。此阶段的执行范围为 CPU 上的数据采样、重建和统计。 [复现入口](../workloads/swe-bench-pro/README.md) · [绘图代码](../workloads/swe-bench-pro/scripts/plot_workload.py)
