# 开发说明

本文件随项目进展更新。实验目标、已验证结果和后续假设分别见 [结果](docs/results.md) 与 [模拟器](docs/simulator.md)。

- 按 [研究七步法](docs/research-seven-steps.md) 维护问题、证据、现有方法局限、唯一 key idea、设计、对照及结论。得到反例时更新主张和实验优先级。把机制代理、支持范围和同平台实测分开记录。
- r69/r78 的 100/200 Gbps 和 r43 的 254 条常规长会话请求提供历史实测参考。按 P 与 D 的阶段时序解释供给和最后完工链。当前使用本地 CPU 和已归档 trace，实机计划等待 NPU。 [NPU 实测数据](results/2026-11-24-native-npu-reference/README.md) · [主实验计划](docs/terminal-throughput-plan.md)
- 优先用已发布的 r14 事件重算，核对同一请求在客户端、代理、调度器、worker、原生 API 和设备事件里的关联。避免重复计入有包含关系的阶段。
- 实机主路线为两台 8 卡 910B2 上的官方 vLLM、vLLM-Ascend 与 Mooncake NPU wheel。Attention TP4 和 expert EP4 共用每实例四张卡。高命中诊断关闭 P 本地 APC，原会话另有启用 APC 的对照。
- 当前部署 baseline 沿用 r43 的 vLLM + vLLM-Ascend + Mooncake、双侧 APC、D 原生重算调度器、自然 EOS、原生路由与上游 HTTP keepalive，使用 `two-sided-8gib-local-first/v1` 的 Store 布局。P/D 每个模型 rank 各贡献 8 GiB，每侧八个模型 rank，主机各 64 GiB，总计 128 GiB。两侧开启 `preferred_segment` 和 `prefer_alloc_in_same_node`，本地 staging 为 32 MiB。容量和布局变更需用户明确授权。新实验统一用维护仓库的生成器和模板，通过两侧 `state.json` 校验布局身份。历史单侧池生成器与 r14/r43 归档用于历史复现。 [当前基线](docs/decode-apc-baseline.md) · [r43 历史归档](docs/r43-native-decode-apc.md)
- Basin 窗口 v1、r69 集中回读和 r43 常规长会话均按双向限速执行。P、D 两端各八口出站使用同一档，每端聚合 100 或 200 Gbps，两端分别留读回与恢复回执。r69 的 400 Gbps 余量诊断也使用双向限速。 [主实验计划](docs/terminal-throughput-plan.md)
- 下一次上机依次完成 r43 和 r69 各四轮正式对照，再执行 Basin 窗口 v1。Basin 各条件共用每档的 `steady`，先跑十个自然完成臂。短会话终止组通过一次原生取消及资源释放检查后加两个终止臂。独立 profiling 和可选 400 Gbps 余量诊断另排在 Basin 批次后。 [上机顺序](docs/terminal-throughput-plan.md#上机顺序) · [Basin 执行矩阵](configs/basin-windows-v1/matrix.json)
- 历史 r28/r42 的 D APC 关闭。r39 固定逐请求输出长度和实际去向，用于归因。同头单读、同步打包、提前接纳和流水各用自己的实验名称。[历史基线和归因对照](docs/cross-run-throughput.md)
- r28 计量复核通过，约两成差距保留为实际生成工作和排空漂移的历史观测。带宽复现以两档真实负载可比、跨复测吞吐差稳定、回读压力传到 D 供给或最终完工为准。[原始证据](docs/cross-run-throughput.md#r28-的差距在同负载复测中怎样变化) · [传输主导的实测对照](docs/simulator.md#传输主导和解码主导的实测对照)
- 首轮在原生执行路径上单独验证主方案。同头单读与 P 侧同步打包在首轮关闭。主方案独立取得可复现的可观吞吐收益后，再做原生、仅主方案、仅工程组件和组合的消融。工程组件对已启用主方案的执行给出正增量时保留。
- 主服务负载使用同一固定版本的 Terminal-Bench 自然长会话和目标部署的采样与停止策略，按实际交接与 GET 字节、P 实算量、D 输出量和 Store 工作集筛选。根到达变化要核对真实释放的后继及命中构成。保留前驱依赖和双侧本地 APC。两臂用相同会话起点、工具间隔、路由策略及缓存配置。固定逐请求输出长度、预热已知目标、强制路由、关闭 APC 或增加后台竞争流量的实验均注明相应诊断条件。[负载筛选](docs/restore-workload-screen.md) · [代表性复查](docs/experiment-audit.md)
- 最终验收的唯一性能指标是整轮输出吞吐，按正式请求的总输出 token 除以首条计划投放至最后一条完成的时间。按同一负载和同一带宽配对比较原生 baseline 与优化臂。阶段吞吐、TTFT 和 profiling 供归因使用，诊断子组单独准备的前驱单列计时。
- 每次数据分析先列出实际对照的含排空吞吐、输出 token 数、完工时长及相对变化。只有一臂时列出其吞吐和缺失的对应对照。有条件回放时同时列实测基准和模型吞吐。存在 EOS、路由或观测差异时明确记录，局部加速和带宽效应分别给出实测依据。
- 对照保持输入计划、路由策略、生成参数、并行配置和版本一致。按实际启动参数记录 P/D APC、Store 布局、图策略、运行槽、分块预算、显存预留和观测模式。正式吞吐与 profiler 采样分开。记录成功数、实际输出长度、端口限速读回、有效载荷、端口计数和恢复回执。
- 硬件命令只在授权实验节点运行，先检查所属角色和原始端口配置。修改驱动上限使用有读回和恢复逻辑的 suite。
- 区分观测条件回放与基于模拟状态决策。队列、可见性与命中由因果事件产生。历史 CPU 回放按 D 单侧 Store 校准。双侧池实测按对象实际来源区分同机和跨机 GET，未观测到来源的载荷单列，端口实际 TX/RX 独立计量。保留测量和模型的适用范围。
- 新实验默认把实验记录、运行产物和分析结果按 `run_id` 归档到 Coder 9443 的 CPU 工作区 `myc/shengxiang-cpu`，归档根目录为 `/root/pd-kv-transfer/runs/`。
- 发布短摘要、源数据引用、哈希和必要的清洗事件。每批实验启动前复查上一批遗留数据，每轮收尾核对完整归档后清理过期临时文件、重复导出和失败轮残留。失败轮保留简短诊断和收尾回执，有效的负结果保留为对照证据。机器配置、凭据、原始 prompt、权重和全量设备捕获存放在 Git 之外。[数据清理口径](docs/data.md#归档与清理)
- 修改后执行相关 CPU 复核。入口和路径见 [README](README.md)。
