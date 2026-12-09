# EXP2-A.1 阶段报告

本页保存部署与试跑验收。正式矩阵于 2026-12-08 21:46（北京时间）按新计划停止，并完成 10 个点的探索性覆盖。结果、图表和完整归档见 [探索性实验报告](EXP2_A1_EXPLORATORY_REPORT.md)。

112 和 180 已加载同一套 HUST 运行时、Ascend 原生插件及 Mooncake NPU 0.3.13.post1。修复后的两端均可读取 `/etc/hccn.conf`。本轮重新按容器分配选择了物理卡，八张卡通过 BF16 运算和双向复制，四组 TP2 通过本机 HCCL all-reduce。软件版本、构建哈希与运行路径见环境清单。[环境清单](../configs/environment_manifest.yaml) · [重启后复测记录](RECOVERY_20261208.md)

| 执行阶段 | 结果 |
|---|---|
| 1. 软件准备 | 双机通过目标模块、原生 NPU 扩展和请求级 Connector 加载检查 |
| 2. 配置解析与冻结 | 四个实例的固定参数及预留端口通过解析核查 |
| 3. 2P2D + TP2 部署 | 四实例和两个固定路由通过健康检查。两组各完成 1,578 输入 Token、8 输出 Token 的流式请求，greedy Token ID 与单实例逐个一致 |
| 4. 设备直连路径 | 两组四条 rank 路径通过 8 MiB HBM → HBM 的实传和逐元素校验。每条 Decode 端口增加 2,049 个 RoCE 包，另一个带 Profiler 的样本捕获设备侧 `HixlBatchGet` |
| 5–7. 观测、Smoke、Pilot | 新版埋点下 Smoke 10/10、Pilot 30/30 通过客户端与服务端关联。每条请求的 P/D 本地缓存命中均为 0，两路读取成功，且收到 128 个输出 Token。ON/OFF 各 30 条请求，四项配对中位变化绝对值均小于 0.9% |
| 8. 原矩阵及探索补采 | 保留原矩阵 666 条有效样本，补齐三个缺失点后累计 726 条有效样本 |
| 9. 数据分析与图表 | 四张探索性图表和逐请求统计已归档 |

已完成的首个正式点为 Pair 1、8,192 输入 Token、Seed 42。100 条正式请求全部成功，产生 12,800 个输出 Token，含排空 357.30 s，吞吐 35.82 Token/s。首个点的配对参照仍在实验矩阵内。P/D 两端每条本地缓存命中均为 0，两路读取合计 1,610,612,736 字节，中位 E2E 3,563.85 ms。[客户端](../results/preflight/exp2-a1-formal-first-point-cpu-20261208T130244499Z.txt) · [P 端](../results/preflight/exp2-a1-formal-first-point-112-20261208T130244556Z.txt) · [D 端](../results/preflight/exp2-a1-formal-first-point-180-20261208T130244501Z.txt)

四个实例共用 BF16、128 Token 的 KV 块、0.90 显存分配比例、TP2 以及原生后端支持的 `LBHNC` KV 布局。后续是否扩大采样由人工根据探索性结果决定。

Pair 0 的 4,096 Token 试跑含 10 条预热和 20 条计时请求。20 条计时请求的中位数为 TTFT 573.54 ms、TTST 585.33 ms、TPOT 18.10 ms、E2E 2,877.21 ms。Decode 端最早一次读取 API 进入至最晚返回的中位窗口为 18.57 ms。该窗口包含同步读取 API 开销。试跑位于 CPU 工作区 `/root/pd-kv-transfer/runs/exp2-a1-pilot-20261208-r1/`，冒烟位于 `/root/pd-kv-transfer/runs/exp2-a1-smoke-20261208-r1/`。[关联校验](../results/preflight/exp2-a1-pilot-joins-20261208T122536291Z.txt)

新版 Pair 0 试跑中，P/D 模型前向在单 rank 流上的跨度取各 rank 累计值中较长的一侧，样本中位数分别为 476.05 ms 和 2,227.90 ms。两路 API 读取窗口的中位数为 18.84 ms，Decode 等待远程状态为 28.54 ms。每条实读 805,306,368 字节，符合 4,096 Token 的理论 KV 大小。P/D 前向使用 NPU 流事件，允许待处理事件异步完成。时钟在 CPU 与节点间直接测得，节点内阶段按单调时钟计算。这些数据为方法验收。CPU 正式记录目录为 `/root/pd-kv-transfer/runs/exp2-a1-formal-20261208-r1/`。[新版试跑验收](../results/preflight/exp2-a1-pilot-r2-gates-20261208T125309189Z.txt) · [时钟校准](../results/preflight/exp2-a1-clock-direct-before-20261208T124050119Z.txt) · [启动回执](../results/preflight/exp2-a1-formal-launch-20261208T125507414Z.txt)

当前代理只向客户端转发 Decode 的流。两路 Rank 的读取均在 Decode 分配后开始，最后的必要返回由 Decode 调度器消费后进入 Decode-ready。每条样本记录 API 读取窗口、调度器等待窗口和两者之间的剩余时间。模型前向流跨度含流上的算子、通信及排队间隙，供分解估计，逐算子与拷贝时间线由独立 Profiler 核查。

| 配对 | Prefill → Decode 物理卡 | 每 rank 设备 Payload | Decode RoCE 接收包增量 |
|---|---|---:|---:|
| P0 → D0 rank 0 | 4 → 0 | 8 MiB | 2,049 |
| P0 → D0 rank 1 | 5 → 1 | 8 MiB | 2,049 |
| P1 → D1 rank 0 | 3 → 2 | 8 MiB | 2,049 |
| P1 → D1 rank 1 | 6 → 7 | 8 MiB | 2,049 |

独立探针释放模型进程后运行。两端 ACL 指针属性均为设备内存，探针显式禁用 ADXL 中转缓冲池。带 Profiler 的 rank 0 重复样本中，8 MiB 数据同样逐元素一致，`hixlOpBatchRead` 和设备侧 `HixlBatchGet` 共享事件关联 ID。API 窗口内还有一个 `aclrtMemcpy`，导出事件缺少拷贝方向及字节字段。该样本使用的 795.2 µs 是设备侧任务时间。四条路径的首次独立读包含连接建立，不能用于估计持续读带宽。[逐 rank 数据](../results/preflight/rdma-isolated-read-180-20261208T120833944Z.txt) · [设备侧任务](../results/preflight/rdma-profiler-batchget-window-180-20261208T121621150Z.txt)

[环境清单](../configs/environment_manifest.yaml) · [原始预检日志](../results/preflight/) · [环境脚本](../scripts/)
