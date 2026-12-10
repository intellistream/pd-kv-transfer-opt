# B3 分散页 H2D 的 CANN 批量提交开销

当前 HUST wheel 已经使用 [vLLM-Ascend PR #7819](https://github.com/vllm-project/vllm-ascend/pull/7819) 所用的批量接口。CANN 9.1 的 profiler 在同一张 910B2 上记录到，每次 B3 搬运实际调用一次 `aclrtMemcpyBatchAsync`，其内嵌一次 Runtime `MemcpyBatchAsync`。五次正式 B3 复测的端到端带宽 P50 为 **18.03 Gbps**，历史 B3 为 **19.31 Gbps**。两次结果都来自现有实现。

| B3 分散页、4 GiB | 样本数 | 主机提交 P50 | 设备事件区间 P50 | 端到端 P50 | 有效带宽 P50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 历史 B3 | 5 | 1,561.59 ms | 1,778.84 ms | 1,779.21 ms | 19.31 Gbps |
| 本轮 B3 | 5 | 1,661.71 ms | 1,905.72 ms | 1,906.04 ms | 18.03 Gbps |

正式复测使用物理卡 0、Pinned Host Memory、与历史 B3 相同的 48 层页布局和固定种子，精确提交 16,384 个 256 KiB 描述符。预热一次、正式测量五次，单独用 profiler 采集一次预热及一次正式样本。正式复测的端到端范围为 1,885.82–2,229.44 ms，目标页抽样检查通过。这是单卡搬运诊断，计量单位为字节和完成时间。

## 从一次 API 到设备上的 16,384 个任务

| 诊断样本 | ACL 批量调用次数 | ACL 调用时间 | 内层 Runtime 时间 | 关联的 PCIe DMA SQE | DMA 任务区间并集 | 首尾任务跨度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 预热 | 1 | 1,895.396 ms | 1,895.353 ms | 16,384 | 238.367 ms | 2,168.123 ms |
| 正式 | 1 | 1,661.869 ms | 1,661.822 ms | 16,384 | 208.043 ms | 1,907.343 ms |

两次批量调用内均未观测到公开的 `aclrtMemcpyAsync` 调用。按 CANN trace 的 `connection_id` 关联，单次批量 API 对应 16,384 个 `PCIE_DMA_SQE` 设备任务。正式样本中，ACL 外层比内层 Runtime 多 **47.26 μs**，设备任务的单项时长 P50 为 **12.68 μs**。设备任务区间只覆盖首尾跨度的 **10.9%**，其余为这些任务区间之间的间隔。首个任务在 ACL 入口后 0.203 ms 出现，最后一个在 ACL 返回后 245.677 ms 完成，提交和设备搬运存在重叠，不能把内层 Runtime 和设备任务耗时相加。profiler 的任务字节字段为零，4 GiB 来自工作负载实际提交的描述符。

未开启 profiler 的正式复测中，算子调用墙钟时间 P50 为 **1,661.23 ms**，提交线程 CPU 时间 P50 为 **1,658.40 ms**，逐轮 CPU/墙钟比值的中位数为 **99.83%**。这组数据把主要开销定位到 CANN Runtime 处理细粒度批量请求的主机路径。现有采集能看到内层 API 和设备任务，未细分 Runtime 内部的描述符处理、驱动提交或忙等各占多少。

## 复算和归档

本地保存 [未开启 profiler 的测量](measurements_b3_acl.jsonl)、[诊断轮测量](measurements_b3_profiled.jsonl)、[关联统计](b3_acl_summary.json)和[复算脚本](analyze_b3_acl.py)。完整 CANN 捕获、启动日志、失败诊断和 NPU 收尾记录保存在 Coder 9443 CPU 工作区 `/root/pd-kv-transfer/runs/h2d-b3-acl-20261210-r2/`。节点压缩包 `node-180.tar.gz` 的 SHA-256 为 `1d190979fe4bdfee42d701dcb868354d71a4f9869f1987ec04076ffc03885908`。
