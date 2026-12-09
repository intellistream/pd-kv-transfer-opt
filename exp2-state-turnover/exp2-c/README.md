# EXP2-C 分层 KV Cache 实验

本实验复用 EXP2-B 的两组固定 P/D 配对、Qwen2.5-14B-Instruct BF16、TP2、128K YaRN 配置及 SWE-TaskFlow 冻结回放。B1、B2、B3 分别表示 8、16、32 会话，每档正式观测 600 秒。现有 vLLM-HUST、vLLM-Ascend-HUST 和 Mooncake 包来自 EXP2-B 运行环境。

部署使用原生 `MultiConnector`、Ascend `OffloadingConnector` 的 `NPUOffloadingSpec`，以及 `MooncakeConnectorV1` 的 Ascend Direct。CPU 缓存参数按 TP2 实例设置为 256 GiB，平分到两个 rank，原生 LRU 按逻辑块索引历史状态。`offload_prompt_only=false` 将 Decode 新生成的完整块纳入已有的异步回写。每档调用 `POST /reset_prefix_cache?reset_external=true` 并取得四实例的 HBM 与 DRAM 清理回执。

Prefill 先选择本地 DRAM，Decode 保持 Mooncake 优先。当前 MultiConnector 一次选一个外部加载器，完成集合按请求 ID 归并。Mooncake 在零负载释放路径也会报告接收完成，若 D 先选择异步 DRAM，释放回执可能使 D 调度器提前判定 KV 就绪。这一版本的组合可用于研究 P 的恢复、双侧回写和 P→D RDMA。D 的 H2D 仅在同一请求被抢占后恢复时出现，跨轮 D 本地恢复仍缺少可用路径。

## 复现

原始数据位于 Coder 9443 CPU 工作区 `myc/shengxiang-cpu` 的 `/root/pd-kv-transfer/runs/exp2-c-20261209-r1/`。该目录含已冻结 Replay Manifest、真实输入、客户端原始事件、两节点源 Trace、端口采样、配置、哈希与运行脚本。首轮启动的失败记录保存在 `failed-initial/`，正式汇总使用完成的三个窗口。机器环境和模型由 CPU 归档中的启动回执追溯。

在 CPU 上复用 EXP1 的 Python 环境，从原始归档运行 `code/postprocess.sh`。该脚本调用 EXP2-B 的 `analyze.py` 以及本目录的 `analyze_turnover.py` 和 `plot.py`。图表使用成功的正式请求，资源时间线按事件实际发生时间保留正式窗内活动。摘要与清洗事件发布在 `results/`。完整报告见 [EXP2_C_REPORT.md](EXP2_C_REPORT.md)。
