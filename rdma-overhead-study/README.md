# RDMA 通信开销量化

本目录保存 Qwen3-8B、8P8D TP1 和 SWE-TaskFlow 多轮回放的独立实验。结果、测量口径及限制见 [实验报告](REPORT.md)，清洗后的逐请求、通信任务、缓存与端口数据和图表见 [results](results/)。

扩大真实长会话工作集后的第二轮结果见 [第二轮实验报告](round2/REPORT.md)，独立代码、清洗事件和图表保存在 [round2](round2/)。

第三轮在 4P4D 上使用 512 GiB 的 P 侧共享 KV Cache Pool，并单独计量客户端准入等待。[第三轮实验报告](round3/REPORT.md) · [配置与复现](round3/README.md)

主要入口：

- `reconstruct_swe_qwen3.py`：以固定版本 Qwen3 模板重建已归档的 SWE-TaskFlow 原始会话。
- `prepare_swe_replay.py`、`run_replay.py`：冻结独立连续会话和执行 600 秒回放；回放复用 `exp2-state-turnover/exp2-b/` 中的请求执行器。
- `generate_launch.py`、`start_node.py`、`start_proxies.py`、`stop_node.py`：生成配置、启动和收尾。
- `remote_only.py`、`sitecustomize.py`：观察 D 端 DRAM 块，同时禁用 D 端 H2D 选择。
- `check_path.py`、`sample_ports.py`、`trace_mirror.py`：路径核查、端口采样及原始证据归档。
- `analyze_rdma.py`、`plot_rdma.py`：逐请求计量、保守覆盖界限和图表。

原始数据和私有配置保存在报告所列的 CPU 工作区；仓库不保存原始 prompt、模型权重或凭据。

公开的启动、路径检查和回放脚本通过 `--hosts` 读取私有 JSON；字段为 `prefill_host`、`decode_host`、`prefill_hostname`、`decode_hostname`。CPU 归档中的 `published-code/` 保留了本次实际执行的脚本快照及其运行时地址配置。
