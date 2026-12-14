# 共享 KV Cache Pool 下的 RDMA 通信开销量化

本轮复用 Qwen3-8B、SWE-TaskFlow 冻结 Token 序列和前两轮的请求关联方法，使用 4P4D TP1、40 条历史会话、每组最多 3 条在途请求。四个 P worker 为同一个 Mooncake Shared Store 各贡献 128 GiB，D 保留 HBM Prefix Cache 并通过原生 Ascend Direct 获取缺失 KV。

实验报告入口为 [REPORT.md](REPORT.md)。原始输入、Trace、日志和私有配置归档在 CPU 工作区 `/root/pd-kv-transfer/runs/rdma-overhead-r3-20261214-r1/`。`nodes/` 保存首次兼容性检查，`nodes-v2/` 保存补齐 P 端 A2 同机 RoCE 配置后的正式部署。

`prepare_manifest.py` 从第二轮选择 40 条独立初始会话并重分配到四组；`fair_admission.py` 和 `run_replay.py` 实现最久就绪优先准入、完整预热屏障和 1800 秒观测窗口。客户端的依赖就绪、准入等待、发送与完成时间单独记录。

`start_node.py` 生成共享池的实际部署，`observations.py` 与 `sitecustomize.py` 增加 Store 和调度限制观测。`check_shared_path.py` 用一次小请求的跨实例读取检查共享对象和 P→D 路径。`sample_resources.py` 读取已分配的物理端口与 Master 指标；`trace_mirror.py` 将事件持续归档到 CPU。

`analyze.py` 通过 `--base-code` 复用第二轮的块身份、阶段区间及载荷归属分析，并增加客户端准入、Store、请求子集和收益边界。`publish_events.py` 导出清洗后的事件。`summarize_published.py` 从发布数据计算端口采样峰值和 D 调度器阻塞计数。`plot.py`、`report.py` 分别生成图表与中文统计报告。

仓库保存 [实际实验配置](experiment_config.json)、[离线工作集](results/offline_workingset.json)、[源数据 SHA-256](results/source_hashes.json) 和 [公开数据校验清单](results/SHA256SUMS)。CPU 归档核验了 P 节点 41 份和 D 节点 23 份原始文件。

CPU 检查：`python -m unittest discover -s rdma-overhead-study/round3 -p test_admission.py`。
