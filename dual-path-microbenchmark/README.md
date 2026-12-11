# H2D 与 RDMA 双路径 Microbenchmark

实验结果与口径见 [报告](REPORT.md)。原始节点归档与运行配置保存在 CPU 工作区 `/root/pd-kv-transfer/runs/dual-path-bandwidth-20261210-r1/`；仓库中的 [results](results/) 包含每轮计时、校验回执、选定比例和图表。

- `layout.py` 定义连续区域、KV 页映射与混合比例。
- `worker.py` 运行真实 Ascend Direct 和二维 H2D，并在所有 rank 传输结束后验证目的数据。
- `launch.py` 和 `driver.py` 管理设备检查、四 rank 同步与实验矩阵。
- `analyze.py` 与 `publish.py` 统计有效样本并生成可发布数据。

执行依赖此前冻结的 vLLM-Ascend / Mooncake 环境、已构建的二维搬运算子和节点私有环境配置；最大规模需每个 rank 约 36 GiB HBM，D 端还需每 rank 36 GiB pinned Host Memory。运行前应核对容器当前的物理卡及占用。节点地址、内存指针和完整进程日志保存在 CPU 归档，不纳入仓库。
