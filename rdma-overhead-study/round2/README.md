# RDMA 通信开销量化：第二轮

实验配置、工作负载、测量口径、结果及局限见 [报告](REPORT.md)。本目录保留实验脚本、配置、清洗事件、逐请求统计和图表；上一轮结果独立保留。

原始输入、完整 Trace、日志和实际启动配置归档于 Coder CPU 工作区 `/root/pd-kv-transfer/runs/rdma-overhead-r2-20261211-r1/`。节点证据逐文件 SHA-256 校验均通过：P 节点 74 文件，D 节点 42 文件。CPU 归档内 P 节点校验清单文件的 SHA-256 为 `6739aa26113f319a5933314b50c76574c72b078e70672d65c4c371c95be700ff`，D 节点清单文件为 `5f39a24a336898c9158a1b4d1ccd53d884de809087a60eded3eb477784c55c1e`。

SWE-TaskFlow 固定版本的源数据归档 SHA-256 为 `219845691ec0eb842b2a897717d282ce3fb0de83ddd44a67a943e4264f821ede`；其 36 个数据分片及 387 条源轨迹均按归档记录核对。公开事件经过字段与路径脱敏检查，原始 prompt 和私有运行配置保留在 CPU 归档。

基本 CPU 检查：`python -m unittest discover -s rdma-overhead-study/round2 -p test_round2.py`。分析入口为 `analyze_rdma.py`，图表与报告入口分别为 `plot_rdma.py` 和 `render_report.py`。
