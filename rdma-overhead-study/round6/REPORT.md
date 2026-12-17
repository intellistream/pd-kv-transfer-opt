# 第六轮 · 同机 KV 恢复与跨机 RDMA

**跨 Worker PCIe 验收失败。仅用当前 Worker 恢复后，RDMA 任务带宽 P50 从同期 133.06 回升到 143.77 Gbps，仍低于纯 RDMA 的 150.58 Gbps。** 215 个共同请求中，相对纯 RDMA 的搬运加速比 1.003×，完整 KV Ready 0.951×，TTFT 0.978×。未观察到明确的服务延迟收益。

## 同窗口实测

第五轮采用前 600 秒发出的请求，三组均最多计至第 720 秒。第五轮此后仍在投放，属于历史截取。吞吐按此批次成功输出除以含排空时间计算，另列严格在前 600 秒完成的请求产出。R6 只跑一次，217 条全部成功，0 失败、0 未完成、0 查询异常、0 回退。

|指标|R5-A 纯 RDMA|R5-B 原配置|R6-B 自身 Worker|
|---|---:|---:|---:|
|含排空 token/s|248.02|244.60|256.31|
|成功输出 token / 秒数|178571 / 720|176112 / 720|181665 / 708.77|
|600 秒内完成的输出 token/s|275.66|265.63|267.89|
|发出 / 截止时完成|220 / 218|216 / 215|217 / 217|
|D 同机恢复|关闭|自身和同机其他 Worker|自身 GET，无载荷级端口流量|
|待加载 GiB/请求 Mean|7.135|7.120|7.133|
|本机副本覆盖率，按字节|≥14.82%¹|16.95%|17.01%|
|实际本地分流|0|16.95%|5.12%|
|自身 / 同机其他 GiB|0 / 0|111.45 / 148.03|79.29 / 0|
|P→D RDMA GiB|1555.38|1271.27|1468.58|
|本地 Gbps P50 / P95|—|92.80 / 140.66|67.26 / 106.89|
|RDMA Gbps P50 / P95|150.58 / 161.72|133.06 / 151.40|143.77 / 160.86|
|两路主机区间交并比 P50|—|15.9%|8.0%|
|搬运 P50 ms|421.49|425.37|422.78|
|完整 KV Ready Mean / P50 ms|519.76 / 520.13|557.37 / 545.69|546.17 / 539.87|
|TTFT P50 ms|1732.06|1805.89|1753.19|
|TPOT P50 ms|39.79|39.90|39.82|

¹ A 沿用第五轮保守的可确认历史位置。B 两臂按加载前 COMPLETE 描述符统计。每请求任务带宽含路径调用至返回，另列 API 和统一加载起点口径。R6 本地 GET 204 次，另 13 条纯远端。端口总平均 P TX/RX 为 22.72/4.14 Gbps，D 为 3.31/22.17 Gbps，含其他业务通信和空闲。详见[各项 Mean/P50/P95/P99](results/metrics.csv)、[端口](results/port_stats.csv)、[逐请求数据](results/dual.csv)。

## 路径证据

- 相同物理卡 P 4–7、D 3–6，端口 200 Gbps。Qwen3-8B BF16、128K、TP1、4P4D，128 token/18 MiB 每块，双侧 APC 和共享池各 256 GiB，每 Worker 64 GiB。原生 P GET/PUT、D 异步 PUT，跨机 Mooncake Ascend Direct 读 P HBM。SWE-TaskFlow、Teacher-forcing、40 会话、每对 10 会话/3 在途，40 条预热及 280 个应写对象全部验证。
- 运行环境为 CANN 9.1.0、Mooncake NPU 0.3.13.post1、vLLM 0.28.1.post1.dev103+ga67f6a5dd.empty、vLLM-Ascend HUST 0.25.1rc2.dev125（74f0c0a2）。AscendStoreConnector 使用 MooncakeBackend。进程加载 libtransfer_engine.so、libcann_hixl.so，日志显示 ADXL 初始化。未取得独立 ADXL 版本号。
- 首次只改 D。进程读回 HCCL_INTRA_ROCE_ENABLE=0、HCCL_INTRA_PCIE_ENABLE=1。AscendTE 日志明确 roce_mode=false、use_fabric_mem=false，未见相反覆盖。D0 自身 18 MiB GET 成功。第二轮同机连接重试两次后 D1 段错误，校验中止。第三轮有 IPC 失败先例，本轮未拿到相同错误码，不能断言硬件不支持 PCIe。该次只做校验。
- 重建服务后恢复第五轮配置，四个 D 进程均读回 RoCE=1。第五轮和本轮 Ascend Direct 初始化记录均为 roce_mode=true。用保留会话真实写回对象，通过 batch_get_into_multi_buffers 隔离读取，等待其结束再启动跨机读。实际方向 D0 DRAM → D1 HBM，36 MiB 载荷对应物理口 3 TX 增 38,330,796 B、口 4 RX 增 38,330,653 B，符合机内 RoCE。该复核支持第五轮相同配置下跨 Worker 使用 RoCE 的判断，未逐笔追溯第五轮。两轮首步 logits 与 R5-A 逐值一致。
- 两次自身 Worker 读取各 18 MiB，四口各方向增量均不超过 310 B，支持同进程本地 H2D，符合 PCIe 路径。未直接追踪 PCIe 事务，无法排除内部 Host Staging。正式运行只选择自身唯一有效 segment，其他块均走远端，保留异步并行和完成屏障。此限制只作用于 D Prompt 恢复，其他流量仍可走 RoCE。[隔离读原始计数](path.jsonl)

## 竞争假设与实际收益

第五轮 119.98 Gbps 属于整轮 30 分钟。按相同时间段对齐后，R6 比 R5-B 提升 10.71 Gbps。进一步限制三组相同逻辑请求的 RDMA 最大与最小载荷比 ≤1.05 且至少 15 块，剩 38 条，三组分别为 150.82、145.35、149.59 Gbps。仅匹配两个 B 组载荷，83 条中为 142.86 和 145.89 Gbps。**有机内 RoCE 流量的实证，竞争造成降速的证据有限。** 排除跨 Worker 也改变了分流比例、批量大小和块分布。

215 条共同请求、40 个会话，按总耗时之比，R6 对 R5-B 搬运 1.030×、完整就绪 1.022×、TTFT 1.033×。对 R5-A 搬运平均仅省 1.15 ms，完整就绪增加 26.70 ms，TTFT 增加 43.95 ms。含排空吞吐比 A 高 3.35%，只计 600 秒内完成的请求则低 2.82%，排空和输出量不同，不能认定吞吐提高。[配对结果](results/speed.csv)

本地和远端任务 P50 为 33.88、422.78 ms，204 条双路请求全部由远端最后完成，结束差 P50 为 374.11 ms。统一起点到首路调用 P50 为 18.02 ms。键准备、描述符查询、过滤与映射平均分别 1.09、3.98、13.50 ms，拆分和首路提交前额外约 0.16 和 0.09 ms。沿用原始映射顺序，过滤跨 Worker 前已产生部分映射成本。主机观测区间包含软件开销，不能据此推断设备并行度。[准备时间](results/detail.csv)

## 复核

CPU 归档 /root/pd-kv-transfer/runs/rdma-overhead-r6-20261217-r1/，B-check1 为未通过的校验，B 为正式组。[原始哈希](results/SHA256SUMS)。基于第五轮 b80e1c3 的部署包，D 端复制 path_probe.py 到 code 后执行 patch.py，备选通过 fallback.py 恢复第五轮启动配置并启用 SELF。回放和分析脚本中的 1800 秒替换为 600 秒。window.py 读取三组客户端事件，analysis.sh 调用第五轮 extract.py。保留第五轮请求 ID 便于关联。运行 python compare.py 即可从归档 CSV 重算。
