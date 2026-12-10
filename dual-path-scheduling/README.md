# 双路径 KV 加载策略

**状态：正式窗口与分析已完成。** A、B 使用历史结果，C 在恢复 180 后完成了一个 600 秒正式窗口。180 物理卡发生变化，历史 D 端原始轨迹不可访问；比较结果及限制见 [实验报告](REPORT.md)，中断经过见 [中断报告](INTERRUPTED_REPORT.md)。

实验比较 D 端 HBM 未命中时的三种 KV 来源选择：Remote-only、Local-first 和 Bandwidth-aware。三组沿用相同模型、HBM 与 DRAM 容量、异步回写、32 会话 Replay Manifest 和 600 秒正式窗口；C 使用恢复后的 D 端卡组。正式窗口前预热 300 秒，结束后最多排空 120 秒。各组切换前清除两侧历史缓存。

模型使用块大小 128 token、TP2。D 端按 HBM 命中前缀之后的逻辑块划分连续区间：本地前缀由 DRAM H2D 恢复，剩余后缀从持有这些块的 P 端经 Mooncake Ascend Direct 获取。启动前确认 P 侧元数据包含所需的完整块列表；目的 HBM 块集合按区间隔离。请求的每个 rank 都在选中的两个子 Connector 完成后上报，调度器继续等待 TP 聚合结果。

`policy.py` 以块为单位最小化预计的最晚完成时刻。C 的初始化带宽来自 A 的 D 端 RDMA 任务和 B 的 D 端 H2D 任务实测中位数。队列可用时刻由本实例已分配任务的预计完成时刻递推；该值是基于单路径串行服务的近似，不是设备队列的直接测量。D 收到 P 返回的可传输块元数据时视为 P 已就绪。预测值与实际路径时间均单独记录，便于检查估计误差。

A、B 的来源选择是固定规则，不使用带宽预测；对应日志中的预测时间使用占位带宽，不能作为测量结果。原生抢占恢复沿用已有路径；实测 A 有 4 条正式请求在抢占后使用 D 端 H2D，因此 A 的 Remote-only 适用于 P/D 初次交接，系统级结果包含这 4 条请求。旧 D 端轨迹缺失，无法重做排除这些请求的配对敏感性分析。策略计划事件可能来自分配前的重复查询，实际加载量以成功提交与完成事件为准。H2D 主机区间与 RDMA API 区间的交集用于描述可观测的并发上界，不能单凭交集证明设备执行重叠或因果干扰。

三组共享同一 page-first pinned DRAM 池、二维 H2D 和原异步 D2H。C.3 使用逐组件持久 DRAM 池并在 H2D 前打包临时 page-first 缓冲；本实验为三组统一使用持久 page-first 池。原 D2H 按 tensor 真实行步长计算地址，缓存容量和驱逐策略保持一致。

- `dual_connector.py`、`policy.py`：来源选择、块范围校验与原有完成屏障。
- `page_first.py`、`sitecustomize.py`：实验进程内的缓存视图与二维 H2D 接入。
- `check_page_first.py`、`verify_barrier.py`：字节映射和 TP 完成顺序检查。
- `calibrate.py`、`run_arm.py`：A/B 实测带宽初始化和独立窗口运行。
- `analyze.py`、`plot.py`：请求配对、含排空吞吐、路径任务和网络采样分析。

完整原始数据、回放输入、日志及运行配置按 run ID 存于 Coder CPU 的 `/root/pd-kv-transfer/runs/`。仓库仅发布清洗后的事件、统计、图表、报告和数据哈希，不包含原始 prompt、权重或凭据。
