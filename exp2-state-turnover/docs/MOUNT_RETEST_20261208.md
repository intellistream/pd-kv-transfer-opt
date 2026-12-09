# 2026-12-08 挂载及设备分配复测

两端的 `/etc/hccn.conf` 均已只读挂载，可读取。新分配的八张 Ascend 910B2 初查均空闲，`hccn_tool` 实际读回的设备 IP 与配置文件相符，八个 RoCE 网口均为 UP。

| 工作区 | 原物理卡 | 当前物理卡 | 当前卡号和 RoCE IP |
|---|---|---|---|
| 112 Prefill | 0、1、3、6 | 3、4、5、6 | 3 对应 `10.52.65.12`，4 对应 `10.52.65.17`，5 对应 `10.52.65.16`，6 对应 `10.52.65.15` |
| 180 Decode | 2、3、4、5 | 0、1、2、7 | 0 对应 `10.52.65.3`，1 对应 `10.52.65.2`，2 对应 `10.52.65.9`，7 对应 `10.52.65.6` |

旧配对和原 TP2 验收仅适用于原卡组。重启后两端原先放在 `/var/tmp/exp2-state-turnover-20261208/runtime` 的运行环境已不存在。本轮采用只读检查，Mooncake 模块验收、跨机 RDMA payload 与服务部署均未执行。恢复原卡组或确认新卡组配对后，需重新准备运行环境并重新验收。

- [112 挂载和占用](../results/preflight/admin-mount-retest-112-20261208T093057103Z.txt) · [112 设备拓扑与实际网口读回](../results/preflight/admin-mount-current-topology-112-20261208T093141789Z.txt)
- [180 挂载和占用](../results/preflight/admin-mount-retest-180-20261208T093057104Z.txt) · [180 设备拓扑与实际网口读回](../results/preflight/admin-mount-current-topology-180-20261208T093141789Z.txt)
