# EXP2-B 真实会话回放

实验归档位于 Coder 9443 的 `myc/shengxiang-cpu` 工作区，目录为 `/root/pd-kv-transfer/runs/exp2-b-20261209-r1/`。配置和启动证据记录在归档的 `nodes/112/` 与 `nodes/180/`，输入 Token ID 和输出流保存在 CPU 归档。

部署沿用 EXP2-A.1 的 Qwen2.5-14B-Instruct BF16、固定 2P2D TP2 配对及 Mooncake Ascend Direct。模型长度设为 131,072，使用 `hf_overrides.rope_parameters` 配置 YaRN factor 4、原始位置上限 32,768 及原始 `rope_theta`。P 和 D 均启用原生 APC。每口按原生 200 Gbps 运行，端口读回和时钟校准随运行归档。

CPU 回放使用 EXP1 已有的 Python 环境。`prepare_replay.py` 核对完整归档和轻量账本，按种子 42 选择两个配对的嵌套会话和候补。每个会话从真实中间轮开始，使用冻结的 Token ID、输出预算和工具间隔。每档缓存重置、投放、等待、排空和取消均在客户端日志中留存。`replay.py` 的 `smoke` 模式用于上机验收，通过后依次运行 `B1`、`B2`、`B3`。

```bash
python prepare_replay.py "$EXP1_RUN/processed" "$EXP2_B_RUN"
python replay.py "$EXP2_B_RUN" ../configs/workload_config.yaml smoke
python replay.py "$EXP2_B_RUN" ../configs/workload_config.yaml B1
python replay.py "$EXP2_B_RUN" ../configs/workload_config.yaml B2
python replay.py "$EXP2_B_RUN" ../configs/workload_config.yaml B3
python analyze.py "$EXP2_B_RUN"
python plot.py "$EXP2_B_RUN"
```

`instrument.py` 对独立的实验包目录添加缓存生命周期观测。事件同时保留物理块编号和逻辑哈希。`sample_ports.py` 按一秒采样两端各四个端口的 MAC 字节计数。P TX 和 D RX 各自求和，P TX 用作单方向聚合值。请求级读时长使用 Mooncake 同步 API 观察到的区间，端口流量来自设备计数器。
