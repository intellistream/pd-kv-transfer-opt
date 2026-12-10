# EXP2-C.2 D 端跨轮状态恢复

本目录补全 EXP2-C 中未生效的 Decode 本地 DRAM 恢复。`instrument_multi_connector.py` 是补丁生成入口，生成补丁位于 `patches/multi_connector-exp2-c2.patch`。正式实验复用 EXP2-C 的 32 Sessions 和 600 秒窗口，只运行一次。

原始数据位于 Coder 9443 CPU 工作区的 `/root/pd-kv-transfer/runs/exp2-c2-20261210-r1/`。CPU 侧重新运行分析时，先将两端 `node-*.tar.gz` 解压到 `nodes/{112,180}`，再依次执行 `analyze.py`、`analyze_turnover.py`、`plot.py` 和 `publish.py`。对照请求与吞吐表来自 EXP2-C 的 B3 分析目录。

`results/` 保存清洗后的 CSV、五组 PNG/PDF、状态事件、配置 Manifest 和 SHA-256。完整结论见 [EXP2_C2_REPORT.md](EXP2_C2_REPORT.md)。
