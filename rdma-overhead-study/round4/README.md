# 双侧共享 KV Cache Pool 下的 P→D 交接开销

[研究报告](REPORT.md) · [实际配置](experiment_config.json) · [请求表](results/requests.csv) · [统计分布](results/summary.json) · [原始文件哈希](results/source_hashes.json)

本轮的私有归档位于 Coder 9443 CPU 工作区的 `/root/pd-kv-transfer/runs/rdma-overhead-r4-20261215-r1/`。保留输入、目标、完整 Trace、服务日志、端口采样、校时和退出回执。Git 中的事件只含白名单字段，源身份、机器地址、提示内容和权重留在私有环境。

## 执行顺序

1. 从第三轮 manifest 用 `build_replay_manifest.py` 分配 80 个初始会话。使用第二轮源轨迹、冻结 Qwen3 tokenizer、已分配 manifest 和本轮目录运行 `prepare_teacher_forcing.py`。从第二轮复制原始 prompt_ids.jsonl.zst。用 `normalize_generation_prompts.py` 和 `analyze_teacher_forcing_alignment.py` 检查模板边界与后继前缀。留出 pair0 最后一条补位会话供验证，正式池排除该会话。
2. 以第三轮私有 launch JSON 为输入，`generate_launch.py` 生成 16 个进程参数。每台节点在私有运行目录下建立 code 和 packages，复制原运行包，用 `apply_teacher_forcing_patch.py` 适配 packages，并在 P 上用 `patch_round3_proxy.py` 适配 code 中的原生代理。保留第三轮运行环境文件和 hosts 文件。运行目录、模型和环境路径见启动脚本。原生 Store 源码的受限变更由 `sitecustomize.py` 在启动时加载。实机在 CANN 9.1、vLLM 0.28.1.post1.dev103、vLLM-Ascend 0.25.1rc2.dev125 环境执行。
3. 核对容器的物理映射、卡占用和端口限制。按 P、D 角色调用 `start_node.py ROLE LAUNCH ENV SERVICES CODE --hosts HOSTS`，P 侧再运行 `start_proxies.py SERVICES CODE ENV --hosts HOSTS`。两端 `sample_resources.py SERVICES --store-url MASTER_METRICS_URL` 采样。使用第三轮 start_trace_mirror.py 和本轮 trace_mirror.py 将源文件按节点镜像到 CPU 的 nodes-v2/112 和 nodes-v2/180。第二轮 measure_clock.py 测量前后时钟偏移。
4. 在 CPU 端运行 `verify_turns.py ROOT HOSTS`，保存标准输出至 check.log，镜像追平后执行 `verify_store.py ROOT check`。验证通过后用 `run_teacher_forced_replay.py ROOT --round3-code R3_CODE --source-replay-code R2_RUNNER_CODE --hosts HOSTS --warmup-verification ROOT/warmup_store_verification.json`。80 条预热结束并同步后，`verify_store.py ROOT warmup` 逐条验证设备输入、P 首 Token、D 写回及副本可见性，写入放行文件。
5. 排空后 `stop_node.py SERVICES` 停止本轮实例，等待日志稳定。每台 `verify_archive.py SERVICES source` 的输出分别保存为 CPU 根目录下的 112-evidence.json 和 180-evidence.json。校验 CPU 端镜像后再停止镜像和工作区。

## 离线重建

下列命令在私有归档的独立分析副本根目录中执行。R2_CODE 指向第二轮的 code，包含 analyze_rdma.py 和 publish_events.py。analysis 和 public/events 为新建目录。

```bash
python code/verify_archive.py . verify
python code/analyze.py . --base-code "$R2_CODE" --output analysis
python code/analyze_store.py . analysis "$R2_CODE"
python code/publish_events.py . public/events --base-code "$R2_CODE"
python code/successor.py . >public/successor.json
python code/bundle.py . analysis
```

将 public 内的公开文件放在本目录 results 下。图表读取同仓库第三轮的 requests.csv，执行 `python plot.py` 和 `python report.py` 即可复现本轮图文。报告正文是对本轮数据的解释，脚本校验批次身份。

## 证据口径

- requests.csv 同时保留预热、完成及截尾请求。主分布筛选 phase=measured 和 status=complete。summary.json 中 detail.groups 提供六个请求子集、重叠分组和各路径调用分布。继承自第二轮的独立 Offloading 字段在本轮不适用，副本覆盖以 history_copy_D、history_copy_P、history_copy_U 为准。
- store_calls.csv 的 location 是观测到的物理主机。mixed 表示一个批次访问两侧，时长只能按批次报告。请求的 d_join_ms 和 p_join_ms 反映所在批次的队列排空等待，不能再加到 TTFT。P 与 D 跨机任务时间用最短往返校时样本校准。
- 首次正确性检查发现设备输入核对计数为零，且原生 tracker 在无新块分配时未推进。修正后重新验证，正式执行仅一次。原始校验和预热结果见 check.json、warmup.json，去重读取与两端收尾回执见 successor.json。Master 按 segment 的占用已整理为 segments.csv。
