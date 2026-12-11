"""Render measured tables for the second RDMA overhead study."""
import argparse
import json
from pathlib import Path


def value(number, scale=1, digits=2):
    return "未观测" if number is None else f"{number * scale:,.{digits}f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("analysis", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("previous_summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = json.loads((args.analysis / "summary.json").read_text())
    previous = json.loads(args.previous_summary.read_text())
    manifest = json.loads((args.replay / "replay_manifest.json").read_text())
    work = json.loads((args.replay / "offline_workingset.json").read_text())
    metrics = result["metrics"]
    paired = result["speedup_sensitivity_paired"]
    old_rate = previous["output_tokens_per_s_including_drain"]
    new_rate = result["observed_output_tokens_per_s_including_drain"]
    relative = f"{(new_rate / old_rate - 1) * 100:+.2f}%" if old_rate and new_rate is not None else "未观测"
    lines = [
        "# RDMA 通信开销量化实验：第二轮",
        "",
        "## 实验结果",
        "",
        f"正式请求完成 {result['formal_completed']} 条，失败 {result['formal_failed']} 条，"
        f"未完成 {result['formal_unfinished']} 条。正式请求共观测到 "
        f"{result['observed_output_tokens_including_partial']:,} 个输出 token，"
        f"正式窗口起点至最后一条正式请求结束或取消耗时 "
        f"{value(result['elapsed_including_drain_s'])} 秒，含排空吞吐为 "
        f"**{value(result['observed_output_tokens_per_s_including_drain'])} token/s**。"
        f"其中成功请求输出 {result['output_tokens']:,} token，成功输出速率为 "
        f"{value(result['output_tokens_per_s_including_drain'])} token/s。",
        "",
        f"上一轮 40 Sessions 的成功输出为 {previous['output_tokens']:,} token，"
        f"含排空 {value(previous['elapsed_including_drain_s'])} 秒、"
        f"{value(previous['output_tokens_per_s_including_drain'])} token/s；本轮相对变化为 {relative}。"
        "上一轮 P、D 均配置 8 GiB/rank DRAM，D 端保留 D2H；本轮同时改变上下文分布、"
        "缓存配置和观测窗口，作为场景对照。",
        "",
        "## 配置与工作负载",
        "",
        "- Qwen3-8B BF16、128K、8P8D TP1；每个 P/D 实例各用一张卡，固定会话亲和性。",
        "- 模型固定 revision b968826d9c46dd6066d109eabc6255188de91218，沿用 YaRN factor 4、"
        "原始位置上限 32,768；软件沿用 CANN 9.1、vLLM 0.28.1.post1.dev103+ga67f6a5dd "
        "和 vLLM-Ascend 0.25.1rc2.dev125+hust.20260903.4.g74f0c0a2.d20261208。",
        "- P 启用 HBM Prefix Cache 和 Page-first DRAM Cache，配置 64 GiB/rank，使用二维 H2D；"
        "D 启用 HBM Prefix Cache，关闭 DRAM Cache、H2D 和 D2H。",
        "- Mooncake Ascend Direct 负责 P→D KV 交接；两端物理端口在实验前后的读回值均为 200 Gbps 硬件上限。",
        "- 预热 60 秒，正式观测 1,800 秒，随后最多排空 120 秒；正式请求从窗口起点计量。",
        f"- [SWE-TaskFlow 固定版本](https://huggingface.co/datasets/JetBrains-Research/"
        f"SWE-TaskFlow-SWE-Bench-Pro-Trajectories/tree/a5ec6ad8428715a689ee62cf7cef82334773c958) "
        f"中重建 {manifest['workload']['source_sessions']} 条独立轨迹，"
        f"筛选 {manifest['workload']['candidate_sessions']} 条连续合法长会话；"
        f"{manifest['workload']['initial_sessions']} 条初始会话、"
        f"{manifest['workload']['reserve_sessions']} 条独立补位。",
        f"- 正式窗口活跃会话数采样 Mean "
        f"{value(result['formal_active_sessions']['mean'])}、P50 "
        f"{value(result['formal_active_sessions']['p50'])}、最低 "
        f"{value(result['formal_active_sessions']['minimum'], digits=0)}；"
        f"共启动 {result['replacement_sessions_started']} 条补位会话。"
        f"按配对记录的补位耗尽事件：{result['reserve_exhaustion_events_by_pair']}。",
        "- 连续片段从实际 48K～64K 轮次进入，优先至少 8 轮且更多请求位于目标区间的会话；"
        "后续输入和输出预算沿原轨迹自然变化，保留调用依赖与记录的工具间隔。",
        f"- 初始会话全部计划轮次的输入长度 P50 为 {value(work['planned_input_tokens_p50'], digits=0)} token、"
        f"P95 为 {value(work['planned_input_tokens_p95'], digits=0)} token；"
        f"记录历史的前缀复用率 P50 为 {value(work['planned_reference_prefix_reuse_p50'], 100)}%。"
        "这些是离线计划统计，实际正式请求分布另见逐请求数据。",
        "- 固定输出至记录的 Qwen3 输出 token 预算；后续请求输入使用记录的原始轨迹历史，"
        "生成文本可能不同于原轨迹。",
        "",
        "| 配对 | 首轮去重工作集 / HBM | 首轮工作集 GiB | 假定轮转顺序复用距离 P50 / P95（块） |",
        "| --- | ---: | ---: | ---: |",
    ]
    for pair, row in work["pairs"].items():
        lines.append(f"| {pair} | {value(row['first_request_working_set_over_hbm'], digits=3)}× | "
                     f"{value(row['first_request_working_set_gib'])} | "
                     f"{value(row['round_robin_reuse_distance_blocks_p50'], digits=0)} / "
                     f"{value(row['round_robin_reuse_distance_blocks_p95'], digits=0)} |")
    lines.extend([
        "",
        "工作集按完整 128-token 前缀块去重；复用距离基于假定的逐轮交错，"
        "用于离线容量估算，实际请求时序以正式 Trace 为准。",
        "",
        "## 请求延迟与 RDMA",
        "",
        f"下表延迟分布仅统计 {result['formal_completed']} 条成功完成的正式请求；"
        f"{result['formal_unfinished']} 条排空时未完成的请求未纳入百分位数。",
        "",
        "| 指标 | Mean | P50 | P95 | P99 | 样本数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for label, key, scale in [
        ("实际输入长度（token）", "input_tokens", 1), ("实际输出长度（token）", "output_tokens", 1),
        ("TTFT（ms）", "ttft_ms", 1), ("TPOT（ms/token）", "tpot_ms", 1),
        ("E2E（ms）", "e2e_ms", 1), ("P 排队（ms）", "prefill_queue_ms", 1),
        ("P 设备 Forward 累计（ms）", "prefill_forward_device_ms", 1),
        ("P 恢复等待（ms）", "prefill_remote_restore_wait_ms", 1),
        ("P 入队到恢复等待（ms）", "prefill_queue_to_restore_wait_ms", 1),
        ("P 恢复就绪到首次调度（ms）", "prefill_restore_ready_to_first_schedule_ms", 1),
        ("D 入队到首次调度（ms）", "decode_queue_to_first_schedule_ms", 1),
        ("D 入队到远端等待开始（ms）", "decode_queue_to_remote_wait_ms", 1),
        ("D KV 就绪到首次调度（ms）", "decode_ready_to_first_schedule_ms", 1),
        ("代理 P 请求往返（ms）", "proxy_prefill_turnaround_ms", 1),
        ("代理 D 请求到首 token（ms）", "proxy_decode_to_first_token_ms", 1),
        ("客户端与代理之外（ms）", "client_outside_proxy_ms", 1),
        ("D 远端 KV 就绪等待（ms）", "rdma_wait_ms", 1),
        ("RDMA 入队到 API（ms）", "rdma_enqueue_to_api_ms", 1),
        ("RDMA API 窗口（ms）", "rdma_api_window_ms", 1),
        ("RDMA API 暴露时间（ms）", "rdma_api_exposed_ms", 1),
        ("RDMA 暴露 / TTFT（%）", "rdma_exposed_ttft_ratio", 100),
        ("RDMA 有效载荷（GiB/请求）", "rdma_bytes", 1 / 2**30),
        ("RDMA 活跃期间有效带宽（Gbps）", "rdma_gbps", 1),
    ]:
        row = metrics[key]
        lines.append(f"| {label} | {value(row['mean'], scale)} | {value(row['p50'], scale)} | "
                     f"{value(row['p95'], scale)} | {value(row['p99'], scale)} | {row['n']} |")
    lines.extend([
        "",
        "P 排队、设备 Forward、远端 KV 等待和 RDMA API 窗口存在包含与重叠关系。"
        "暴露时间为 RDMA API 窗口与 D 端远端 KV 等待区间的交集。"
        "逐请求有效带宽以载荷除以该请求的 API 窗口，端口时间线则包含空闲时段。"
        "P 侧 TX 与 D 侧 RX 是同一方向的两端观测，分别列示。",
        f"正式窗口按端口计数采样的八口总带宽样本均值为 P TX "
        f"{value(result['network_formal_eight_port_gbps']['P_TX']['mean'])} Gbps"
        f"（{result['network_formal_eight_port_gbps']['P_TX']['n']} 个样本）、"
        f"D RX {value(result['network_formal_eight_port_gbps']['D_RX']['mean'])} Gbps"
        f"（{result['network_formal_eight_port_gbps']['D_RX']['n']} 个样本）。",
        "",
        "## 状态容量与载荷归属",
        "",
        f"- P HBM token 加权命中率：{value(result['hbm_token_hits']['p']['hbm_hit_fraction'], 100)}%；"
        f"D HBM：{value(result['hbm_token_hits']['d']['hbm_hit_fraction'], 100)}%。",
        f"- 正式窗口内 HBM 占用率采样 P50：P "
        f"{value(result['hbm_occupancy_fraction']['P']['p50'], 100)}%、D "
        f"{value(result['hbm_occupancy_fraction']['D']['p50'], 100)}%；"
        f"P DRAM 占用率 P50 为 {value(result['p_dram_occupancy_fraction']['p50'], 100)}%。",
        f"- 对 {result['p_dram_first_restore_coverage']['requests']} 条可关联请求，"
        f"P 首次 DRAM 恢复覆盖 HBM 未命中输入的 "
        f"{value(result['p_dram_first_restore_coverage']['fraction_of_hbm_missing_tokens'], 100)}%；"
        "该比例按 token 计量，描述已观察到的恢复覆盖。",
        f"- 窗口内 HBM 容量驱逐累计：P {result['hbm_capacity_evicted_blocks_in_window']['P']} 块、"
        f"D {result['hbm_capacity_evicted_blocks_in_window']['D']} 块；"
        f"P DRAM 驱逐 {result['p_dram_evicted_blocks_in_window']} 块。"
        "这些是事件累计，同一块可能多次驱逐。",
        f"- 正式请求中，查到曾经容量驱逐且当前缺失的块：P "
        f"{result['p_evicted_missing_block_lookups']} 次、D {result['d_evicted_missing_block_lookups']} 次；"
        f"分别涉及 {result['p_requests_with_evicted_missing_blocks']} 和 "
        f"{result['d_requests_with_evicted_missing_blocks']} 条请求；"
        f"有查找记录的请求分别为 {metrics['p_hbm_hit_tokens']['n']} 和 {metrics['d_hbm_hit_tokens']['n']} 条。",
        f"- 以下 RDMA 载荷及其归属仅统计 {result['formal_completed']} 条完成的正式请求；"
        f"未完成请求的传输保留在原始 Trace。累计有效载荷：{value(result['rdma_bytes'], 1 / 2**30)} GiB；"
        f"成功映射至逻辑位置：{value(result['logical_position_mapped_rdma_bytes'], 1 / 2**30)} GiB。",
        f"- 映射后同一会话的历史输入或上一轮实际生成前缀："
        f"{value(result['same_session_history_rdma_bytes'], 1 / 2**30)} GiB；"
        f"新增至已观测会话前缀：{value(result['new_to_session_rdma_bytes'], 1 / 2**30)} GiB；"
        f"各会话在本轮回放中的首轮：{value(result['initial_session_rdma_bytes'], 1 / 2**30)} GiB；"
        f"未分类：{value(result['unclassified_rdma_bytes'], 1 / 2**30)} GiB。",
        f"- 在已映射的同会话历史状态中，曾发生容量驱逐且本次查找缺失的保守统计为 "
        f"{value(result['history_previously_capacity_evicted_missing_rdma_bytes_lower_bound'], 1 / 2**30)} GiB。"
        "统计排除了运行期曾出现非容量驱逐的身份，记录这类状态的后续访问；"
        "曾发生容量驱逐并不能单独证明当前缺失的唯一原因。",
        f"- P 端归属正式请求的 H2D 完成 {result['p_h2d_measured']['completed_tasks']} 次，"
        f"累计 {value(result['p_h2d_measured']['bytes'], 1 / 2**30)} GiB；"
        f"设备时间有效带宽 P50 为 {value(result['p_h2d_measured']['device_gbps']['p50'])} Gbps，"
        f"从主机开始准备到观察完成的有效带宽 P50 为 "
        f"{value(result['p_h2d_measured']['observed_completion_gbps']['p50'])} Gbps。",
        f"- D 端观测到 H2D 完成 {result['d_h2d_completed_tasks']} 次、"
        f"D2H 完成 {result['d_d2h_completed_tasks']} 次；D DRAM 命中率在本配置下不适用。",
        "",
        "历史归属依据同会话此前成功请求的输入块身份和上一轮实际生成前缀。"
        "更早轮次生成但未进入后续输入的块可能计入未见过的前缀；跨界部分块及无法映射的载荷保留在未分类部分。",
        "",
        "## 理论加速敏感性",
        "",
        f"下表使用同时具有 TTFT、E2E 和 RDMA 暴露时间的 {paired['requests']} 条请求。",
        "",
        "| 假设 | Mean TTFT（ms） | Mean E2E（ms） |",
        "| --- | ---: | ---: |",
    ])
    for label, t, e in [
        ("当前实测", "ttft_ms", "e2e_ms"),
        ("RDMA 暴露部分提速 1.53×", "ttft_if_rdma_1_53x_ms", "e2e_if_rdma_1_53x_ms"),
        ("RDMA 暴露部分提速 1.63×", "ttft_if_rdma_1_63x_ms", "e2e_if_rdma_1_63x_ms"),
    ]:
        lines.append(f"| {label} | {value(paired[t]['mean'])} | {value(paired[e]['mean'])} |")
    lines.extend([
        "",
        "估算只缩短每条请求观测到的 RDMA 暴露区间，其他时间及队列保持不变；"
        "此前 Microbenchmark 的加速比用于敏感性分析，不能直接推断吞吐变化。",
        "",
        "## 结论",
        "",
        "- 自然容量压力下，完成请求的 RDMA 载荷中约 93.83% 属于已观测的同会话历史状态；"
        "历史重传在本次工作负载下大量发生。",
        "- RDMA API 暴露时间 P50 为 389.54 ms，高于上一轮的 7.53 ms；"
        "其占 TTFT 的 P50 为 0.82%，上一轮为 0.35%。两轮配置不同，不能据此作单变量因果结论。",
        "- P 排队 P50 为 21.63 秒，D 入队至远端等待开始 P50 为 11.10 秒，"
        "随后 D 的完整远端 KV 等待 P50 为 0.53 秒。排队和准备值得继续研究，"
        "现有埋点不足以将等待细分归因于某个单一因素。不同指标的中位数不应直接相加。",
        "- 只将实测暴露的 RDMA 区间提速 1.53～1.63 倍并保持其余时间不变，"
        "平均 TTFT 预计缩短 138～154 ms（0.247%～0.276%），"
        "平均 E2E 缩短约 0.154%～0.171%。这是条件敏感性估算；系统吞吐收益需要单独验证。",
        "- 长尾分位数仅针对已完成请求，28 条排空期限内未完成的请求未纳入，"
        "因此这些分位数不能代表包含未完成请求的完整尾部分布。",
        "",
        "## 图表与数据",
        "",
        "![TTFT 分解](results/figures/ttft_proxy_breakdown.png)",
        "",
        "![RDMA 载荷与速率](results/figures/rdma_volume_bandwidth.png)",
        "",
        "![物理端口时间线](results/figures/network_per_port.png)",
        "",
        "![缓存占用](results/figures/cache_occupancy_timeline.png)",
        "",
        "![P 端 H2D](results/figures/p_h2d_restore.png)",
        "",
        "![两轮场景对照](results/figures/previous_round_comparison.png)",
        "",
        "清洗后的逐请求、DMA、端口和缓存统计位于 [results](results/)。"
        "原始轨迹、输入、Trace、日志和实际启动配置保存在 CPU 工作区："
        "/root/pd-kv-transfer/runs/rdma-overhead-r2-20261211-r1/。",
        "",
    ])
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print("report tables written")


if __name__ == "__main__":
    main()
