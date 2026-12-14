"""Write measured tables and methodological limits for the shared-pool run."""
import argparse
import json
from pathlib import Path


def fmt(v,scale=1):return '未观测' if v is None else f'{v*scale:,.3f}'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('analysis',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--previous',type=Path,nargs=2,required=True)
    a=p.parse_args()
    s=json.loads((a.analysis/'summary.json').read_text())
    previous=[json.loads(x.read_text()) for x in a.previous]
    group=s['round3_subsets']['all_completed']
    work=json.loads((a.analysis/'offline_workingset.json').read_text())
    validation=json.loads((a.analysis/'shared_pool_validation.json').read_text())
    mib=1/2**20
    gib=1/2**30
    own_rate=s['observed_output_tokens_per_s_including_drain']
    prev_rate=previous[1]['observed_output_tokens_per_s_including_drain']
    lines=['# 第三轮 RDMA 通信开销量化：共享 KV Cache Pool','',
        '## 整轮性能','',
        f"正式请求完成 {s['formal_completed']} 条，失败 {s['formal_failed']} 条，排空期限内未完成 {s['formal_unfinished']} 条。"
        f"观测输出 {s['observed_output_tokens_including_partial']:,} token，"
        f"含排空时长 {fmt(s['elapsed_including_drain_s'])} 秒，输出吞吐 {fmt(own_rate)} token/s，"
        f"请求吞吐 {fmt(s['formal_request_throughput_including_drain'])} request/s。"
        f"整轮输出吞吐为 R2 的 {fmt(own_rate/prev_rate,100)}%。本轮仅运行一个实验臂。",'',
        '延迟、载荷分类及敏感性估算针对完成的正式请求，有效样本数逐项列示。R2 的吞吐计入 28 条未完成请求的部分输出。','',
        '| 轮次 | 请求数 | 观测输出 token | 含排空秒 | token/s | 服务 TTFT P50 ms | RDMA P50 MiB | RDMA 暴露 P50 ms | 逐请求暴露/TTFT P50 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for i,r in enumerate(previous+[s],1):
        tokens=r.get('observed_output_tokens_including_partial',r['output_tokens'])
        rate=r.get('observed_output_tokens_per_s_including_drain',r['output_tokens_per_s_including_drain'])
        m=r['metrics']
        lines.append(f"| R{i} | {r['formal_completed']} | {tokens:,} | {fmt(r['elapsed_including_drain_s'])} | {fmt(rate)} | {fmt(m['ttft_ms']['p50'])} | {fmt(m['rdma_bytes']['p50'],mib)} | {fmt(m['rdma_api_exposed_ms']['p50'])} | {fmt(m['rdma_exposed_ttft_ratio']['p50'],100)}% |")
    lines+=['','三轮的上下文分布、缓存配置、硬件规模、实时并发与观测窗口不同。R3 采用公平的闭环准入，每组最多 3 条在途、全局最多 12 条；会话内串行。场景间差异不作为单变量因果证据。','',
        '## 实际路径与状态复用','',
        '模型沿用固定 revision 的 Qwen3-8B BF16、TP1、128K、YaRN factor 4、128-token KV Block。P/D 各四个实例，双侧 HBM Prefix Cache 开启。P 使用同一 Master 的 AscendStoreConnector，Store 同步 GET。D 使用 MooncakeConnectorV1，所有 HBM 未命中 Prompt KV 通过 Ascend Direct 获取。两端分配端口在实验前后均读回 200 Gbps。公开配置见 [experiment_config.json](experiment_config.json)，实际启动参数和映射保存在 CPU 归档。','',
        f"40 条 SWE-TaskFlow 初始会话各完成一次真实预热后，在同一缓存状态上继续后继轮。另有 111 条独立备选会话，实际启动 {s['replacement_sessions_started']} 条补位。"
        f"离线去重后的各组首轮前缀工作集为 {min(x['first_request_working_set_gib'] for x in work['pairs'].values()):.2f}–{max(x['first_request_working_set_gib'] for x in work['pairs'].values()):.2f} GiB。"
        '每个 D 实例实际 HBM 池 2,210 块，约 38.85 GiB，首轮历史工作集约为单实例 HBM 的 1.72–1.75 倍。'
        '工作集按完整前缀块去重，按同一固定路由继续回放，不使用人工缓存隔离。连续请求使用同一轨迹原始 Token 与工具间隔，生成固定至记录长度，后续上下文仍取原轨迹。','',
        'P 的四个 worker 各配置 128 GiB segment，共 512 GiB；scheduler 客户端不贡献缓存容量。P 端设置 `HCCL_INTRA_ROCE_ENABLE=1` 以支持 A2 同机跨实例读取；补齐此配置前的兼容性检查及 CANN IPC 错误保留在独立归档中。','',
        '| Master 观测 | Mean | P50 | P95 | P99 | n |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
        '| 注册容量 GiB | '+' | '.join(fmt(s['shared_store_capacity_bytes'][q],1/2**30) for q in ['mean','p50','p95','p99'])+f" | {s['shared_store_capacity_bytes']['n']} |",
        '| 有效载荷占用 % | '+' | '.join(fmt(s['shared_store_occupancy_fraction'][q],100) for q in ['mean','p50','p95','p99'])+f" | {s['shared_store_occupancy_fraction']['n']} |",'',
        f"Master 在正式窗口采样区间记录 {int(s['master_eviction_counters_formal_delta']['master_successful_evictions_total'])} 次成功驱逐。原生计数及采样端点见统计数据。",'',
        f"部署验证中 P1 成功读取 P0 写入的 {validation['cross_instance_shared_keys']} 个对象，载荷 {fmt(validation['successful_p1_get_bytes'],mib)} MiB，两个请求均完成。包括验证和预热在内，检测到 {s['cross_instance_successful_get_key_count']} 次成功对象读取，其此前 PUT 记录只出现在其他 P 实例。",'',
        f"Store 对 HBM 未命中输入 Token 的恢复覆盖率为 {fmt(s['store_restore_coverage_of_hbm_miss_tokens'],100)}%，"
        f"{s['store_request_prefix_hit']['requests_with_nonzero_restore']}/{s['store_request_prefix_hit']['eligible_requests_with_at_least_one_block_missing']} 条符合条件的请求恢复了至少一段前缀。"
        'P HBM 命中、Store 恢复及实际调度计算 Token 同时记录；对账残差保留，避免把对齐和边界 Token 自动分配给某一路径。','',
        'Store GET 的计时为原生同步 API 的主机可见窗口，包含内部查找、提交及完成等待；现有数据不将该窗口进一步等同于纯设备 DMA 执行时间。此轮共享池的贡献者均在 P 主机，实际对象来源还需结合 Master 注册与读源记录核对。','',
        f"正式窗口里，Store GET {s['store_api_formal_window']['get']['calls']} 次，原生内存命中 {fmt(s['master_native_counters_formal_delta']['mem_cache_hit_bytes_total'],gib)} GiB。"
        f"Store PUT {s['store_api_formal_window']['put']['calls']} 次，API 逻辑请求载荷 {fmt(s['store_api_formal_window']['put']['requested_bytes'],gib)} GiB，"
        f"Master 有效载荷净增 {fmt(s['master_native_counters_formal_delta']['master_allocated_bytes'],gib)} GiB。GET 来源均为 P 机，跨主机 Store GET 为 0。",'',
        f"P/D HBM 输入 Token 加权命中率分别为 {fmt(s['hbm_token_hits']['p']['hbm_hit_fraction'],100)}% 和 {fmt(s['hbm_token_hits']['d']['hbm_hit_fraction'],100)}%。"
        f"D 端记录 {s['hbm_capacity_evicted_blocks_in_window']['D']:,} 次容量驱逐块事件，{s['d_requests_with_evicted_missing_blocks']} 条请求重新查找曾被驱逐且当前缺失的块。"
        '驱逐事件可重复计入相同身份。原生 HBM 容量计数和细项见统计数据。','',
        '## 请求延迟、准入与传输','',
        '| 指标 | Mean | P50 | P95 | P99 | n |','| --- | ---: | ---: | ---: | ---: | ---: |']
    metrics=s['metrics'] | group['metrics']
    for key,label,scale in [
        ('input_tokens','输入 Token',1),('output_tokens','输出 Token',1),
        ('ttft_ms','实际发送至首 Token ms',1),('client_admission_wait_ms','客户端并发准入等待 ms',1),
        ('ready_to_first_token_ms','可发送至首 Token ms',1),('e2e_ms','服务 E2E ms',1),
        ('ready_to_completion_ms','可发送至完成 ms',1),('tpot_ms','TPOT ms/token',1),
        ('prefill_queue_ms','P 排队 ms',1),('prefill_forward_device_ms','P Forward 设备累计 ms',1),
        ('prefill_scheduled_tokens','P 实际调度计算 Token',1),('p_store_restored_tokens','Store 恢复 Token',1),
        ('p_token_accounting_residual','P Token 对账残差',1),('p_store_get_ms','P Store GET API ms',1),
        ('p_store_get_bytes','P Store GET GiB',1/2**30),('p_store_get_gbps','P Store GET API 带宽 Gbps',1),
        ('decode_queue_to_remote_wait_ms','D 入队至远端等待开始 ms',1),
        ('rdma_wait_ms','D 完整远端 KV 等待 ms',1),('decode_ready_to_first_schedule_ms','KV Ready 至 D 首次调度 ms',1),
        ('rdma_enqueue_to_api_ms','RDMA 入队至 API ms',1),('rdma_api_window_ms','RDMA API 执行窗口 ms',1),
        ('rdma_api_exposed_ms','RDMA 暴露 ms',1),('rdma_bytes','RDMA GiB/请求',1/2**30),
        ('rdma_gbps','RDMA 活跃有效带宽 Gbps',1),('rdma_exposed_ttft_ratio','逐请求 RDMA/TTFT %',100),
        ('rdma_exposed_e2e_ratio','逐请求 RDMA/E2E %',100)]:
        m=metrics[key]
        lines.append('| '+label+' | '+' | '.join(fmt(m[q],scale) for q in ['mean','p50','p95','p99'])+f" | {m['n']} |")
    lines+=['',f"RDMA 暴露总和 / 对应请求 TTFT 总和为 {fmt(group['sum_rdma_exposed_over_sum_ttft'],100)}%。"
             '逐请求比例和总和比例使用各自分母。各阶段存在包含和重叠关系，不能直接累加独立分布的分位数。','',
        '客户端准入等待以请求满足前驱与工具间隔条件且正式窗口已经开始至实际发送计量，用户侧时间从同一可发送时刻计量。首个正式后继在预热屏障前的依赖就绪时刻另存原始事件，预热屏障属于准备阶段。','',
        f"请求事件重建得到全局峰值 {s['observed_admission_limits']['global_maximum']} 条，每组峰值 3 条。采样平均在途 {fmt(s['formal_in_flight_requests']['mean'])} 条，活跃会话始终为 40。"
        f"截止时有 {s['client_ready_unsent_at_cutoff']['requests']} 条已就绪但未提交的后继请求，其已等待时长的中位数至少 {fmt(s['client_ready_unsent_at_cutoff']['already_waited_ms_lower_bound']['p50'],.001)} 秒。"
        '这些请求没有服务 TTFT，等待下界单列。','',
        f"D 端有 {s['d_scheduler_block_observation']['formal_requests_with_sampled_block']} 条正式请求命中新增阻塞观测，按原因采样计数为 `{json.dumps(s['d_scheduler_block_observation']['reason_sample_counts'])}`。"
        '观测覆盖 KV 分配失败、运行槽上限和输入预算分支。第二轮缺少对应分支观测，其 11.10 秒传输前等待的成因仍不能由本轮反推。','',
        '## 网络计量','',
        '| 观测方向 | 四口平均 Gbps | 四口采样峰值 Gbps | 平均利用率 | 采样数 |',
        '| --- | ---: | ---: | ---: | ---: |']
    for direction,n in s['network_formal_counter_rates'].items():
        peak=s['network_formal_four_port_peak_samples'][direction]
        lines.append(f"| {direction} | {fmt(n['counter_interpolated_mean_gbps'])} | {fmt(peak['peak_sample_gbps'])} | {fmt(n['fraction_of_four_200gbps_ports'],100)}% | {peak['samples']} |")
    lines+=['','平均速率由正式窗口边界插值后的物理字节差计算，利用率以四口各 200 Gbps 为分母。峰值是采样区间速率的最大值，分母与逐请求活跃速率不同。','',
        'P 端口计数可能同时包含同机跨 P Store 访问与 P→D 交接，单凭端口总量不能逐流精确拆分。Store GET/PUT 与 P→D API 的逻辑载荷、耗时独立归类；D RX 与 P TX 是同一交接流的两端观测，不相加计算有效带宽。Store 读取中同进程本地复制和同机跨实例路径的占比未逐次识别；当前注册池全部位于 P 主机，没有 D 主机 Store segment。','',
        '## 历史状态与子集','',
        f"完成正式请求的 RDMA 有效载荷 {fmt(s['rdma_bytes'],1/2**30)} GiB，其中已观测同会话历史状态 {fmt(s['same_session_history_rdma_bytes'],1/2**30)} GiB，"
        f"新增至已观测前缀 {fmt(s['new_to_session_rdma_bytes'],1/2**30)} GiB，首轮 {fmt(s['initial_session_rdma_bytes'],1/2**30)} GiB，"
        f"未分类 {fmt(s['unclassified_rdma_bytes'],1/2**30)} GiB。预热完成请求纳入历史身份建立。",'',
        f"历史状态中曾容量驱逐且本次缺失的保守载荷统计为 {fmt(s['history_previously_capacity_evicted_missing_rdma_bytes_lower_bound'],1/2**30)} GiB。该历史标记不单独证明当前缺失的唯一原因。",'',
        '| 子集 | n | TTFT Mean ms | 暴露 Mean ms | 逐请求 RDMA/TTFT Mean % | 总暴露 / 总 TTFT % |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    subset_labels = {'all_completed': '全部完成请求', 'successor_rounds': '非首轮',
                     'historical_retransmission': '发生历史 KV 重传',
                     'prefill_compute_at_most_2048': 'Prefill 实算 ≤ 2,048 Token'}
    for name,g in s['round3_subsets'].items():
        m=g['metrics'];lines.append(f"| {subset_labels[name]} | {g['requests']} | {fmt(m['ttft_ms']['mean'])} | {fmt(m['rdma_api_exposed_ms']['mean'])} | {fmt(m['rdma_exposed_ttft_ratio']['mean'],100)} | {fmt(g['sum_rdma_exposed_over_sum_ttft'],100)} |")
    lines+=['','各子集完整 Mean、P50、P95、P99 及 n 保存在 `results/summary.json`。','',
        '## 理论收益边界','',
        '| 情景 | 节省 Mean ms | 平均服务 TTFT 改善 % | 平均服务 E2E 改善 % | 平均就绪到首 Token 改善 % | n |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name,r in group['sensitivity'].items():
        lines.append(f"| {name.replace('history_eligible_volume_bound','仅历史载荷').replace('all_payload','全部载荷').replace('infx','完全去除')} | {fmt(r['saved_ms']['mean'])} | {fmt(r['fraction_of_mean_ttft'],100)} | {fmt(r['fraction_of_mean_e2e'],100)} | {fmt(r['fraction_of_mean_ready_to_first_token'],100)} | {r['n']} |")
    lines+=['','估算按每条请求缩短观测到的 RDMA 暴露区间，固定其他阶段和队列。完全移除暴露区间给出直接收益上限。历史载荷情景假定传输时间与字节成正比、带宽不变、所有历史载荷均可从 D DRAM 提供，节省时间为 `T_exposed × min(1−1/speedup, history_bytes/total_bytes)`，新增载荷仍经 RDMA。实际收益还取决于 D DRAM 命中、API 固定开销与调度重叠。1.53–1.63 倍来自真实分散页 Microbenchmark 的独立测量，在这里仅作为传输时间敏感性输入。系统吞吐仍需同负载的实测对照。','',
        '## 研究判断','',
        '共享 Store 达到了预期的历史复用。P 端平均实际调度计算从 R2 的约 28,776 token 降到 1,548 token，下降约 94.6%。R3 的 P 排队 P50 为 11.3 ms，D 入队至开始等待远端 KV 为 3.0 ms，且新增埋点未采到这批请求在 D 的运行槽、输入预算或 KV 分配失败分支。Store GET 与 P Forward 的 P50 各约 0.42 秒和 0.47 秒，仍是 P 路径的重要组成。', '',
        'D 端容量压力仍然存在。已观测历史状态占完成请求 RDMA 载荷的 97.32%，逐请求 RDMA 暴露占服务 TTFT 的 P50 达 21.65%。从 P→D 提交到 API 启动的 P95 达 386 ms，单请求活跃带宽 P50 为 154.39 Gbps。四口采样的全窗口平均约占额定单向总带宽的 3.1%。这些观测支持存在短时传输压力，端口计数和 API 窗口不足以确定并发冲突的因果关系。', '',
        '双路径值得做同负载的受控服务延迟验证。按历史载荷边界估计，平均服务 TTFT 可缩短约 158–176 ms（6.55%–7.31%）。当前用户侧首 Token 时间主要受客户端准入等待支配，平均改善只有约 0.20%–0.23%。因此这组结果支持研究发送后延迟，尚不足以把双路径列为改善当前用户等待或整轮吞吐的首要方案。', '',
        '## 图表','']
    for name in ['three_round_comparison','ttft_breakdown','p_token_accounting','rdma_payload_composition',
                 'rdma_exposure_distribution','rdma_volume_time_bandwidth','network_ports','theoretical_gain']:
        lines+=['!['+name+'](results/figures/'+name+'.png)','']
    lines+=['## 归档','',
        '原始输入、实际配置、预热与正式 Trace、Master 与服务日志、端口计数保存在 CPU 工作区 `/root/pd-kv-transfer/runs/rdma-overhead-r3-20261214-r1/`。公开的事件与 CSV 使用独立字段清洗。']
    a.output.write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':main()
