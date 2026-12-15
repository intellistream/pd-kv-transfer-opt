"""Write the R4 report from its frozen public measurements."""
import json
from pathlib import Path
root=Path(__file__).resolve().parent
s=json.loads((root/'results/summary.json').read_text())
d=s['detail']; groups=d['groups']; metrics=groups['all']['metrics']
def table(keys):
    result=['| 指标 | Mean | P50 | P95 | P99 | n |','|---|---:|---:|---:|---:|---:|']
    for name,key,mult in keys:
        x=metrics[key]
        result.append('| '+name+' | '+' | '.join(f'{x[k]*mult:,.3f}' for k in ['mean','p50','p95','p99'])+f" | {x['n']} |")
    return '\n'.join(result)
def subsets():
    result=[]
    for key,label in zip(['all','successor','history','compute_le_2048','remote_get','reuse_D'],['全部完成','多轮后继','有历史重传','P 实算 ≤ 2,048','P 有跨机 GET','P 读到 D 历史写回']):
        g=groups[key];m=g['metrics']
        result.append(f"| {label} | {g['n']} | {m['ttft_ms']['mean']:,.1f} | {m['rdma_api_exposed_ms']['mean']:.1f} | {100*m['rdma_exposed_ttft_ratio']['mean']:.2f}% |")
    return '\n'.join(result)
text="""# 第四轮 RDMA 开销量化实验

## 整轮表现与研究判断

| 场景 | 实际输出 Token（含截尾） | 含排空秒 | Token/s | 相对 R3 | 完成请求 | 服务 TTFT P50 | RDMA 暴露 P50 | 逐请求暴露 / TTFT P50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R3，4P4D，P 单侧池 | 481,098 | 1,863.216 | 258.208 | 基准 | 622 | 2,132.04 ms | 456.93 ms | 21.65% |
| R4，8P8D，双侧池 | 960,297 | 1,920.049 | 500.142 | +93.70% | 1,037 | 2,052.75 ms | 455.40 ms | 22.61% |

**P→D 状态交接仍占服务首 Token 延迟的约五分之一。** 从 4 对扩至 8 对后，暴露时间中位数只变了约 1.5 ms。历史重传占 97.74%，但交接前能确认在 D 主机 DRAM 有副本的历史 KV 仅占总载荷 22.54%。这为按块协同加载提供了研究依据，实际可分流比例受副本位置约束。若只缩短交接，长输出请求的 E2E 改善空间较小。

R4 提交 1,040 条，完成 1,037 条，失败 0 条，排空到期仍有 3 条。仅计完成请求为 948,639 Token、494.070 Token/s、0.540 请求/s，平均每个 D 实例 61.76 Token/s。另有 11,658 个截尾输出 Token，计入上表整轮吞吐。完整窗口按正式起点至排空截止计算。R3 和 R4 同时改变卡数、会话数、对象放置、写回、模板和回放方式，吞吐差异无法单独归因于缓存或 Teacher-forcing。

![四轮对比](results/figures/rounds.png)

[第一轮](../REPORT.md) 小工作集下 RDMA 占比中位数 0.35%，[第二轮](../round2/REPORT.md) 高并发时为 0.82%。[第三轮](../round3/REPORT.md) 解耦会话池和实时并发后达到 21.65%。四轮图中的吞吐均含排空，RDMA 占比按每请求先求比值再取分位数。

## 配置、回放与验收

两台各 8 张 910B2，TP1，Qwen3-8B BF16，128K、YaRN 4、每块 128 Token、18 MiB。每侧 8 个 Worker 各贡献 64 GiB，逻辑共享同一 Mooncake Master。P 先查 HBM，随后同步 Store GET，再计算缺失部分并保存。D 开 HBM Prefix Cache，只用 MooncakeConnectorV1 Ascend Direct 接收缺失 Prompt 块。两侧 AscendStoreConnector 通过 MultiConnector 共用原生优先本地分配、去重及驱逐逻辑。D 开启 consumer_is_to_put 和 save_decode_cache，关闭 consumer_is_to_load。D Store GET 与独立 Offloading H2D 均为 0。

两端各约 1.97 TiB 物理内存、1.5 TiB 容器上限，保留原 64 MiB memlock 限制。实际 16 个贡献端注册成功，502 个正式 Master 采样均为 1,024 GiB。运行证据能验证注册和读写，未逐页核验 Linux 锁页状态。启动与停机读回两端各八个端口均为 200 Gbps。见[参数](experiment_config.json)、[回执](results/successor.json)。

SWE-TaskFlow 151 条独立会话保留 R3 全部 40 条初始会话，新增 40 条，70 条补位、1 条用于连续两轮正确性检查。固定每对 10 条会话、最多 3 条在途，最久就绪者优先，保留真实工具间隔及生成长度。80 条初始会话各真实预热一次，确认 76 条有整块、4 条无新增整块，519 块都已写回可见。随后沿用同一缓存状态，正式运行一次 1,800 秒、排空 120 秒。1,800 个客户端采样平均在途 23.995，峰值 24，每对峰值 3，活跃会话始终 80，补位 1 次。截止时另有 51 条已就绪未投放，等待下界 P50 为 62.55 秒。

### Teacher-forcing 和跨轮前缀

- 从原始轨迹重建 4,260 轮目标，逐条核对 Qwen3 模板、输出长度和冻结输入。原生成模板在末尾多出 4 个空思考标记，后继历史未保留它们。以官方 enable_thinking=True 的生成起始格式去掉这 4 个后缀 Token，逐条验证此前历史 Token 完全不变。全池 4,109 对相邻轮次的输出 KV 可匹配比例从 0 提升至 48.47%。2,741 对在输出内部自然分叉，分叉位置与冻结轨迹一致。
- 正常 Forward 和采样后覆盖目标 Token。P 内部首 Token 独立核对，D 从位置 0 开始生成客户端可见的整段输出。每次 Decode 在设备输入准备后对比上一目标，末步异步回读计数。末 Token 没有后续 Forward，不计作已生成 KV。1,037 条完成请求的 P 首 Token、948,639 个流式输出、947,602 个后续设备输入均精确匹配。逐条 Decode 步数与输出长度相等。
- 初次校验发现设备核对漏计，且原生调度器对无新块分配的 Decode 步跳过进度更新。将核对点放在 Ascend 输入准备调用后，并让启用 save_decode_cache 的请求逐步更新 tracker，保留原生整块、哈希及后台队列条件。重启后同一验证会话两轮生成 554、551 Token，设备核对 1,103 个输入，9 个新块真实可读，后继 P 从 D 读回其中 2 块。该会话独立于正式池。见[验证](results/check.json)、[预热](results/warmup.json)。
- 正式完成请求 D 写回 7,411 个新增整块，含 884,274 个生成 Token。按 1,036 条具有前驱的正式后继重新统计，前驱可计算输出 920,940 Token，匹配 462,012，内容差异损失 458,928，尾部不齐损失 63,536。余下 398,476 个生成 Token 涉及 3,615 个完整块，紧邻后继 P 实际读取 3,611 块、398,040 个生成 Token，覆盖 958 条后继。另 4 块共 436 Token 缺少直接读取证据，原因未定。
- 对任意更早的同会话写回，1,027 条正式完成请求实际复用了 D 提交对象，共 24,536 块次、431.30 GiB，包含 2,683,475 次生成 Token 读取。同一块可以跨多轮重复读取。按对象去重后共 3,611 块。判定要求原生键摘要相同、写回成功、可见时间早于 GET、GET 成功、同一会话且在合法前缀范围。设备输入和后继真实读取共同验证身份，未独立重算底层每个哈希。

![相邻轮复用](results/figures/reuse.png)

## 服务关键路径

服务 TTFT 从客户端发起 HTTP 到首个可见输出。客户端准入另计。按请求重建的均值分解如下，各项按包含关系扣除重叠。

| 阶段 | Mean ms | 服务 TTFT 占比 |
|---|---:|---:|
| P 往返，含排队、GET、计算及保存等待 | 1,493.19 | 63.23% |
| D 等待内 RDMA 执行并集 | 455.13 | 19.27% |
| D 远端等待其余部分 | 140.77 | 5.96% |
| D 远端等待外至首 Token | 221.46 | 9.38% |
| 代理和客户端其余时间 | 50.85 | 2.15% |

![首 Token 分解](results/figures/ttft.png)

RDMA 暴露取成功 API 执行区间并集与 D 等待远端 KV 区间的交集。排队另列，完整远端等待含控制、完成通知等环节。Store GET 为同步调用，未得到独立的完整恢复等待边界。P 端同时发生计算、GET 与写回等待，各自的累计时间不能直接相加。P 实算均值从 1,547.74 降至 1,296.91 Token，下降 16.21%。P 的整体往返仍是最大项。

@@TABLE@@

RDMA 暴露总和 / TTFT 总和为 19.27%。逐请求占比达到 10%、20%、25%、30% 的比例分别为 95.37%、62.10%、33.27%、3.09%。调度器没有采到运行槽、输入预算或分块分配失败分支的阻塞记录。正式请求的客户端准入等待中位数 85.06 秒，对就绪后总响应时间影响更大。

![暴露分布](results/figures/exposure.png)

| 同一次回放的子集 | n | TTFT Mean ms | 暴露 Mean ms | 占比 Mean |
|---|---:|---:|---:|---:|
@@SUB@@

完整分布见 [summary.json 的 detail.groups](results/summary.json)，子集可重叠。GET 时间只在发生调用时统计。P/D join 为同一请求所参与各批排空等待之和，批内请求共享一段时间。

## 存储、计算与数据来源

P、D 每实例 HBM 分别容纳 2,196、2,210 个块。正式窗口占用率均值均超过 99.99%，窗口内容量驱逐分别 486,398、494,297 块。完成请求按输入 Token 加权 HBM 命中率为 P 4.14%、D 3.91%。P Store 覆盖 97.83% 的 HBM 未命中 Token。逐请求输入减去 P HBM 命中、Store 恢复和实际调度计算，残差均为 0。

![P 输入来源](results/figures/prefill.png)

Master 采样中 P 已分配约 511.88 GiB，D 从 42.77 增至 347.13 GiB。正式窗口全池驱逐计数增量为零。P 在预热后接近满载，正式完成请求的 P 新写入落在 D 主机，D 也写入 D 主机。API 后台查询了副本描述，492,158 个成功 GET/PUT 键次都只有一个 COMPLETE 内存副本。提交方、实际位置按 Worker 与注册端点分别识别。原生跳过已存键的候选数没有单独埋点，无法计算去重率。

![共享池分布](results/figures/occupancy.png)

| 功能与方向 | 完成请求逻辑 GiB | 独立来源调用 n | API P50 ms | P50 Gbps |
|---|---:|---:|---:|---:|
| P DRAM → P HBM | 6,415.14 | 3 | 333.08 | 168.19 |
| D DRAM → P HBM | 1,930.34 | 68 | 436.81 | 149.85 |
| 两侧混合 GET，字节已分入上两行 | — | 965 | 429.35 | 171.90 |
| P HBM → D HBM | 8,559.54 | 1,037 请求 | 455.40 | 154.24 |
| P HBM → P DRAM | 0 | 0 | — | — |
| P HBM → D DRAM | 175.46 | 1,000 | 8.04 | 130.24 |
| D HBM → D DRAM | 130.27 | 7,411 | 20.62 | 7.32 |
| D HBM → P DRAM | 0 | 0 | — | — |

GET 中 D 主机来源占 23.13%。混合 GET 只得到整个批次的执行时间，无法确认批内同机与跨机传输的实际并行程度。纯同机只有 3 次，样本和载荷差异很大，不能据此比较硬件上限。端点反映对象位置，不能进一步区分同机进程、RoCE 回环或 Host Staging。表中为成功对象载荷，链路字节另计。

![通信路径](results/figures/paths.png)

D 保存由后台线程执行，原生 wait_for_save 等待队列排空。7,411 次写回调用均与本请求首末生成事件之间的区间相交，D 每请求累计 join 均值 376.25 ms。该区间包含 Decode 间隙，不能当作与 Attention 内核并行的时间，也不能将全部 join 计为独占延迟。缺少独立的资源释放延迟对照。

## 历史重传和本地副本

以 P 元数据就绪时的物理块版本为准，对齐两端逻辑哈希和前驱已计算输出的 LCP。8,559.54 GiB 中，同会话历史 8,366.04 GiB，新增 151.38 GiB，初始 6.73 GiB，未分类 35.39 GiB。历史部分均匹配 D 容量驱逐后缺失记录。未分类包含 18.11 GiB 无法通过物理位置映射的载荷，其余包括跨边界块。

![历史重传](results/figures/payload.png)

| 历史块在交接前的位置证据 | GiB | 占历史重传 | 占全部交接 |
|---|---:|---:|---:|
| P HBM 和 D DRAM | 1,929.15 | 23.06% | 22.54% |
| P HBM 和 P DRAM，唯一可见副本位于 P | 6,406.07 | 76.57% | 74.84% |
| 未确认 | 30.83 | 0.37% | 0.36% |

覆盖按 TP1 顺序 GET 的完整恢复范围映射，要求匹配此前同键 PUT 的逻辑位置、成功 GET、当次 COMPLETE 副本端点，描述回执比交接早至少 2 ms，查询到交接间隔小于 10.99 秒，处于配置的 11 秒租约范围。校时前后边界见 [successor.json](results/successor.json)。当前交接后的写回不回填。结果是有时间证据的可见副本估计，未测试 D 是否能低开销地直接读取其他 Worker 的 segment。D DRAM 也包含 P 提交的对象，因此该比例与 D 生成对象的读取量不同。

![交接前副本](results/figures/copies.png)

## 网络和自然重叠

窗口内八口计数插值得到 P TX 44.07、D RX 42.40、D TX 9.40、P RX 11.05 Gbps。分别占单侧 1,600 Gbps 总额的 2.75%、2.65%、0.59%、0.69%。同一传输的 TX 与 RX 分开读数，采样粒度为秒级，包含恢复、保存和其他通信。逐口均值、峰值、分位数见 [port_stats.csv](results/port_stats.csv)，时间序列见 [network_ports.csv](results/network_ports.csv)。

![双向物理流量](results/figures/network.png)

| RDMA 期间集群另有任务 | 重叠 / 无重叠 n | 活跃带宽 P50 Gbps，重叠 / 无 | 暴露 P50 ms，重叠 / 无 |
|---|---:|---:|---:|
| 含跨机来源的 P GET | 451 / 586 | 154.25 / 154.20 | 454.60 / 455.67 |
| D 写回 | 876 / 161 | 154.40 / 153.68 | 458.30 / 434.19 |
| P 跨机保存 | 219 / 818 | 154.69 / 154.15 | 450.19 / 456.58 |

按校时后的主机 API 区间求交，混合 GET 只表示包含远端对象。P 跨机恢复与交接方向相反，P 跨机保存与交接同向。三种情况下带宽中位数相近，尚未看到明显降速。重叠组中较长的传输有更多机会遇到写回，未控制负载和端口差异，无法认定因果干扰。

## 能获得多大收益

| 仅压缩交接暴露区间 | 平均节省 | 平均 TTFT 改善 | 平均 E2E 改善 |
|---|---:|---:|---:|
| 1.53× | 157.66 ms | 6.68% | 0.37% |
| 1.63× | 175.91 ms | 7.45% | 0.42% |
| 完全消除 | 455.13 ms | 19.27% | 1.08% |

用[独立微基准](../../dual-path-microbenchmark/REPORT.md)的速度倍率，逐请求计算暴露时间乘以 1−1/倍率，固定其他阶段和队列，再对总延迟求比。这里把整段交接视作可加速，属于理想敏感性分析。即使假定 D 本地加载瞬时完成、RDMA 时间与字节成正比，只有部分载荷具备本地来源，不能直接套用整段倍率。长输出和准入等待进一步稀释用户端收益。

**计入副本位置后的估算。** 在每个已完成请求内，用交接暴露时间乘以已确认 D 副本字节占比，再按同一批请求汇总。若这些块全部可瞬时本地加载、剩余 RDMA 耗时与字节成正比，平均节省 @@BOUND@@。这是基于已确认副本和线性假设的情景值，尚未扣除实际本地搬运、同步及争用成本。

**研究判断。** 如果目标是服务首 Token 延迟，值得继续验证按真实副本位置协同加载。优先量化每请求可分流上限、跨 Worker 的实际本地读取成本和 P 跨机 GET 的等待。现有证据不足以断言能提升整轮吞吐，亦不足以证明存在显著的网络饱和或多任务因果干扰。

原始数据位于 Coder 9443 CPU 工作区的 /root/pd-kv-transfer/runs/rdma-overhead-r4-20261215-r1/。两台服务器 111 份源文件已与 CPU 镜像逐个核验。见[哈希](results/source_hashes.json)、[逐请求表](results/requests.csv)、[Store 调用](results/store_calls.csv)、[清洗事件](results/events/)和[复现说明](README.md)。
"""
keys=[('输入 Token','input_tokens',1),('输出 Token','output_tokens',1),('服务 TTFT ms','ttft_ms',1),('TPOT ms','tpot_ms',1),('E2E ms','e2e_ms',1),('客户端准入 ms','client_admission_wait_ms',1),('P 排队 ms','prefill_queue_ms',1),('P 往返 ms','proxy_prefill_turnaround_ms',1),('P 实算 Token','prefill_scheduled_tokens',1),('P Forward 累计 ms','prefill_forward_device_ms',1),('P GET ms','p_store_get_ms',1),('P GET Gbps','p_store_get_gbps',1),('P 保存 join ms','p_join_ms',1),('D 保存 join ms','d_join_ms',1),('D 入队至远端等待 ms','decode_queue_to_remote_wait_ms',1),('D 远端等待 ms','rdma_wait_ms',1),('D 就绪至首次调度 ms','decode_ready_to_first_schedule_ms',1),('RDMA 提交等待 ms','rdma_enqueue_to_api_ms',1),('RDMA API 窗口 ms','rdma_api_window_ms',1),('RDMA 暴露 ms','rdma_api_exposed_ms',1),('RDMA GiB','rdma_bytes',2**-30),('RDMA 活跃 Gbps','rdma_gbps',1),('暴露 / TTFT %','rdma_exposed_ttft_ratio',100),('暴露 / E2E %','rdma_exposed_e2e_ratio',100)]
import csv
with (root/'results/requests.csv').open(encoding='utf8') as stream:
    rows=[r for r in csv.DictReader(stream) if r['phase']=='measured' and r['status']=='complete']
save=sum(float(r['rdma_api_exposed_ms'])*float(r['history_copy_D'])/float(r['rdma_bytes']) for r in rows)
text=text.replace('@@BOUND@@',f"{save/len(rows):.2f} ms，服务 TTFT 改善 {save/sum(float(r['ttft_ms']) for r in rows):.2%}，E2E 改善 {save/sum(float(r['e2e_ms']) for r in rows):.2%}")
assert s['formal_completed']==1037 and s['output_tokens']==948639
(root/'REPORT.md').write_text(text.replace('@@TABLE@@',table(keys)).replace('@@SUB@@',subsets()),encoding='utf8')
