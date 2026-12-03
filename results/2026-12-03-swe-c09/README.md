# C09 混合页数 SWE 工具回复索引

**状态为暂定的后续 SWE P/D 交接与调度实验负载。** 固定版本 `tool-reply-page-mix-aligned-96`。原生整页四臂中，25 Gbps/口相对 12.5 Gbps/口的含排空吞吐两对分别增加 27.43% 和 30.44%，合并增加 **28.92%**。 [冻结计划](workload/plan.json) · [八个有效实机臂](#实机结果)

## 数据集

从 32 个固定来源的 SWE-bench Pro 任务取完整归档工具回复，组成 8,064 条不同索引请求。每条请求用同一份对齐至 2,048 token 的共享输入头，加一条完整归档工具消息和一个字面关键词核验。词面答案仅供事后计分。共有 17,582,122 个输入 token，单条最长 16,996 token。seed 216 冻结顺序，96 个客户端各 84 条，首条在两秒内投放，后继在自己的前驱结束后立即释放。使用自然 EOS 与 8,192 的输出预算。 [逐请求来源、答案键、完整输入哈希与依赖](workload/requests.jsonl.gz) · [CPU 完整性检查](workload/cpu-audit.json)

### 对象间的传输页差异

下表把一个请求跨两个 TP rank 的同一次成功 P→D 交接视为一个对象，页指 D 实际缺失并接收的 2,048-token Attention 逻辑页。每次交接另外携带完整的 64,389,120 B GDN 和卷积状态，每个 Attention 页增加 41,943,040 B。

| Attention 页数 | D 热命中 2,048 token 时预计请求数 | 原生四臂实测请求数/臂 | 含 GDN/卷积的两 rank 载荷 |
| ---: | ---: | ---: | ---: |
| 1 | 7,988 | 7,953–7,963 | 106.33 MB |
| 2 | 50 | 75–85 | 148.28 MB |
| 3 | 8 | 8 | 190.22 MB |
| 4 | 14 | 14 | 232.16 MB |
| 5 | 2 | 2 | 274.10 MB |
| 8 | 2 | 2 | 399.93 MB |

**极值差距明确，整体分布仍偏单页。** 每个原生臂都有 1 到 8 页的对象，跨两 rank 的总载荷最大约为最小的 3.76 倍。每臂 76 条完整长回复在 D 热态仍需多页，占全部请求的 0.94%，贡献约 1.57% 的交接字节。再计入每臂 25–35 条冷 D 多传一整页的请求，实际多页比例为 1.25%–1.38%。p95 为 1 页，每臂只有 26 条达到 3 页以上。两路 D 和连接器的逻辑 peer 队列均观察到单页与多页交接共存。该批输入适合在明确的带宽瓶颈下观测少数大对象，负载分布主要代表单页请求。 [实测缺页、同路径共存和两 rank 证据](experiments/native.json)

## 实机结果

Qwen3.5-35B-A3B BF16，2P2D，每实例 TP2/EP2/DP1。两机各四张 910B2，两机各四个实验口对称限制 TX。各臂统一使用双侧 APC、自然 EOS、原生远端路由、每模型 rank 8 GiB 的空初始共享池和 2,048-token 整页交接。 [固定软件版本与部署参数](experiments/deployment.json)

| 配置 | Gbps/口 | 成功请求 | 输出 token | 排空秒 | 含排空 token/s | TTFT p95 秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原生资格轮 | 25 | 8,064 | 16,128 | 116.244 | 138.743 | 1.786 |
| 原生正序低档 | 12.5 | 8,064 | 16,128 | 144.022 | 111.983 | 2.143 |
| 原生正序高档 | 25 | 8,064 | 16,128 | 113.017 | 142.704 | 1.727 |
| 原生反序高档 | 25 | 8,064 | 16,128 | 110.768 | 145.602 | 1.709 |
| 原生反序低档 | 12.5 | 8,064 | 16,128 | 144.482 | 111.626 | 2.119 |
| 整段续算选择 | 12.5 | 8,064 | 16,128 | 129.647 | 124.400 | 2.351 |
| 整段续算选择 | 25 | 8,064 | 16,128 | 105.403 | 153.012 | 1.892 |
| 逐位置续算与接收信用 | 12.5 | 8,064 | 16,128 | 142.698 | 113.022 | 2.069 |

- **原生四臂**按总 token 除以两次总排空时间合并，两档分别为 111.804 和 144.139 token/s。实际匹配载荷由 47.936 升至 61.779 Gbps，D 分配到 KV 就绪均值从约 959 降至 168 ms。资格轮的两段同口 TX 为 15.912 和 16.735 Gbps，并观测到 D 缺页在途。 [原生归档及每个请求](experiments/native.json) · [请求账本](experiments/native-requests.jsonl.gz)
- **整段续算选择**按同档原生合并基准分别提高 11.27% 和 6.16%。两档实际本地路径为 1,340 和 1,339 条，减少约 16.5% 的交接载荷，TTFT p95 两档均升约 10%。 [方法、时序与恢复](experiments/whole-suffix-choice.json) · [请求账本](experiments/whole-suffix-choice-requests.jsonl.gz)
- **逐位置续算**的单个低档诊断比同档原生提高 1.09%。D0 和 D1 含热续算的 357 和 1,569 个步全为 FULL 图。两边共完成 91 条热续算与两个冷种子，2,595 条候选回到 P 路径。实跑热续算速率为 47.68 位置/s。 [逐位置模式、信用和实机回执](experiments/position-credit.json) · [请求账本](experiments/position-credit-requests.jsonl.gz)

正式各臂各完成 8,064 条自然 EOS 请求，逐笔关联完成、字节、页数和端口观测。归档中的排空从首个计划投放算至最后完成。资格轮用于筛选，统计同档收益时使用正式四臂和完整选择实验。原生反序的三个 HTTP 中断尝试与整段续算的投放前检查中止、单次 HTTP 中断在实验记录中单列，完成样本按相同配置重跑。三个实验系列最后均独立读回两机八口原值 200,000 Mbps，卡空闲。 [中断与恢复口径](experiments/excluded-attempts.json)

## 从固定来源重建

发布包提供冻结计划、请求索引、去除共享输入正文后的构造参数和重建程序。重建从固定的公开源轨迹恢复每条完整工具回复，并校验每条请求及整份输入。准备对应模型的 `tokenizer.json`、`chat_template.jinja`，安装 `tokenizers`、`jinja2` 和 `PyYAML`。已有原始 32 会话 token 归档时可直接从第二条命令开始。 [固定源清单](../../configs/swe-pro-rdma-32.json) · [构造参数](workload/recipe.json.gz)

```shell
python -B -m pd_kv_transfer_opt.workloads.swe_pro_rdma --selection configs/swe-pro-rdma-32.json --tokenizer MODEL_DIR --output data/swe-pro-rdma-32
python -B results/2026-12-03-swe-c09/workload/rebuild.py --parent-workload data/swe-pro-rdma-32/prompts.jsonl.gz --tokenizer MODEL_DIR --output data/swe-c09-reconstructed
python -B results/2026-12-03-swe-c09/verify.py
```

本次重建的 `prompts.jsonl.gz`、`plan.json` 和 `recipe.json` 均与实跑字节逐一匹配。若另一个 zlib 版本生成不同的压缩字节，脚本仍核对完整未压缩 JSONL 和逐请求 token 哈希，并写回重建产物的压缩哈希。公开实验包含清洗的请求记录、物理描述符计数、端口读回及源归档指纹。 [发布清单](manifest.json) · [输入指纹](workload/fingerprints.json)
