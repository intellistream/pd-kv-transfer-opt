# HiCache Ascend 二维 DMA 的 4 GiB H2D 对照

同一张 910B2 上，`transfer_kv_dim_exchange` 的端到端带宽 P50 为 **91.54 Gbps**，已计入主机布局转换，约为已有分散页批量 DMA 的 **5.08 倍**。本轮只测 C 组，A、B 复用同一卡的历史结果。

| 组 | 4 GiB 传输路径 | 正式样本 | 端到端 P50 | 有效带宽 P50 |
| --- | --- | ---: | ---: | ---: |
| A | 连续 DMA | 5 | 207.56 ms | 165.54 Gbps |
| B | 分散页 `aclrtMemcpyBatchAsync` | 5 | 1,906.04 ms | 18.03 Gbps |
| C | `transfer_kv_dim_exchange`，含主机布局重排 | 5 | 375.35 ms | 91.54 Gbps |

C 的主机重排 P50 为 **104.70 ms**，从重排结束到 H2D 完成的 P50 为 **270.56 ms（127.00 Gbps）**。算子调用的主机耗时 P50 为 **256.28 ms**，同一 stream 的设备事件区间 P50 为 **256.57 ms**。主机提交与设备事件区间重叠，端到端时间以同步完成为准。各阶段的中位数独立计算。

| C 正式样本 | 主机重排 | H2D 完成 | 端到端 | 端到端带宽 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 104.73 ms | 267.76 ms | 372.49 ms | 92.24 Gbps |
| 2 | 104.50 ms | 272.89 ms | 377.39 ms | 91.05 Gbps |
| 3 | 104.70 ms | 266.97 ms | 371.66 ms | 92.45 Gbps |
| 4 | 104.80 ms | 270.56 ms | 375.35 ms | 91.54 Gbps |
| 5 | 104.46 ms | 286.60 ms | 391.05 ms | 87.86 Gbps |

## 搬运路径与计时

在 180 工作区的物理卡 0 上复用 B 组环境。将 SGLang kernel 仓库的原始 C++ 函数和头文件编译为独立 Torch 扩展，薄注册层直接调用该函数。固定源码提交为 `0ba13a9ae17ae0179d068419e1bc039456abc1f7`。原生函数使用 `aclrtMemcpy2dAsync`，按逻辑页以二维拷贝搬运该页的多个层。源端为 pinned page-first，目标端为 layer-first。每层每页原本连续的 K/V 共 256 KiB，作为一个不透明载荷传入，目标端可以用原布局的视图直接接收。[上游算子源码](https://github.com/sgl-project/sgl-kernel-npu/blob/0ba13a9ae17ae0179d068419e1bc039456abc1f7/csrc/data_move/transfer_kv_dim_exchange.cpp) · [上游算子文档](https://github.com/sgl-project/sgl-kernel-npu/blob/0ba13a9ae17ae0179d068419e1bc039456abc1f7/docs/api/en/operators/data_move/transfer_kv_dim_exchange.md)

沿用 B 组的源页与目标页顺序，载荷由 341 个完整逻辑页和最后一页中前 16 层的数据构成。用两次算子调用表示同一个映射，分别处理前 16 层的 342 页和后 32 层的 341 页。总计 16,384 个层页、4,294,967,296 字节。按源码和给定输入，每轮发出 683 次二维 ACL 提交。该调用数由循环和参数得出，非设备任务采样。

每轮从原始 pinned layer-first 源开始，由 8 个 CPU 线程把选中的 4 GiB 重排到已分配的 pinned page-first 缓冲区，随后提交 H2D 并同步。一次预热和五次正式计时均包含重排。分配和验证在计时区间外。测量结束后逐字核对全部目标数据及未选中的保护页，校验通过。C 使用独立微基准，结果衡量传输路径及重排，尚无模型服务吞吐数据。

## 归档

[测量数据](measurements_hicache.jsonl) · [页映射与配置](hicache_config.json) · [基准脚本](benchmark_hicache.py) · [A 组](REPORT.md) · [B 组](B3_ACL_REPORT.md)

CPU 工作区 `/root/pd-kv-transfer/runs/h2d-hicache-20261210-r1/` 保存源码、编译参数、原始测量、校验和设备收尾记录。原始包 `node-180.tar.gz` 的 SHA-256 为 `57a58c245feccd8a8b0554020c5e4ef1ea38e3a2a1d6131d7ba1a87b5fe6a304`。
