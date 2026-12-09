# EXP2-A.1 软件环境验收记录

2026-12-08，112 和 180 的硬件与基础算子检查完成。软件环境停在 Mooncake 导入验收。两端都能加载分发包中的传输库，但单独执行 `from mooncake.engine import TransferEngine` 并正常退出 Python 时，glibc 报 `corrupted size vs. prev_size`，进程退出码为 134。加载 PyTorch 和 Mooncake 后执行单卡运算，同样以 134 退出。仅加载 PyTorch 的独立进程以及四个 TP2 HCCL 进程组均正常退出。

## 节点、模型和计算

| 节点 | 控制面 | 逻辑 0、1、2、3 对应物理卡 | TP2 HCCL all-reduce | 根文件系统可用空间 |
|---|---|---|---|---:|
| `myc/shengxiang-112` | `192.168.0.84` / `bond1` | 0、1、3、6 | 0+1、3+6 均通过 | 203 GiB |
| `myc/shengxiang-180` | `192.168.0.6` / `bond1` | 2、3、4、5 | 2+3、4+5 均通过 | 56 GiB |

八张卡均为 64 GiB Ascend 910B2，驱动 26.1.1，固件 9.0.0.9.220。逐卡通过 ACL 核对物理编号，验证 BF16 矩阵乘法及 H2D、D2H 数据一致性。后续独立进程完成各卡组 all-reduce，两个 rank 各读回 3.0 并正常退出。初查用 `hccn_tool` 核对了分配卡的 RoCE 地址和链路状态。

两端的 `/models/Qwen2.5-14B-Instruct` 均有 8 个权重分片，总计 29,540,134,000 字节。各分片完整 SHA-256 两端一致。配置和分片头确认 `Qwen2ForCausalLM`、48 层、40 个注意力头、8 个 KV 头、head dimension 128 和 BF16，模型配置的上下文上限为 32,768 token。模型服务加载需在部署阶段验收。

## 双机版本与来源

| 组件 | 版本或提交 | 验收结果 |
|---|---|---|
| Ubuntu / 架构 | 22.04.5 LTS，aarch64 | 两端一致 |
| CANN Toolkit / runtime / HCCL | 9.1.0 | 官方 910B ARM64 镜像层验哈希后提取，ACL 可用，四组 HCCL 通过 |
| HIXL | CANN 9.1.0 镜像中的 `libcann_hixl.so` | 两端哈希相同，动态加载成功 |
| Python | 3.12.13 | 从相同镜像层提取，两个 venv 的依赖清单哈希一致 |
| PyTorch / torch-npu | `2.13.0+cpu` / `2.13.0rc1` | 实际导入和 NPU 操作通过 |
| Transformers / tokenizers / Triton-Ascend | 5.14.1 / 0.22.2 / 3.6.0 | 两端安装，Transformers 实际导入通过 |
| Mooncake NPU | `0.3.11.post1`，CPython 3.12、manylinux 2.35 ARM64 | 与 Ascend 源码 Dockerfile 固定版本一致，导入探针复现退出崩溃 |
| vLLM-HUST | `a67f6a5dda6e6b81eb42d0ef82c7fca864ca969f` | 已核对配套源码提交，未生成或加载实验构建 |
| vLLM-Ascend-HUST | `74f0c0a272376412b51e1c1864803d5f3a0f1b5f` | 已核对配套源码提交，未生成或加载实验构建 |
| `msprof` | CANN 9.1.0 镜像中的 `bin/msprof` | 命令和帮助可用，设备级采集待验收 |

CANN 镜像摘要、Python 模块加载路径、短探针结果和模型哈希记录在 [环境清单](../configs/environment_manifest.yaml)。实验运行时位于两端各自的 `/var/tmp/exp2-state-turnover-20261208/runtime`。采用官方镜像中的 CANN 与 Python，是因为容器初查只发现驱动，厂商独立安装包在执行驱动用户组检查时停止。独立镜像树和基础 Python 依赖已准备完成。[官方 CANN 镜像](https://github.com/Ascend/cann-container-image/tree/main/cann/9.1.0-910b-ubuntu22.04-py3.12) · [HUST 提交配套记录](https://raw.githubusercontent.com/vLLM-HUST/vllm-ascend-hust/74f0c0a272376412b51e1c1864803d5f3a0f1b5f/.github/vllm-main-verified.commit) · [HUST Ascend 构建定义](https://github.com/vLLM-HUST/vllm-ascend-hust/blob/74f0c0a272376412b51e1c1864803d5f3a0f1b5f/Dockerfile#L32)

## Mooncake 故障及恢复条件

1. 从官方 Ubuntu 签名仓库下载 RDMA 用户态依赖并提取到实验目录，补齐 `libibverbs`、`libnl`、NUMA 库、`librdmacm` 和 `liburing`。Mooncake 的 `ldd` 能解析动态依赖，固定版本导入探针在两端仍退出 134。
2. 在 112 以 `ctypes.CDLL` 单独加载 `libtransfer_engine.so` 即可复现。加载 `libascendcl.so` 和 `libcann_hixl.so` 单独退出均正常。动态加载器日志最后记录到 CANN 日志库的析构阶段，故障根因尚未确定。
3. 两端容器内 `/etc/hccn.conf` 均不存在。该文件是昇腾文档列出的设备直连前置条件，Mooncake 同版本发布源也包含从该固定路径读取设备配置的实现。需要平台提供对应宿主机的受支持挂载，再验收实际使用的 Ascend transport。[昇腾 Mooncake 文档](https://ascend.github.io/docs/sources/mooncake/index.html) · [Mooncake 发布源码](https://github.com/kvcache-ai/Mooncake/blob/v0.3.11.post1/mooncake-transfer-engine/src/transport/ascend_transport/hccl_transport/hccl_transport.cpp#L328)
4. 昇腾文档的 `0.3.13.post1` 参考包仅在 112 的独立目录测试，单独导入并退出成功。该结果覆盖导入探针，仍缺少此 HUST 提交组合的兼容性证据和传输验收。[昇腾 A2 软件组合](https://ascend.github.io/docs/sources/mooncake/index.html#id2)

恢复时先取得与上述 HUST 提交对相容的 910B2 原生构建和能正常结束的 Mooncake Ascend Transport，再从双机模块导入和基础运算开始重新验收。构建、模块加载和设备传输应各自保存独立证据。

## 原始证据

- [112 逐卡、TP2 及进程退出结果](../results/preflight/runtime-isolation-ioctl-112-20261208T081326033Z.txt) · [180 逐卡、TP2 及进程退出结果](../results/preflight/runtime-isolation-ioctl-180-20261208T081326084Z.txt)
- [112 Mooncake 动态加载诊断](../results/preflight/mooncake-loader-isolation-112-20261208T081603425Z.txt) · [112 补齐依赖后的复测](../results/preflight/mooncake-vendor-prereqs-112-20261208T081637674Z.txt) · [180 补齐依赖后的复测](../results/preflight/mooncake-vendor-prereqs-180-20261208T081637684Z.txt)
- [112 四卡 ACL 映射](../results/preflight/runtime-base-recheck-112-20261208T081028736Z.txt) · [180 四卡 ACL 映射](../results/preflight/runtime-base-recheck-180-20261208T081028812Z.txt)
- [112 权重全量 SHA-256](../results/preflight/weights-112-20261208T073932804Z.txt) · [180 权重全量 SHA-256](../results/preflight/weights-180-20261208T073932256Z.txt)
