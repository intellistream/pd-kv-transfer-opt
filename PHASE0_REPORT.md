# EXP2 Phase 0 实验环境与功能核查

调查日期为 2026-12-08。Server 1 为拟定 Prefill 节点 `myc/shengxiang-112`，Server 2 为拟定 Decode 节点 `myc/shengxiang-180`。经 Windows PowerShell 7 使用 Coder 9443 登录态访问两个运行中的工作区。CPU 工作区在上次连接核查时返回 `workspace must be started`，本次调查对象是两台 NPU 工作区，证据保存在本机临时目录 `%TEMP%\pd-exp2-phase0-20261208`。

两端各有四张可访问的 64 GiB 910B2，目标模型的 14 个 BF16 权重分片均在位。两端当前 Coder 容器都缺少可加载的目标推理栈和 CANN toolkit。硬件、模型文件和网络端口已具备调查条件，目标 EXP2 运行时尚待确认。Phase 0 的证据限于只读探测、文件头核对及源码审阅，未执行模型推理、HCCL 集体通信或 D2D payload 测试。

## Part A · Environment Report

### A.1 主机和容器

| Item | Server 1 · 112 | Server 2 · 180 | Consistent? |
|---|---|---|---|
| Coder SSH / hostname | `host-192-168-0-84` | `host-192-168-0-6` | 两端可访问 |
| OS / kernel | Ubuntu 22.04.5 LTS / `5.10.0-153.12.0.92.oe2203sp2.aarch64` | 同左 | 是 |
| CPU | aarch64 HiSilicon Kunpeng-920，192 逻辑 CPU、192 物理核，1 线程/核 | 同左 | 是 |
| CPU socket | sysfs `physical_package_id` 四组，`lscpu` 的 Socket 字段为 `-` | 同左 | 是，按内核 package 拓扑 |
| NUMA CPU | 8 nodes，0–7 依次为 `0–23`、`24–47`、`48–71`、`72–95`、`96–119`、`120–143`、`144–167`、`168–191` | 同左 | 是 |
| Host DRAM 总量 / 当时可用 | `2,112,191,660 / 2,063,785,084 KiB` | `2,112,191,652 / 2,082,306,260 KiB` | 总量相同量级，可用量随时点变化 |
| NUMA 0–7 内存总量，KiB | `263628244, 264237668, 264237660, 264197816, 264237660, 264237668, 264237660, 263177284` | `263628244, 264237668, 264237660, 264237668, 264237660, 264237668, 264237660, 263137424` | 轻微差异 |
| 数据盘和根挂载 | `/data` 和 `/` 底层 439 GiB，可用 228 GiB；`/root` 20 GiB PVC | `/data` 和 `/` 底层 439 GiB，可用 79 GiB；`/root` 20 GiB PVC | 180 余量少 149 GiB |
| 容器及限制 | Kubernetes `cri-containerd`，cgroup v1，80 CPU 等效配额，CPU 集 `0–191`，NUMA 集 `0–7`，内存上限 768 GiB | 同左 | 是 |
| 设备权限 | `devices.list` 放行 `davinci0,1,3,6`、manager、SVM、HDC、`uverbs2/3`、`umad2/3`、`rdma_cm` | `davinci2,3,4,5`，其余同左 | NPU 分配不同 |

证据为 `inventory-112.txt`、`inventory-180.txt` 和 `ports-*.txt`，主要读回 `/proc`、`/sys`、`df`、`lscpu` 和 cgroup。Host DRAM 是容器读到的宿主内存视图，容器内可用预算受 cgroup 上限约束。

### A.2 NPU、HBM 和设备拓扑

| Item | Server 1 · 112 | Server 2 · 180 | Consistent? |
|---|---|---|---|
| 芯片型号和物理数量 | 910B2，宿主 PCI 枚举 8 个 `19e5:d802`，容器可访问 4 张 | 同左 | 是 |
| 已分配物理 NPU | `0,1,3,6` | `2,3,4,5` | 否 |
| Driver / 管理工具 / firmware | 驱动和 `npu-smi` `26.1.1`，`ascendhal 7.35.23`，可见卡 firmware `9.0.0.9.220` | 同左 | 是 |
| PCIe / HCCS | 可见卡 PCIe 当前 16 GT/s ×16，端点上限 32 GT/s ×16；HCCS 健康 | 同左 | 链路规格一致，NUMA 分布不同 |
| 当时占用 | 四卡 Health `OK`、AICore 0%，`npu-smi` 未列运行进程 | 同左 | 是 |

以下 HBM 可用值为 `npu-smi` 总量减占用，保留原工具的 `MB` 口径。板内 chip ID 均为 0，逻辑编号来自 `npu-smi info -m`，实际 rank 绑定由后续部署指定。

| Workstation | Physical → logical | PCI BDF | NUMA | HBM used / free / total，MB |
|---|---|---|---:|---:|
| 112 | 0 → 0 | `0000:c1:00.0` | 6 | 3,416 / 62,120 / 65,536 |
| 112 | 1 → 1 | `0000:c2:00.0` | 6 | 3,417 / 62,119 / 65,536 |
| 112 | 3 → 2 | `0000:82:00.0` | 4 | 3,411 / 62,125 / 65,536 |
| 112 | 6 → 3 | `0000:41:00.0` | 2 | 3,412 / 62,124 / 65,536 |
| 180 | 2 → 0 | `0000:81:00.0` | 4 | 3,412 / 62,124 / 65,536 |
| 180 | 3 → 1 | `0000:82:00.0` | 4 | 3,416 / 62,120 / 65,536 |
| 180 | 4 → 2 | `0000:01:00.0` | 0 | 3,416 / 62,120 / 65,536 |
| 180 | 5 → 3 | `0000:02:00.0` | 0 | 3,412 / 62,124 / 65,536 |

`npu-smi info -t topo` 显示每台四张已分配卡之间的六组无序卡对均为 HCCS。PCIe 上游桥以 sysfs 路径记录，例如 112 的卡 0 在 `0000:c0:00.0` 下，180 的卡 2 在 `0000:80:00.0` 下。两端卡组覆盖的 NUMA 节点不同，若绑定 worker 或 Host Cache 内存，须按各端 BDF 和 NUMA 本地性确定。证据为 `ports-*.txt`。

### A.3 网络、RDMA 与时钟

| Item | Server 1 · 112 | Server 2 · 180 | Consistent? |
|---|---|---|---|
| 管理网，`bond0.1104` | `10.12.104.58/24`，10 Gbps，MTU 1500，UP | `10.12.104.183/24`，其余同左 | 网段及链路一致 |
| 已验证的 Host 通信网，`bond1` | `192.168.0.84/24`，50 Gbps，MTU 1500，UP，至 180 同网段直连路由 | `192.168.0.6/24`，50 Gbps，MTU 1500，UP，至 112 同网段直连路由 | 双向 ICMP 和 TCP/22 成功；实验服务绑定地址待定 |
| 另一 Host VLAN，`bond1.2` | `10.17.0.82/26`，50 Gbps，MTU 1500，UP | `10.17.1.23/26`，50 Gbps，MTU 1500，UP | 不同子网 |
| Host 数据与 verbs | `data0.1029`、`data1.1029` 主 IPv4 `10.17.29.51/52`；`mlx5_2/3` port 1 ACTIVE、以太网、25 Gbps、MTU 1500，`uverbs2/3` 可见 | `data0.1033`、`data1.1033` 主 IPv4 `10.17.33.45/46`，其余同左 | 数据 VLAN 和 IP 不同；专用 Host RoCE 跨机有效性 Unknown |
| 额外 Host RDMA | sysfs `mlx5_bond_0` port 1 ACTIVE，可见 RoCE GID；`/dev/infiniband/uverbs0` 未挂入 | 同左 | 是 |
| 物理 Ethernet | `enp61s0f0/f1` 10 Gbps UP；`enp195s0f0np0/f1np1`、`enp67s0f0np0/f1np1` 25 Gbps UP；`enp61s0f2/f3`、`enp189s0f0–f3` DOWN；均 MTU 1500 | 同左 | 是 |
| Device RoCE | `eth0=10.52.65.11`、`eth1=.10`、`eth3=.12`、`eth6=.15` | `eth2=10.52.65.9`、`eth3=.4`、`eth4=.7`、`eth5=.8` | 所有分配卡为 `/24`、UP、200 Gbps、MTU 8192，默认网关 `10.52.65.1` |
| Device RoCE 端到端 IP | 四个同逻辑序号卡对 `0→2`、`1→3`、`3→4`、`6→5`，均收到 3/3 ICMP 回应 | 四个逆向，均收到 3/3 ICMP 回应 | 双向 24/24，覆盖八张分配卡 |
| Device QoS 初始读回 | 每口 200 Gbps。`DSCP 0→TC 3`、`DSCP 33→TC 2`，其余 DSCP→TC 0。PFC priority 4 开启，priority 0–7→TC 为 `3,3,3,2,2,1,0,3`。TC0–3 各 25% ETS，TC4–7 strict | 同左 | 是，应用 QP 使用的 TC / SL 和交换机侧配置待核验 |
| Device RoCE UDP / LLDP | 端口读回 UDP 4791、`custom`、无 IP pair override；四口 LLDP 指向 CE8875 | UDP 同左；四口 LLDP 指向另一台 CE8875 | 配置一致，邻接交换机不同 |
| HCCL 配置 | 当前 shell 未设置 `HCCL_*`，toolkit 和可识别的运行配置待提供 | 同左 | 未确定服务端配置 |
| Clock | `adjtimex` 返回 `TIME_OK`，`status=0`，该次读回 `maxerror=51,636 µs`、`esterror=734 µs` | `TIME_OK`，`status=0`，`maxerror=154,443 µs`、`esterror=757 µs` | 从容器可看内核状态，NTP/Chrony/PTP 服务、时源及跨机偏差 Unknown |

Host 网络探测来自两端容器，`bond1` 的单次 ICMP 往返分别为 0.223 和 0.216 ms。`ip`、`rdma`、`ibv_devinfo`、`ethtool` 均未找到，通过 ioctl、`/proc/net/route`、sysfs 和 `hccn_tool` 交叉核对。设备 `net_health` 的目标是网关。对端证据来自四对双向 `hccn_tool -ping -g address`，单次回报 0.047–0.256 ms。只覆盖指定卡对的三包 IP 探测，更换 rank 映射或需要跨 rank 路由时须核对对应路径。目标包、设备内存注册、QP、D2D payload 和 Host staging 的配置及数据路径仍待确认。证据为 `ports-*.txt`、`roce-help-*.txt` 和 `roce-peers-*.txt`。[昇腾 Device IP 探测方法](https://www.hiascend.com/document/detail/zh/canncommercial/850/commlib/hcclug/hcclug_000050.html)

### A.4 软件和 Git

| Item | Server 1 · 112 | Server 2 · 180 | Consistent? |
|---|---|---|---|
| 当前 Python / venv | `/usr/bin/python3` → Python 3.10.12，prefix `/usr`，无激活 venv/Conda | 同左 | 是 |
| 当前 Python 包 | `find_spec` 找不到 `torch`、`torch_npu`、`transformers`、`tokenizers`、`triton`、`vllm`、`vllm_ascend`、`mooncake` | 同左 | 是，当前环境均缺失 |
| CANN / HCCL / Ascend Runtime | 当前 `/usr/local/Ascend` 只有驱动目录；toolkit 路径缺失，用户态组件版本 Unknown | 同左 | 是 |
| msprof | PATH 和 toolkit 常见位置均未找到，版本 Unknown | 同左 | 是 |
| HUST / Ascend-HUST / Mooncake Git 工作树 | 搜索项目常见挂载和工作目录，未定位可归属于当前环境的工作树 | 同左 | 路径、remote、branch、commit、dirty、submodule 和两端提交一致性均 Unknown |
| 实际 Python 加载路径 | 目标三个模块无法解析 | 同左 | Git 与实际包的对应关系 Unknown |
| 默认环境 | `ASCEND_RT_VISIBLE_DEVICES`、`ASCEND_VISIBLE_DEVICES`、`ASCEND_HOME_PATH`、`ASCEND_TOOLKIT_HOME`、`PYTHONPATH`、`VIRTUAL_ENV`、`CONDA_PREFIX` 为空或未设置；未发现 `HCCL_*`、`MC_*`、`MOONCAKE_*`、`VLLM_*` 或 Gloo/TP/NCCL 网口绑定 | 同左 | 是 |
| `LD_LIBRARY_PATH` | `/usr/local/Ascend/driver/lib64`、其 `common`、`driver` 子目录及 `/usr/local/Ascend/ascend-toolkit/latest/lib64` | 同左 | 是，toolkit 字符串存在于变量中 |
| 已留存的替代运行时线索 | `/data/users/myc/myc-concur-mod-install-1206/.venv` 指向 `/usr/local/python3.12.13/bin/python`，属于另一实验 | `/data/.myc-assets-1129-staging/npu-base.oci.tar` 可见，归档目录读取报 `unexpected end of data` | 归档和目录不同，尚无可用的共同运行时 |

软件证据为 `runtime-*.txt`、`software-180.txt` 和 `/usr/local/Ascend/driver/version.info`。180 的 OCI 文件长度为 `6,889,988,608 B`。其中一个 OCI layer 按 tar 头应结束于偏移 `6,890,115,601 B`，已有文件在此之前结束。112 的历史 venv 目标解释器也不在当前容器。B.2 的 B1 归档源码可审阅，其身份需与后续实际使用的镜像和包重新匹配。

### A.5 模型及 Hybrid 状态

| Item | Server 1 · 112 | Server 2 · 180 | Consistent? |
|---|---|---|---|
| checkpoint | `/models/Qwen3.5-35B-A3B`，同本机 `/data/shared_models/Qwen3.5-35B-A3B`；标识 `Qwen/Qwen3.5-35B-A3B` | 同左 | 文件结构、索引和配置一致 |
| Checkpoint revision | Unknown，未定位可绑定到文件的 Git/HF snapshot revision | 同左 | revision 一致性 Unknown |
| 权重完整性与大小 | 14 个 safetensors 分片，1,811 个索引张量，分片共 `71,903,878,016 B`（66.97 GiB），模型目录 28 个文件共 `71,927,086,369 B`。索引、各张量偏移和分片文件长度互相吻合 | 同左 | 结构和文件头匹配，权重 payload 未全量比较 |
| dtype / quantization | `text_config.dtype=bfloat16`；1,751 个 BF16 张量和 60 个 F32 张量，F32 共 19,200 B；配置无 `quantization_config` | 同左 | 是，BF16 非量化 checkpoint |
| tokenizer | `Qwen2Tokenizer`，最大长度 262,144；`tokenizer.json`、`tokenizer_config.json` SHA-256 相同 | 同左 | 是 |
| chat template | `chat_template.jinja` SHA-256 相同；149–152 行有 `enable_thinking=false` 分支 | 同左 | 是 |

| 配置 | 本地 `config.json` 读回 |
|---|---|
| 模型类型、架构 | `qwen3_5_moe`、`Qwen3_5MoeForConditionalGeneration`；文本 `qwen3_5_moe_text` |
| 文本尺度 | `hidden_size=2048`，`num_hidden_layers=40`，`num_attention_heads=16`，`num_key_value_heads=2`，`head_dim=256`，`max_position_embeddings=262144`，`vocab_size=248320`，embedding 与 LM head 不共享 |
| `layer_types` | 每四层为三层 `linear_attention` 加一层 `full_attention`。Full Attention 的 0 基层号 `3,7,11,15,19,23,27,31,35,39`，其余 30 层为 Gated DeltaNet |
| MoE | `num_experts=256`，`num_experts_per_tok=8`，expert 与 shared expert intermediate size 512 |
| Gated DeltaNet | conv kernel 4，16 个 K heads、32 个 V heads，K/V head dim 均为 128，`mamba_ssm_dtype=float32` |
| Vision | 27 层，hidden 1152，16 heads，intermediate 4304，输入 3 通道，2304 个位置，patch 16，spatial merge 2，temporal patch 2，输出 hidden 2048 |
| MTP | `mtp_num_hidden_layers=1`，`mtp_use_dedicated_embeddings=false`，权重中含 `mtp.*` |

模型证据为 `assets-112.txt`、`assets-180.txt`。两端 SHA-256 `config.json` 为 `5e4d7f74fec2f360eb9cfbfcd6ec0c4c76e684d3a11caaed259d9fd9bfbc7944`，模型索引为 `d8d0b7ca4e61ae107e3e87a3ff21136b3ac7c789e64bb24267227ca804e04205`，分片名、长度与文件头的组合为 `010a2ab32bd51cb8a01a15c35556a5bedd395582531bce563bab00cac92a994d`。分词器 JSON 为 `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`，tokenizer config 为 `316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8`，模板为 `a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715`。

**理论估算，TP4，EP 关闭。**

| 资源或状态 | 估算与约束 |
|---|---|
| Weights | 文本张量 `69,321,230,976 B`，其中 experts `64,424,509,440 B`。去除约 0.83 GiB Vision、1.57 GiB MTP，理想均分约 **16.14 GiB/rank**。如果每个 rank 各保留至少一个物理 KV head，则两份额外 K/V 投影副本使每 rank 增约 10 MiB。门控、归一化复制、算子布局、对齐、加载暂存与图内存另计，实际分片由运行时决定。 |
| Full Attention | 每层存按 token 追加的 K/V，BF16 下完整模型逻辑大小 `10 × 2 × 2 × 256 × 2 B` = **20 KiB/token**。若 TP4 复制两组 KV 头且每 rank 存一头，则每 rank **10 KiB/token**，四 ranks 物理合计 40 KiB/token。40,960 tokens 约 400 MiB/rank/序列，64 条同时满长约 25 GiB/rank，另计块取整和共享前缀。 |
| Gated DeltaNet | 每层需短卷积历史和递归矩阵，用相同分配假设估算。每 rank Q/K/V 合计 `(2 × 16 × 128 + 32 × 128)/4 = 2,048` 通道，三步 BF16 conv history 为 12,288 B。递归状态 `8 × 128 × 128 × 4` 为 524,288 B。每层每 rank 约 524 KiB，30 层 **15.35 MiB/rank/状态快照**。单个正在推进的递归状态对上下文长度为常数。若运行时保留 prefix checkpoints 或额外分配块，分配随快照数和对齐策略变化。 |

实际 Hybrid cache manager、cache group、KV head 复制、recurrent snapshot 和磁盘权重的跳过规则取决于部署源码。模板可表达关闭 thinking，后续需确认服务能传递 `chat_template_kwargs`。禁用 MTP 与拒绝多模态输入需核对实际 CLI 和模型 runner。单次权重文件形状及容量估算不足以确认 TP4/EP-off 加载、显存预算或请求正确性。

## Part B · Capability Matrix

### B.1 当前工作区

状态针对本次 112 / 180 和尚待识别的 EXP2 部署包。`Runtime Verified` 表示该行所述对象已有运行证据，`Source Verified` 要求源码可归属于当前目标包，`Unsupported` 要求目标版本明确排除该能力。`Unknown` 记录证据缺口。历史源码中找到的实现位置见 B.2。

| Capability | Status | Evidence | Limitation |
|---|---|---|---|
| 两端 Host IP 连通 | Runtime Verified | `bond1` 双向 ICMP 及 TCP/22 通 | 应用服务端口和绑定待定 |
| 每端四张可访问的 910B2 | Runtime Verified | `devices.list`、`/dev/davinci*`、`npu-smi info -m` | 后续重进容器需复查分配 |
| 每张 NPU 的 RoCE 端口 | Runtime Verified | 八口 IP、link、速率、MTU、QoS 读回 | 应用 QP、数据内容及 HBM 边界待验证 |
| NPU 对端 IP 连通 | Runtime Verified | 四卡对双向共 24/24 个 ICMP 回应 | 只验证选定卡对的 Device IP 连通 |
| Qwen3.5-35B-A3B BF16 权重与模板在位 | Runtime Verified | 两端 safetensors 索引、文件头、配置及模板校验 | 权重 payload 全量相等和加载待验证 |
| Qwen3.5-35B-A3B BF16 推理 | Unknown | 目标 checkpoint 存在，当前 Python 无推理栈 | 需要确定镜像、实际 imports 及加载结果 |
| TP4 | Unknown | 每端四卡且卡间 HCCS 连通拓扑可见 | TP4/EP-off 模型分片、算子和 HCCL communicator 待核验 |
| Hybrid KV Cache Manager | Unknown | 模型同时声明 Full Attention 和 Gated DeltaNet | 需要所选 runner 与 cache coordinator 的实现和配置 |
| Cross-node P/D | Unknown | Host 控制面路径已通，NPU 端口已配置 | Connector 和代理均未加载，未观察请求交接 |
| Device RDMA | Unknown | 驱动和八个 200 Gbps 端口存在 | 需目标 wheel、CANN 及 HIXL 或对应 transport 的设备 buffer 注册和数据传输证据 |
| Hybrid State Transfer | Unknown | 目标模型至少有三类张量：K/V、conv、recurrent | 需核对组布局、dtype、层覆盖、完成同步和恢复后 logits |
| Decode Prefix Cache | Unknown | 归档源码有 engine APC 线索 | 当前目标包与 HMA 模式未知 |
| Decode Host Cache | Unknown | Host DRAM 和设备节点可见 | 目标 CPU KV Offload 或 Store 模块、完整状态覆盖待核对 |
| Decode 请求抢占及恢复 | Unknown | 归档 scheduler 有重算路径 | 需要目标 D scheduler 和所选 connector 的交互证据 |
| Preempt D2H Offload | Unknown | 需要核对抢占分支、D2H 请求及块释放时序 | 不能仅以发生 preemption 或 offload connector 存在推断 |
| H2D Restore | Unknown | 需 D 本地 Host Cache 命中和可消费完成事件 | `get` 命中、介质来源和 H2D 完成需关联 |
| Persistent Host Cache | Unknown | 需终止请求后的对象可见性与下一轮命中证据 | 需覆盖全部必要 cache groups，形成独立对照 |
| Async Incremental D2H | Unknown | 需运行中各 decode step 的提交、完成与落库证据 | 需确定每步追加规则、粒度、阈值及 recurrent 快照一起提交的条件 |
| DRAM Cache Eviction | Unknown | 需当前 Host Cache 的容量与 eviction 实现 | 需核对淘汰单位、in-flight pinning 和组间一致性 |
| Incremental P/D Transfer | Unknown | 需区别整次交接按层发送、只回读缺失块和持续追加新 decode 状态 | 目标 connector 的支持范围待确认 |
| MultiConnector | Unknown | 归档中可核查组合入口 | HMA、connector 顺序、双完成事件和布局兼容性待验证 |
| Mooncake Store | Unknown | 当前 Python 无 `mooncake` 可加载模块 | 需确认 Store wheel/SDK、启动组件及与 P/D 路径的组合 |
| Request-level Metrics | Unknown | 当前目标包不可加载 | 需以实际 proxy、engine、connector、worker 版本确定事件及字段 |

### B.2 历史 B1 归档的源码线索

两端均可见 `/data/shared_upload/vllm-hust-third-party-self-run-20261112/b1-original-assets/`。本次读取其中的 `b1-r4-recovered-components.tar.gz`、`full-answer-frozen-sources-20261030-r4.tar.gz` 和 `joint-b1-r4-runtime-config.zip` 的必要成员。`V` 表示组件归档中的 `source/root/modcost-runtime-028-20261017/vllm-workspace/vllm/`，`A` 表示 `source/workspace/m01-qualification-20261101/runtime-b1/runtime/`。下列相对路径及行号均出自这些归档。归档中有不同构建来源和历史工作区，当前两端的 Python 无对应模块可绑定。历史代码用于确定检查入口和候选路径。

历史 `runtime-identity.json` 记录 `vllm 0.28.1.post1.dev143+gf18cf803c`、`vllm-ascend 0.25.1rc2.dev125+hust.20260903.4.g74f0c0a27.d20260909`、CANN 路径 `/usr/local/Ascend/cann-9.1.0` 和历史 venv。该 JSON 的 Ascend 源路径是另一历史目录，须单独核对其与 `A` 的关系。历史版本字符串中的短提交可作为定位线索，仓库 remote、分支、dirty 状态、子模块和完整 commit 身份仍 Unknown。组件提取和检索证据为 `source-index-180.txt`、`source-details-112.txt`，已选取的源码副本位于 `%TEMP%\pd-exp2-phase0-20261208\b1-readonly-source`。组件 tar 两端 SHA-256 均为 `565c3a3e73333b54af2cad969db1f15d8743f627dc9e6c28de55178767db8c33`。冻结源码 tar SHA-256 为 `3b13f565c2b94c4c1ba7dbfa1a1a3ac6af222085ef4e74fefe50906a3bd9c961`，运行身份 zip 为 `2a8e0371fdf122f9d0bdc705ee5284ba03cb50779e67c5a433c748fe75688e87`。

#### Mooncake Connector 注册和数据路径

表中 `P2P` 展开为 A `vllm_ascend/distributed/kv_transfer/kv_p2p/`，`Pool` 展开为 A `vllm_ascend/distributed/kv_transfer/kv_pool/`，`Core` 展开为 V `vllm/distributed/kv_transfer/kv_connector/v1/`。列出所审归档两处工厂的全部 Mooncake KV 注册项。Encoder Cache 的 `MooncakeECConnector` 单独位于 V `vllm/distributed/ec_transfer/ec_connector/mooncake_ec_connector.py`，与此处文本 KV connector 入口分开。

| 注册名 | 类、注册入口与代码 | 路径和粒度 | Hybrid、设备 RDMA 与 TP4 |
|---|---|---|---|
| `MooncakeConnectorV1` | P2P `mooncake_connector.py:1606`，`MooncakeConnector`；A `vllm_ascend/distributed/kv_transfer/__init__.py:45` | D pull，按 request/group 整理批量读，`batch_transfer_sync_read`，P 保留源页至完成通知 | `SupportsHMA`，Full Attention 与 Mamba 各有地址构造。TP4+TP4 符合 `P TP≥D TP` 约束；存在 GDN 和 KV-head 副本路径。`ascend` transport 是设备直连候选，需核对底层 SDK 模式及实际内存注册。 |
| `MooncakeHybridConnector` | P2P `mooncake_hybrid_connector.py:1116`，`MooncakeConnector`；A 注册 49 行 | D pull，`_transfer_kv_cache_all_groups:638`，同步读提交在 734、834 行 | `SupportsHMA`，Mamba 独立取块及 conv/SSM 长度；该版本 Mamba 要求 P/D TP 相同（1590、1987 行），TP4+TP4 满足该检查。真实设备路径待验证。 |
| `MooncakeLayerwiseConnector` | P2P `mooncake_layerwise_connector.py:740`，同名类；A 注册 67 行 | P push，模型端 `save_kv_layer:1844`，按层组织批写，生产事件同步后批量写（约 527–556 行），结束通知 2089 行 | `SupportsHMA`，有 `MambaCacheMode=align` 分支、conv/SSM 长度和层地址（338–364 行）；需核对同 TP 下所有层及撤销/完成语义。设备路径仍取决于 `GlobalTE` 与 SDK。 |
| `MooncakeConnectorStoreV1`、`AscendStoreConnector` | Pool `ascend_store/ascend_store_connector.py:77`，均为 `AscendStoreConnector`；A 注册 55、61 行 | Store `put/get`，独立读写队列；按请求批量或按层。D 端可配置为读者并作为写者 | `SupportsHMA`，Mamba 组、有条件的对齐与布局支持；服务端侧局部 DRAM、共享池或额外 staging 由配置决定。不能由 Store 命名推断 HBM→HBM。TP 与所有组的 key/rank 布局须一起核对。 |
| `MooncakeConnector` | Core `mooncake/mooncake_connector.py:448`，同名类；V `vllm/distributed/kv_transfer/kv_connector/factory.py:218–222` | D 发起接收控制请求，P `send_kv_to_decode:1176` 组织批量 push write（1613 行），请求级完成集合 | 归档有 `SupportsHMA`，624 行对 GDN 限定，`mooncake_protocol` 默认 `rdma`（914 行）。该文件含 GPU 设备分支。对 910B2 和该路径 TP4 不据此承诺兼容。 |
| `MooncakeStoreConnector` | Core `mooncake/store/connector.py:125`，同名类；V 工厂 223–227 行 | Store `put/get`，group/rank 进入 key，独立 Store worker 生效 | `SupportsHMA`，132–149 行限制 Mamba 与通用块长对齐、Hybrid 与 PCP 约束。归档不能证明 Ascend 设备专用后端或等同 P/D direct 路径。 |

`A/vllm_ascend/distributed/kv_transfer/utils/mooncake_transfer_engine.py:12–39` 的 `GlobalTE` 以 `P2PHANDSHAKE`、`ascend` 初始化 `mooncake.engine.TransferEngine`，随后注册地址。Python 层传入设备指针并调用设备传输后端，HIXL 或其他 transport 的实际选路、Host 中转、DMA 完成和 C++ 版本仍须由所选 SDK 的构建及运行证据确认。历史仓库中同平台软件栈与本次候选来源独立。参见 [历史实机软件记录](docs/deployment.md) 和 [历史 baseline](docs/decode-apc-baseline.md)。

#### Hybrid 地址、布局与完成路径

- V `vllm/model_executor/models/qwen3_5.py:608–642` 选择 Gated DeltaNet conv/temporal state 的 dtype、shape 和 copy function，`vllm/model_executor/layers/mamba/mamba_utils.py:122,274–295` 定义由 TP 切分的形状。模型 config 钩子在 `vllm/model_executor/models/config.py:806–814` 将默认 `auto` 的 SSM dtype 解析为本模型的 FP32。V `vllm/config/model.py:1527–1547` 的最小一头逻辑给出 A.5 中 TP4 Attention KV 头复制估算的源码依据。
- V `vllm/v1/core/kv_cache_coordinator.py:589,808,943` 定义 Hybrid 按 spec 组织 cache group 及共同 prefix 命中。A `vllm_ascend/worker/model_runner_v1.py:4139,4357,4705,5355` 负责 cache spec、分配、reshape 与注册。归档中同时传两类状态的路径依赖 HMA 的 group 布局，计划应保持 HMA 启用并核对平台修正后的值。Block size 是逻辑 token 粒度，page size、tensor stride、register range 与 kernel block 可以分别变化。P、D 对同一对象须有兼容的 group/层、dtype、地址跨度、head 和有效长度。块 ID 可由元数据映射，无须在两端使用相同的编号。
- 请求级 `MooncakeConnectorV1` 的 `_transfer_kv_cache_all_groups:787` 拆分 Attention 与 Mamba，`_append_mamba_transfer_meta:1193` 构造 conv/SSM 片段，`register_kv_caches:2567` 和 `register_buffer` 调用 2630 行提供注册区间。96 行的 2 MiB 对齐常量用于设备内存注册相关边界，不能用作 token block size。`batch_transfer_sync_read:1040` 的返回是 Python 可见的同步 API 结果，`_send_done_recv_signal:1500`、worker `get_finished:2707` 和 Scheduler 完成集合决定何时可调度以及 P 何时释放页。
- Mamba 字面量在 V `vllm/config/cache.py:71` 为 `all/align/none`。模型钩子在 `vllm/model_executor/models/config.py:623–652` 结合 APC、模型能力和调度设置处理模式。请求级 P2P `mooncake_connector.py:918–947` 对 `align` 要求一个归一化源状态块，对 `none` 选择尾部活动状态，源码注释限定支持范围为 `align/none`。Store 对 Mamba 的 mode、块对齐和 backend 另有约束，见 Pool `ascend_store/pool_scheduler.py:78–128`。Phase 0 可确定 B1 的全组代码路径，模型在当前四卡上是否能完整交接、TP4 下如何分配与 release，以及版本限制均待实际目标包验证。

#### Decode-side CPU cache 和 Mooncake Store

| 机制 | 历史源码证据和适用边界 |
|---|---|
| Decode HBM prefix cache / 纯重算抢占 | V `vllm/v1/core/sched/scheduler.py:544,933,1579–1616` 有 local prefix 命中及抢占。核心 `_preempt_request` 释放页且清零计算进度，属于可重算路径。 |
| 运行请求的抢占保存与恢复 | A 注册 `RecomputeCPUOffloadConnector`（107 行）。Pool `recompute_cpu_offload/manager.py:58,143–146,222–256` 提供抢占状态、Mamba group 分类及 H2D 分配入口。`enable_offload_prefix_caching` 的 connector 默认 `false`（`recompute_cpu_offload_connector.py:56`）。需要观察抢占前的完整 D2H、释放与后续 H2D，明确被保存的各组和生命周期。 |
| Native CPU offload / 恢复 / 驱逐 | A 注册覆盖 `OffloadingConnector` 和 NPU spec（注册 21–36、85–88 行）；Pool `kv_offload/native/npu.py:41` 使用 pinned Host buffers，`offloading_connector.py:172,279` 有 Mamba 规范化。Core `offloading/scheduler.py:1421,1699` 生成增量 full/chunk 级工作，并 flush 被抢占或复用的页；`offloading/worker.py:208,248,262` 提交和收完成。Pool `kv_offload/native/cpu_npu.py:196–246` 分离 NPU DMA 提交与 event query。V `vllm/v1/kv_offload/cpu/spec.py:135` 和 `manager.py:30–59` 有可配置淘汰策略，归档默认 `lru`。这条路径需分别验证当前模型的 prefix 覆盖、job 完成和缓存回收。 |
| Simple CPU offload | A 注册 91–105 行按 Core 模块可用性覆盖 `SimpleCPUOffloadConnector`。Pool `kv_offload/simple/simple_cpu_offload_connector.py:26,48` 连接 NPU worker，`npu_mem_ops.py:76` 走 stream 内异步 DMA。HMA 接口见 Core `simple_cpu_offload_connector.py:54`，全量 GDN 路径须验证。 |
| 跨请求 DRAM 复用 | Store 通过 prefix/block/group key 查找和 put/get，可在进程存活的缓存域复用已完成请求。Pool `ascend_store/coordinator.py:99,132` 和 `pool_scheduler.py:269` 组织命中及组。容量、驱逐和是否允许跨节点对象由部署配置及 Store C++ 决定。当前进程重启后的持久性 Unknown。 |
| Decode 运行期间主动异步回写 | Pool `ascend_store/pool_scheduler.py:103–104,733–779` 的 `save_decode_cache` 缺省 `false`，还存在 `layerwise_offload` 的逐步保存路径。读写角色受 `consumer_is_to_load`、`consumer_is_to_put`（92–96 行）控制，后者默认 `false`，`ascend_store_connector.py:267–283` 以角色 gate save。`pool_worker.py:490–586,1713` 启动和调度异步发送，`kv_transfer.py:665,872–873,1163–1164` 在生产事件后写入。`pool_scheduler.py:907–925` 在批量发送时保护 Mamba 页引用。保留 decode 增量仍受有效块、分组、状态快照对齐与 Store backend 约束。需在实机验证每批是否新增了文本 K/V 和两类 GDN 状态。 |
| 增量 P/D 传输 | 请求级 P2P 对本次交接的缺块批量读取，layerwise P2P 可将一次交接拆成层事件。Core Offload / Store 有独立的逐步写入逻辑。持续将 D 推进产生的状态直接追加到对端 P/D connector 未在当前环境确认。 |
| MultiConnector | A `vllm_ascend/distributed/kv_transfer/ascend_multi_connector.py:18,69,86,115,127,162,175` 实现 Ascend 覆盖。V `Core/multi_connector.py:159,543` 检查子 connector 的 HMA 与结束接口。可作为 P2P+Store 组合候选，须确认查找顺序、重叠请求的完成归属和数据路径。 |

Pool `ascend_store/backend/mooncake_backend.py:104–195,252,286,333–386` 需要 `mooncake.store.MooncakeDistributedStore`。归档 `MooncakeStoreConfig` 从 `MOONCAKE_CONFIG_PATH` 读取 `metadata_server`、`master_server_address`、`global_segment_size`、`local_buffer_size`、`protocol` 和 `device_name`，另有 `MOONCAKE_MASTER` 与容量覆盖项。配置提供可复用本地及远程 DRAM segment、就近分配与在适用版本中的独立 staging。Master 和 metadata endpoint 需由部署配置提供，是否共进程取决于现有服务组织。切换到通过 Store 发布和查找时，数据可走 Store segment 及其 staging。未发现当前容器的 Store Python/C++ 包和服务配置，无法判定当前 C++ eviction、实际 GET 来源、是否发生 Host 中转或组合后何处交接。

### B.3 性能观测清单

以下是 B1 归档的观测入口和限制。当前工作区目标服务的所有可观测性为 `Unknown`。`S` 指 V `vllm/v1/core/sched/scheduler.py`，`K` 指 V `vllm/v1/core/kv_cache_manager.py`，`T` 指 V `vllm/v1/metrics/stats.py`，`L` 指 V `vllm/v1/metrics/loggers.py`，`R` 指 A `vllm_ascend/worker/model_runner_v1.py`。同一调度器类可用于 P、D，通过不同实例身份关联。请求和设备事件须显式带 phase、request/transfer ID、rank 及 cache group。跨进程和跨主机的 wall/monotonic/device clock 需同步或校准后才能拼接。

| Event | 可用的历史字段或位置 | 时间边界及后续观测 |
|---|---|---|
| Request Arrival | V proxy `examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py:315–343` 分配 request ID；`v1/engine/output_processor.py:183,780` 取 `arrival_time` 和 trace context | engine 前端到达时间，不等于 proxy socket 到达。需要 proxy arrival 时间和服务 ID 关联。 |
| Prefill Queue Enter / Exit | S `2643` 的 `QUEUED`，`616,1255` 的 `SCHEDULED`；T `521–527,545`；L `957` | scheduler 记录入队与首次调度，后者使用该调度轮的 `monotonic`。逐次等待、重入与角色划分需要请求事件，queue histogram 无法回溯单个请求。 |
| Prefill Compute Start / End | R `2094,2375` 的 execute/forward profiling scope；L `977` 的 prefill histogram | Host forward scope 与 kernel 的执行起止分开。`first_token_ts-scheduled_ts` 含调度至首输出的多个阶段。需要按 prefill chunk 关联设备计划与完成。 |
| Prefill Cache Load Start / End | Pool `ascend_store/kv_transfer.py:973–1014` 的 backend GET 前后；Core `offloading/worker.py:234–246,262` | 有 API 调用边界及 worker 完成。需为 P 记录每个加载 job 的 Host/Device 时间与缓存介质，不能以命中 lookup 替代 DMA 完成。 |
| D-side Allocation Wait | K `allocate_slots:360`；S `746–748,1167,1220` | 有分配分支和等待状态，缺逐请求 wait begin/end 与失败原因。需记录页资源阻塞及实际分配时点。 |
| RDMA Submit / Complete | P2P `mooncake_connector.py:1040,1500`；P2P `mooncake_layerwise_connector.py:542–550,2089` | 可围绕同步 SDK 调用及控制面 ACK 插桩。Python API 返回与 RDMA WQE/CQE 硬件时间分别记录，须实际传输后确认语义。 |
| H2D Submit / Complete | Pool `kv_offload/native/cpu_npu.py:196–246,367–376`；Store `kv_transfer.py:980` | DMA stream start/end event，CPU 端分别记录 submit 和 query 完成，GET 返回未提供所有 backend 的 DMA 硬件时点。需要逐 job、介质来源和 rank 的关联。 |
| D2H Submit / Complete | Pool `kv_offload/native/cpu_npu.py:196–246,359–365`；Store `kv_transfer.py:872–873,1163–1164` | 生产事件先等，DMA 提交与 end event 已有代码边界。需单独记录物理 DMA、API 完成和对象可读时点。 |
| Decode Ready | S `3065,3144–3164`，P2P worker `get_finished:2707` | ready 是 scheduler 消费 `finished_recving` 并处理远程 KV 的时点。需事件区分各 rank、最后完成和 ready 到真正调度。 |
| Decode Scheduled | S `616,1255` 的 `SCHEDULED` 及后续 decode 调度输出 | 归档有调度事件，首个待执行 decode batch 需以 role、输出进度和 batch/token 标签明确；不是 device forward start。 |
| Decode Forward Start / End | R `2094,2375`，A `vllm_ascend/worker/worker.py:740,772,1163–1172` | CPU profiling scope 与 NPU execute 边界可定位。需针对图模式核对设备区间和请求归属。 |
| Request Preempted | S `1579–1616`，T `528–530`，L `696,997` | scheduler 状态变化及计数。可与 D2H jobs 用 request ID 关联，抢占事件本身仅表明调度行为。 |
| Request Resumed | S `1220–1255,3065` 的等待/重新调度路径 | T `525–526` 只保留首次 `scheduled_ts`。需加 resume 分支事件或使已有调度输出可关联到先前抢占和 load job。 |
| First Token | T `473–475,501`，L `831`，proxy 的流式返回 `283–343` | 前端看见首个输出的 TTFT 和 engine 首输出时点有不同计时域。需外部请求级 SSE 事件验证客户端首 token。 |
| Second Token | T `503–506`，L `864` | ITL 是相邻 engine output 间隔分布。第二 token 需要输出索引，批/多 token 输出须按实际流式语义处理。 |
| Request Finished | T `533–557`，L `749`，V `vllm/v1/engine/output_processor.py:780–828` trace | request 完成统计或请求 span 与最后一次 engine output 关联。客户端流结束、最后 token 与资源回收需单列。 |

| Measure | 可用的历史指标或位置 | 粒度或待补内容 |
|---|---|---|
| Actual transfer bytes | Core `mooncake/stats.py:48–58` 的 `bytes_transferred`，Core `mooncake/store/metrics.py:86–94,149`，Core `offloading/metrics.py:22–30` | 这些是对应 backend 的 payload 统计。Ascend P2P 可从 `length_list` 取提交字节，以成功/完成分支确认。接口报文字节应由独立 MAC 计数得到。 |
| Per-rank bytes | P2P `mooncake_connector.py:787–1040` 的 rank 内 transfer descriptors | 聚合指标不能自动还原 rank，需保存 rank、请求、API 完成结果。 |
| Per-cache-group bytes | 同文件 886–949 行的 group 分支和 conv/SSM 构造 | 需在合批前标识 group，并区分有效 payload、padding、重试和重复副本。 |
| Prefix cache hit tokens | L `630,655` 的 `vllm:prefix_cache_hits`、`vllm:external_prefix_cache_hits`；T `263–295` | counters 汇总。请求级需保留 `PrefillStats` 和 HMA 组/有效 token。 |
| Host Cache Hit Tokens | T `num_external_cached_tokens:279`，Store `pool_scheduler.py:269` 的命中路径 | external 命中含 connector 来源，D 本地 DRAM 命中需标识对象存放位置并与实际 GET 关联。 |
| HBM Cache Hit Tokens | T `num_local_cached_tokens:278`，S `544,933` | 调度器本地前缀命中可作为 HBM APC 证据，仍须在实际环境核对 metric 标签与逐请求口径。 |
| Recomputed Tokens | T `num_computed_tokens:276`，S `1579–1616` 清零进度 | `num_computed_tokens` 包含正常计算。需按 request、token 区间与 preemption 代次计数重算工作。 |
| HBM KV Cache Utilization | L `562` 的 `vllm:kv_cache_usage_perc`；T `kv_cache_usage:198` | 周期性 engine-level block pool 占用，按组和 pinning 需要更细观测。 |
| Host KV Cache Utilization | V `vllm/v1/kv_offload/cpu/manager.py:45–70` 有容量与可驱逐计数；Store 节点同样有 segment 概念 | 未定位可绑定至当前运行时的统一指标，需以实际 backend 对已占、可驱逐及在途空间记账。 |
| Preemption Count | L `696,997`，T `528–530` | 全局 counter 及请求终止时的 count，可同日志时间线交叉核对。 |
| Restore Count | Core `offloading/worker.py:234–246,262` 的 load jobs 和完成回报 | 需分开计数每次请求恢复、实际传输批和失败重试，未取得可归属当前版本的专用 counter。 |

当前两端 `msprof` 不可定位。归档 A Worker 的 torch-npu profiler 能提供代码入口，工具版本、CANN 安装、是否可用及与请求 timeline 的时钟对齐均须另行验证。

## Part C · Parameter Matrix

两端当前无可运行的目标服务包，因此与服务相关的 **Actual Default** 和 **Supported?** 为 `Unknown`。`Source` 中的键和示例以历史 B1 快照为索引，实际部署参数需在确定镜像后由该镜像的配置类、CLI 和平台修正阶段重新读回。固定实验参数均需在统一配置文件显式记录。对由平台推导的值，同时记录用户输入、推导结果和生效日志。波动项由实验设计决定是否显式设定。

| Parameter | Actual Default | Planned Value | Supported? | Constraints | Source |
|---|---|---|---|---|---|
| Model | Unknown | `Qwen3.5-35B-A3B` | Unknown | 两端明确使用本地路径和共同 revision；服务 registry 须匹配架构 | 本地 `config.json`；V `vllm/config/model.py:124` |
| Weight dtype | Unknown | BF16 | Unknown | 显式；候选 `auto`、FP16、BF16、FP32，须核对 NPU kernel | V `vllm/config/model.py:169`，`dtype` |
| Attention KV dtype | Unknown | BF16 | Unknown | 显式记录最终 dtype；若 CLI 仅以 `auto` 表达 BF16，需从实际配置读回 | V `vllm/config/cache.py:120`，`cache_dtype` / `--kv-cache-dtype` |
| P/D ratio | Unknown | 1P1D | Unknown | 显式记录实例角色、各自监听地址、proxy endpoints | V `vllm/config/kv_transfer.py:41`，`kv_role`；归档 proxy |
| Prefill TP | Unknown | 4 | Unknown | 整数 ≥1；需 KV head 复制、GDN heads 可分片及 4 卡 HCCL | V `vllm/config/parallel.py:124`，`--tensor-parallel-size` |
| Decode TP | Unknown | 4 | Unknown | 同上；P/D rank 映射、group 和 dtype 必须相容 | 同上 |
| DP | Unknown | 1 | Unknown | 整数 ≥1，显式 | V `vllm/config/parallel.py:129`，`--data-parallel-size` |
| PP | Unknown | 1 | Unknown | 整数 ≥1，显式 | V `vllm/config/parallel.py:122`，`--pipeline-parallel-size` |
| EP | Unknown | Disabled | Unknown | 布尔；记录实际 MoE 分片及通信方式，重点验证 TP4/EP-off | V `vllm/config/parallel.py:167`，`enable_expert_parallel` |
| Max model length | Unknown | 40,960 | Unknown | 模型 config 262,144；KV 容量、块对齐和图策略约束；显式 | V `vllm/config/model.py:214`，`--max-model-len` |
| Max sequences | Unknown | 64 | Unknown | 正整数，须核对内存与实际 admission；显式 | V `vllm/config/scheduler.py:63`，`--max-num-seqs` |
| Prefill token budget | Unknown | 8,192 | Unknown | 正整数；固定 chunk 预算须结合 block size、graph captures 和调度可行性 | V `vllm/config/scheduler.py:49`，`--max-num-batched-tokens` |
| Decode token budget | Unknown | 8,192 | Unknown | 同上，须记录是否对 P/D 使用相同预算 | 同上 |
| HBM memory utilization | Unknown | 0.90 | Unknown | 比例 `(0,1]`；目标 runtime 的权重、图和保留显存须独立观测 | V `vllm/config/cache.py:112`，`--gpu-memory-utilization` |
| Prefix caching | Unknown | Enabled | Unknown | 布尔，P/D 两侧显式，核查 Mamba cache mode 和完整组命中 | V `vllm/config/cache.py:139`，`enable_prefix_caching` |
| Chunked prefill | Unknown | Enabled | Unknown | 布尔，核对 Mamba 对齐、P/D 路径与 8,192 budget | V `vllm/config/scheduler.py:116`，`enable_chunked_prefill` |
| Hybrid KV Cache Manager | Unknown | Enabled | Unknown | 负向配置键须读回生效值；核查 `SupportsHMA` 和平台自动覆盖 | V `vllm/config/scheduler.py:187`，`disable_hybrid_kv_cache_manager` |
| Speculative decoding | Unknown | Disabled | Unknown | `speculative_config` 应为空；归档 `VllmConfig` 为可选对象 | V `vllm/config/vllm.py:379` |
| MTP | Unknown | Disabled | Unknown | checkpoint 有 MTP 层；核查未启用 drafter 及是否跳过加载 | 本地模型；V `vllm/model_executor/models/qwen3_5.py` |
| KV compression | Unknown | Disabled | Unknown | 核查 attention KV dtype、connector 格式与 NPU 侧压缩开关，记录有效状态 | V `vllm/config/cache.py:120`；A `vllm_ascend/ascend_config.py:226` |
| LoRA | Unknown | Disabled | Unknown | 布尔；同一基线应固定，不加载 adapter | V `vllm/engine/arg_utils.py`，`enable_lora` |
| Multimodal input | Unknown | Disabled | Unknown | 归档有 `language_model_only` 和 `limit_mm_per_prompt`；核对拒绝输入和跳过编码器是否同时达到 | V `vllm/config/model.py:394–395` |
| Thinking mode | 模板缺省走 thinking 分支，服务默认 Unknown | Disabled | 模板可表达；服务 Unknown | 请求显式 `enable_thinking=false`，用模板渲染输出核对 | 本地模板 `chat_template.jinja:149–152`；候选服务 `chat_template_kwargs` |
| Scheduler policy | Unknown | FCFS | Unknown | 归档有 `fcfs`、`priority`；显式 | V `vllm/config/scheduler.py:141`，`--scheduling-policy` |
| Transfer backend | Unknown | Mooncake | Unknown | 核对驱动/CANN/wheel ABI、Connector 注册和实际 SDK 加载 | V `vllm/config/kv_transfer.py:26`；A `distributed/kv_transfer/__init__.py:21` |
| Transfer path | Unknown | HBM→HBM Device RDMA | Unknown | 显式固定 transport、注册的指针介质和 rank 配置，验证 Host staging 策略 | A `distributed/kv_transfer/utils/mooncake_transfer_engine.py` |
| Block size | Unknown | 待定 | Unknown | 正整数及平台允许集合；HMA page size、Attention/Mamba 与分块预算耦合 | V `vllm/config/cache.py:82`；A `vllm_ascend/platform.py:1271` |
| Hybrid cache block alignment | Unknown | 待定 | Unknown | 需核对统一页长、padding、stride、P/D 一致性；显式记录生效值 | V `vllm/config/vllm.py:2896`；B.2 connector 布局 |
| Mamba cache mode | Unknown | 待定 | Unknown | 历史字面量见 B.2；必须与 APC 及 connector 一致 | V `vllm/config/cache.py:189,335`，`mamba_cache_mode` |
| Mamba conv/state dtype | Unknown | 待定 | Unknown | conv 和 SSM 独立；checkpoint 指定 SSM FP32，运行时可覆写，P/D 必须同布局同 dtype | V `vllm/config/cache.py:181–185`，`mamba_cache_dtype` / `mamba_ssm_cache_dtype` |
| CUDA/NPU graph mode | Unknown | 待定 | Unknown | `compilation_config.cudagraph_mode` 的归档枚举为 `NONE`、`PIECEWISE`、`FULL`、`FULL_DECODE_ONLY`、`FULL_AND_PIECEWISE`。平台可覆写，需读回 P/D 生效值 | V `vllm/config/compilation.py:53,607`；A `vllm_ascend/platform.py` |
| Graph capture sizes | Unknown | 待定 | Unknown | 正整数列表，核对 parallelism、调度 budget、补齐与峰值显存 | V `vllm/config/compilation.py:648`，`cudagraph_capture_sizes` |
| Async scheduling | Unknown | 待定 | Unknown | 布尔或自动；Check connector、PP、spec 和平台约束 | V `vllm/config/scheduler.py:213`，`async_scheduling` |
| Attention backend | Unknown | 待定 | Unknown | 归档有 Ascend Attention、MLA/FA3 选择分支；需按 910B2 与 Hybrid KV 明确实际值 | A `vllm_ascend/platform.py:248–252`；V `vllm/config/attention.py:21` |
| MoE backend | Unknown | 待定 | Unknown | TP4/EP-off、dtype、910B2 与 fused kernel 可用性耦合 | A `vllm_ascend/ascend_config.py:226`、`ascend_forward_context.py` |
| MoE communication mode | Unknown | 待定 | Unknown | 确认是否由设备、batch、TP/EP 或启动配置推导 | A `vllm_ascend/worker/model_runner_v1.py:212`，`select_moe_comm_method` |
| CPU binding | Unknown | 待定 | Unknown | 按每端分配卡和 CPU quota 定义；显式记录实际 affinity | A `vllm_ascend/cpu_binding.py:59,204`；`/proc/self/status` |
| NUMA binding | Unknown | 待定 | Unknown | 候选 `numa_bind`；HBM 邻近 CPU/Host DRAM 布局，两端卡组不同 | V `vllm/config/parallel.py:291`；`ports-*.txt` |
| HCCL communication settings | 当前 shell 未设置；库默认 Unknown | 待定 | Unknown | 记录 `HCCL_SOCKET_IFNAME` / `HCCL_IF_IP`、connect/exec timeout、缓冲与 QoS；`HCCL_RDMA_TIMEOUT` 与 `HCCL_RDMA_RETRY_CNT` 在历史 wrapper 中还影响传输时间限制 | `runtime-*.txt`；A `utils/utils.py:55–61` |
| Mooncake connector class | Unknown | 待人工确定 | Unknown | 记录 `kv_connector`、注册模块、P/D role、两侧一致的布局 | V `vllm/config/kv_transfer.py:26`；B.2 |
| Mooncake transfer mode | Unknown | 待定 | Unknown | P 推送、D pull、逐层发送和持久化 Store 各有不同完成边界 | B.2 中各 connector |
| Mooncake transfer threads | Unknown | 待定 | Unknown | 历史请求级 read executor 和逐层 executor 各为固定 32 上限；`VLLM_MOONCAKE_LOAD_RECV_THREADS` 属于特定接收路径，需由实际实现确定作用范围 | A `kv_p2p/mooncake_connector.py:489`、`mooncake_layerwise_connector.py:880`；V `envs.py:1720–1722` |
| Mooncake transfer concurrency | Unknown | 待定 | Unknown | 同时在途 request、rank、context、QP/worker 上限须分开，实际可调键待选 | B.2 connector 与 wheel |
| Mooncake transfer chunk size | Unknown | 待定 | Unknown | 块、slice、API batch 和 transport split 含义不同，量纲和可调项待核实 | A `kv_p2p/mooncake_connector.py:3981–4019`，SDK transport 待识别 |
| Mooncake transfer timeout | Unknown | 待定 | Unknown | 区分 `ASCEND_TRANSFER_TIMEOUT`、`VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT`、ZMQ 控制面 timeout 和排空期限，明确秒/毫秒及生效层 | A `utils/utils.py:55`、`kv_p2p/mooncake_connector.py:238,511,2110`；V `vllm/envs.py:1832–1834` |
| RDMA interface binding | Unknown | 待定 | Unknown | 绑定按实分物理卡、NPU Device IP 和 rank，明确 Host 控制面 `bond1` 地址 | A `GlobalTE.get_transfer_engine`；`ports-*.txt` |
| RDMA QoS | 当前 Device DSCP/TC、PFC、ETS 见 A.3；应用 SL Unknown | 待定 | 端口策略已读回；应用 Unknown | 记录 QP 的 TC/SL、交换机配置与瓶颈隔离 | `roce-help-*.txt` 及实际 transport |
| RDMA protocol configuration | 当前 RoCE UDP 4791；应用协议 Unknown | Device RDMA | Unknown | 明确 HIXL/Ascend transport、缓冲介质、连通性和失败分支 | `roce-peers-*.txt`；A `GlobalTE` |
| CPU cache capacity | Unknown | 待定 | Unknown | `kv_offloading_size` 和 Mooncake segment 是不同资源。显式记录每 rank/实例/节点容量、NUMA 及 staging | V `vllm/config/cache.py:249`；A `MooncakeStoreConfig` |
| Host cache eviction policy | Unknown | 待定 | Unknown | native 的 `eviction_policy` 可配置；归档有 `lru`、`arc` 策略。Store 对象淘汰由 Store 本体负责，和 connector 持页期限分别观察 | V `vllm/v1/kv_offload/cpu/spec.py:135` 及 `cpu/policies/`；B.2 Store |
| KV offload policy | Unknown | 待定 | Unknown | 可选 backend 和关停语义须按目标包确认；同时记录源/dst 介质 | V `vllm/config/cache.py:249–255`，`kv_offloading_backend` |
| Write-back granularity | Unknown | 待定 | Unknown | 可用 block/group/request/step 机制取决于 backend，记录 actual bytes 和提交边界 | B.2 Store、scheduler 与 Worker |
| Write-back threshold | Unknown | 待定 | Unknown | 历史 native `kv_connector_extra_config.store_threshold=0`；整数小于 2 表示无重复提议过滤。Store 是否另有阈值及单位依实际后端 | V `vllm/v1/kv_offload/cpu/spec.py:141–158`；B.2 Store |
| P/D proxy routing | Unknown | 待定 | Unknown | 确定 1P1D 路由、预填充返回何时放行 D、请求 ID、连接复用与超时 | V `examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py` |
| HTTP service port | Unknown | 待定 | Unknown | 有效 TCP port，P/D/proxy 显式分别绑定并核查冲突 | CLI `--host` / `--port` 候选；归档 proxy |
| RPC port | Unknown | 待定 | Unknown | 控制面 RPC 与 HTTP、Mooncake 元数据各自识别，按实际实现预留 | V `vllm/config/kv_transfer.py`；归档 proxy/connector |
| KV transfer port | Unknown | 待定 | Unknown | 候选 `kv_port`、`kv_ip`，与 connector 用途、rank 偏移、控制面和设备 RoCE UDP 区分 | V `vllm/config/kv_transfer.py:53–59` |
| Metrics port | Unknown | 待定 | Unknown | 确认是否与 HTTP `/metrics` 共端口，并记录 proxy / engine 标签 | V `vllm/v1/metrics/loggers.py`；实际 API runner |
| KV cache byte budget | Unknown | 待定 | Unknown | 可选整数 byte；核对和 `gpu_memory_utilization` 的优先级 | V `vllm/config/cache.py:240`，`kv_cache_memory_bytes` |
| Prefix hashing / KV cache event export | Unknown | 待定 | Unknown | 固定 hash 算法和请求盐，跨机 cache key 对齐；观测模式独立记账 | V `vllm/config/cache.py`、`vllm/config/vllm.py` |
| Generation config / EOS / sampling | 服务默认 Unknown，模型有 `generation_config.json` | 待定 | Unknown | 两臂固定 natural EOS、采样和 token budget，核对模型默认是否被服务覆盖 | A.5 本地模型；V `vllm/config/model.py` |
| Weight CPU offload | Unknown | 待定 | Unknown | 把模型权重的 CPU offload 与 Decode KV Cache 容量分别记录 | V `vllm/config/offload.py:23`，`cpu_offload_gb` |
| Store Decode load / put / async | Unknown | 待定 | Unknown | `consumer_is_to_load`、`consumer_is_to_put`、`load_async`、`save_decode_cache` 均为布尔；逐层另有 `use_layerwise` 和复用约束 | Pool `ascend_store/pool_scheduler.py:92–104,745–748`；`ascend_store_connector.py:84–92` |
| Store 地址、segment、staging | Unknown | 待定 | Unknown | `MOONCAKE_CONFIG_PATH`、`MOONCAKE_MASTER`、`global_segment_size`、`local_buffer_size`、`metadata_server`、`preferred_segment`、`prefer_alloc_in_same_node`；统一配置显式记录。容量、布局沿用项目的授权流程 | Pool `ascend_store/backend/mooncake_backend.py:333–386`；[项目 Store 基线](docs/decode-apc-baseline.md) |
| Context parallelism | Unknown | 待定 | Unknown | 归档 `prefill_context_parallel_size`、`decode_context_parallel_size` 与 KV group、Connector 及 attention backend 耦合，记录两侧有效值 | V `vllm/config/parallel.py`；Core `mooncake/store/connector.py:146–149` |
| Host 控制面绑定 / bootstrap | Unknown | 待定 | Unknown | 核对 `VLLM_HOST_IP`、`VLLM_PORT`、`VLLM_MOONCAKE_BOOTSTRAP_PORT` 是否适用于目标 connector，显式分开 proxy/worker/transfer 监听 | V `vllm/envs.py:718–722,1708–1710` |

为便于后续比对，归档 V 配置类声明的默认值包括 TP/DP/PP 各 1、EP `false`、权重与 KV dtype `auto`、APC 和 chunked prefill `true`、HBM 利用率 `0.92`、FCFS、Mamba `none`、`kv_offloading_size=None`、`kv_offloading_backend=native`、`kv_port=14579`。`SchedulerConfig` 常量是 2,048 batched tokens 和 128 sequences，`EngineArgs` 可按使用场景和平台另行推导。配置验证及模型钩子可改变有效值，例如 APC 可使模型进入 `align`。这些数字均有相应归档文件作为依据，目标运行时尚未绑定。

## Part D · Blockers and Recommendations

| 问题 | 本次结论及下一阶段前置条件 |
|---|---|
| 1. 能否部署 Qwen3.5-35B-A3B？ | 权重、模板、四卡与 HBM 的基本条件已具备。当前 112 和 180 默认容器缺少目标 Python 栈和 CANN toolkit。需要确定可用的同一镜像和 entrypoint 才能确认实际加载、BF16 和纯文本功能。 |
| 2. 能否部署 TP4 + TP4 跨节点 P/D？ | 两侧 4 张卡的本机 HCCS、Host 网络和四卡对 Device IP 连通已核实。TP4/EP-off、HCCL、Connector 和 1P1D 调度仍待验证。 |
| 3. 推荐哪个 Mooncake Connector？ | 以 B1 的 Ascend `MooncakeConnectorV1` 作为首个源码候选。它有请求级 D pull、全组地址构造、GDN `align` 分支和独立完成回报。待目标包确认该注册与同 TP 的 HMA 路径，再决定基线；逐层路径另有生产事件和批写边界。 |
| 4. 能否完整 D2D 传输 Hybrid State？ | Unknown。后续验证须同时检查 Full Attention K/V、conv history、SSM state，在 P/D 各 rank 匹配地址和长度，核实 HBM 注册、HIXL/transport 模式、D 可消费完成事件和输出一致性。 |
| 5. D 端 CPU 状态恢复？ | Unknown。当前容器无目标 Store / Offload 运行时。需先确认 D 可从本机 Host DRAM 命中完整状态，然后关联 H2D 完成与 D 放行。 |
| 6. Decode 期间异步回写？ | Unknown。需逐步观测运行中 D2H 的提交与完成、可见写入、状态快照一致性和独立 eviction，区分等待恢复和跨轮复用。 |
| 7. 哪些能力需运行验证？ | BF16 TP4/EP-off 模型加载、纯文本和 MTP 生效值、HCCL、Hybrid P/D 零缺组、D2D 与 Host staging、抢占和恢复、已完成请求下一轮命中、主动异步 D2H 以及指标和时钟。 |
| 8. 两端版本或功能差异？ | 默认 Python/驱动同版并同时缺目标依赖。112/180 的卡组、NUMA、VLAN 和磁盘余量有差异，历史运行时线索不同。目标 HUST/Ascend/Mooncake git commit、扩展注册和依赖差异须在目标镜像中比对。 |
| 9. 人工决策项？ | 镜像/checkout、Connector/transport、TP4 EP-off 保持条件、P/D rank 和接口绑定、Mamba 模式、块、图、异步、CPU cache 与追踪范围，以及端口、sampling、EOS 和路由。 |
| 10. Baseline 前先解决什么？ | 提供或指认可用的两端同源镜像与环境入口，记录镜像 digest、Python 路径、实际模块文件、Git/SHA 或 wheel 指纹及 CANN/SDK ABI；确认授权后再运行单请求功能核验和独立 profiling。 |

Phase 0 在环境和源码证据交付处结束。当前结果不回答 KV 状态周转是否构成显著性能瓶颈，亦不为 EXP2-A 冻结配置。
