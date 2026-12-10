# EXP2-C.3 双侧二维 H2D

C.3 沿用 [C.2](../exp2-c2/EXP2_C2_REPORT.md) 的模型、TP2 P/D 配对、缓存策略、RDMA、异步 D2H、32 会话 Replay Manifest 和 600 秒正式窗口。以包含排空的正式输出吞吐作为服务对照，预热和未完成请求按 C.2 的口径处理。

`sitecustomize.py` 只在带 `EXP2C3_NATIVE` 的实验进程里替换 H2D worker 提交分支。`h2d.py` 验证 96 个现有的 K/V 组件共享同一 HBM backing 且具有规则间距。原 DRAM 池保留逐组件的页存储。每个 rank 将当前 job 需要的页重排入一个可复用的 pinned page-first 缓冲区，由上游 `transfer_kv_dim_exchange` 直接恢复到原 HBM 块。复用缓冲区之前等待前一笔 H2D 完成，随后由原完成事件与 C.2 MultiConnector 发布就绪。工作区的冻结 wheel 保持原样。

在各 NPU 节点把本目录的部署文件与 C.2 节点的 `deploy.py`、采样和归档脚本放入同一个私有目录。取固定 [sgl-kernel-npu 提交](https://github.com/sgl-project/sgl-kernel-npu/tree/0ba13a9ae17ae0179d068419e1bc039456abc1f7) 的 `csrc/data_move/transfer_kv_dim_exchange.cpp` 和 `transfer_utils.h`，把 SHA-256 清单写入 `upstream.sha256`。以 `deploy_node.py` 复用 C.2 启动参数与当前已核对的物理卡。若旧 AOT 编译缓存无法恢复，用 `--fresh-compile-cache` 在独立目录按同一配置重新编译。

CPU 端从 C.2 归档复制同一个 manifest、prompt 数据、replay 和分析依赖。`prepare_analysis.py` 生成 C.3 识别及导出规则。`run_b3.py` 在两轮服务校验和 manifest 哈希通过后启动一次 B3。`postprocess.py` 在节点收尾和归档后复算，`analyze_h2d.py` 按实例、rank、job ID 关联重排和完成事件，`compare_b3.py` 对比 C、C.2、C.3 以及共同完成的请求。
