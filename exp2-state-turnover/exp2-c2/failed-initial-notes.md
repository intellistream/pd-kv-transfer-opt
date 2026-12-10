# EXP2-C.2 启动与正确性检查事件

正式数据来自节点临时目录 `exp2-c2-20261210-r6`，随后归档到 CPU 运行标识 `exp2-c2-20261210-r1`。

- `exp2-c2-20261210-r1`：节点环境重建时误删 CANN 的 `PYTHONPATH`，Worker 未找到 `acl`。模型未加载。
- `exp2-c2-20261210-r2`、`r3`：复用旧 Decode AOT 缓存后，编译执行函数为 `None`。未进入请求阶段；`r4` 生成新缓存后解决。
- `exp2-c2-20261210-r4`：服务成功启动；正确性检查发现调度器以 0 外部 Token 探测分配时补丁未清空候选计划，Decode 在 H2D 提交前退出。
- `exp2-c2-20261210-r5`：D1 的旧进程仍占用物理卡 2，部署前置检查拒绝启动，未生成正式数据。
- `exp2-c2-correctness-20261210-r1`：CPU 检查脚本误用同步 `with` 打开异步 HTTP 流，首个请求前失败。
- `exp2-c2-correctness-20261210-r2`：触发上述 0 Token 分配边界，P→D RDMA 已完成，D 调度器在 H2D 提交前退出。
- `exp2-c2-correctness-20261210-r3`：两轮请求成功，但第二轮仍命中 D 的 HBM，未分离 DRAM 层。
- `exp2-c2-correctness-20261210-r4`：先完成 D2H，再仅清 HBM 并保留 DRAM；同一请求出现 29,440 Token H2D 与 963 Token RDMA，二者都完成后才发出 `kv_load_ready`。

正式回放只执行一次 32 会话、600 秒窗口，退出码为 0。
