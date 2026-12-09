# SWE-TaskFlow 回放准备

本目录保存 EXP1 的采样和分析代码、统计表及图件。原始轨迹和含 prompt 的回放数据保存在 Git 忽略的 `raw/` 和 `processed/`，以 Coder CPU 归档为交付位置。研究结论见 [EXP1 报告](../../docs/EXP1_WORKLOAD_REPORT.md)。

## 数据入口

`source_manifest.json` 固定数据集 revision 和 36 个 Parquet 文件的内容标识，`sample_manifest.json` 保存种子、采样和被拒绝的候选记录。`raw/pilot-schema.json` 保存 8 条试样的字段盘点。`capacity_reference.json` 记录 EXP2-A.1 存档中的实测 KV 分配。

`processed/sessions.jsonl` 保存会话级指标及可用连续前缀轮数。`processed/requests.jsonl.zst` 保存全部可重建调用。`processed/replay_eligible.jsonl.zst` 保存每个会话从首轮开始、逐轮满足 32K 预算的连续片段。两个 zstd 文件解压后均为 UTF-8 JSONL，含原消息、映射消息、渲染 prompt、Qwen token ID、观测输出、调用依赖和数据质量标记。`processed/request_metrics.jsonl` 保存供统计重算使用的轻量指标。

回放程序可按 `session_id` 保持同一会话的前后顺序和路由亲和性。按 `parent_request_id` 和 `next_request_dependency` 建立依赖。下一轮输入由已归档的原始历史构造。生成预算使用 `reference_output_token_count`，会话候选身份由 `full_session_eligible` 与 `eligible_prefix_calls` 给出。源报告与可观测调用数不一致的轨迹带数据质量标记，选完整会话时以 `full_session_eligible` 为准。

## 可复现执行

依赖为 Python 3.10+、`requests`、`pyarrow`、`tokenizers` 0.22.2、Jinja2 3.1.6、`zstandard` 和 Matplotlib。把与 `reconstruct_requests.py` 中校验哈希一致的 `tokenizer.json`、`tokenizer_config.json` 和 `config.json` 放入 `raw/tokenizer/`。无需模型权重。Tokenizer 来源是 [Qwen2.5-14B-Instruct 固定版本](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/tree/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8)。

```text
python scripts/sample_trajectories.py . pilot
python scripts/reconstruct_requests.py . --count 8
python scripts/validate_replay_data.py . --pilot
python scripts/sample_trajectories.py . formal
python scripts/reconstruct_requests.py .
python scripts/validate_replay_data.py .
python scripts/analyze_workload.py .
python scripts/plot_workload.py .
```

抽样按发布的模型 × 提示条件组合排列，分层种子为 42。对同一任务的后续候选只保留第一次抽到并有模型调用的轨迹。发布者把一部分 Split 的实际轨迹同时归入 Split+QA。样本仍保留发布条件标签，跨层任务去重覆盖重复轨迹。

重建遵循源客户端的无状态调用方式，按顺序展开此前响应的 `output` items，并剥离仅用于日志的 `extra`。工具结果使用模型可见的 `output`，完整原始工具 stdout 存在 `raw`。对可见推理文本使用 `<reasoning>` 内容段，保留原始结构。Qwen 原生模板负责工具声明、工具调用和工具响应的最终序列化。调用 ID 在结构化数据内保留。工具参数按 JSON 解析后供模板序列化，并保存源字符串。无工具声明的记录使用空工具定义；源数据仍保留可见的调用及返回。发布原始行记录继续保存元数据、风险标记及源端裁剪痕迹。[源客户端实现](https://github.com/SWE-agent/mini-swe-agent/blob/v2.4.5/src/minisweagent/models/litellm_response_model.py)

输入保留完整长度分布。长度检查使用重建输入长度加上 Qwen 序列化可见原输出的 token 数。空输出预算保留为未知候选。提供方记录的 token usage 独立保存。源模型、工具链和评测各自的绝对时钟用于会话内分析。回放计划中的并发、到达、等待、路由和模型采样参数由下一阶段实验确定。
