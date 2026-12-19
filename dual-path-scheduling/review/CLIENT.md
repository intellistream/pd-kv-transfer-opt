# 从客户端原始日志核对排空

[公开事件复算](COMPLETION.md)仅能还原 D 端相对末尾。若已持有相应归档，在本地仓库根执行以下命令。第三个参数为单臂原始客户端日志的路径。无需连接设备或服务。勿上传原日志。

```sh
python -B -m unittest discover -s dual-path-scheduling/review -p 'test_*.py'
python -B dual-path-scheduling/review/client_drain.py results C /path/to/C/B3/client.jsonl
python -B dual-path-scheduling/review/client_drain.py results-interrupted C /path/to/old/C/B3/client.jsonl
```

对 A、B 也分别使用 results 和对应臂字母、路径。检查器只认两个归档清单的日志 SHA-256，用原始字节计算，勿转换行尾。先按 [B3 事件字段](../../exp2-state-turnover/exp2-b/replay.py)排除预热，逐请求对齐完成计数与收词，核对正式投放和排空标志、摘要中的状态、分子和时长。缺标志或失败的窗口不计速率。归档字段变化、清单不符、计数错误或超时时停止，不自动放宽约束。

- elapsed_s 从计划起点算至末条完成。observed_stop 和 planned_stop 分别以 submission_stopped 的单调时间和计划终点为界，等于边界计入后段。stop_slip_s 是前者减后者。
- completed 为边界后完成数，whole_request_tokens 为这些请求的全程输出，received_tokens 只含边界后收到的流式块。seconds_to_last 只计到末次完成，提前完成则为零。
- 此工具用合成事件验证了边界、异常和哈希检查。公开归档没有原始 client.jsonl，真实排空收词数仍未知。单臂日志也无法证明硬件或到达一致。
