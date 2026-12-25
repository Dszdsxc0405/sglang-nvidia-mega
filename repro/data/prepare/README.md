# 筛选与请求清单

`bash run.sh prepare` 从校验过的原始文件生成每种 tokenizer 对应的 JSONL，`bash run.sh prepare --verify` 逐字节重建比较。参数在 configs/workloads.json 和 configs/quick.json。manifests/{h100,b300}/index.json 给出输入版本、数量、排除数、时长、tokenizer、模板和内容 SHA256。H100 可离线冻结两种输入，B300 单独校验自己的清单。

- 公开测速材料没有提供 100 个实际请求 ID、原始预热、缓存状态和服务端计时脚本。替代集从锁定 GSM8K test 的第 201 题起选，固定种子，原始索引见 source。自然文本按题解和下一题顺序拼接后精确裁到目标长度。发送 token ID，贪心，忽略 EOS，输出 128。原始记录包含拼接来源与末尾裁量。并发负载复用单请求输入的 32 条前缀。短测单并发取 8 条，四档各取 4 条。
- 正确性使用官方 SGLang 代码对应的前 8 个例子和前 200 个 test 问题。沿用上游首 8 题重合设置，见 shots_test_overlap。短测只取前 32 题。8-shot 顺序，512 个新 token 上限，贪心，chat 单轮关闭思考。按官方提取器移除英文逗号后取最后一串十进制数。metadata-only 阶段只用 tokenizers 和本地模板统计，性能集及轨迹直接发 ID。替代请求和流式 API 会造成口径差异。
- B600 与 H60 的页面、会话、原始触发和时刻来自原实验的 FreeInference Agentic Trace 切片，内容已匿名化。按原页种子合成 ID，长度、输出预算和前缀条件保留。历史串行，随后按相对纳秒到达，同会话等前序完成，保留空闲及工具等待，无时间加速。短测取开头 22 秒和 50 秒，每个窗各 2 次正式请求及所涉会话全部历史。B600 的真实历史只用于恢复。长期窗各含 31/142 个正式请求。时间切片覆盖不代表真实工具语义。见 workloads/README.md、sources.json、B600/traces/NOTICE.txt。
- GSM、性能、回放分开落盘。每项先清缓存、预热，原始请求在 manifests，重跑使用相同 ID 和客户端分组。功率窗口覆盖历史之后的等待、突发和排空。完整回放 duration 不可改。
