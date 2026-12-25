# Qwen3-8B 双卡服务回放 · V3

## 先看哪几份数据

- graph 是此次 CUDA Graph + PDL。prev 是同一服务器、同一双卡、相同请求计划和输入的上一版 Hybrid V2 历史实测。hybrid 是此次并行合并与重新选档后的 Hybrid V3。跨表中的 tuned 代表 V3。
- decode-power.csv 的 all 是主表。isolated 为三组都不与其他请求重叠的共同子集，identical 进一步要求三组输出 token ID 全部相同。first6 只用于读取前六条的过程检查。
- compare-service.json 的 metrics 对请求等权，token_weighted_tpot_ms 对输出间隔等权。service-requests.csv 记录流式时间和首次输出分歧的位置。context.csv 按输入长度区间分组。
- workload.csv 是 600 秒内 31 条非评测请求。保留 FreeInference 的到达、长度、会话和缓存关系。提示词由匿名页标识确定性构造，未使用原始文本。先逐条恢复 25 条历史。3 组的完整输入完全相同，包内只保留一份 graph/inputs.jsonl.gz。每个目录的 tokens.jsonl 保留输出 ID、文本和单调时间戳。窗口外另有 6 个短问答。
- 每个服务目录的 coverage.json 是两张卡独立核对后的窗口增量，worker-*.jsonl 中还有历史预热与窗口外检查。pdl-*.jsonl 记录 FlashInfer 实际调用。verify_run 是独立校准服务，未进入正式统计。
- 用已加载的 6 个编译版本，在相同页表和位置各取 6 轮，每轮 11 次前向。先取两卡较慢值，再取各轮中位数。Q 为 128 Worker，I 为 256 Worker，分片上限为每卡 Worker 总数除以批量再除以 4。阈值的计算规则见 cal_report.py。切换用同批最短已计算长度，行内有效分片数依本行长度确定。calibration.csv 记录各个测点，threshold.json 是实际采用值。长档选择受既有连续输出检查约束。
- cal-quality.csv 保留两个候选档的逐步数值诊断。target 对同一条 71,342 token 输入做 166 步，subset 对另外 7 个长度各做 16 步。按 Graph 给出的 token 前进，同时分别维护各路径已生成部分的 KV。flags 为隐藏状态余弦不超过 0.98 或最低 KV 余弦不超过 0.95 的步数。over2 为同前缀下 Graph 最高 logit 减 Graph 对 MPK 选择的 logit 超过 2 的步数。selected-check.json 为最终策略下的子集。输出分歧不剔除，保留具体 token。

## 统计口径

服务每请求的解码间隔按最后一个与第一个输出 token 的 SSE 到达时间差除以输出数减一。首个输出来自 Prefill。Decode 总时长取各个首末输出区间的并集，剔除与任何请求从发出至首个输出重叠的时间。它表示流式服务的解码时段，包含采样、框架开销及设备等待。所有请求间隔仍按完整请求计算。

整窗含 Prefill、Decode 和无请求时的空闲时间。忙碌用从请求发出到响应结束的并集。能耗按两卡 NVML 总能耗计数器的端点差值相加，时间边界线性插值。计数器常规读取约 50 ms 一次，整窗边缘加密。平均功率等于焦耳数除以实际时长。瞬时功率字段约 10 ms 轮询一次，设备的真实更新间隔见 measured.json。对齐后的曲线仅用于展示，积分值不参与主表。request23-power.csv 按计划到达点取最近样本。

## 本地复核

在解压根目录运行 `python check.py` 即可从记录独立复算 3 组的解码间隔、解码时段和完整窗口耗电。脚本只用 Python 标准库。其余分析脚本保留服务器的目录变量。附带代码与变更差异在独立的源码包中。源码包和本包均不包含权重、虚拟环境或编译二进制。
