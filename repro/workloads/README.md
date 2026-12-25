# FreeInference 回放工作负载

从同学的 vLLM + MPK 实验目录复制，供 SGLang 复用。原文件逐字节保留，来源路径和 SHA256 见 `sources.json`；`SHA256SUMS` 可校验全部复制文件。

| 目录 | 计时窗口 | 历史预热 | 正式请求 | 正式会话数 |
| --- | --- | --- | --- | --- |
| `B600/` | 600 秒 | 25 条 | 31 条 | 3 |
| `H60_0622/` | 3600 秒 | 45 条 | 142 条 | 3 |

两组均使用 FreeInference Agentic Trace 的到达、长度、会话和前缀关系，输入 token 根据匿名页 ID 合成。没有原始提示词文本。来源署名及许可说明保存在 `B600/traces/NOTICE.txt`。

## 10 分钟：B600

- `trace.json`：正式服务保存的完整计划，按历史、正式请求排列，共 56 条；包含 `pages`。
- `workload.csv`：31 条正式请求的易读摘要。
- `traces/B.csv`：切片前的 B 组数据。
- `slice600.py`、`policy.py`：原始切片逻辑及其依赖，能在本目录独立导入，只需 Python 标准库。

切片取 B 组相对起点的 `[6775, 7375)` 秒。保留窗口内活跃会话在此前的全部 25 条历史，并重新编号页 ID。`dense()` 返回 `(live, history)`；保存的 `trace.json` 顺序是 `history + live`。

`trace.json` 的 `arrival` 单位是纳秒，已相对切片起点平移，负值为历史。`rid` 不是文件行号：正式请求为 0～30，历史为 31～55。`fresh` 由 `prompt - reuse` 得到。

在此目录下复现并核对切片：

```bash
cd /team/xyq/Mega-Kernel/scripts/sglang-mpk/workloads
python3 - <<'PY'
import json, sys
from dataclasses import asdict
from pathlib import Path
sys.path.insert(0, 'B600')
from slice600 import dense
live, history = dense()
actual = json.loads(json.dumps([asdict(r) for r in history + live]))
assert actual == json.loads(Path('B600/trace.json').read_text())
print('B600: history =', len(history), 'live =', len(live))
PY
```

## 1 小时：V6 H60_0622

- `replay.jsonl`：已切好的完整计划，共 187 条，包含 `phase`、`relative_ms`、`pages`、`prompt`、`output`、`reuse`、`fresh`。
- `summary.json`：原始窗口为北京时间 2026-06-22 12:28:00～13:28:00，`start_unix_ms = 1782102480000`。
- `source_requests.csv`：142 条正式请求的原始记录，可核对到达、结束和输入输出长度。
- `calls.csv`、`sessions.csv`、`intervals.csv`、`demand.csv`、`next_arrivals.csv`：原有分析表。
- `replay1h.py`、`meter7200.py`、`input-hash.json`：原版回放、功耗采样和输入校验记录，作为实现参考保留。

`phase == "history"` 的 45 条先用于恢复缓存；`phase == "window"` 的 142 条按 `relative_ms` 在 `[0, 3600000)` 毫秒内到达。`order` 从 1 开始，原回放的请求 ID 为 `order - 1`。与 `source_requests.csv` 对照时，原表的 `step` 比计划中的 `step` 小 1。

这里保留已生成切片及原回放中的窗口校验逻辑；未找到从完整 FreeInference 数据集生成 H60 的原始选窗脚本。`reference/prepare_v6.py` 仅是原回放脚本的配置生成逻辑，不是原始数据集提取器。

## SGLang 复用约定

原 token 构造函数原样保存在 `reference/token_trace.py`：每个逻辑页生成 256 个 token，按请求 `pages` 的顺序拼接，再截取到 `prompt` 长度。移植 `tokens()`、`prompt()` 时，可将原相对导入替换为本地 `CAP = 131072`，两函数本身保持不变。两组 workload 应分别从空缓存开始。

原回放先串行执行历史请求，全部完成后才启动计时；正式阶段会话间并发、会话内串行，每条请求按计划到达时刻等待。如果前一请求尚未结束，则同会话后续请求延后。原始 600 秒回放参考 `reference/pilot600.py`，一小时参考 `H60_0622/replay1h.py`。

为保持输入一致，向 SGLang 传递合成的 token ID，避免先解码成文本再重新分词。沿用贪心采样、固定 `output` 个输出 token、忽略 EOS，并保留完整历史预热。`pages` 是合成输入用的 256-token 逻辑页标识；运行时 KV 分页由 SGLang 管理，实际缓存命中量需要单独测量。

原回放脚本依赖 vLLM 模块、端口和 GPU 记录，未改写为 SGLang 客户端。本次仅复制 workload 和原逻辑，不启动服务或 GPU 测试。

复制完整性校验：

```bash
cd /team/xyq/Mega-Kernel/scripts/sglang-mpk/workloads
sha256sum -c SHA256SUMS
```
