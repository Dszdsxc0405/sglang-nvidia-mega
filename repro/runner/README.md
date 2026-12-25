# 服务、正确性和性能

`bash run.sh b300-quick --dry-run` 从合并提交的实际默认 slots 展开四卡命令，无需权重。正式目标用 TP4、EP1、fp8_e4m3、FlashMLA、DSpark block 5、Engram host table per-rank、FULL decode graph。环境差异见 results/plan/switch.diff。ON 独占 megakernel flag 和 shipped slots + sm148；OFF 清除 slot 配置和测试开关。OFF 与 ON 均启动全新服务。按本地回环端口检查服务和 server_info，检查实际参数、rank 和图宽，按阶段预热与清理缓存。每次退出只清理所启动的服务进程组。

## 快速验证

- H100 用 `bash run.sh h100-quick`。两轮各自独立启动 OFF 服务，每轮先串行请求，再跑并发 2 的四档输入和两种原速回放短窗。当前单卡 Qwen3-8B，BF16，FA3，TP1；YaRN 对齐原基础包的长上下文，窗口长度 131072，所有长度点均保留。
- B300 用 `bash run.sh b300-quick`。单请求 OFF/ON 各 8 条，独立进程，decode graph 最大批次为 1。再启动容量 16 的 OFF/ON，执行 GSM8K 前 32 题、并发 2/4/8/12/16 各 32 条相同的定长性能输入、四档长度及两个原速短窗。记录客户端实际在途峰值与服务端 decode batch 证据。短版只做验证。GSM8K 必须大于 85%，ON 答对数不得降低。没有配对时停止出结论。
- 实际执行证据来自固定版 SGLang 的 binding.py 中 capture 记录、sgl_nvidia_mega 两个 spec 的 plan 覆盖和 decode_cuda_graph_runner.py 中 replay 的 worker/shape 日志。要求 TP0–3 各自 target 与 draft 激活，报告 slots、宽度和已路由 bs。按每个正式请求窗口截日志，逐条对照官方运行时的图键。草稿超过 8 的原生宽度单列覆盖率。单并发异常形状、TP 缺失、OFF 激活、显式 fallback、GPU 错误、空或只有启动日志都拒绝。保留命令、info.json、启动记录、各点 evidence.json 和退出状态。H100 只执行 stock 服务。
- 未取得 PR 原 100 个测速 prompt。交付包采用等长、固定输入的近似复现。PR #35 的单请求数字与多并发 GSM8K 使用不同测试；比较五对交替启动统计见长版。客户端使用 HTTP 流式计时。两臂强制完整输出，常规输出预算 128，GSM8K 512，trace 沿用原预算。

## 可选长版

完整流程 `bash run.sh b300-all` 包含 `b300-smoke` 与 `b300-bench`。smoke 用并发 1/2 探针和 12/16 的 GSM8K-200，ON/OFF 均执行。验收文件保存当前机器、修订、请求和配置指纹。bench 只接受同机器匹配的验收，依次执行 5 对 OFF/ON 单并发主对照、2/4/8/12/16 吞吐、长度点和全窗回放。每条命令独立建目录，失败后按相同命令恢复，失败窗口不合并。H100 两轮全窗可用 `bash run.sh h100-e2e`。
