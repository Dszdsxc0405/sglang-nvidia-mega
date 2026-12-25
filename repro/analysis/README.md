# 指标与原始记录

实验退出并生成 metrics.json 后，按[实验记录归档](../docs/delivery.md#b300-原始实验记录归档)执行归档命令，即可同时得到原始记录和指标。下列命令可单独复核。Python 3.10+ 标准库即可。解压结果包后进入 `payload/`，输出指定全新目录。

```bash
read -r state id < STATUS
test "$state" = COMPLETE
python3 -B repro/analysis/offline.py "results/b300/$id" --out "../recheck-$id"
```

H100 包复核时将上述命令中的 `results/b300/` 改为 `results/h100/`。在仓库根目录也可将第一个参数改为原始运行目录的绝对路径。中断实验在日志停止后加 `--diagnostic`，保留日志错误、缺项与失败请求，退出码 2 表示未完成。保留没有窗口文件的失败尝试，缺少计划时无法核算未实发数。

| 输出 | 查询内容 |
|---|---|
| report.md、quality.json、fields.csv | 概览、复核说明、每列的有效行数与覆盖率。OK 通过，REVIEW 保留需复核的能量窗口，INCOMPLETE 停止配对。 |
| windows.csv | 每轮每负载的吞吐、时延样本量与分位数、在途与空闲、缓存、卡级能耗。work 沿用主报告，回放 fixed 从正式起点到固定截止，complete 从同一起点到末响应，两种窗口共享原请求。 |
| requests.csv、request_pairs.csv、pairs.csv | 实发与首末输出、按 ID 匹配的延迟差、左右各自结果及变化。H100 为 A/A。TTFT 依赖首个有效输出 ID，聊天只用首段文本。 |
| scheduler.csv | 服务日志字节区间的调度、队列、吞吐、缓存、投机接受长度和接受率样本。B300 另列分卡分角色的启动、回放与原门禁。覆盖率按原图形状口径解释。 |
| series_1s.csv、figures/ | 同一单调时钟下的 HTTP 在途、功率、累计电量及可确认的交付量。短尾按真实时长计算。跨界且无逐块时间时交付量留空。 |

时延字段以 ms 为单位。均值和 P50/P95/P99 仅使用有效样本，空值表示缺证据或该负载不适用。日志区间覆盖请求和排空。逐卡按客户端单调时间插值对齐累计电量端点，末值减初值后跨卡求和并换算为 J。平均 W 为总 J 除以时长。默认相邻间隔上限 300 ms，跨卡覆盖率取最小值。瞬时功率单独按点保留，power_coverage_pct 只反映采样覆盖。缺卡、计数器回退、停滞、端点缺少前后样本或跨越超限间隔时，相关能耗和平均功率留空，标记 REVIEW。相对开启收益只用于证据和正确性通过的配对。

## 原有报告重算

先按[独立复核](../docs/delivery.md#独立复核)核对结果包和逐文件 SHA256。按 `payload/STATUS` 的运行目录名读取 `payload/results/b300/<运行目录>/`，可直接查看 report.md、metrics.json、rounds.csv 和各窗口的请求与功率数据。保留原包和失败尝试。在 B300 本机生成原始记录包并校验通过，即完成归档。后续可按需重算。

如需重算，在已配置 B300 分析环境的仓库中使用结果副本。重算会写入报告和证据文件，先复制整轮目录，包括每次启动的完整 server.log。以下命令沿用独立复核时的 work 变量，从仓库根目录执行。

```bash
read -r state id < "$work/payload/STATUS"
test "$state" = COMPLETE
copy=$(mktemp -d)
cp -a "$work/payload/results/b300/$id" "$copy/"
bash run.sh analyze --input "$copy/$id"
```

H100 从仓库根目录运行 `bash run.sh analyze --input results/h100/<RUN>`。参数是以 repro 为工作目录的相对路径，也可以传绝对路径。默认重算最近完成的 quick。完整报告用 `bash run.sh analyze --mode h100-e2e` 或 `bash run.sh analyze --mode b300-bench`。机器根据 configs/local.env 选择。服务关闭后也可执行。

requests.jsonl 包含预热、历史和正式 ID、计划、实际发送、首尾有效输出块、结束、真实 token 数和错误。所有时间为客户端单调时钟 ns。服务端上报 token 数，单请求 decode 估计为 (tokens−1)/(末块−首块秒数)，只取多 token、正时间差请求。TTFT 与端到端延迟按实际发送计算。窗口吞吐为完成输出 tokens 除以总时长。history 和预热单列。server.log 每步记录 batch，日志区间保存在 window.json。每个 streams 的合并发送可能缩短 decode 估计时间。报告计入日志开启时的实际开销。

power.csv 每卡原始功率和累计毫焦，ownership.jsonl 审计 GPU 进程，失败轮保留原始文件。按首末边界插值计算能量差，再按卡相加，单位 J。均功率和每输出 token 能耗使用同一窗口。缺少有效计数器时保留原因。每次分析重新检查命令、服务配置、请求数、阶段、时序和哈希。A/A 计算第二轮相对第一轮的差异；B300 成对用 (ON/OFF−1)×100%，五对主项报中位数和离散度。多并发优先看窗口总吞吐、实际最大在途数、批次直方图和 P95 延迟。

B300 原始日志同时是证据门禁输入。保留 activation.json、evidence.json 和独立正确性输出。缺少一次完整配对、实际重放证据、质量门禁或请求失败均停止当前主报告。
