请在当前 4×B300 上接手 SGLang 官方 sgl-nvidia-mega 复现。目标是验证四卡能否实际运行官方 MegaKernel，并初步判断开关对正确性、时延、吞吐和能耗的影响。只执行短测 b300-quick，保留单请求和多并发。跳过全量跑分、长时间回放、重复多轮性能测试。

**最终交付产物**  在 B300 本机生成本次实验的原始记录压缩包和配套的 `.sha256` 文件。按 [B300 原始实验记录归档](delivery.md#b300-原始实验记录归档) 在本机新目录解压、核对原始文件并校验通过后，记录两个文件的绝对路径。

## 接收与校验

请从交付文件所在目录开始，使用新的可写工作目录解压，避免覆盖已有仓库。压缩包已经包含固定提交的官方源码和实验入口。直接使用交付包，无需再拉取插件仓库或叠加补丁。

```bash
set -euo pipefail
sha256sum -c sgl-nvidia-mega-handoff.tar.gz.sha256
work=$(mktemp -d "$PWD/b300-quick.XXXXXXXX")
tar -xzf sgl-nvidia-mega-handoff.tar.gz -C "$work"
cd "$work/sgl-nvidia-mega"
sha256sum --quiet -c SHA256SUMS
sha256sum --quiet -c repro/env/upstream.sha256
pwd
```

校验失败时先确认交付文件与校验文件配套，重新取包。后续命令从刚打印的仓库根目录执行。

## 从 Git 获取源码时

完整交接包解压后可直接执行。若采用单独克隆方式，把 repro.patch 和 repro.patch.sha256 放在一个新的工作目录，进入该目录后执行以下命令。公开仓库提供插件基线，增量补上 run.sh 和 repro/。使用 HTTPS 匿名拉取和 git apply，无需设置 user.name 或 user.email。使用完整交接包时跳过这段。

```bash
sha256sum -c repro.patch.sha256
git clone https://github.com/Dszdsxc0405/sglang-nvidia-mega.git sgl-nvidia-mega
cd sgl-nvidia-mega
git switch --detach b61745efcd99cbe9f5d350a2e07a926dfff0a33b
git apply --whitespace=nowarn --check ../repro.patch
git apply --whitespace=nowarn ../repro.patch
sha256sum --quiet -c repro/env/upstream.sha256
cp -n repro/configs/local.example.env repro/configs/local.env
```

## 阅读顺序

1. repro/README.md 和 repro/docs/delivery.md，读快速入口、直接解压及 B300 原始实验记录归档部分。
2. repro/docs/status.md，查看 H100 已做的工作、依赖试装记录及 PENDING_B300。包内 H100 的两轮结果只用于流程参考。
3. README.md 的目标模型、B300 和插件开关段落，接着读 repro/manifests/sources.json、repro/manifests/model.json 的仓库与 revision。以包内固定版本为准。
4. repro/env/README.md、repro/env/versions.md、repro/configs/local.example.env，核对系统工具、构建和版本差异。
5. repro/data/fetch/README.md、repro/data/prepare/README.md，确认模型复用、分片校验和固定请求。
6. repro/runner/README.md、repro/configs/quick.json、repro/analysis/README.md、run.sh，确认 OFF/ON 配对、实际执行证据、正确性门槛和报告口径。

## 操作顺序

1. 实查 nvidia-smi、nvidia-smi topo -m、nvcc --version、python3.12 -V、gcc/g++、磁盘和内存。确认四张空闲 B300，逐卡 SM103、148 SM，NVLink 可用，主机有 CUDA 13 工具链和头文件。检查已有模型目录、HF 缓存和数据缓存。保留共享环境、驱动和其他用户的进程。
2. 执行 cp -n repro/configs/local.example.env repro/configs/local.env。按本机情况编辑 local.env，填写可写且空间充足的 ENV_ROOT、MODEL_ROOT、GPU_LIST、PORT 和 CUDA_HOME。需要时填 DATA_ROOT、PYTHON_B。先不要执行任何模型下载命令。为本次实验将 RESULTS 设为单独的可写空目录，重试沿用该目录。下文以 R 表示实际结果根目录，默认是 repro/results。所有运行路径都按 B300 主机配置。
3. **先在你所在的 B300 主机扫描共享存储和本地硬盘，再决定是否联网补权重。** 按 repro/data/fetch/README.md 操作。执行 findmnt -rn -o TARGET,FSTYPE 和 df -hT，核查共享盘、挂载的 SSD/NVMe、已有模型目录、Hugging Face 与 ModelScope 缓存。在 local.env 里将这些可读模型目录追加到 MODEL_SEARCH_ROOTS。执行 bash run.sh fetch --scan，核对候选路径、分片数量及权限错误。深层目录和软链接目录直接填实际路径。默认目录为空时继续检查其他挂载。
4. 找到完整副本就用 MODEL_PATH 指向包含索引和权重的实际目录，按只读方式校验复用。若多个副本各有缺片，取消 MODEL_PATH，用独立可写的 MODEL_ROOT 和 MODEL_SEARCH_ROOTS 组合通过校验的分片。先处理可恢复的挂载和读取问题。保持共享源文件原样。仅当所有可用来源均缺失、不可读或哈希不匹配时，才准按固定 revision 联网补取剩余文件。记录扫描范围、可用副本、不可用原因、复用量和实际下载字节数，并核对 R/model-preparation.json 中的 reused_files、unresolved_after_scan 和 downloaded_weight_bytes。完整已有模型应为零权重下载。预留缺片、编译及缓存所需空间。
5. 执行 bash run.sh b300-quick --dry-run，查看 R/plan/b300-quick.json 和 switch.diff。确认四卡 TP4，单请求 OFF/ON 各一次，容量 16 的 OFF/ON 各一次，客户端并发 2、4、8、12、16。逐对核对模型、引擎、服务参数和请求输入一致。ON 增加 --enable-nvidia-megakernel 和官方 slots 环境变量，OFF 清除开关。确认 B300 的 sm148 已包含在 ON 中。
6. 直接执行下面的命令，等待报告生成。

```bash
bash run.sh b300-quick
```

该入口负责隔离安装、四卡预检、完整模型与数据获取及校验、请求生成、独立启动 OFF/ON、正确性验证、流式性能对照、功率采集和报告。按需排错时可单独执行 bash run.sh env b300、bash run.sh env b300 --check、bash run.sh fetch --models --full（先核查全部存储再执行）、bash run.sh fetch --datasets、bash run.sh fetch --verify --full。校验成功的资产允许复用。

7. 记录实际的 `R/b300/<时间戳>-b300-quick`。停止写入后，填写 `R/RUNS.md`，执行 `repro/docs/delivery.md` 的“B300 原始实验记录归档”。保存本次所有尝试、四次启动的完整日志、每个窗口的请求、功率、GPU 归属和执行证据。失败或受阻也要归档已有文件，标为 INCOMPLETE。
8. 服务退出且主报告完成后，在仓库根目录执行 `bash repro/packaging/records.sh <实际运行目录名> COMPLETE`，将尖括号和其中的说明一起替换为本次目录名。命令在副本中生成指标、封存原始目录并解压校验。成功时核对 4 次启动、26 个负载点、13 对 OFF/ON。保留原始目录。若命令失败，按归档章节处理 INCOMPLETE。仓库的 `bash run.sh pack` 会跳过 B300 实测目录。

9. 检查 `payload/metrics/<运行目录>/report.md`、`fields.csv` 和 `quality.json`，报告有效样本数、缺项和能耗复核原因。核对 `scheduler.csv` 中各卡两种角色的回放证据以及实际接受长度样本。只有原日志可证的字段才能给出数值。禁止添加分析器、实时转发或额外采样影响正式计时。

## 排错及完成条件

- 只修改本机配置和必要的实验脚本。保持官方插件目录、固定 SGLang 源码和内核原样。修复后校验上游哈希，重跑受影响的短测。保持 OFF/ON 可比，保留失败目录及每次启动日志。
- 检查 TP0–3 各自 target 和 draft 的激活、图捕获与真实请求期间回放证据。检查实际 batch、未命中的形状、回退和超时。缺 rank、证据不足或正确性门槛失败时，先排错，标明无效窗口。按原门槛检查 GSM8K 32 题两组各自 >85% 且 ON 答对数不下降，说明前 8 题与示例存在重合。
- 每个负载报告两臂成功和失败数、实际并发峰值、解码速度、窗口吞吐、TTFT/E2E P95、能耗及相对变化。分别说明哪些并发观察到收益、持平或回退。按单对短测解释，标注与官方 PR 提示集及测量口径的差异。
- 最终回复列出原始记录压缩包和 .sha256 在 B300 上的绝对路径、大小、SHA256、解压校验结果和包内实测目录。附本机配置摘要、软硬件版本、模型版本及校验、四卡证据、开关差异、报告位置和各负载成功与失败数。标清实测通过、失败、受阻和待验证项。
- 可恢复的问题自行修复并重试，受阻时继续完成独立检查。若确实缺少权限、资源或资产，请给出具体错误、相关日志、已尝试修复和恢复命令。无需再次确认计划。
