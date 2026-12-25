# 迁移和复核

## 直接解压

在交付目录执行以下命令。需要一台有四张 B300 的 Linux 主机，确保能访问 GitHub、PyPI、Hugging Face 和 codeload，或将相应缓存放入配置目录。先准备 Python 3.12、CUDA 13 工具链、驱动、gcc/g++ 及本机可用的 NVLink。

```bash
sha256sum -c *-handoff.tar.gz.sha256
tar xzf *-handoff.tar.gz
cd sgl-nvidia-mega
sha256sum --quiet -c SHA256SUMS
cp -n repro/configs/local.example.env repro/configs/local.env
```

填写可写 ENV_ROOT、MODEL_ROOT、四张 GPU 的 GPU_LIST、服务 PORT、CUDA_HOME。先执行 findmnt 和 df -hT，按[权重准备说明](../data/fetch/README.md)把共享盘及本地模型目录填入 MODEL_SEARCH_ROOTS，运行 `bash run.sh fetch --scan`。完整副本可用 MODEL_PATH 直接复用。缺片先查其他副本，所有本机来源均不可用时才联网补缺。可覆盖 DATA_ROOT、RESULTS 和 PYTHON_B。目录含空格时按 shell 语法加引号。修改配置后，运行 `bash run.sh b300-quick`。只看命令和开关差异可加 `--dry-run`。按本次运行输出的目录名查看 report.md、metrics.json 和 rounds.csv。按下文归档原始实验记录。

## 从公开仓库克隆

公开仓库提供固定的插件源码。实验入口和脚本随 `repro.patch` 交付。将补丁及校验文件放在克隆目录的上一级，执行下面的命令。仓库提交和 SGLang 修订见 manifests/sources.json。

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

HTTPS 匿名克隆、切到固定提交、应用补丁均可在空 Git 用户配置下执行。无需 git config user.name 或 user.email。B300 用独立目录，实验期间固定提交。

填写配置后运行相同入口。增量包含 run.sh 和 repro 下的实验代码、锁、清单与原始 trace。完整压缩包额外包含 H100 实测记录。原仓库 README.md 属于固定源文件，复现入口文档见 repro/README.md。

## B300 原始实验记录归档

**实验结束后，在 B300 本机生成以下两个文件。**

- `B300-<运行目录名>-<状态>.tar.gz`，包含 `payload/results/b300/` 下本次所有原始实验记录、失败尝试及重试、日志、计划、配置摘要、冻结输入、已有报告和逐文件校验清单。
- 同名的 `.tar.gz.sha256`，用于校验压缩包。

在本机新目录解压并核对全部文件后即完成归档。实验通过与否另见 `payload/STATUS`。仓库入口 `bash run.sh pack` 用于制作实验开始前的交接包，跳过 `results/b300/`。

### 确定本次范围

1. 新实验在 `repro/configs/local.env` 给 `RESULTS` 填一个独立、可写的空目录。已跑过的实验直接用当时的目录。默认值 `results` 对应仓库下的 `repro/results`，相对路径以 `repro/` 为基准。下文用 `R` 表示解析后的绝对路径。
2. 执行 `bash run.sh b300-quick --dry-run` 保存计划，再执行 `bash run.sh b300-quick`。记录本次打印的 `R/b300/<时间戳>-b300-quick`。重试保留原目录。等服务退出、分析结束、文件停止写入再打包。
3. 在 `R/RUNS.md` 写明本次运行目录名、每次尝试的状态、选用哪次 OFF/ON、四卡型号与版本、配置摘要、模型 revision 和复用情况、各负载成功与失败数、受阻原因及恢复命令。注明交接包或补丁的 SHA256。若启用自定义目录，记录实际路径。配置摘要中省略凭据。保留原始日志的完整字节，`window.json` 中的偏移指向 `server.log`。
4. 服务和日志写入结束后，从仓库根目录执行下一节命令。使用本次真实目录名，重试沿用同一结果根目录。目录以实验时的 `repro/configs/local.env` 为准。

### 生成并验收原始记录包

```bash
bash repro/packaging/records.sh 20261225T120000-b300-quick COMPLETE
```

将示例目录名替换为实际目录名。执行前确认 `python3 -V` 至少为 3.10，确保可用空间足够保留暂存、压缩包和解压副本。该命令读取本次 `RESULTS`，在仓库上一级创建独立的 `b300-artifacts.*` 目录。若更改了配置，先恢复本轮结果根目录。命令按顺序完成以下检查。

1. 复制 `RUNS.md`、所有实测尝试、启动和准备日志、计划、冻结清单、请求、功率、GPU 进程归属、开关证据与原报告。排除模型、虚拟环境及 local.env。
2. 逐个核对 4 次启动、26 个测量点、13 对 OFF/ON、正确率、四卡执行文件、请求 SHA256 和日志偏移。在副本上执行 [指标复算](../analysis/README.md)。`payload/metrics/<运行目录>/` 是派生表，`payload/results/b300/` 保留全部原始记录。附带离线脚本、锁和运行配置。
3. 生成包内 `SHA256SUMS`，打包后在 `verify/` 重新解压，对比原始目录并逐个校验文件。记录控制台输出的两个文件的本机绝对路径、字节数、SHA256 与验收状态，保留原目录。核对 `metrics/<运行目录>/quality.json` 中的质量提示，`REVIEW` 要在实验摘要说明原因。

受阻、缺配对或完整性检查失败时保留现场，使用同一运行目录名将第二个参数改为 `INCOMPLETE`。如果运行目录尚未创建，把首个参数改为 `NO_RUN`。失败包带已有材料和诊断，阻断正式性能比较。保留原始错误、已尝试修复和恢复命令。

### 独立复核

打包时已自动校验。如需日后独立复核，在含同一轮压缩包和 .sha256 的目录执行以下命令。校验失败时检查文件是否配套，并从原始目录重新打包。

```bash
set -euo pipefail
files=(B300-*.tar.gz)
[[ ${#files[@]} == 1 ]]
file=${files[0]}
sha256sum -c "$file.sha256"
work=$(mktemp -d "$PWD/checked.XXXXXXXX")
tar -xzf "$file" -C "$work"
cd "$work/payload"
sha256sum --quiet -c SHA256SUMS
cat STATUS RUNS.md
ls -ld results/b300/*-b300-quick || echo "核对 INCOMPLETE 的中断阶段"
```

按 `STATUS` 中的目录名核对 `results/b300/<运行目录>/` 和四次启动的原始文件。实验结论以该次运行的门禁、原始证据和报告为准。保留压缩包原件，后续在副本上按[分析说明](../analysis/README.md)复核。

## H100 交接包验收和打包

在解压目录校验 SHA256SUMS 后，H100 填写 repro/configs/h100.local.env，按需覆盖 H_PROJECT、H_MODEL、GPU_LIST、PORT。用下列命令核验环境和可迁移性。analyze 使用包内最近一次已完成的 A/A。short 独立启动并发送一个短请求。

```bash
bash run.sh env h100 --check
bash run.sh fetch --verify --metadata-only
bash run.sh prepare --verify
bash run.sh short
bash run.sh analyze --mode h100-quick
bash run.sh b300-quick --dry-run
bash run.sh test
```

`bash run.sh pack --dest /absolute/path` 在仓库外生成压缩包和 SHA256。每次检查固定上游所有受控文件。默认包括最近一次已分析的 H100 短测、快速验证和日志。只打源码用 `--code-only`。本机覆盖文件、虚拟环境、模型、下载缓存和 Git 历史均外置。验收后的改动需要重新打包。
