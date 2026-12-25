# SGLang 官方 NVIDIA MegaKernel · 4×B300

仓库的 `sgl_nvidia_mega/` 使用 PR #35 合并提交。实验入口位于仓库根目录，新增代码在 `repro/`。从[指定公开仓库](https://github.com/Dszdsxc0405/sglang-nvidia-mega.git)拉取时还需应用交付包中的增量，见 [克隆与离线迁移](docs/delivery.md)。

B300 Agent 先读[操作指令](docs/B300-AGENT.md)，按其中的顺序准备本机配置和权重。

## 快速开始

先复制并填写 `repro/configs/local.env`。**在 B300 上先查共享盘、硬盘和缓存。** 用 `findmnt -rn -o TARGET,FSTYPE`、`df -hT` 盘点挂载，将可用模型目录填入 MODEL_SEARCH_ROOTS。按[权重准备说明](data/fetch/README.md)扫描并复用，只有本机副本都无法提供有效文件时才联网补缺。

```bash
sha256sum -c SHA256SUMS --quiet
cp -n repro/configs/local.example.env repro/configs/local.env
# 按本机情况编辑 repro/configs/local.env，填入共享盘和本机模型目录
bash run.sh fetch --scan
bash run.sh b300-quick --dry-run
bash run.sh b300-quick
```

最后一行搭建环境、预检四卡、获取和校验资产、生成请求、启动 OFF/ON、检查答题及各 rank 执行证据、生成结果。多并发验证用 2、4、8、12 和 16。首轮只跑短测。首次在 B300 加载必须有全部权重。

**最终产物**  短测结束后，按[原始实验记录归档](docs/delivery.md#b300-原始实验记录归档)执行 `bash repro/packaging/records.sh <运行目录名> COMPLETE`，在 B300 本机生成包含本次 `RESULTS/b300/` 全部尝试的压缩包和 .sha256，解压校验后记录绝对路径。

H100 本机用 `bash run.sh env h100`、`bash run.sh fetch`、`bash run.sh prepare --verify`、`bash run.sh h100-quick`。本机覆盖写入 `repro/configs/h100.local.env`。

## 导航

[环境与锁](env/README.md) · [资产](data/fetch/README.md) · [冻结清单](data/prepare/README.md) · [服务和门禁](runner/README.md) · [结果分析](analysis/README.md) · [打包与验收](docs/delivery.md) · [本次实测记录](docs/status.md)

所有命令在仓库根目录执行。运行目录见 `repro/results/<机器>/`，通过后会有 `COMPLETE`、`metrics.json`、`rounds.csv`、`report.md`。
