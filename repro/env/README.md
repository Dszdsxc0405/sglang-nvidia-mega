# 环境重建

- `bash run.sh env h100 --probe` 检查主机。H100 使用 Python 3.10、uv、CUDA 12.8、Linux x86_64。先运行 `bash run.sh env h100`，再用 `bash run.sh env h100 --check`。本机从只读依赖缓存复制到一个新建 venv，校验已安装 RECORD 和 SGLang 源码清单。可选缓存参数 H_CACHE 和 H_SOURCE 在 configs/h100.env。离线搬迁保留环境根目录。若不复用缓存，安装采用 env/h100.lock，torch 锁为 cp310 cu128，环境检查拒绝 SGLang 源码漂移。
- B300 主机准备 Linux x86_64、glibc ≥2.28、Python 3.12、CUDA 13 命令行工具和头文件、支持 CUDA 13 的驱动、gcc/g++、四卡 NVLink、可写文件系统、足量主机锁页内存及 /dev/shm。H100 上可运行 `bash run.sh env b300 --prepare-only`，该分支无实卡检查，保留版本、入口、sm148、CLI、导入、工具链哈希。B300 实卡用 `bash run.sh env b300` 与 `bash run.sh env b300 --check`，加入 SM103、148 SM、P2P、矩阵算例、NCCL 四进程 all-reduce。B300 阶段用 Python 3.12，无权重安装时先构建 Python 部分，DSpark 及 CUDA Graph 专用编译在实际开服验证。
- 先核对 env/official.sha256，再拉取 manifests/sources.json 固定 SGLang 源码并验 tar SHA256。uv 用锁文件安装依赖，随后从项目专用临时副本构建官方插件以及 SGLang，采用 --no-deps --no-build-isolation，保留已有锁。SG 引擎关闭可选 Rust 扩展。B300 的 FlashInfer 源码与 spec 白名单一致才允许继续。编译测试 `bash repro/env/compile.sh` 需在 repro 目录按本模块脚本调用，详见 setup.sh。
- 失败先看 results/logs/env-*.log，修正 PATH、组合或磁盘后重跑同一命令。无完成标记会续装，环境损坏可更换 ENV_ROOT。请勿将本机 uv/torch/cuda 缓存加入移交包。首台机修复和实测覆盖见 docs/status.md。

## 安装顺序和制品

锁文件为 env/h100.lock、env/b300.lock，解析输入为 env/b300.in。B300 的 wheel 从 PyPI 由 uv 针对 cp312/x86_64 选择，每个版本带 SHA256 允许集合；H100 校验 dist RECORD 和源码清单，外部 wheel 以锁中的 URL 为准。定制源码见 manifests/sources.json，插件安装取仓库固定树。每台机使用独立环境，test 与服务共享同一客户端。程序输出依赖冻结表和按包解析版本。下载失败可以复用 uv 缓存重试。每个包作用和验证见 versions.md。
