# 验证记录

## 实机通过

- 从 https://github.com/sgl-project/sgl-nvidia-mega 克隆，固定 b61745efcd99cbe9f5d350a2e07a926dfff0a33b。按 env/upstream.sha256 对照上游 239 个文件。增量在根目录 run.sh 和 repro/。服务端依赖固定 c10e0e17735f7981c7cc46891eed6908b7701e58，来源及散列见 manifests/sources.json。
- 实际环境 /team/xyq/envs/sgl-official/h100，另从空目录建立 /team/xyq/envs/sgl-official/rebuild/h100。Python 3.10，Torch 2.9.1+cu128，SGLang 0.5.7，179 项依赖通过检查。缓存复制后检查 RECORD 和引擎文件，隔离重建记录见 results/logs/rebuild-clean.log。运行时为单张 H100。读取本地 /team/xyq/models/Qwen3-8B，修订 b968826d9c46dd6066d109eabc6255188de91218，同目录 tokenizer 与模板，BF16、TP1、YaRN 4×、131072 上下文。H100 仅用于客户端、服务、数据和统计验证。
- 短测目录 results/h100/20261224T112101-h100-quick。独立进程 A1、A2 各 28 个正式请求成功。每轮单请求 8，各长度并发 2 各 4，B600、H60_0622 各 2。全程 46 个历史请求、14 个预热均成功。窗口逐一保留功率、能量计数器及进程归属。两个服务完成所有响应后，清理超时触发进程组 SIGKILL，见各轮 stop.json 的 -9。另一路径重建环境执行 short 并在短请求结束后清理进程组，退出记录同样为 -9。切换长测到短测后，只对已完成短测离线统计。长测的原始片段、失败与重试见 results/logs/aa.log、interrupted.log、quick.log。
- 固定 deepseek-ai/DeepSeek-V4.1-Flash-1017，修订 08c8657f02291e11b6f6b63e0e16014f8e748518。H100 小文件目录 /team/xyq/models/DeepSeek-V4.1-Flash-1017。已核验 config.json, tokenizer.json, tokenizer_config.json, chat_template.jinja, model.safetensors.index.json, encoding/encoding.py。权重索引列出 48 片，总计 510,296,708,312 字节，目标权重下载为 0 字节。见 manifests/model.json、results/assets.json 和 results/logs/retry.log。强制 full 的 H100 探针在联网前被拒绝。
- GSM8K、评分脚本及原始 trace 校验通过。隔离副本移除评分文件后触发校验失败，默认拉取补回，随后缓存命中。两个 tokenizer 的完整请求清单可逐字节重建。manifests/inputs.sha256 保存本次固定参考。独立执行 bash run.sh prepare 后可在 repro 下执行 sha256sum -c manifests/inputs.sha256 复核。
- 迁移验收使用另一个绝对目录和独立重建环境，见 results/transfer/relocation.log。短请求和两轮 A/A 可用 bash run.sh analyze --mode short 和 bash run.sh analyze --mode h100-quick 重算。

## 仅预演和交叉编译

- B300 快速版四次启动，TP4，单请求和并发 2/4/8/12/16 成对。见 results/plan/b300-quick.json 和 switch.diff。H100 上 7 项门禁与故障注入测试通过，见 results/logs/gates.log。模拟输入包括部分 rank 缺失、未激活、开关差异、回退、超时、清理和恢复。
- B300 的 Python 3.12 锁解析完成，构建并试装官方插件和固定 SGLang Python 包。试导入插件、CuTe DSL 并核对 39 个默认 slot、插件入口及 FlashInfer 摘要。NVCC 对两个独立 CUDA 文件完成 sm_103a 离线编译。见 results/logs/b-wheel.log、b-compile-scan.log、precompile.log。源码核对后取副本构建，关闭可选 Rust 扩展并设置固定 SCM 构建版本。两台机器的版本差异见 env/versions.md。
- 本次以可行性和初步效果为限。复现用替代请求集，A/A 差异衡量测量波动。四卡短测须先看正确率及逐 rank 图回放，再看匹配负载的窗口吞吐、单请求解码、TTFT、能耗和实际并发。只测一对的结果属于初步对照。

## 已处理的问题和恢复

- GPU ownership changed 由同卡环境检查触发。现在隔离准备过程，服务独占测试 GPU。排空后用 bash run.sh h100-quick 重试。OSError [Errno 98] Address already in use 出现在第二次启动前，服务脚本已加入端口重用和监听检测，随后第二轮成功。正式重跑会新建结果目录。
- 首次恢复测试在已有工作目录的残留分片断言失败。改用临时隔离副本，确认分片防护和缺文件恢复。重跑见 data/fetch/README.md。失败长测记录只用于诊断。
- B300 完整依赖安装尚未通过。轻量构建环境导入 SGLang 报 ModuleNotFoundError: No module named 'orjson'，见 results/logs/b-cpu.log。锁内已包含 orjson。提前尝试下载并校验多个大型依赖 wheel，记录见 verified-wheel.log。按短测范围停止剩余下载。B300 执行 bash run.sh env b300 和 bash run.sh env b300 --check，核实所有包、服务 CLI、FlashInfer、CUDA、拓扑和 NCCL。检查通过后重跑 bash run.sh b300-quick。依赖可复用 uv 缓存。

## PENDING_B300

- 四卡环境、锁文件整体安装、入口导入及服务 CLI、NVLink、TP4、目标模型加载和主机侧 Engram。先盘点 B300 的共享盘、硬盘和缓存并执行 bash run.sh fetch --scan。按 data/fetch/README.md 优先复用完整目录或已有分片，只有本机候选都无法提供的文件才用 bash run.sh fetch --models --full 补取，校验用 bash run.sh fetch --verify --full。完整流程在模型准备后获取数据集。直接复用权重时设置 MODEL_PATH。
- 在四卡上执行 bash run.sh b300-quick。检查 target 与 draft 各 rank 的图捕获及实际回放、原生形状覆盖、输出评分、插件效果、多并发吞吐和能耗。若运行失败，检查最近一轮 server.log、activation.json、evidence.json 和环境日志，按相同入口重试。报告与原始数据保存在该次运行目录。可选长版入口 bash run.sh b300-all。
