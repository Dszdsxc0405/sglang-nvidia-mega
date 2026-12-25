# 资产与续传

`bash run.sh fetch --list` 查看固定文件集合和字节数。默认 fetch 拉取六个小文件和两个数据文件，H100 工作不触碰目标权重。运行 `bash run.sh fetch --models --metadata-only`，再执行 `bash run.sh fetch --verify --metadata-only`。允许清单、大小硬限制、卡数和型号门禁均在 data/fetch/assets.py。列表由 Hugging Face API 对固定 revision 及 blobs=1 查询获得。小文件比对 Git blob ID 或 LFS SHA256，再与 safetensors 索引逐名比对。权重路径位于 MODEL_PATH。缺片只列入 results/assets.json，清单中的 size、lfs.sha256 可在 manifests/model.json 逐一核对。H100 本地 Qwen3-8B 的精确版本及校验记录在 manifests/h100.json。

## B300 准备权重，先查共享存储和本机磁盘

**在 B300 Agent 所在机器上，先扫描所有可用的共享挂载、硬盘和已有缓存，最后才考虑联网。** 在执行 b300-quick、b300-all 或任何拉取模型的命令前完成以下检查。目标固定为 deepseek-ai/DeepSeek-V4.1-Flash-1017，revision 为 08c8657f02291e11b6f6b63e0e16014f8e748518。详见 repro/manifests/model.json。

1. 运行 `findmnt -rn -o TARGET,FSTYPE` 和 `df -hT`，核对团队共享存储、网络盘、挂载的本地 SSD/NVMe 及模型所在盘。检查本机模型配置、HF_HOME、HF_HUB_CACHE、默认 ~/.cache/huggingface/hub 和 ModelScope 缓存。共享盘暂未挂载或权限异常时先排查可恢复问题，再检查其他副本。
2. 复制 repro/configs/local.example.env 为 local.env。MODEL_ROOT 指向本机可写目录。把上一步查到的模型根目录加入 MODEL_SEARCH_ROOTS，按冒号分隔。请使用实际目录，示例如下。扫描搜索各起点下最多六层，保留原始缓存路径，跳过子目录软链接。更深的路径、挂载别名或软链接可把实际目录直接加入搜索列表。

   ```bash
   MODEL_SEARCH_ROOTS="${MODEL_SEARCH_ROOTS:+$MODEL_SEARCH_ROOTS:}/mnt/shared/models:/data/models:/mnt/hf/hub"
   ```

3. 在仓库根目录执行 `bash run.sh fetch --scan`。它只列候选目录和匹配的分片文件名数量，不联网、不打开权重、不写入候选目录。核对 scan unavailable、scan error、候选目录及遗漏的挂载。名字和数量只用于筛选。HF 缓存请定位到 snapshots 下包含索引的快照目录。
4. 找到完整副本时，可设置 MODEL_PATH 为该目录的绝对路径，支持只读共享盘。明确填写的 MODEL_PATH 按只读源处理，缺失或损坏会中止。若有多份残缺副本，请取消 MODEL_PATH，将各副本放入 MODEL_SEARCH_ROOTS，选择独立、可写的 MODEL_ROOT。程序在工作目录为通过校验的文件创建软链接，运行期间保持源盘挂载。遇到工作目录内已有损坏文件时，请改用干净的 MODEL_ROOT 并把旧目录列为候选源。
5. `bash run.sh b300-quick` 和 `bash run.sh b300-all` 的完整模型准备步骤会再扫描配置的范围。逐项按固定清单核验小文件、索引和全部分片的大小及哈希，先尝试其他本地副本。**只有所有本机候选都缺失、无法读取或校验失败时，才按固定 revision 联网补取仍缺的文件。** 仅凭默认目录为空不能判定机器缺少模型。模型下载限于四卡 B300。数据集和软件依赖有各自的缓存与获取流程。

日志中保存扫描范围、命中路径、不可用原因、local scan complete 的未命中清单和下载记录。结束后结合日志和 repro/results/model-preparation.json 汇报权重来源、实际下载的分片与字节数。完整复用时分片下载量应为 0。全量校验需要读取约 510 GB，优先使用带宽足够的存储。

## 独立获取和校验

按上文完成 B300 存储盘点，确认四张可见卡且硬件约束满足后运行

```bash
bash run.sh fetch --models --full
bash run.sh fetch --datasets
bash run.sh fetch --verify --full
bash run.sh prepare
```

预置完整目录时，在本地配置里指向那个包含 config.json、索引和全部分片的目录。续传优先从同一目录 .partial 继续，校验成功才原子重命名。缺失或损坏时先查其他本地副本，verify 只读检查权重。遇到 ENOSPC/权限问题先查该挂载点，调整目录或空间再执行同一命令。准备完整权重后会再检查元数据及文件身份，模型加载时只读本地文件。仓库公开，可通过本机 HF_TOKEN 增加可用额度。

`bash run.sh fetch --datasets` 获取固定提交的 GSM8K test 和官方评分脚本。DATA_ROOT 有离线缓存时可以在本机直用，同时核对 workloads/SHA256SUMS 和两个 trace。自测恢复命令为 H100 下执行 `cd repro && MACHINE=h100 bash -c 'source env/paths.sh; python -m data.fetch.probe'`。
