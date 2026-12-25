# Git Commit 规范

采用 [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/)。

## 格式

```text
<type>(<scope>): <description>

[可选正文：说明原因、主要改动和验证情况]
```

`type`、说明必填；`scope`、正文可选。冒号使用英文，后面留一个空格。
不兼容变更在冒号前加 `!`，或使用 `BREAKING CHANGE:` 尾注说明迁移方式。

## type：改动类型

| type | 用途 |
| --- | --- |
| `feat` | 新增功能 |
| `fix` | 修复错误 |
| `docs` | 文档变更 |
| `refactor` | 重构，不改变行为 |
| `perf` | 性能优化 |
| `test` | 测试变更 |
| `build` | 构建、打包或依赖变更 |
| `ci` | 持续集成配置 |
| `style` | 仅格式调整 |
| `chore` | 其他维护工作 |
| `revert` | 撤销提交 |

## scope：影响范围

| scope | 范围 |
| --- | --- |
| `energy` / `profiler` | 能耗计算 / 采集与 profiling |
| `scheduler` / `dynamollm` | 调度器 / DynamoLLM 基线 |
| `benchmarks` / `datasets` | 评测流程 / 数据集 |
| `env` / `scripts` | 环境配置 / 运行脚本 |
| `docker` / `deps` | 容器 / 依赖 |
| `repo` | 仓库级规范与维护 |

选主要影响区域即可；可按需要增加 scope，不必填写完整路径。

## 写法约定

- type、scope 使用小写；标题默认英文、动词开头，建议不超过 72 个字符。
- 标题写清具体改动，避免 `update code`、`fix bug`，末尾不加句号。
- 按用途组织提交；相关路径和环境适配可以合并，不必按文件拆分。
- 简单改动只写标题；复杂改动补充简短正文，如实说明验证情况。

## 示例

```text
feat(benchmarks): add native execution and Vanilla baseline support
fix(profiler): include pipeline GPUs and use H100 clock profiles
docs(repo): add commit conventions and energy evaluation notes
chore(repo): disable scheduled Dependabot updates
```

## 源码管理

`projects/` 采用普通源码目录，源码随主仓库管理。上游提交、依赖和用户批准的补丁记录在 `projects.lock.json`，官方原始文件清单在 `projects.upstream.json`。旧实验补丁位于项目外归档；当前仅应用用户批准的 Hopper 格式串单行修复。新增实验代码放在 `scripts/`。
