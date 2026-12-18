# MemoryBear 记忆基准评测

[English](README.md) | **中文**

**MemoryBear** 是 **RedBear AI** 打造的新一代 AI 记忆系统。它的核心突破在于超越了传统"静态知识存储"的局限：受生物大脑认知机制的启发，MemoryBear 构建了一套贯穿**感知 → 提取 → 关联 → 遗忘**全生命周期的智能知识处理框架。

与把知识当作静态数据来检索的传统记忆工具不同，MemoryBear 模拟海马体的记忆编码、大脑新皮层的知识固化，以及基于突触修剪的遗忘机制——让知识具备类生命的动态演化特性，也让 AI 与用户的关系从被动查询转变为主动的认知协助。

本仓库记录了我们在两个公开长期记忆基准上对 MemoryBear 的评测。我们公开实际运行的评测代码、逐题检索记忆及复现脚本，支持基于发布的检索结果重新执行答案生成和判分。

## 评测结果

> **评测适用版本**：以下成绩来自 MemoryBear 内部完整版本，部分算法与功能尚未在开源版中开放。

| 基准 | 题数 | 主要结果 |
| ---- | ---: | ------- |
| **LongMemEval**（ICLR 2025） | 500 | LLM-judge 准确率 **95.0%** |
| **LoCoMo**（ACL 2024） | 1,986 | LLM-judge 准确率 **91.5%** · token-F1 **0.675** |

两项评测均沿用基准自带的 judge 协议与评分代码，未做任何修改。完整的分题型/
分类别表格、详细配置与发布产物：**[docs/results.md](docs/results.md)**。逐题
发布产物同时镜像在 Hugging Face 数据集：
[redbearai/MemoryBear_eval_result](https://huggingface.co/datasets/redbearai/MemoryBear_eval_result)。

## 快速开始

依赖：[uv](https://docs.astral.sh/uv/) 和一个 LLM API key
（任何 OpenAI 兼容的服务商都可以，端点通过 `LLM_BASE_URL` 设置）。

```bash
cp .env.example .env               # 填入 LLM_API_KEY

uv run src/lme/reproduce.py        # LongMemEval（500 题）
uv run src/locomo/reproduce.py     # LoCoMo（1,986 题）
```

每个脚本直接基于发布的 retrieved memories 运行
（`results/<benchmark>/memorybear/*_retrieved_memories.json(.gz)`，即我们评测时
MemoryBear 逐题返回的上下文原文）：把它们交给 reader 大模型，再按基准原版协议
判分——无需访问 MemoryBear 服务。两个脚本都支持断点续跑，结束时打印分类别成绩表，并接受
`--reader-model` / `--judge-model` / `--workers` / `--force` 参数。

如需查看原始评测数据集：

```bash
uv run data/lme/download_lme.py        # LongMemEval 数据集（约 277 MB，来自 Hugging Face）
uv run data/locomo/download_locomo.py  # LoCoMo 数据集（约 2.8 MB，来自 GitHub）
```

## FAQ

### 评测成绩基于哪个版本的 MemoryBear？

当前发布的成绩来自 MemoryBear 内部完整版本，部分算法与功能尚未在开源版中开放。评测所用的记忆检索结果来自该内部版本。独立部署开源版进行完整评测时，请记录开源版本、服务配置和模型配置。

### LongMemEval 的 95.0% 具体衡量什么？

该成绩是基于 LongMemEval-S Cleaned 全量 500 道问题的 LLM Judge 问答准确率。评测包含记忆写入、检索、答案生成（Reader）和答案评分（Judge）四个阶段，官方结果使用 `qwen3.7-plus` 作为 Reader 和 Judge，Temperature 为 0。检索召回率、问答准确率和检索延迟是不同的指标，具体配置见 [docs/results.md](docs/results.md)。

### 为什么更换模型后会得到不同的评测成绩？

Reader 会根据召回的记忆生成答案，Judge 会根据评测协议判断答案是否正确。即使检索内容相同，不同 Reader 的理解与推理能力、不同 Judge 的评分尺度也可能影响最终成绩。建议使用相同的模型版本、提示词、采样参数和裁判设置进行对比；Temperature 为 0 时，模型输出也可能存在少量波动。

如希望接近官方配置，请在 `.env` 中填写对应服务商的 `LLM_API_KEY` 和 `LLM_BASE_URL`，运行：

```bash
uv run src/lme/reproduce.py --reader-model qwen3.7-plus --judge-model qwen3.7-plus
uv run src/locomo/reproduce.py --reader-model qwen3.7-plus --judge-model qwen3.7-plus
```

如已有使用其他评分配置的缓存结果，可加 `--force` 重新运行。

### 当前公开的复现流程覆盖哪些阶段？

本仓库公开了逐题检索记忆、模型回答、评分结果及评测代码。一键复现脚本基于已发布的检索记忆重新执行答案生成和评分，运行时无需连接 MemoryBear 服务。

完整端到端复现还需要从原始对话重新写入记忆、执行检索，并保存相应结果。由于官方评测使用内部完整版本，这两个阶段目前需要相应的 MemoryBear 服务，部分内部能力及写入清单尚未开放。评测流程详见 [docs/pipeline.md](docs/pipeline.md)。

### 如何公平比较不同系统的 Benchmark 结果？

建议统一数据集及其版本、题目覆盖范围、模型配置、提示词和评分协议，并注明所使用的记忆系统版本。LoCoMo 的 LLM Judge 准确率与 Token-F1 反映不同的评价口径，比较时应采用相同指标。对于覆盖对抗性问题数量不同的结果，建议在相同的题目子集上重新计算综合分数。

## 文档

| 文档 | 内容 |
| ---- | ---- |
| [docs/pipeline.md](docs/pipeline.md) | 四段式流水线（写入 → 检索 → 作答 → 判分）与设计原则 |
| [docs/results.md](docs/results.md) | 完整成绩表、评测配置、发布产物、验证方法 |
| [src/lme/README.md](src/lme/README.md) | LongMemEval 流水线详解（取记忆 → 作答 → 判分） |
| [src/locomo/README.md](src/locomo/README.md) | LoCoMo 流水线详解（双库检索、rerank、LoCoMo 评分） |

## 仓库结构

```
├── docs/               流水线与结果文档（英文）
├── src/
│   ├── lme/            LongMemEval 评测代码 + reproduce.py
│   └── locomo/         LoCoMo 评测代码 + reproduce.py
│       └── task_eval/  LoCoMo 官方评分代码（逐字 vendor）
├── data/
│   ├── lme/            数据集下载脚本（数据集本身已 gitignore）
│   └── locomo/         数据集下载脚本（数据集本身已 gitignore）
├── results/
│   ├── lme/            按系统分目录的发布产物（memorybear/ 及基线系统）
│   └── locomo/         按系统分目录的发布产物（记忆为 gzip）
├── manifests/          内部写入 manifest（仅占位）
└── .env.example        复现只需一个 LLM_API_KEY
```

## 声明

基准相关组件分别按上游项目的许可使用——LongMemEval（MIT）与 LoCoMo
（CC BY-NC 4.0），详见 [NOTICE](NOTICE)。基准数据集不在本仓库分发——
`data/` 下的脚本会从官方渠道下载。

## 联系我们

关于 MemoryBear 或评测的问题，请联系 RedBear AI 团队。
