# ToolForge

## 当前进度 · Step 4 数据构建与 10k 对照实验

LoRA-v2 用 200 条 No-call 样本替换等量正样本。新版 No-call 测试的逐字符匹配从 0/200 提高到 200/200，ID 与 OOD 合计从 787/1,000 变为 785/1,000。后续实验以 v2 为对照。

- [x] Step 1 · 整理 xLAM 数据，构造 Qwen3 工具调用对话模板
- [x] Step 2 · 使用 vLLM 完成原始模型的 0-shot 和 3-shot 基线评测
  - [x] Step 2.1 · 实现格式校验、工具序列匹配、参数名检查和逐字符匹配
  - [x] Step 2.2 · 固定训练集、偏好样本池、验证集和三个测试集
- [x] Step 3 · 完成小规模 LoRA 预热和零样本复测
  - [x] v1 使用 2,000 条工具调用正样本
  - [x] v2 使用 1,800 条正样本、100 条无可用工具样本和 100 条无需工具的问答
  - [x] 用新版 No-call 测试集复测原模型和 v1，完成三组对照
  - [x] [分析 v2 的 195 条工具序列匹配但逐字符不匹配的样本](docs/Step3.md)
- [ ] Step 4 · [全量数据 LoRA 实验计划](docs/Step4.md)
  - [x] 实现固定评测集的训练池扩展、公开问答筛选和 v2 适配器继续训练
  - [ ] 在 Colab CPU 上盘点可用训练量，构建 10k 并抽查新增问答
  - [ ] 对照直接训练 10k 和从 v2 继续训练 8k
  - [ ] 在 Colab 验证 Drive 检查点恢复
  - [ ] 完成规模对照和 0-shot 复测

### 如何进行实验

已有 Step 3 归档、`sft-lora-v2` 和 `eval-lora-v2` 的实验，在 Colab CPU 挂载 Drive 并同步代码后执行以下命令。默认启用限非商业用途的 No Robots。数据来源、抽查和 GPU 命令见 [Step 4 操作指南](docs/Step4.md)。

```bash
cd /content/ToolForge
./colab/runtime.sh restore                  # 仅新运行时需要
./colab/runtime.sh prepare-step4            # 生成 10k 并自动保存到 Drive
```

首次运行时，按 [Colab 运行指南](docs/Colab.md) 在 CPU 上构建环境并打包到 Google Drive。下列命令用于 Step 3 的 2,000 条预热实验。

在 Colab GPU 运行时挂载 Google Drive，用 Git 将代码同步到 `/content/ToolForge`，然后在终端运行以下命令。

```bash
cd /content/ToolForge
./colab/runtime.sh restore                  # 每个新运行时只需恢复一次
./colab/runtime.sh run --smoke              # 先用少量样本试跑
./colab/runtime.sh run --mode lora          # 试跑成功后启动正式实验
```

正式实验依次完成原模型评测、LoRA 训练和复测，训练前后默认都只做 0-shot 评测。各阶段成功后自动保存到 `MyDrive/ToolForge/runs/`，打开对应目录的 `report.html` 即可查看结果。

[项目计划书原文](docs/ToolForge.md) · [Colab 运行指南](docs/Colab.md) · [实验配置](configs/experiment.yaml)

## 项目计划书

### 核心目标

对小模型进行工具调用的后训练，提升其工具调用的能力，探究不同方法的效果，同时交付一个推理系统，能运行我们微调后的小模型。

### 模型与训练框架

拟采用 Qwen3-1.7B 作为 base model，之后可考虑拓展到 Qwen3-4B，使用 Transformers 加载模型；使用 trl 作为 SFT 训练框架，包括 DPO；使用 PEFT 进行 LoRA，QLoRA 微调；训练后端采用 PyTorch + Accelerate；对于 GRPO（如果之后需要使用），则采用 verl ；推理系统使用 vLLM；

使用 WandB 记录关键信息，使用 YAML/Hydra 记录配置。

我们的实验将在 google colab 上进行，预计使用单卡 A100 （如果能拿到）。

初步实验先不启用 thinking 模式。

### 数据集

采用 [Salesforce xLAM-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) 作为单轮（仅）工具调用数据集。对于通用 agent 表现，还需要进一步引入/或者尝试构造多轮对话工具调用数据集。

或许可以考虑，对 xLAM-60k 中的工具调用，撰写程序返回其需要的值，再根据这些值构造单轮/多轮自然对话数据集。

### Sketch

SF T -> 学习工具调用，先构造一个“专用“仅进行工具调用的模型，测试效果。

后续对比 LoRA, QLoRA, RL 等方法的效果。后续尝试多轮通用对话 agent 的训练

### Step 1：数据整理与输入构造

将数据整理成：

```
<|im_start|>system
You are a function-calling assistant.

Available tools:
<tools>
{"name":"get_weather", "description": ...}
</tools>
<|im_end|>
<|im_start|>user
What is the weather in Shanghai?
<|im_end|>
<|im_start|>assistant
<tool_call>
{"name":"get_weather","arguments":{"city":"Shanghai"}}
</tool_call>
<|im_end|>
```

这样的 Qwen-like 对话形式，用 \<tool\> \</tool\> 以及 \<tool_call\> \</tool_call\> 等关键字形式标识出工具调用。

上述是完整的一份对话，若在测试阶段，则不将 tool call 部分（参考答案）加入样本中

### Step 2: 构造通用 vllm 推理引擎，测试原始模型的表现效果

使用 vllm 引擎，实现模型的加载与批量推理。

测试 zero-shot/few-shot 原始模型在该数据集下的表现。

如何评估？**评估方法值得进一步细探究**

格式正确性 -> 是否学会使用工具 -> 正确性；

### Step 2.1: 如何评估模型生成的回答是否符合要求？

- 格式正确性：生成的回答能否被解析，是否有回答格式崩坏
- 是否学会使用工具：\<tool_call\> \</tool_call\> 等关键字是否出现，各个domain的参数名称是否表述正确
- 正确性：最初版本可以是字符精确匹配，工具调用的相关参数是否允许顺序切换？还是逐字符匹配合适

### Step 2.2: 初步实验数据集划分

初步实验先不使用全量数据集，按下表数量划分并固定：

| Split                  | 初期使用数量 |
| ---------------------- | ------------ |
| SFT Training           | 2,000        |
| Preference Mining Pool | 1,000        |
| Validation             | 200          |
| ID Test                | 500          |
| OOD Test               | 500          |
| No-call Test           | 200          |

### Step 3: 预热 SFT

不实用全量数据集，使用少量数据，进行全参数 SFT/部分参数 LoRA，让其学会工具调用

Loss 先采用逐 token CE loss.

格式正确性，是否学会工具在少量预热后能否被掌握

### RESULTS

1. LoRA-v1 用 2,000 条工具调用正样本训练一轮。ID 和 OOD 的逐字符匹配率分别为 76.8% 和 80.6%，但在新版 No-call 测试中，200 条样本有 198 条生成了成对的工具调用标签，未正确拒绝任何一条。
2. LoRA-v2 将其中 200 条替换为两类等量的 No-call 样本。新版 No-call 逐字符匹配率达到 100%，ID 和 OOD 分别为 77.0% 和 80.0%。1,000 条需要调用工具的样本中有 5 条误拒绝。
3. 目前的目标仍是训练工具调用专用模型，后续可以将工具调用返回的结果“包装”后送回给原模型进行测试？

---

### Step 4 · 全量数据 SFT

固定 Step 3 的评测集与 OOD 预留工具，逐步扩大 LoRA 训练数据量。以 v2 为基线，比较逐字符匹配、参数差异、No-call 能力及训练成本。
