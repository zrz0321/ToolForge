# ToolForge

## 当前进度 · Step 3 预热 SFT

首轮 LoRA 训练和评测已完成。下一轮将验证加入 No-call 样本后，模型能否在保留工具调用准确率的同时，减少不必要的调用。

- [x] Step 1 · 整理 xLAM 数据，构造 Qwen3 工具调用对话模板
- [x] Step 2 · 使用 vLLM 完成原始模型的 0-shot 和 3-shot 基线评测
  - [x] Step 2.1 · 实现格式校验、工具序列匹配、参数名检查和逐字符匹配
  - [x] Step 2.2 · 固定训练集、偏好样本池、验证集和三个测试集
- [x] Step 3 · 使用 2,000 条正样本完成首轮 LoRA 预热训练和复测
- [x] 在训练和测试中加入两类 No-call 样本，分别覆盖无可用工具和无需工具的问答
- [ ] 使用混合样本重新训练，在同一新版测试集上对比两轮模型的表现
- [ ] Step 4 · 全量 SFT

### 如何进行实验

首次运行时，按 [Colab 运行指南](docs/Colab.md) 在 CPU 上构建环境并打包到 Google Drive。已有归档可跳过这一步。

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

1. 2000 的训练样本，一轮 Lora 训练已经可以让摸模型基本掌握工具调用：格式合规~99%，工具序列匹配～97%，逐字符acc：in distribution 76.8%, out distribution 80.6%
2. 模型总是倾向于调用工具，no call test 准确率为 0，几乎总是调用工具。因此后续训练将构造 no call 数据集，包含无需进行工具调用的情况以及提供的工具与问题不匹配的情况
3. 目前的目标仍是训练工具调用专用模型，后续可以将工具调用返回的结果“包装”后送回给原模型进行测试？

---

以下部分还未完善，请忽略

### Step 4：全量 SFT

使用大量数据进行全量 SFT，观察模型表现效果。
