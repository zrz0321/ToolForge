# ToolForge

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

### Step 3 · 为 GRPO 做预热 SFT

用 2,000 条样本进行 LoRA 训练，以逐 token 交叉熵监督工具调用和拒绝调用的格式。保留 LoRA-v2 适配器，供后续 GRPO 初始化策略模型。

### RESULTS

1. LoRA-v1 用 2,000 条工具调用正样本训练一轮。ID 和 OOD 的逐字符匹配率分别为 76.8% 和 80.6%，但在新版 No-call 测试中，200 条样本有 198 条生成了成对的工具调用标签，未正确拒绝任何一条。
2. LoRA-v2 将其中 200 条替换为两类等量的 No-call 样本。新版 No-call 逐字符匹配率达到 100%，ID 和 OOD 分别为 77.0% 和 80.0%。1,000 条需要调用工具的样本中有 5 条误拒绝。
3. 目前的目标仍是训练工具调用专用模型，后续可以将工具调用返回的结果“包装”后送回给原模型进行测试？

---

### Step 4 · 全量数据 SFT

从原始 Qwen3-1.7B 新建 LoRA，在全部可用训练数据上训练一轮。沿用 Step 3 的测试集和 OOD 预留工具，只做零样本评测。以逐字符匹配为主指标，另记录两类 No-call 正确率、误拒率、参数差异及训练成本。

### Step 5.1 · Pass@k 采样分析

用预留的偏好样本池比较预热和全量 LoRA 在相同问题上的随机采样表现。按逐字符匹配估计每题采样 k 次至少一次正确的概率，记录组内正确次数分布，作为设计 GRPO 实验的依据。保留原有零样本贪心评测作为正式测试。

### Step 5.2 · 固定逐字符二值奖励

首轮 GRPO 将使用固定的 `exact_match_v1` 规则。解码后的回答与参考文本逐字符相同得 1 分，其他回答得 0 分。两类 No-call 的参考文本均为 `<no_call/>`。奖励在 CPU 计算，优先在 L4 上试跑 LoRA 训练。

### Step 5.3 · 单卡 GRPO 实验

以预热 LoRA-v2 初始化策略，冻结另一份 v2 适配器作为 KL 参考。用 vLLM 在线采样，使用 verl 核心算法更新 LoRA。在 900 条工具调用、50 条无可用工具和 50 条日常问答上训练一轮。以原有 1,200 题零样本贪心评测对照预热 v2 和全量 SFT v3。
