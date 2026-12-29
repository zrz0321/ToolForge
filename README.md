# ToolForge

## 当前进度 · Step 5.1 已取得 v2 采样结果，下一轮比较温度 0.7 与 1.0

LoRA-v2 在偏好池的 256 题上各采样 8 次，Pass@1 为 **71.97%**，Pass@8 为 **81.64%**。其中 57 题（22.27%）有对有错，在逐字符二值奖励下能产生组内差异。见 [v2 采样分析](docs/Step5.md#v2-采样结果)。

`sft-lora-v3-b4` 在 NVIDIA L4 上完成一轮训练，共 2,124 次更新，耗时约 1 小时 57 分。1,200 条测试样本中有 **1,042 条逐字符匹配（86.83%）**。ID 为 84.8%，OOD 为 83.8%，No-call 为 99.5%。

在需要调用工具的 1,000 条样本中，843 条逐字符匹配，862 条解析后相同，986 条工具序列匹配。[逐条复核](docs/Step4.md#逐条复核)发现，5 条人口增长预测中有 4 条把年增长率写成参考值的 1/100。另有两条请求出现经纬度对调。No-call 唯一一次误调用包含一次无关的体积换算。

- [x] Step 1 · 整理 xLAM 数据，构造 Qwen3 工具调用对话模板
- [x] Step 2 · 使用 vLLM 完成原始模型的 0-shot 和 3-shot 基线评测
  - [x] Step 2.1 · 实现格式校验、工具序列匹配、参数名检查和逐字符匹配
  - [x] Step 2.2 · 固定训练集、偏好样本池、验证集和三个测试集
- [x] Step 3 · 完成小规模 LoRA 预热和零样本复测
  - [x] v1 使用 2,000 条工具调用正样本
  - [x] v2 使用 1,800 条正样本、100 条无可用工具样本和 100 条无需工具的问答
  - [x] 用新版 No-call 测试集复测原模型和 v1，完成三组对照
  - [x] [分析 v2 的 195 条工具序列匹配但逐字符不匹配的样本](docs/Step3.md)
- [x] Step 4 · [全量数据 LoRA SFT](docs/Step4.md)
  - [x] 固定评测集，盘点训练池，构建 10k 样本并抽查公开问答
  - [x] 实现全量训练的 Drive 检查点保存与恢复，通过本地模拟测试
  - [x] 构建全量训练集 `step4-all`
  - [x] 在 L4 上完成 `sft-lora-v3-b4` 训练，每批 4 条，梯度累积 4 次
  - [x] 核对 `eval-lora-v3-b4` 的 ID、OOD 和两类 No-call 零样本评测结果
  - [x] 复核 158 条逐字符不匹配的输出，细分 83 条同类型值差异，定位唯一一次 No-call 误调用
- [ ] 对照原问题和工具定义，复核参数值差异是否影响调用结果
- [ ] 核对 Drive 上的最终适配器和检查点
- [ ] Step 5.1 · [Pass@k 和组内奖励差异](docs/Step5.md)
  - [x] 实现配对采样、逐字符计分、对比报告与分阶段保存，通过本地模拟测试
  - [x] 核对 `passk-256-v2` 的 2,048 次采样汇总和组内奖励分布
  - [x] 支持复用已保存的单模型采样，按题对照两个温度的结果
  - [ ] [提高 v2 采样温度至 1.0](docs/Step5.md#单模型温度对比)，检查全错题和全对题的变化
  - [ ] 核对 `passk-256-v3` 的 2,048 次采样汇总和两版配对命中情况
  - [ ] 分析 Pass@1 到 Pass@8、有对有错的题目占比和反复答错的样本
- [x] Step 5.2 · [固定逐字符二值奖励](docs/Step5.md#step-52--固定逐字符二值奖励)，已用 v2、v3 共 2,400 条预测核对
- [ ] Step 5.3 · 接入 verl，在 L4 上验证采样、反向传播与优化器更新的显存峰值

### 如何进行实验

在 Colab 挂载 Drive 并通过 Git 同步代码。等当前 GPU 任务结束，再运行下面的温度对比。仅在新运行时执行 `restore`。

```bash
cd /content/ToolForge
./colab/runtime.sh restore
./colab/runtime.sh passk --name passk-256-t10 --temperature-baseline passk-256-v2 --temperature 1.0
```

上述命令复用 v2 在温度 0.7 下的记录，只新增 2,048 次 v2 生成。温度对比报告保存在 `MyDrive/ToolForge/runs/passk-256-t10-v2/report.html`。原来的 v2 和 v3 对照实验见 [Step 5.1 运行指南](docs/Step5.md)。

新采样的每条回答会保存 `reward`，与已有的 `metrics.exact_match` 一一对应。评分在 CPU 完成，沿用现有环境。已采样的数据无需为此重跑。

上轮零样本测试报告在 `MyDrive/ToolForge/runs/eval-lora-v3-b4/report.html`。可按 [Step 4 结果复核指南](docs/Step4.md#46--复核评测结果) 读取已有记录。

从头复现实验时，按 [Step 4 操作指南](docs/Step4.md) 在 CPU 上准备全量数据，再切换 GPU 训练。默认使用的 No Robots 仅限非商业用途。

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
