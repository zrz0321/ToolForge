# ToolForge · Colab 运行指南

本文介绍[项目计划](ToolForge.md) 的 Step 1–3。在 Google Colab 上准备 xLAM、评测 Qwen3-1.7B、做一次小规模 SFT，再用相同的样本和提示模板复测。代码用 Git 同步，运行环境和实验产物通过个人 Google Drive 保存。

已有 Step 3 归档时直接按 [Step 4 全量训练指南](Step4.md) 构建 `step4-all`，再从原始模型训练一轮。下面的预热命令仅用于复现 Step 3，预热权重留给后续 GRPO。

已有 `sft-lora-v2`、`sft-lora-v3-b4` 两组适配器时，按 [Step 5.1 指南](Step5.md) 运行 `./colab/runtime.sh passk --name passk-256`。沿用已有归档。

**Step 5.3 单卡 GRPO** 复用原归档、`sft-lora-v2` 和 `step4-all`。恢复环境后，在空闲的 L4 终端执行 `./colab/runtime.sh grpo --name grpo-v2-smoke --smoke`。首次运行会用 uv 准备独立的临时环境并检查依赖，需能访问 PyPI。通过后执行 `./colab/runtime.sh grpo --name grpo-v2 --evaluate`，评测自动对照 `eval-lora-v2`。详见 [显存检查与断点恢复](Step5.md#step-53--单卡-grpo-实验)。

## 从 Colab 终端运行

默认入口为 [colab/runtime.sh](../colab/runtime.sh)。整套实验都可以在 Bash 终端运行。本地只需编写和同步代码，无需安装依赖或下载模型。每次切换运行时后，在 Colab 的「文件」面板挂载 Google Drive 并完成授权，然后通过 Git 将代码同步到 `/content/ToolForge`。

```bash
cd /content/ToolForge
./colab/runtime.sh --help
ls /content/drive/MyDrive
```

脚本默认把归档和实验结果写入 `/content/drive/MyDrive/ToolForge`。可在每次打开终端时用 `export TOOLFORGE_DRIVE=/content/drive/MyDrive/ToolForge-v2` 指定其他目录，父目录必须已挂载。所有相对路径均从仓库根目录解析。

### 1. 首次 CPU 构建

确认 Hugging Face 账号有权访问 [xLAM](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)。需要授权时用下列命令输入只读令牌，输入内容不会回显。终端通过环境变量读取密钥。

```bash
read -rsp 'HF token: ' HF_TOKEN && echo
export HF_TOKEN
./colab/runtime.sh build && ./colab/runtime.sh pack
unset HF_TOKEN
```

确认 Drive 中的 `toolforge-runtime.tar.gz` 和 `.sha256` 文件同步完成后再切换到 GPU。打包失败时可在同一运行时单独重试 `pack`。

`pack` 默认使用 `nproc` 检测到的 CPU 数并行压缩。优先使用系统中的 `pigz`，缺少时自动使用 Python 标准库的多线程压缩，无需安装依赖。可用 `TOOLFORGE_PACK_THREADS=2 ./colab/runtime.sh pack` 手动指定线程数。只同步 Git 代码或更换运行时无需重新打包。

终端进度条会显示百分比、已处理量、总量、平均速度和预计剩余时间。交互式终端原行刷新，重定向到日志时每隔约 10 秒输出一行。

| 进度条 | 统计口径 |
| --- | --- |
| `Pack` | 进入压缩器的 tar 字节数。总量按目录大小估计，包含归档头和对齐填充时可能短暂停在 99% |
| `Upload` | 从本地压缩包写入 Drive 的字节数，同时计算 SHA-256 |
| `Restore` | 从 Drive 读取并送入解压器的压缩字节数，解压和校验都成功后才显示 100% |

### 2. GPU 恢复和试跑

建议单卡 A100。新运行时重新挂载 Drive、同步 Git 工作区后，在终端执行以下命令。

```bash
cd /content/ToolForge
./colab/runtime.sh restore
./colab/runtime.sh run --smoke
```

`restore` 兼容旧的 `.tar.gz` 和 `.sha256` 文件，只需在新运行时执行一次。恢复进度达到 100% 后还会执行环境检查和测试，请等命令成功结束再启动实验。已有环境可用 `./colab/runtime.sh check` 检查。试跑每个划分取 2 条，训练更新 2 步，验证取 4 条。试跑分数仅用于检查流程。

### 3. Step 3 预热实验

```bash
./colab/runtime.sh run --name warmup --mode lora
```

这条命令依次启动三个独立进程。每个阶段成功后自动保存到 Drive，释放显存后执行下一阶段，最后在终端显示逐字符准确率及变化的百分点。

| 阶段 | 本地和 Drive 下的目录名 |
| --- | --- |
| 原模型 0-shot 评测 | `warmup-base` |
| SFT 训练、验证和模型导出 | `warmup-lora` |
| 仅做 0-shot 复测，与原模型的 0-shot 结果比较 | `warmup-lora-eval` |

省略 `--name` 会使用 UTC 时间戳，`--smoke` 会给前缀追加 `-smoke`。省略 `--mode` 使用 YAML 的 `sft.mode`，指定 `--mode full` 可进行全参数训练。不同实验使用不同前缀，避免覆盖旧结果。可用 `--config configs/experiment.yaml` 选择配置文件。

### 在单卡 L4 上调整 LoRA 批大小

`train` 和 `run` 的 LoRA 训练默认以 **23 GiB 整卡峰值显存**为目标，配置项为 [`sft.lora.target_vram_gib`](../configs/experiment.yaml)。首次启动训练时，脚本用本次训练集中最长的样本，逐个测试每批并行 1、2、4、8、16 条。每次探测只做前向和反向计算，不更新权重，结束后清空梯度并恢复随机数状态。

脚本依据 PyTorch 预留峰值、CUDA 上下文等额外占用和 AdamW 状态估计整卡峰值。探测上限取目标的 105% 和 GPU 总容量扣除 `sft.lora.vram_reserve_mib`（默认 64 MiB）后的较小值。若下一档超过上限或探测时显存不足，则沿用上一档。最小批次能运行但已超过预算时仍使用 1 条并提示。

以 CUDA 报告 22.03 GiB 的 L4 为例，探测上限约为 21.97 GiB。Batch 4 若估算为 21.93 GiB 即可入选，梯度累积 4 次，有效批大小仍为 16。此时预计仅余约 0.10 GiB，正式训练仍可能出现 OOM。可将预留值调回 1280 MiB，或用 `--micro-batch-size 2` 启动新的训练。运行中的任务和从检查点恢复的任务都会保留原批大小。

等当前训练结束且显卡空闲后，同步 Git 代码即可，无需重新打包。以下两条命令分别执行试跑和正式训练，两次各自探测。

```bash
./colab/runtime.sh train --name l4-auto-smoke --mode lora --smoke
./colab/runtime.sh train --name l4-auto-warmup --mode lora
```

终端的 `LoRA batch probe` 显示每档估计峰值和最终选择。`config.yaml` 的 `sft.batch_probe`、`metrics.json` 的 `batch_probe` 和 `report.html` 均记录探测结果。正式训练按 YAML 中的 `train_batch_size × gradient_accumulation_steps` 保持每次更新的样本数。学习率、验证批大小和 vLLM 推理设置保持原值。

| 单次并行样本数 | 梯度累积次数 | 每次更新样本数 | 每轮 2,000 条的更新步数 |
| ---: | ---: | ---: | ---: |
| 1 | 16 | 16 | 125 |
| 2 | 8 | 16 | 125 |
| 4 | 4 | 16 | 125 |
| 8 | 2 | 16 | 125 |
| 16 | 1 | 16 | 125 |

- 给 `train` 或 `run` 传入 `--micro-batch-size 1` 可沿用原先的 `1 × 16`。手动指定批大小会跳过探测，必须选每次更新样本数的正整数因数。配置项设为 `null`、旧配置没有该项或使用全参数训练时，默认沿用 YAML 指定的固定批大小。
- 训练批大小大于 1 时，默认开启 `sft.group_by_length`，将长度相近的样本分组以减少补齐。这会改变样本顺序。只想比较批大小时可设为 `false`，不同批处理方式仍可能有数值差异。
- `--smoke` 关闭梯度累积，只更新两步。批大小大于 1 时选取训练集中最长的两个批次，验证仍取前 4 条。试跑用于检查显存，无法保证正式训练一定不会显存不足，也不适合用来比较吞吐量。
- 比较同一 GPU、同一数据集和相同轮数下的正式训练。查看 `metrics.json` 的 `train.train_samples_per_second`、`train.train_runtime` 和 `performance`，也可直接打开 `report.html`。PyTorch 峰值显存覆盖训练及验证，排除启动探测，按分配和预留量分别统计，单位为 GiB。它们与 `nvidia-smi` 的整卡占用口径不同。

### 实时进度和离线图表

`run`、`evaluate` 和 `train` 默认显示进度条。进度写入标准错误流，终端原行刷新，重定向到文件时定期输出纯文本。模型加载时间不计入预计剩余时间。

| 阶段 | 进度条的计数方式 | 实时指标 |
| --- | --- | --- |
| `Eval` | 默认原模型和 SFT 后的模型各预测 1,200 条。每个推理批次完成后更新 | 整轮平均速度、预计剩余时间、当前划分的已完成条数及累计逐字符准确率 EM |
| `Pass@k` | 每个适配器默认 256 题 × 8 次生成 | 已完成的回答数、预计剩余时间、累计 Pass@1 和 Pass@8 |
| `Train` | 优化器更新步，梯度累积的多个小批次合并计一步 | 训练速度、预计剩余时间、最近一次记录的 Loss 和学习率。默认每 5 步记录，试跑每步记录 |
| `Valid` | 每轮训练结束后的验证批次数 | 验证速度、预计剩余时间、验证结束时的平均 Loss |

每个阶段结束后会在该阶段目录生成 `report.html`，随其他结果一起保存到 Drive。把文件下载到本地，用浏览器直接打开即可，无需联网或登录 W&B。评测报告按划分和 shot 数展示指标与基线差异，训练报告展示损失和学习率曲线。默认只训练一轮，验证损失只有一个点。

旧实验可用下列命令从已有 `summary.json` 或 `metrics.json` 补生成报告。使用实际的阶段目录名，优先查找 `/content/toolforge-runs/`，本地目录不存在时查找已挂载的 Drive。报告写入找到的目录，无需恢复模型或使用 GPU。

```bash
./colab/runtime.sh report warmup-lora
./colab/runtime.sh report warmup-lora-eval
```

### 分阶段运行和重试

单独运行 `evaluate` 或 `train` 也会自动复制结果。若已有可复用的基线，可以跳过第一条命令。

```bash
./colab/runtime.sh evaluate --name base
./colab/runtime.sh train --name warmup01 --mode lora
./colab/runtime.sh evaluate --name after01 \
  --model /content/toolforge-runs/warmup01/export \
  --baseline /content/toolforge-runs/base
```

- 本地输出位于 `/content/toolforge-runs/<阶段名>`，成功后复制到 `$TOOLFORGE_DRIVE/runs/<阶段名>`，默认对应 `MyDrive/ToolForge/runs/`。看到 `Saved to` 后可核对目标目录。
- 如果 Drive 复制失败，流水线会停止，本地结果保留。在当前运行时修复挂载或空间问题后，执行 `./colab/runtime.sh sync warmup01` 重试该阶段的复制，然后按需运行下一条命令。只有存在 `_SUCCESS` 标记的完整阶段可以重试。
- 更换运行时后，可将先前的基线和训练目录从 Drive 复制回 `/content/toolforge-runs/`，只运行复测。脚本会核对数据清单、协议、依赖锁和对应测试集的样本数。旧基线中的验证集和 few-shot 结果不影响 0-shot 对比。只有进行 few-shot 对比时才核对示例 ID。
- Step 3 在训练结束时导出最终权重，中断后需重跑训练。Step 4 全量 LoRA 默认每 100 步自动保存训练状态，参见 [Drive 检查点恢复](Step4.md#44--中断后从本轮检查点继续)。

### 环境如何保存

- [pyproject.toml](../pyproject.toml) 固定主要依赖。CPU 运行时会把 uv 安装到独立目录，由 uv 管理 Python 3.11 和 `.venv`，首次解析时在运行目录生成 `uv.lock`。CPU 阶段也安装带 CUDA 的 PyTorch 和 vLLM。
- [colab/runtime.sh](../colab/runtime.sh) 将解释器、虚拟环境、锁文件、Qwen3 权重、原始 xLAM 快照、固定划分和清单一起归档为 `MyDrive/ToolForge/toolforge-runtime.tar.gz`。同名归档不会被覆盖。请预留下载、解包和输出所需空间，归档按模型和数据许可保存在个人网盘。
- GPU 运行时从 Drive 顺序读取一次归档，边预读、边计算 SHA-256、边解压到 `/content` 下的临时目录，省去整份压缩包的本地副本。解压和校验成功后才将目录改名为 `/content/toolforge-runtime`，保留虚拟环境的绝对路径和符号链接。校验或解压失败时自动清理临时目录。只恢复自己制作的可信归档。依赖相同的 Linux x86_64 运行时和兼容的 NVIDIA 驱动。恢复后训练和推理都启用 Hugging Face 离线模式。
- Git 工作区独立于归档。只改训练学习率、批大小等参数时直接同步代码即可。若修改依赖、模型或数据来源，请重新在 CPU 构建并换一个 Drive 存储目录。如果只改种子、划分或长度限制，可在 CPU 恢复后运行 `bash colab/runtime.sh python -m toolforge.prepare --offline` 重新划分，再换目录打包。

## 实验定义

所有默认值见 [configs/experiment.yaml](../configs/experiment.yaml)。初次构建会把 Hugging Face 的 `main` 解析到具体提交，写入 `data/manifest.json`。如需从头复现同一批数据，可把其中的 SHA 填回 YAML 的 `revision`。

### Step 1 · 数据和模板

解析 xLAM 的 `query`、`tools`、`answers`，兼容 JSON 字符串和已解析对象。检查工具及参数名，按 ID 和忽略大小写、合并空白后的问题去重。种子默认为 42。超长样本直接跳过，数量不足时终止并报告缺口。固定划分保存在运行目录的 `data/*.jsonl`，读取时核对 SHA-256。

| 划分 | 数量 | 用途和限制 |
| --- | ---: | --- |
| `sft_train` | 2,000 | 固定的 xLAM 正样本池，供原模型 few-shot 评测和 SFT 构造训练样本 |
| `preference_pool` | 1,000 | 与 SFT 和正式测试分开。Step 5.1 用前 256 条做 Pass@k，Step 5.3 用整池构造 GRPO 训练集 |
| `validation` | 200 | 仅在每轮 SFT 结束时计算验证损失（`eval_loss`） |
| `id_test` | 500 | 所有目标工具名在训练答案中出现过 |
| `ood_test` | 500 | 所有目标工具名来自预留集合，训练提示和答案均未出现 |
| `no_call_test` | 200 | 默认 100 条无可用工具、100 条无需工具的问答，期望输出 `<no_call/>` |

OOD 按工具名定义。随机预留约 15% 的目标工具名，训练集、偏好池、验证集和 ID 测试的可用工具列表都排除这些名称。

#### No-call 测试集

评测时从归档中的 200 条工具不匹配样本构造两类测试，保留全部非空工具列表。前 100 条沿用原问题（`unavailable`），后 100 条的问题替换为[独立英文测试题库](../configs/no_call_qa_test.txt)中的普通问答（`direct_qa`）。两类交替排列，试跑各取 1 条。训练时会排除与测试题重复的问答。

`inference.no_call_test.direct_qa` 控制问答条数，剩余样本均为工具不匹配。设为 0 或使用未设置该项的旧配置时沿用原测试集。训练配比可独立修改。无需改动归档或重建数据。

[协议实现](../toolforge/protocol.py) 在系统消息的 `<tools>` 中逐行放置工具定义，使用 Qwen3 关闭思考时的空 `<think>` 前缀。评测输入到当前助手前缀为止。训练在其后拼接目标和 `<|im_end|>`。每个调用使用一个独立块，多次调用按参考顺序用单个换行连接。

```text
<tool_call>
{"name":"get_weather","arguments":{"city":"Shanghai"}}
</tool_call>
```

### Step 2 · 批量评测

`evaluate` 只在 `id_test`、`ood_test` 和 `no_call_test` 上做生成评测。旧配置的 `inference.splits` 若含 `validation`，脚本会提示并跳过。vLLM 默认贪心解码，保存原始预测、参考、停止原因和各项布尔指标。汇总按测试集和 shot 数分别取平均。

- 原模型默认只做 0-shot 评测（`inference.shots: [0]`）。如需复现早期的 3-shot 基线，可显式配置 `[0, 3]`。少样本示例取自训练集中满足长度预算的前几条完整对话。
- 指定 `--model` 加载 LoRA 或全参数 SFT 导出时，只做 0-shot，不读取训练集示例。`--baseline` 仅对比相同测试集的 0-shot 结果。

No-call 整体准确率按全部样本计算。终端、W&B 和报告同时展示两类结果，`summary.json` 中按类型汇总到 `no_call_by_type`。逐条预测保留 `no_call_type`、`query`、`candidate_tool_names` 和 `donor_id`。工具不匹配样本的 `original_tool_names` 是原候选列表，可能包含干扰项。

使用旧的 `base-v1` 仍可比较 ID 和 OOD。脚本核对 No-call 实际样本的 SHA-256，测试问题或候选工具变化时保留本轮成绩并跳过对应差值。要在相同的新测试集上比较旧模型和新模型，可以只复测 No-call。以下命令假定已有 `sft-lora-v1` 和 `sft-lora-v2` 的导出目录。

```bash
./colab/runtime.sh evaluate --split no_call_test --name nocall-v1 \
  --model /content/toolforge-runs/sft-lora-v1/export
./colab/runtime.sh evaluate --split no_call_test --name nocall-v2 \
  --model /content/toolforge-runs/sft-lora-v2/export \
  --baseline /content/toolforge-runs/nocall-v1
```

| 指标 | 定义 |
| --- | --- |
| `exact_match` | 逐字符比较解码文本与规定的参考文本。只去掉终止 EOS。空白、大小写、换行、JSON 字段顺序、参数顺序、调用顺序均影响成绩 |
| `format_valid` | 完整输出可解析为一个或多个合法结构的工具调用，或明确的 `<no_call/>`。禁止额外说明文字和重复 JSON 键 |
| `has_tool_call` | 出现完整的一对调用标记，即使 JSON 损坏也可能为真 |
| `tool_names_valid` | 至少一个调用且所有工具名均在可用列表中 |
| `argument_names_valid` | 工具名有效，参数均已声明且覆盖必填项。此项不检查参数值和类型 |
| `tool_sequence_match` | 调用名称序列和参考一致，忽略参数 |
| `no_call` / `length_limit` | 明确拒绝调用的比例 / 达到生成长度上限的比例 |

参考文本由原始答案生成紧凑 JSON，外层固定为 `name`、`arguments`，保留参数原顺序。预测文本直接比较，不经解析、重新序列化或去空格。对于 No-call 主要看 `exact_match`、`no_call` 和 `has_tool_call`，正确拒绝时工具名和参数名两项为假。

### Step 3 · 预热和对照

#### 训练中的 No-call 样本

LoRA 和全参数 SFT 都在训练前按 [配置](../configs/experiment.yaml) 的 `sft.no_call` 构造训练集。默认从 2,000 条正样本中替换 200 条，训练总量和每轮更新步数不变。数量是样本条数，两个值均设为 0 或使用没有该配置的旧 YAML 时沿用全正样本训练。

| 类型 | 默认条数 | 输入与监督目标 |
| --- | ---: | --- |
| 正样本 | 1,800 | 保留 xLAM 原问题、候选工具及正确调用 |
| `unavailable` | 100 | 保留需要工具的原问题，换成其他训练样本的非空工具列表，目标为 `<no_call/>` |
| `direct_qa` | 100 | 常识、阅读理解、语言和简单推理等无需外部工具的问题，仍提供训练集中的非空工具列表，目标为 `<no_call/>` |

本阶段训练工具调用决策，普通问答的自然语言答案不参与训练。两类负例均只对 `<no_call/>` 和 EOS 计算损失。问答从 [英文问题库](../configs/no_call_qa.txt) 按种子选取，排除与固定划分重复的问题。可修改 `sft.no_call.questions` 指向自备的 UTF-8 文本，每行一个问题，路径相对仓库根目录。

抽样保留每个原目标工具至少一条正例，避免改变 ID 测试的含义。负例的候选工具只取自保留的正例。工具不匹配样本排除同名工具、部分共享关键词的工具和相同描述的工具，仍可能存在功能相近的工具。训练前可在已恢复的 CPU 或 GPU 运行时预览样本，只加载分词器。修改混合数量或问题库只需同步代码，无需重新划分、打包或运行历史基线。

```bash
./colab/runtime.sh python -m toolforge.training_data --examples 5
```

训练阶段目录内的 `no_call_train.jsonl` 保存选入训练集的负例、类型和工具来源 `donor_id`。工具不匹配样本还记录 `original_tool_names` 和 `original_calls`，便于核对标签。原始答案不出现在模型输入中。`metrics.json` 的 `training_mix` 和 `report.html` 显示各类样本数量。`--smoke` 只报告试跑子集，可能不包含全部类型。

#### 训练与输出

Transformers 加载本地模型，TRL SFTTrainer 和 Accelerate 完成单卡训练。默认 PEFT LoRA，秩 16，学习率 2e-4，训练 1 轮。全参数模式学习率 2e-5。训练前检查标签掩码，系统、用户、助手前缀和补齐位置均为 `-100`，只对助手目标及 EOS 计算逐 token 交叉熵。

- `config.yaml`、`metadata.json` 保存配置、Git 提交、协议和数据清单及依赖锁的摘要。
- 训练的 `metrics.json` 记录训练和验证日志，`export/` 是适配器或完整权重。
- 评测的 `*_Nshot.jsonl` 保存逐样本结果，`summary.json` 中 `results` 是绝对值，复测的 `delta` 是相对基线的差值。例如 `0.03` 表示上升 3 个百分点。
- W&B 默认离线写入各实验目录。需要在线同步时将 YAML 的 `wandb.mode` 设为 `online`，在启动实验的终端用 `read -rsp 'W&B key: ' WANDB_API_KEY && echo` 输入密钥并执行 `export WANDB_API_KEY`。设为 `disabled` 可关闭记录。
