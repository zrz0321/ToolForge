# Step 4 · 全量数据 LoRA 实验计划

数据构建和两条训练路径已实现，待在 Colab 验证。先用同一批 10,000 条数据比较从 Qwen3-1.7B 直接训练和从 LoRA-v2 继续训练，再选择全量实验的起点。

核心问题是增加训练样本能否提高 ID 和 OOD 的参数准确率，同时保留拒绝不必要调用的能力。[LoRA-v2](Step3.md) 在 1,000 条正样本上有 785 条逐字符匹配、807 条解析后相同、980 条工具序列匹配，另有 5 条错误拒绝。两类 No-call 测试均为 100/100。

## 4.1 · 在 Colab CPU 运行时构建 10k 数据

挂载 Drive 并同步 Git。沿用 Step 3 的运行环境和 xLAM 原始快照，无需重新打包。确认 Drive 的 `ToolForge/runs/` 中有完整的 `sft-lora-v2` 和 `eval-lora-v2`。如果目录名不同，在 [配置](../configs/experiment.yaml) 的 `step4` 下修改 `warmup_run` 和 `evaluation_run`。

```bash
cd /content/ToolForge
./colab/runtime.sh restore  # 每个新运行时只执行一次
./colab/runtime.sh prepare-step4
```

这条命令先盘点原始 xLAM，打印过滤量、可用总量和新增正样本的序列长度分布，再从 Hugging Face 读取问答。只盘点时用 `./colab/runtime.sh prepare-step4 --audit-only`，不联网取题、不写新文件。正常准备已包含盘点，不必重复执行。

- 固定原有环境锁、协议、划分清单以及新版 No-call 输入指纹。保留 1,000 条偏好池、200 条验证集、500 条 ID、500 条 OOD 和 200 条 No-call 测试样本。
- 用原始 2,000 条训练记录和 v2 保存的 `no_call_train.jsonl` 还原 v2 的真实训练样本，保留原来的问答及候选工具。新增数据按来源 ID 和规范化问题去重，排除保留集及 v2 候选池。训练提示和答案都排除 OOD 预留工具，构建后复核 ID 目标工具覆盖率。
- 保留 `data.sizes.sft_train: 2000` 与归档一致。Step 4 单独保存训练数据。直接增大这个字段并重新划分会改变评测样本。
- 完成后自动同步至 `MyDrive/ToolForge/runs/step4-10k/`。原始文件为 `train.jsonl`，新增问答抽查表为 `new_qa.jsonl`，数据清单为 `training_manifest.json`。重试上传可以运行 `./colab/runtime.sh sync step4-10k`。另建版本可使用 `--name`，不会覆盖旧目录。

## 4.2 · 问答来源和质量抽查

| 数据源 | 读取范围 | 许可证 |
| --- | --- | --- |
| [Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | `train` 中无外部上下文的问答、创意与写作指令 | CC BY-SA 3.0 |
| [No Robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots) | `train` 中 Open QA、Chat、Brainstorm、Generation、Rewrite 的首轮用户输入 | CC BY-NC 4.0，限非商业用途 |
| [UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | 前两者不足时才读取 `train_sft` 中的首轮用户输入 | MIT |

默认使用 No Robots，实验按非商业研究用途设计。需要排除此来源时，在数据准备前设 `step4.qa_sources.no_robots: null`。清单中记录实际使用的数据源、版本 SHA、划分、许可证和数量。发布前需核对各来源的署名、相同方式共享和使用限制。When2Call 暂留作独立实验。

只使用问题，仍然给出非空的训练工具列表，监督目标为 `<no_call/>` 和 EOS。对新增问答近似按常识、建议、写作、语言推理 4:2:2:2 轮流抽取，某类不足时由其他类别补足。规则过滤明显的实时、联网、外部操作、缺上下文问题及协议标记，按关键词避开可能适用的工具。去重会忽略部分填充词、标点和词序。规则无法判断所有语义相近的问题或同义工具，建议按来源抽查。

```bash
python3 - <<'PYQA'
import json, random
from pathlib import Path
path = Path('/content/drive/MyDrive/ToolForge/runs/step4-10k')
info = json.loads((path / 'training_manifest.json').read_text())
print(info['stats'], info['qa'])
rows = [json.loads(line) for line in (path / 'new_qa.jsonl').read_text().splitlines()]
for name in sorted({r['source'] for r in rows}):
    group = [r for r in rows if r['source'] == name]
    for row in random.Random(42).sample(group, min(5, len(group))):
        print(name, row['topic'], row['query'], row['tools'])
PYQA
```

两类负样本各取训练总数的 5% 向下取整，其余是正样本。全量 N 由 CPU 盘点确定。

| 数据 | 正样本 | 无可用工具 | 无需工具问答 | 更新步数 |
| --- | ---: | ---: | ---: | ---: |
| v2 前缀 | 1,800 | 100 | 100 | 125 |
| 新增 8k | 7,200 | 400 | 400 | 500 |
| 合计 10k | 9,000 | 500 | 500 | 625 |
| 全量示例，N 为 40,000 | 36,000 | 2,000 | 2,000 | 2,500 |

## 4.3 · 验证长训练能恢复

- 当前训练只在结束后导出权重。计划每 100 次优化器更新在本地保存一次完整训练状态，再同步到 Drive。保留最近两份完整检查点，复制成功后才标记为可恢复。
- 检查点包含适配器、优化器、学习率调度器、随机状态、训练进度和适用的混合精度状态。核对数据清单、训练配置和批大小，确保续跑时不重新选择批大小。
- 在 L4 上用全量训练集的最长样本探测约 20 GiB 的批大小，再进行短程中断与恢复对照。确认恢复后的步数、学习率、数据顺序与连续训练一致，记录实际显存、吞吐量和检查点耗时。

## 4.4 · 在 GPU 运行时比较两条训练路线

切换到 GPU 后重新挂载 Drive、同步 Git 并恢复运行环境。程序直接从本地或 Drive 读取已完成的数据阶段，核验清单、训练文件和 v2 前缀。训练和评测离线运行。每个阶段结束时自动保存至 Drive。

```bash
cd /content/ToolForge
./colab/runtime.sh restore  # 每个新运行时只执行一次
./colab/runtime.sh train --name step4-cold-smoke --train-data step4-10k --smoke
./colab/runtime.sh train --name step4-warm-smoke --train-data step4-10k --warm-start --smoke
```

确认试跑通过后分别启动正式训练。按相同的有效批大小 16、学习率 2e-4、预热比例 5%、LoRA 秩 16、最大长度 4,096 和种子 42 运行一轮。默认沿用约 20 GiB 自动探测。若两组选择了不同批大小，可在两条正式命令上用相同的 `--micro-batch-size` 固定到两边都能运行的档位。

```bash
./colab/runtime.sh train --name sft-lora-v3 --train-data step4-10k
./colab/runtime.sh train --name sft-lora-v4 --train-data step4-10k --warm-start
```

- v3 从原始模型新建 LoRA，使用全部 10k。v4 载入 v2 的可训练适配器，只使用新增 8k。两组累计样本相同。v2 仅导出了最终适配器，v4 会重新创建优化器和学习率调度器。这项对照包含样本顺序、阶段切换和调度差异。
- 先用验证集损失和实际训练成本比较两条路线，再进行固定测试集报告。训练阶段的 `metrics.json` 记录当前阶段实际样本构成和训练文件摘要。验证集只包含正样本，无法说明 No-call 能力。
- 也可给 `run` 传 `--train-data` 和 `--warm-start`，它会额外运行原模型基线。已有 v2 评测时，推荐下列分阶段命令复用结果。

```bash
runs=/content/drive/MyDrive/ToolForge/runs
./colab/runtime.sh evaluate --name eval-lora-v3 --model "$runs/sft-lora-v3/export" --baseline "$runs/eval-lora-v2"
./colab/runtime.sh evaluate --name eval-lora-v4 --model "$runs/sft-lora-v4/export" --baseline "$runs/eval-lora-v2"
```

全量阶段在 CPU 上执行 `./colab/runtime.sh prepare-step4 --all`，默认写入 `step4-all`。为保持前 10k 一致，先将 10k 清单中 `qa.sources` 记录的版本 SHA 填回 `step4.qa_sources` 对应字段。两份清单的 `pilot_sha256` 应当一致。全量训练用新的实验名及 `--train-data step4-all`，需要从 v2 继续训练时再加 `--warm-start`。完整断点恢复尚未实现。

按 v2 在 L4 上的 1.942 条/秒粗估，10k 约需 1 小时 26 分，30k 约 4 小时 17 分，40k 约 5 小时 43 分。实际预算按试跑吞吐量重算，另计恢复环境、保存检查点、生成评测及上传耗时。

## 4.5 · 固定评分并复盘

- 验证集用于监测训练和选择路线。各组固定使用一轮结束的权重，在相同的 1,200 条测试样本上做一次 0-shot 评测。按样本 ID 和参考答案配对，报告从错变对、从对变错的数量。
- 主指标保留 ID、OOD 逐字符 Exact Match，分别列出两类 No-call 正确率及正样本误拒率。辅助报告工具序列匹配及保留调用顺序的 JSON 结构匹配。同名调用换序单列，暂不判为正确。
- 复用 [Step 3 的差异分析](Step3.md)，按每 1,000 条正样本报告值差异、缺少字段、多余字段及嵌套结构问题。复核 v2 的 195 条旧差异修复了多少，同时统计新引入的差异。测试样本不进入训练集或题库。
- 最终并列报告准确率、训练耗时、吞吐量及显存峰值。先判断规模收益和误拒代价，再决定是否增加轮数、引入困难负样本或做全参数对照。
