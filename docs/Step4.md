# Step 4 · 全量数据 LoRA SFT

本轮只训练一个模型 `sft-lora-v3`。从原始 Qwen3-1.7B 新建 LoRA，使用全部可用训练样本训练一轮，随后只做一次零样本评测。Step 3 的 [LoRA-v2](Step3.md) 适配器留给后续 GRPO。已生成的 `step4-10k` 用于核查数据质量，无需在 GPU 上运行。

## 4.1 · Colab CPU 构建全量数据

本轮 xLAM 共 60,000 条。依次计入各排除原因的记录合计 28,031 条，其中 21,515 条涉及 OOD 预留工具，6,247 条来自已保留样本或重复记录，264 条无效，5 条超长。剩余 31,969 条新增候选，加上 v2 的 2,000 条，预计全量训练池为 **33,969 条**。新增正样本在混合前的长度中位数为 340 token，P95 为 706，最长 2,077。这组统计不包含 v2 前缀和替换后的负样本。

两类 No-call 各占训练总数的 5%（向下取整），其余为正样本。全量构建后以 `training_manifest.json` 的 `count` 和 `stats.mix` 为准。

| 训练数据 | 正样本 | 无可用工具 | 无需工具问答 | 总计 |
| --- | ---: | ---: | ---: | ---: |
| 保留的 v2 样本 | 1,800 | 100 | 100 | 2,000 |
| 新增样本（预计） | 28,773 | 1,598 | 1,598 | 31,969 |
| 全量（预计） | 30,573 | 1,698 | 1,698 | 33,969 |

全量数据包含已抽查的 10k。构建时直接读取归档和问答来源，不需要下载、拼接或重建 10k 文件。

挂载 Drive 并同步 Git。沿用 Step 3 的运行环境和 xLAM 原始快照，无需重新打包。确认 Drive 的 `ToolForge/runs/` 中有完整的 `sft-lora-v2` 和 `eval-lora-v2`。如果目录名不同，在 [配置](../configs/experiment.yaml) 的 `step4` 下修改 `warmup_run` 和 `evaluation_run`。前者提供 v2 的 No-call 训练记录，后者提供测试集指纹。两者都不参与模型初始化。

```bash
cd /content/ToolForge
./colab/runtime.sh restore  # 每个新运行时只执行一次
./colab/runtime.sh prepare-step4 --all
```

默认构建全量，省略 `--all` 效果相同。命令先盘点原始 xLAM，打印过滤量、可用总量和新增正样本的序列长度分布，再从 Hugging Face 读取问答。只盘点时用 `./colab/runtime.sh prepare-step4 --audit-only`，不联网取题、不写新文件。正常准备已包含盘点，不必重复执行。

- 固定原有环境锁、协议、划分清单以及新版 No-call 输入指纹。保留 1,000 条偏好池、200 条验证集、500 条 ID、500 条 OOD 和 200 条 No-call 测试样本。
- 用原始 2,000 条训练记录和 v2 保存的 `no_call_train.jsonl` 还原 v2 的真实训练样本，保留原来的问答及候选工具。新增数据按来源 ID 和规范化问题去重，排除保留集及 v2 候选池。训练提示和答案都排除 OOD 预留工具，构建后复核 ID 目标工具覆盖率。
- 保留 `data.sizes.sft_train: 2000` 与归档一致。Step 4 单独保存训练数据。直接增大这个字段并重新划分会改变评测样本。
- 完成后自动同步至 `MyDrive/ToolForge/runs/step4-all/`。原始文件为 `train.jsonl`，新增问答抽查表为 `new_qa.jsonl`，数据清单为 `training_manifest.json`。重试上传可以运行 `./colab/runtime.sh sync step4-all`。另建版本可使用 `--name`，不会覆盖旧目录。

## 4.2 · 问答来源和质量抽查

已抽查的 10k 数据覆盖 2,277 个目标工具。10k 沿用了 v2 的 100 条普通问答，另取 Dolly 215 条和 No Robots 185 条，未使用 UltraChat。新增 400 条的规则分类为常识 160、建议 80、写作 80、语言推理 80。按来源各抽查了 5 条，未见明显需要调用所列工具的请求。两条写诗指令含有 `word`，被归入语言类。主题统计只用于抽样，训练目标仍为 `<no_call/>`。仅凭 `txt`、`get` 等工具名无法确认功能，必要时可在 `train.jsonl` 查看对应描述。

| 数据源 | 读取范围 | 许可证 |
| --- | --- | --- |
| [Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | `train` 中无外部上下文的问答、创意与写作指令 | CC BY-SA 3.0 |
| [No Robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots) | `train` 中 Open QA、Chat、Brainstorm、Generation、Rewrite 的首轮用户输入 | CC BY-NC 4.0，限非商业用途 |
| [UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | 前两者不足时才读取 `train_sft` 中的首轮用户输入 | MIT |

配置已固定 10k 清单中的 Dolly 和 No Robots 版本。默认使用 No Robots，实验按非商业研究用途设计。需要排除此来源时，在数据准备前设 `step4.qa_sources.no_robots: null`。清单中记录实际使用的数据源、版本 SHA、划分、许可证和数量。发布前需核对各来源的署名、相同方式共享和使用限制。When2Call 暂留作独立实验。

只使用问题，仍然给出非空的训练工具列表，监督目标为 `<no_call/>` 和 EOS。对新增问答近似按常识、建议、写作、语言推理 4:2:2:2 轮流抽取，某类不足时由其他类别补足。规则过滤明显的实时、联网、外部操作、缺上下文问题及协议标记，按关键词避开可能适用的工具。去重会忽略部分填充词、标点和词序。规则无法判断所有语义相近的问题或同义工具，建议按来源抽查。

```bash
python3 - <<'PYQA'
import json, random
from pathlib import Path
path = Path('/content/drive/MyDrive/ToolForge/runs/step4-all')
info = json.loads((path / 'training_manifest.json').read_text())
print(info['count'], info['stats'], info['qa'])
pilot = path.parent / 'step4-10k' / 'training_manifest.json'
if pilot.is_file():
    print('Same first 10k:', json.loads(pilot.read_text())['sha256'] == info['pilot_sha256'])
rows = [json.loads(line) for line in (path / 'new_qa.jsonl').read_text().splitlines()]
for name in sorted({r['source'] for r in rows}):
    group = [r for r in rows if r['source'] == name]
    for row in random.Random(42).sample(group, min(5, len(group))):
        print(name, row['topic'], row['query'], row['tools'])
PYQA
```

## 4.3 · Colab GPU 直接训练一轮

等 CPU 终端显示 `Saved to .../runs/step4-all`，再切换至 L4 等 GPU 运行时。重新挂载 Drive、同步 Git 并恢复环境。训练直接从本地或 Drive 读取已完成的数据阶段，核验训练清单、文件摘要、原有 2,000 条样本和测试隔离。

```bash
cd /content/ToolForge
./colab/runtime.sh restore
./colab/runtime.sh train --name sft-lora-v3 --mode lora --train-data step4-all
```

- `--train-data step4-all` 选择全量数据。省略它会沿用 Step 3 的 2,000 条训练集。`--mode lora` 只更新 LoRA 参数，`--mode full` 才是全参数训练。
- 启动日志应显示约 33,969 条训练样本和 200 条验证样本。按有效批大小 16，预计 2,124 次更新。脚本用最长样本探测，目标为 23 GiB，默认从 GPU 总容量中预留 64 MiB。若探测选中 Batch 4，梯度累积为 4 次。显存紧张时可参考 [L4 批大小设置](Colab.md#在单卡-l4-上调整-lora-批大小)。
- 使用 LoRA 秩 16、学习率 2e-4、最大长度 4,096、随机种子 42。`sft.warmup_ratio: 0.05` 是本轮优化器的学习率预热比例，和 Step 3 的预热模型无关。
- 按此前 L4 的 1.942 条/秒粗估，训练一轮约 4 小时 52 分。实际耗时受批大小、样本长度及检查点上传影响，另计环境恢复和评测时间。

## 4.4 · 中断后从本轮检查点继续

全量 LoRA 正式训练默认每 100 次优化器更新保存一次，Drive 目录为 `MyDrive/ToolForge/checkpoints/sft-lora-v3/`。每份 ZIP 包含本轮 LoRA、优化器、调度器、随机状态、训练进度和适用的混合精度状态。上传完成后才发布文件，保留最近两份。结束时将最终适配器和报告单独保存到 `runs/sft-lora-v3/`。

运行时丢失后，在新的 GPU 运行时挂载 Drive、同步相同代码和配置。只从自己生成的可信检查点恢复。

```bash
cd /content/ToolForge
./colab/runtime.sh restore
./colab/runtime.sh train --name sft-lora-v3 --mode lora --train-data step4-all --resume-from sft-lora-v3
```

- `restore` 恢复环境和基础模型，`--resume-from` 恢复本轮训练状态。续跑会检查训练数据清单、训练配置和精度，沿用原批大小。不要再指定 `--micro-batch-size`。若原运行时仍有同名本地目录，改用新的 `--name`，保留原来的 `--resume-from`，后续评测也改用新目录。
- 若提示 `Drive checkpoint failed`，训练会继续。请检查 Drive 挂载和空间。中断后只能恢复至最近一次完整保存的步数。在首次成功保存前中断需要从头训练。将 `step4.checkpoint_steps` 设为 0 可关闭检查点。Step 3、试跑和全参数训练不启用该机制。
- 检查点流程已通过本地模拟测试，真实 Colab 断线续跑仍待验证。续跑会开启新的 W&B 记录，Trainer 历史保留此前已存的步数和日志。

## 4.5 · 只做零样本评测

训练完成后在同一个 GPU 运行时执行以下命令。若换过运行时，恢复环境后把 `--model` 改为 `/content/drive/MyDrive/ToolForge/runs/sft-lora-v3/export`。

```bash
./colab/runtime.sh evaluate --name eval-lora-v3 \
  --model /content/toolforge-runs/sft-lora-v3/export
```

只评测固定的 ID 500 条、OOD 500 条和 No-call 200 条。验证集仅计算训练期间的损失。评测以逐字符 Exact Match 为主，分别查看两类 No-call 正确率、正样本误拒率、工具序列匹配和参数差异。无需重跑原始模型或预热实验。

打开 `MyDrive/ToolForge/runs/` 下对应目录的 `report.html`，训练详情见 `sft-lora-v3/metrics.json`，评测统计和逐条预测见 `eval-lora-v3/summary.json` 和 `*_0shot.jsonl`。
