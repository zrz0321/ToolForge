# Step 4 · 全量数据 LoRA SFT

`sft-lora-v3-b4` 从原始 Qwen3-1.7B 新建 LoRA，已完成一轮全量训练和 1,200 条零样本评测。Step 3 的 [LoRA-v2](Step3.md) 适配器留给后续 GRPO。已生成的 `step4-10k` 用于核查数据质量，无需在 GPU 上运行。

### 零样本评测记录

根据 `eval-lora-v3-b4/summary.json`，共 **1,042/1,200 条逐字符匹配（86.83%）**。此项按样本数加权。全部输出可解析，未发生截断。ID 与 OOD 各有 500 条，逐字符匹配数相差 5 条，即 1.0 个百分点。

| 测试集 | 逐字符匹配 | 工具序列匹配 | 明确拒绝调用 |
| --- | ---: | ---: | ---: |
| ID | 424/500（84.8%） | 494/500（98.8%） | 1/500（0.2%，误拒） |
| OOD | 419/500（83.8%） | 492/500（98.4%） | 3/500（0.6%，误拒） |
| 需要调用工具合计 | 843/1,000（84.3%） | 986/1,000（98.6%） | 4/1,000（0.4%，误拒） |
| 无可用工具 | 99/100（99%） | 99/100（99%） | 99/100（99%） |
| 无需工具的问答 | 100/100（100%） | 100/100（100%） | 100/100（100%） |
| No-call 合计 | 199/200（99.5%） | 199/200（99.5%） | 199/200（99.5%） |

只看是否应该调用工具，模型在 1,195/1,200 条上判断正确（99.58%）。4 条误拒，另有 1 条无可用工具的请求触发了误调用。No-call 的参考工具序列为空，输出 `<no_call/>` 即可匹配该序列。

#### 需要调用工具的样本错在哪里

| 逐字符匹配失败的情况 | ID | OOD | 合计 |
| --- | ---: | ---: | ---: |
| 工具名称和顺序均匹配，完整输出有差异 | 70 | 73 | 143 |
| 生成了调用，工具序列不匹配 | 5 | 5 | 10 |
| 错误拒绝调用 | 1 | 3 | 4 |
| 合计 | 76 | 81 | 157 |

**143/157（91.1%）的错误发生在工具序列已经匹配的样本上。** 996 条生成调用的正样本均通过工具名和参数名检查。[评分代码](../toolforge/protocol.py) 检查顶层参数名是否合法、必填键是否齐全，但不校验参数值。

#### 143 条差异的分类

[分析脚本](../toolforge/analyze_errors.py) 按样本归类，每条只计入一行。下面的计数来自本轮 Colab 输出，与评测汇总中的工具序列匹配数减去逐字符匹配数一致。

| 差异类别 | ID | OOD | 合计 |
| --- | ---: | ---: | ---: |
| 仅同类型的值不同，含数组长度差异 | 38 | 45 | 83 |
| 仅缺少字段 | 11 | 3 | 14 |
| 仅多出字段 | 10 | 3 | 13 |
| 仅字段类型不同 | 1 | 1 | 2 |
| 多类参数差异 | 4 | 7 | 11 |
| 同名调用顺序不同 | 0 | 1 | 1 |
| 仅 JSON 键顺序不同 | 5 | 11 | 16 |
| 其他序列化差异 | 1 | 2 | 3 |
| **合计** | **70** | **73** | **143** |

**19 条解析后相同。** 诊断时按键对齐 JSON 对象，保留数组和工具调用的顺序。ID 增加 6 条匹配，OOD 增加 13 条。按逐字符匹配，ID 高出 1.0 个百分点。按解析后的结构匹配，OOD 高出 0.4 个百分点，仅相差 2 条。正式评分仍采用逐字符匹配。

| 需要调用工具的样本 | 逐字符匹配 | 解析后相同 | 差值 |
| --- | ---: | ---: | ---: |
| ID | 424/500（84.8%） | 430/500（86.0%） | +1.2 个百分点 |
| OOD | 419/500（83.8%） | 432/500（86.4%） | +2.6 个百分点 |
| 合计 | 843/1,000（84.3%） | 862/1,000（86.2%） | +1.9 个百分点 |

**123 条存在参数内容差异，另有 1 条同名调用换序。** OOD #18112 的两次 `downloadmovie` 都请求 Inception 的 mp4，带 `hq=true` 的调用从第一位移到第二位。保留调用顺序时，此条仍算错。把 11 条混合差异拆开后，共 88 条涉及值变化、22 条缺字段、22 条多字段、3 条类型变化，同一条可涉及多项。

### 逐条复核

核对了 `eval-lora-v3-b4` 的三份逐条预测，1,200 个样本 ID 均唯一。逐字符匹配、格式、工具序列和拒绝调用结果与汇总一致。以下只分析预测与参考之间的差异。正样本文件未保存用户问题和工具参数定义，不能单凭输出认定接口执行结果或哪种表示符合用户意图。

#### 83 条同类型值差异

下表按每条样本出现差异的值来分组。例如，字符串形式的经纬度归入字符串，条件数组长度不同则整组比较。

| 发生变化的值 | ID | OOD | 合计 |
| --- | ---: | ---: | ---: |
| 字符串，仅大小写变化 | 3 | 5 | 8 |
| 字符串，仅内部空白变化 | 2 | 2 | 4 |
| 字符串，其他内容变化 | 24 | 25 | 49 |
| 仅数值变化 | 8 | 8 | 16 |
| 条件数组长度变化 | 0 | 5 | 5 |
| 同时有字符串和数值变化 | 1 | 0 | 1 |
| 合计 | 38 | 45 | 83 |

8 条大小写和 4 条内部空白差异发生在参数字符串内部，与 19 条解析后相同的样本分开计数。比如 OOD #20580 把 `">= 18"` 写成 `">=18"`。另有 OOD #35063 将 URL 查询串中的 `+` 换为 `%20`。这些写法是否等价取决于接口，均保留原评分。

#### 值得优先核实的样本

| 观察 | 逐条证据 | 还需核对什么 |
| --- | --- | --- |
| 增长率的单位 | OOD 的 `project_population` 共 5 条，工具全部选对。#27112、#24557、#40725、#31276 的年增长率分别由 0.8、1、2.5、2 变成 0.008、0.01、0.025、0.02。#31894 的 1.5 保持一致 | 核实工具接收百分数还是小数，避免把所有百分比一律除以 100 |
| 成对字段互换 | ID #45427 在第二次调用中对调经纬度。#51229 两次均对调，第一次 `lat=139.6917` 超过常规纬度范围。另有 #30705 互换 `fname` 和 `sname` | 核对字段语义、顺序及地理坐标范围 |
| 查询条件结构 | OOD 的 `simulate_query_database` 共 13 条，工具全部选对，5 条完全匹配。8 条差异中，4 条拆分条件对象、1 条合并、2 条重写条件键、1 条只改变比较符后的空白 | 核实条件数组的组合逻辑，以及比较运算符应放在键还是值里。#41019 将同一对象的 age 与 city 拆成两个对象 |
| 位置参数 | OOD 的 3 条 `weather_statistics` 都用城市名 `place_id` 替代参考经纬度。#28433 还将 `metric` 改为 `C` | 城市定位和指定坐标是否指向同一观测点 |
| 搜索条件缩减 | OOD #41782 保留 `filetype:pdf` 却漏掉 `site:nyc.gov`。ID #45035 将完整检索词缩成 `pharmaceutical` | 原请求中是否明确要求站点、行业、主题等限定条件 |
| 日期与标识符 | OOD 的 3 条 `racecards` 中，#11293 和 #2112 均将年份从 2023 改为 2021，月日不变。ID #35513 的文档 ID 从 `2016` 变为 `MMXVI` | 先检查原问题是否直接给定值，再判断是复制、时间推断还是格式转换问题 |
| 默认值与参考质量 | ID 的 5 条 `sort_numbers` 中，3 条仅因 `descending=false` 的显式传入或省略而不同。OOD #57085 的参考是字符串 `"list(range(1, 11))"`，预测为 1 到 10 的整数数组 | 核实接口默认值及类型。表达式字符串仅作为文本比较 |

以上工具出现次数按包含该工具的参考样本计数，各工具的小样本比例不宜外推。按参考调用次数分组，单次调用的逐字符匹配为 500/598（83.6%），多次调用为 343/402（85.3%）。本轮没有观察到多次调用整体匹配率更低。

#### 其余 15 条逐字符错误

- **10 条生成了调用但工具序列不匹配。** 4 条增加调用，2 条减少调用，4 条调用数量不变但工具名称变化。ID #51105 重复调用同一组参数，OOD #50319 的参考本身有两次完全相同的调用，预测只保留一次。需要结合原问题判断重复请求的意义。
- **4 条正样本误拒。** ID #37227 与 OOD #31843、#12031、#59558 输出了 `<no_call/>`。其中 #59558 的参考含日期和认证占位符，不能单凭参考确定原问题已提供必要信息。
- **1 条 No-call 误调用。** #32374 要求查询编号 98765 的 Beyblade 详情，以及某个 YouTube 频道最近添加视频的播放列表。候选工具来自样本 #51231，包括 `get_product`、`qr_code_gen`、`volume_from_to_number`。预测将 98765 填入商品 ID，又调用体积换算把 100 立方千米换为立方米。原问题没有换算需求或这个数量。两次调用的工具名都在列表内。供体 ID 只标明候选工具的出处，无法据此推断模型复用了供体答案。

#### 后续训练建议

保留逐字符匹配作为主指标，另报保序的 JSON 结构匹配率。下一步优先核对单位、成对字段、嵌套条件和默认值的工具定义，再判断哪些差异适合用于奖励设计。No-call 可在训练池构造“部分字段能对上，但工具无法完成请求”的多意图负样本。独立构造训练题，保留本轮测试样本用于评测。

### 本轮训练记录

以下数据来自本轮 W&B 训练摘要。验证集只包含需要调用工具的样本。

| 指标 | 结果 |
| --- | ---: |
| GPU | NVIDIA L4 |
| 每批样本数 × 梯度累积次数 | 4 × 4 = 16 |
| 轮数 / 优化器更新步数 | 1 / 2,124 |
| 训练耗时 / 吞吐量 | 1 小时 57 分 1 秒 / 每秒 4.84 条 |
| PyTorch 峰值分配 / 峰值预留 | 18.37 GiB / 21.58 GiB |
| 全程平均训练损失（`train_loss`） | 0.04195 |
| 最后一次记录的训练损失（`train/loss`） | 0.0083 |
| 验证损失（`eval/loss`） | 0.02722 |
| 验证集平均 token 准确率（`eval/mean_token_accuracy`） | 99.222% |

训练期间验证时，模型根据参考答案中已有的正确前缀预测下一个 token。零样本评测时，模型自行生成完整回答，工具名、参数、顺序和空白都要与参考文本逐字符一致。即使只错一个数字，整条样本也会计为错误。

下文保留本次运行的目录名。复现时使用新名称，避免与已保存的阶段冲突。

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
./colab/runtime.sh train --name sft-lora-v3-b4 --mode lora --train-data step4-all
```

- `--train-data step4-all` 选择全量数据。省略它会沿用 Step 3 的 2,000 条训练集。`--mode lora` 只更新 LoRA 参数，`--mode full` 才是全参数训练。
- 启动日志应显示约 33,969 条训练样本和 200 条验证样本。按有效批大小 16，预计 2,124 次更新。脚本用最长样本探测，目标为 23 GiB，默认从 GPU 总容量中预留 64 MiB。若探测选中 Batch 4，梯度累积为 4 次。显存紧张时可参考 [L4 批大小设置](Colab.md#在单卡-l4-上调整-lora-批大小)。
- 使用 LoRA 秩 16、学习率 2e-4、最大长度 4,096、随机种子 42。`sft.warmup_ratio: 0.05` 是本轮优化器的学习率预热比例，和 Step 3 的预热模型无关。

## 4.4 · 中断后从本轮检查点继续

全量 LoRA 正式训练默认每 100 次优化器更新保存一次，Drive 目录为 `MyDrive/ToolForge/checkpoints/sft-lora-v3-b4/`。每份 ZIP 包含本轮 LoRA、优化器、调度器、随机状态、训练进度和适用的混合精度状态。上传完成后才发布文件，保留最近两份。结束时将最终适配器和报告单独保存到 `runs/sft-lora-v3-b4/`。

运行时丢失后，在新的 GPU 运行时挂载 Drive、同步相同代码和配置。只从自己生成的可信检查点恢复。

```bash
cd /content/ToolForge
./colab/runtime.sh restore
./colab/runtime.sh train --name sft-lora-v3-b4 --mode lora --train-data step4-all --resume-from sft-lora-v3-b4
```

- `restore` 恢复环境和基础模型，`--resume-from` 恢复本轮训练状态。续跑会检查训练数据清单、训练配置和精度，沿用原批大小。不要再指定 `--micro-batch-size`。若原运行时仍有同名本地目录，改用新的 `--name`，保留原来的 `--resume-from`，后续评测也改用新目录。
- 若提示 `Drive checkpoint failed`，训练会继续。请检查 Drive 挂载和空间。中断后只能恢复至最近一次完整保存的步数。在首次成功保存前中断需要从头训练。将 `step4.checkpoint_steps` 设为 0 可关闭检查点。Step 3、试跑和全参数训练不启用该机制。
- 检查点流程已通过本地模拟测试，真实 Colab 断线续跑仍待验证。续跑会开启新的 W&B 记录，Trainer 历史保留此前已存的步数和日志。

## 4.5 · 只做零样本评测

W&B 摘要在 Drive 上传前打印。看到 `Saved to .../runs/sft-lora-v3-b4` 后，在同一个 GPU 运行时执行以下命令。若换过运行时，恢复环境后把 `--model` 改为 `/content/drive/MyDrive/ToolForge/runs/sft-lora-v3-b4/export`。

```bash
./colab/runtime.sh evaluate --name eval-lora-v3-b4 \
  --model /content/toolforge-runs/sft-lora-v3-b4/export
```

只评测固定的 ID 500 条、OOD 500 条和 No-call 200 条。验证集仅计算训练期间的损失。评测以逐字符 Exact Match 为主，分别查看两类 No-call 正确率、正样本误拒率、工具序列匹配和参数差异。无需重跑原始模型或预热实验。

打开 `MyDrive/ToolForge/runs/` 下对应目录的 `report.html`，训练详情见 `sft-lora-v3-b4/metrics.json`，评测统计和逐条预测见 `eval-lora-v3-b4/summary.json` 和 `*_0shot.jsonl`。

## 4.6 · 复核评测结果

在仓库根目录用系统 Python 读取现有文件，无需 GPU 或恢复模型环境。下面的命令优先读取当前 Colab 运行时的结果，找不到时读取已挂载的 Drive。也可把 `run` 设为下载到本地的评测目录。

```bash
run=/content/toolforge-runs/eval-lora-v3-b4
if [ ! -f "$run/summary.json" ]; then
  run=/content/drive/MyDrive/ToolForge/runs/eval-lora-v3-b4
fi
python3 - "$run" <<'PY'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
summary = json.loads((run / 'summary.json').read_text())
groups = summary['no_call_by_type']['no_call_test_0shot']
for split, result in {**summary['results'], **groups}.items():
    print(f"{split:22} n={result['count']:3}  EM={result['exact_match']:.2%}  "
          f"sequence={result['tool_sequence_match']:.2%}  no_call={result['no_call']:.2%}")
with (run / 'no_call_test_0shot.jsonl').open() as stream:
    for row in map(json.loads, stream):
        if not row['metrics']['exact_match']:
            print(row['id'], row['no_call_type'], row['query'], row['candidate_tool_names'], repr(row['prediction']))
PY
python3 -B -m toolforge.analyze_errors "$run"
```

### 导出逐条差异和原始输入

若 Colab 仍有本轮的 `/content/toolforge-runtime/data`，可在上面的终端继续执行。以下命令把 143 条差异明细和对应划分的原始输入打包到运行时本地，供离线复核。原始输入包含完整的 ID 和 OOD 测试集，按划分和样本 ID 关联，保留作评测用途。

```bash
python3 -B -m toolforge.analyze_errors "$run" --json > /content/v3-argument-errors.json &&
python3 -m zipfile -c /content/v3-review.zip /content/v3-argument-errors.json \
  "$run/metadata.json" /content/toolforge-runtime/data/{manifest.json,id_test.jsonl,ood_test.jsonl}
```

在切换运行时前下载 `/content/v3-review.zip`。若只需查看预测与参考之间的字段差异，单独运行第一条命令（去掉行末的 `&&`）即可，无需恢复原始输入。
