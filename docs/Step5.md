# Step 5.1 · 用 Pass@k 分析 GRPO 的采样条件

本轮只做零样本推理，使用逐字符 Exact Match。先看预热模型 v2 在同一道题上是否能采到有对有错的回答，再用全量 SFT 模型 v3 作对照。原来的 `evaluate` 命令继续在正式测试集上做贪心评测。

## 在 Colab GPU 终端运行

挂载 Drive 并用 Git 同步代码。新运行时先恢复归档，已有环境时跳过 `restore`。无需安装 verl、重新训练、准备数据或打包。

```bash
cd /content/ToolForge
./colab/runtime.sh restore
./colab/runtime.sh passk --name passk-256
```

脚本先在 `/content/toolforge-runs/`、再在 `MyDrive/ToolForge/runs/` 查找以下已完成的训练目录。启动前核对两组导出的适配器文件、数据清单、协议和环境锁的记录。

| 模型 | 训练目录 | 默认生成次数 |
| --- | --- | ---: |
| 预热 LoRA-v2 | `sft-lora-v2/export/` | 2,048 |
| 全量 LoRA-v3 | `sft-lora-v3-b4/export/` | 2,048 |

如果训练目录用了其他名称，修改 [配置文件](../configs/experiment.yaml) 的 `passk.v2_run` 和 `passk.v3_run`，填训练阶段名。vLLM 仅加载一次基座模型，依次启用两个适配器。进度条对每个模型单独统计生成条数、预计剩余时间和累计命中率。

### 采样设置

直接读取已打乱并固定的 `preference_pool` 前 256 条。这 1,000 条候选题都需要调用工具，构建 SFT 训练集时已排除。这里不会读取 ID、OOD、No-call 测试集或验证集，结果不能用来推断拒绝调用能力。

| 参数 | 默认值 | 说明 |
| --- | ---: | --- |
| `--limit` | 256 | 两版使用相同的前 N 道题，最多 1,000 道 |
| `--n` | 8 | 每道题的采样次数，计算所有 1 ≤ k ≤ n |
| `--temperature` | 0.7 | 随机采样温度 |
| `--top-p` | 0.95 | 核采样阈值 |
| `--seed` | 42 | 采样起始种子，独立于数据划分种子 |
| `inference.max_new_tokens` | 512 | 沿用归档中的最大生成长度 |
| `inference.batch_size` | 32 | vLLM 同时调度的序列上限，默认每批提交 4 题 × 8 次 |

从 0 计数，第 i 题第 j 次生成使用 `seed + i × n + j`。两版按相同顺序使用相同种子，保留所有重复输出。硬件和调度差异仍可能影响结果。若要独立重复实验，用新实验名和新的 `--seed`，不要改 YAML 顶层的划分种子。

```bash
# 可选，两题试跑
./colab/runtime.sh passk --name passk-smoke --limit 2

# 可选，扩大到整个偏好池。默认种子相同，前 256 题与首轮重叠
./colab/runtime.sh passk --name passk-1000 --limit 1000
```

## 结果与复核

每个模型完成后自动上传到 `MyDrive/ToolForge/runs/`。默认的 `passk-256-v2/` 保存 v2，**`passk-256-v3/report.html` 包含两版对比**。下载报告后可离线查看。需要复核个案时，分别下载两个目录的 `samples.jsonl`，保留各自的文件夹名。

| 文件 | 用途 |
| --- | --- |
| `summary.json` | 每个 k 的估计、答对次数分布、组内差异和生成质量。v3 文件另有两版配对命中题数 |
| `samples.jsonl` | 每题一行，包含 ID、问题、工具定义、参考答案、正确次数、不同回答数，以及每次生成的原文、种子、结束原因、token 数和评测指标 |
| `report.html` | 准确率、命中分布与组内差异的离线报告 |
| `config.yaml`、`metadata.json`、`wandb/` | 本次配置、复现信息和默认的 W&B 离线记录 |

在终端查看汇总，不需要恢复模型。

```bash
cat /content/drive/MyDrive/ToolForge/runs/passk-256-v3/summary.json
```

### 如何解读

每题采样 n 次，其中 c 次逐字符正确。均匀选取 k 个采样位置时，全部错误的组合有 C(n−c, k) 种。逐题计算以下估计后，对题目取算术平均。

$$
\widehat{\mathrm{Pass@}k}=1-\frac{\binom{n-c}{k}}{\binom{n}{k}}
$$

例如 8 次里答对 2 次，单题 Pass@1 为 25%，Pass@2 为 46.43%，Pass@8 为 100%。输出顺序不影响结果。只剔除终止协议 token，空格、换行和 JSON 键顺序都参与比较。截断回答保留在分母。

1. **先看 v2 的 `mixed_group_rate`**。同一道题 8 次中答对 1 到 7 次，逐字符二值奖励才有组内差异。全对和全错都没有这种差异。该比例反映本轮采样能提供的信号，不能直接预测训练收益。
2. **再看 `pass_gain`**。Pass@8 减去 Pass@1 衡量多次采样增加的命中机会。Pass@1 估计随机单次正确率，与 Step 4 使用的题目和贪心解码均不同。Pass@8 假设能识别候选中的正确答案，部署时仍需要选择机制。
3. **检查全错组**。`correct_histogram[c]` 是恰好答对 c 次的题数。`identical_all_wrong_count` 统计全错且每次原文相同的题数。优先对照问题和工具定义，区分稳定的参数错误与序列化差异。`unique_response_rate` 是每题不同回答原文数除以 n 后的均值，8 次相同时为 12.5%。
4. **比较覆盖范围**。`paired` 按两版各自 n 次中是否至少命中一次，记录两版都中、仅 v2 中、仅 v3 中和两版都没中的题数。混合组减少时，结合全对率和全错率看题目流向。

## 中断与重试

v2 已经显示 `Saved to`、v3 尚未完成时，在恢复环境后用新前缀只补跑 v3。保留原来的采样参数。脚本会校验 v2 记录、原始输入、参考答案和采样配置。

```bash
./colab/runtime.sh passk --name passk-retry --reuse-v2 passk-256-v2
```

对比报告将保存为 `passk-retry-v3/report.html`。恢复粒度为整个模型阶段，未完成阶段需重新采样。若仅 Drive 复制失败且原运行时尚在，可执行 `./colab/runtime.sh sync passk-256-v2` 或 `./colab/runtime.sh sync passk-256-v3` 重试对应上传。
