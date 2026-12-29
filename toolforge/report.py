"""Standalone, offline HTML reports built only from saved aggregate metrics."""

import argparse
import math
import sys
from html import escape

from .common import DRIVE, read_json, run_path


STYLE = """
*{box-sizing:border-box}
body{background:#f3f6f9;color:#172b42;font:15px/1.5 system-ui,sans-serif;margin:0}
main{max-width:1160px;margin:auto;padding:36px 20px}
header{color:#07685d;font-weight:700;letter-spacing:.09em}
h1{font-size:28px;overflow-wrap:anywhere;margin:5px 0 24px}
h2{font-size:18px;margin:0 0 10px}
section{background:white;border:1px solid #dde4ec;border-radius:14px;padding:22px;margin:16px 0;overflow:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{text-align:right;padding:11px 8px;border-bottom:1px solid #e4eaf0}
th:first-child{text-align:left}
td.bar{min-width:105px;background:linear-gradient(90deg,var(--fill) var(--value),transparent 0) no-repeat left bottom/100% 5px}
p,thead,svg{color:#52667c;font-size:13px}
svg{display:block;width:100%;min-width:560px}
text{fill:currentColor}
.legend{display:inline-block;padding-left:9px;margin-right:18px;border-left:8px solid}
.scores{font-variant-numeric:tabular-nums;min-width:465px}
.score{display:grid;grid-template-columns:160px 1fr 95px;align-items:center;gap:15px;padding:11px 0;border-top:1px solid #e4eaf0}
.series{display:grid;grid-template-columns:1fr 72px;align-items:center;gap:3px 10px;text-align:right;font-size:13px}
.track{height:10px;background:#edf2f7;border-radius:2px}
.track div{height:100%;border-radius:inherit}
.score small{display:block;color:#52667c}
.change{text-align:right;font-weight:600}
@media(max-width:650px){section{padding:14px}main{padding:20px 10px}h1{font-size:22px}}
"""
BLUE, GREEN, ORANGE = "#2862bf", "#007969", "#c35416"


def bar(value, color=GREEN):
    return f'<td class="bar" style="--value:{value:.3%};--fill:{color}">{value:.2%}</td>'


def score_bar(value, color):
    return (f'<div class="track"><div style="width:{value:.3%};background:{color}"></div></div>'
            f'<span>{value:.2%}</span>')


def evaluation(summary):
    delta = summary.get("delta", {})
    metrics = {"format_valid": "格式合规", "tool_sequence_match": "工具序列匹配",
               "argument_names_valid": "参数名合规", "no_call": "明确拒绝调用", "length_limit": "截断"}
    metrics = {k: v for k, v in metrics.items() if any(k in row for row in summary["results"].values())}
    legend = f'<span class="legend" style="border-color:{GREEN}">本次评测</span>'
    if delta:
        legend = f'<span class="legend" style="border-color:{BLUE}">基线</span>' + legend
    scores, rows = [], []
    for key, stats in summary["results"].items():
        em = stats["exact_match"]
        count = f'<small>{int(stats["count"])} 条样本</small>' if "count" in stats else ""
        bars = score_bar(em, GREEN)
        change_text = ""
        if key in delta:
            change = delta[key]["exact_match"]
            bars = score_bar(max(0, min(1, em - change)), BLUE) + bars
            color = GREEN if change > 0 else ORANGE if change < 0 else "#52667c"
            change_text = f'<span class="change" style="color:{color}">{100*change:+.2f} pp</span>'
        elif key in summary.get("skipped_deltas", {}):
            change_text = '<span class="change">样本不同</span>'
        scores.append(f'<div class="score"><div>{escape(key)}{count}</div>'
                      f'<div class="series">{bars}</div>{change_text}</div>')
        cells = [f'<th>{escape(key)}</th>', bar(em)]
        cells.extend(bar(stats[k], BLUE) if k in stats else "<td>—</td>" for k in metrics)
        rows.append("<tr>" + "".join(cells) + "</tr>")
    note = "右侧为本次评测相对基线的变化，单位为百分点。" if delta else ""
    result = (f'<section><h2>逐字符准确率</h2><p>{legend}{note}</p>'
              f'<div class="scores">{"".join(scores)}</div></section>')
    if summary.get("no_call_by_type"):
        labels = {"unavailable": "无可用工具", "direct_qa": "无需工具的问答"}
        details = []
        for key, groups in summary["no_call_by_type"].items():
            for kind, group in groups.items():
                change = group.get("delta_exact_match")
                text = f"{100 * change:+.2f} pp" if change is not None else "—"
                details.append(f'<tr><th>{escape(key)} · {escape(labels.get(kind, kind))}</th>'
                               f'<td>{int(group["count"])}</td>{bar(group["exact_match"])}'
                               f'<td>{text}</td>{bar(group["no_call"], BLUE)}</tr>')
        result += ('<section><h2>No-call 分项</h2><table><thead><tr><th>评测集与类型</th>'
                   '<th>样本数</th><th>逐字符准确率</th><th>较基线</th><th>明确拒绝调用</th>'
                   f'</tr></thead><tbody>{"".join(details)}</tbody></table></section>')
    if metrics:
        headers = "".join(f"<th>{title}</th>" for title in ["评测集", "准确率", *metrics.values()])
        result += ('<section><h2>本次评测明细</h2>'
                   f'<table><thead><tr>{headers}</tr></thead><tbody>{"".join(rows)}</tbody></table></section>')
    return result


def passk_series(summary):
    """Display baseline first, with temperature labels only for same-adapter comparisons."""
    models = summary["models"]
    if baseline := summary.get("temperature_baseline"):
        current, = models.values()
        return {f'T={float(baseline["temperature"])}': baseline["stats"],
                f'T={float(summary["sampling"]["temperature"])}': current}
    return {label: models[label] for label in ("v2", "v3") if label in models}


def temperature_transitions(summary):
    labels = {"all_wrong": "全错", "mixed": "有对有错", "all_correct": "全对"}
    rows = []
    for src, title in labels.items():
        counts = summary["transitions"][src]
        cells = "".join(f"<td>{int(counts[dst])}</td>" for dst in labels)
        rows.append(f"<tr><th>{title}</th>{cells}</tr>")
    left, right = passk_series(summary)
    return (
        f'<section><h2>同一道题的变化</h2><p>行表示 {left} 的结果，列表示 {right} 的结果。每格为题数。</p>'
        f'<table><thead><tr><th>{left} → {right}</th><th>全错</th><th>有对有错</th><th>全对</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></section>'
    )


def passk_report(summary):
    settings = summary["sampling"]
    n, total = settings["n"], settings["limit"]
    models = passk_series(summary)
    labels = dict(zip(models, (BLUE, GREEN)))
    left, right = next(iter(models)), next(reversed(models))
    temperature = (f"{left} → {right}" if "temperature_baseline" in summary
                   else f'温度 {settings["temperature"]:g}')
    legend = " ".join(
        f'<span class="legend" style="border-color:{labels[label]}">{label} · {escape(stats["adapter_run"])}</span>'
        for label, stats in models.items()
    )
    header = (f'<p>preference_pool · {total:,} 道工具调用题 × 每题 {n} 次 · 零样本 · '
              f'{temperature} · top-p {settings["top_p"]:g} · 种子 {settings["seed"]}</p>')

    def compare(title, key):
        series = "".join(score_bar(stats[key], labels[label]) for label, stats in models.items())
        change = ""
        if len(models) == 2:
            delta = models[right][key] - models[left][key]
            change = f'<span class="change">{100 * delta:+.2f} pp</span>'
        return (f'<div class="score"><div>{title}</div>'
                f'<div class="series">{series}</div>{change}</div>')

    scores = "".join(compare(f"Pass@{k}", f"pass@{k}") for k in range(1, n + 1))
    detail = "".join(compare(title, key) for key, title in [
        ("mixed_group_rate", "有对有错"), ("all_correct_rate", "全部正确"),
        ("all_wrong_rate", "全部错误"), ("unique_response_rate", "不同回答占比"),
        ("format_valid", "格式合规"), ("tool_sequence_match", "工具序列匹配"), ("length_limit", "截断"),
    ])
    hist = []
    for c in range(n + 1):
        cells = [f"<th>{c} / {n}</th>"]
        for label, stats in models.items():
            count = stats["correct_histogram"][c]
            cells.extend([f"<td>{count}</td>", bar(count / total, labels[label])])
        hist.append(f'<tr>{"".join(cells)}</tr>')
    columns = "".join(f"<th>{label} 题数</th><th>占比</th>" for label in models)
    repeats = " · ".join(f'{label} {stats["identical_all_wrong_count"]} 题' for label, stats in models.items())
    gains = " · ".join(f'{label} {100 * stats["pass_gain"]:+.2f} pp' for label, stats in models.items())
    paired = ""
    if pair := summary.get("paired"):
        paired = (f'<p>两版都命中 {pair["both"]} 题 · 仅 v2 命中 {pair["v2_only"]} 题 · '
                  f'仅 v3 命中 {pair["v3_only"]} 题 · 两版均未命中 {pair["neither"]} 题</p>')
    note = f"右侧为 {right} 相对 {left} 的变化，pp 表示百分点。" if len(models) == 2 else ""
    transitions = temperature_transitions(summary) if "transitions" in summary else ""
    return (
        f'<section><h2>逐字符匹配 · 至少一次正确的概率</h2>{header}<p>{legend}{note}</p>'
        f'<div class="scores">{scores}</div><p>Pass@{n} − Pass@1　{gains}</p>{paired}'
        f'<p>按题平均所有 k 次采样组合的命中率。Pass@1 估计随机采样一次的准确率。'
        f'Pass@{n} 只要求有一次正确，实际使用时仍需从候选回答中选出正确答案。</p></section>'
        f'{transitions}'
        f'<section><h2>每题答对次数分布</h2><table><thead><tr><th>答对次数</th>{columns}</tr></thead>'
        f'<tbody>{"".join(hist)}</tbody></table><p>全错且每次回答相同　{repeats}</p></section>'
        f'<section><h2>组内差异与生成质量</h2><p>{legend}</p><div class="scores">{detail}</div>'
        f'<p>有对有错的题在逐字符二值奖励下有组内奖励差异。不同回答占比为每题不同原文数除以 {n} 后取平均。'
        '重复输出也参与评分。格式、工具序列及截断按全部回答统计。</p></section>'
    )


def curve(title, history, series, xlabel="优化器更新步"):
    values = {}
    for key, label, color in series:
        points = [(int(r["step"]), r[key]) for r in history if "step" in r
                  and isinstance(r.get(key), (int, float)) and math.isfinite(r[key])]
        if points:
            values[label, color] = points
    if not values:
        return ""
    points = [p for line in values.values() for p in line]
    xmax = max(1, max(int(x) for x, _ in points))
    ymax = max(y for _, y in points) or 1
    legend, svg = [], []
    for i in range(5):
        y = 204 - i * 45
        svg.append(f'<path d="M85 {y}H895" stroke="#dce4ed"/>'
                   f'<text x="73" y="{y+4}" text-anchor="end">{ymax*i/4:.3g}</text>')
    for x in sorted({round(i * xmax / 5) for i in range(6)}):
        svg.append(f'<text x="{85+810*x/xmax:.1f}" y="228" text-anchor="middle">{x}</text>')
    for (label, color), samples in values.items():
        legend.append(f'<span class="legend" style="border-color:{color}">{label} · 最近值 {samples[-1][1]:.5g}</span>')
        coords = [(85 + 810 * x / xmax, 204 - 180 * y / ymax) for x, y in samples]
        line = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
        svg.append(f'<polyline points="{line}" stroke="{color}" stroke-width="2.5" fill="none"/>')
        for (x, y), (step, value) in zip(coords, samples):
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{color}">'
                       f'<title>{label} · step {step} · {value:.6g}</title></circle>')
    return (f'<section><h2>{title}</h2><p>{"".join(legend)}</p>'
            f'<svg viewBox="0 0 930 260" role="img" aria-label="{title}">'
            f'{"".join(svg)}<text x="490" y="255" text-anchor="middle">{xlabel}</text></svg></section>')


def grpo_report(metrics):
    history = metrics["history"]
    prompts = int(metrics["processed_prompts"])
    updates = int(metrics["optimizer_updates"])
    n = int(metrics["group_size"])
    reward = sum(row["mean_reward"] * row["prompts"] for row in history) / prompts
    mixed = sum(row["mixed_group_rate"] * row["prompts"] for row in history) / prompts
    mode = "显存试跑" if metrics["smoke"] else "在线训练"
    return (
        f'<section><h2>{mode} · {escape(metrics["gpu"])}</h2>'
        f'{prompts:,} 道题 × {n} 次采样 · {len(history)} 个批次 · {updates} 次参数更新'
        f'<p>平均逐字符奖励 {reward:.2%} · 有对有错 {mixed:.2%} · 跳过 {len(history)-updates} 个批次</p>'
        f'<p>训练进程 PyTorch 峰值分配 {metrics["actor_peak_allocated_gib"]:.2f} GiB · '
        f'估算整卡峰值 {metrics["estimated_peak_gib"]:.2f} GiB</p>'
        '<p>曲线来自训练期间的随机采样。正式测试集的贪心解码结果见独立评测报告。</p></section>'
        + curve("逐字符奖励与组内差异", history,
                [("mean_reward", "平均奖励", BLUE), ("mixed_group_rate", "有对有错", GREEN)], "采样批次")
        + curve("相对冻结 v2 的 KL", history, [("kl", "KL", ORANGE)], "采样批次")
        + curve("裁剪前梯度范数", history, [("grad_norm", "梯度范数", BLUE)], "采样批次")
        + curve("估算整卡显存峰值", history, [("estimated_peak_gib", "GiB", GREEN)], "采样批次")
    )


def training(metrics):
    history = metrics["history"]
    stats = metrics.get("train", {})
    perf = metrics.get("performance")
    summary = []
    resumed = metrics.get("resumed_from")
    if resumed:
        summary.append(f"从第 {int(resumed['step']):,} 步恢复")
        if perf and "resumed_samples_per_second" in perf:
            summary.append(f"续跑吞吐量 {float(perf['resumed_samples_per_second']):.2f} 条/秒")
    elif "train_samples_per_second" in stats:
        summary.append(f"吞吐量 {float(stats['train_samples_per_second']):.2f} 条/秒")
    if "train_runtime" in stats:
        duration = "续跑耗时" if resumed else "总耗时"
        summary.append(f"{duration} {float(stats['train_runtime']):.1f} 秒")
    if perf:
        summary.extend([
            escape(perf["gpu"]),
            f"每次更新 {int(perf['micro_batch_size'])} × {int(perf['gradient_accumulation_steps'])} "
            f"= {int(perf['effective_batch_size'])} 条",
            f"PyTorch 峰值分配 {float(perf['peak_allocated_gib']):.2f} GiB",
            f"峰值预留 {float(perf['peak_reserved_gib']):.2f} GiB",
        ])
    overview = f'<section><h2>训练性能</h2>{" · ".join(summary)}</section>' if summary else ""
    if probe := metrics.get("batch_probe"):
        trials = []
        for trial in probe["trials"]:
            peak = trial["estimated_peak_gib"]
            estimate = "显存不足" if peak is None else f"{float(peak):.2f} GiB"
            trials.append(f'每批 {int(trial["micro_batch_size"])} 条，{estimate}')
        overview += (f'<section><h2>LoRA 启动探测</h2>整卡显存目标 {float(probe["target_gib"]):g} GiB'
                     f'<p>最长样本下的预计峰值（含 CUDA 上下文和优化器状态）</p>{" · ".join(trials)}</section>')
    if mix := metrics.get("training_mix"):
        overview += (f'<section><h2>训练样本</h2>调用工具 {int(mix["positive"]):,} 条'
                     f' · 无可用工具 {int(mix["unavailable"]):,} 条'
                     f' · 无需工具的问答 {int(mix["direct_qa"]):,} 条</section>')
    loss = curve("交叉熵损失", history, [("loss", "训练", BLUE), ("eval_loss", "验证", ORANGE)])
    lr = curve("学习率", history, [("learning_rate", "学习率", GREEN)])
    if not loss and not lr:
        return overview + "<p>日志中没有可绘制的损失或学习率记录。</p>"
    return overview + "<p>仅展示已记录的数值。将鼠标停在数据点上可查看步数和数值。</p>" + loss + lr


def write_report(path):
    if (path / "summary.json").is_file():
        summary = read_json(path / "summary.json")
        if summary.get("task") == "passk":
            title = "Pass@k"
            body = passk_report(summary)
        else:
            title = "生成评测"
            body = evaluation(summary)
    else:
        metrics = read_json(path / "metrics.json")
        if metrics.get("task") == "grpo":
            title = "GRPO 训练"
            body = grpo_report(metrics)
        else:
            title = "SFT 训练"
            body = training(metrics)
    output = path / "report.html"
    output.write_text(
        f'<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>ToolForge · {escape(path.name)}</title><style>{STYLE}</style>'
        f'<main><header>TOOLFORGE / {title}</header><h1>{escape(path.name)}</h1>{body}</main></html>',
        encoding="utf-8",
    )
    print(f"Report saved to {output}", flush=True)


def save_report(path):
    """A rendering error must not prevent archiving a finished experiment."""
    try:
        write_report(path)
    except (OSError, KeyError, ValueError, TypeError) as error:
        print(f"Could not generate report: {error}", file=sys.stderr, flush=True)


def main():
    cli = argparse.ArgumentParser(prog="./colab/runtime.sh report", description=__doc__)
    cli.add_argument("name", help="Local or Drive stage name, e.g. warmup-lora")
    args = cli.parse_args()
    try:
        path = run_path(args.name)
        if not path.exists():
            path = DRIVE / "runs" / path.name
        write_report(path)
    except (ValueError, OSError, KeyError, TypeError) as error:
        sys.exit(f"Report unavailable: {error}")


if __name__ == "__main__":
    main()
