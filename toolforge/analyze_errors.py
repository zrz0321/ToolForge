"""Inspect positive zero-shot predictions with the right tool sequence but a failed exact match."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from .protocol import parse_response, response


LABELS = {
    "key_order": "仅 JSON 键顺序不同",
    "serialization": "其他序列化差异",
    "call_order": "同名调用顺序不同",
    "missing": "仅缺少字段",
    "extra": "仅多出字段",
    "type": "仅字段类型不同",
    "value": "仅同类型的值不同",
    "mixed": "多类参数差异",
}


def differences(ref, pred, path):
    """Compare by call position and array index. An absent key is distinct from null."""
    # JSON has one numeric type, but booleans must never compare equal to 0 or 1.
    numbers = type(ref) in (int, float) and type(pred) in (int, float)
    if type(ref) is not type(pred) and not numbers:
        yield {"kind": "type", "path": path, "reference": ref, "prediction": pred}
    elif isinstance(ref, dict):
        for key, expected in ref.items():
            if key not in pred:
                yield {"kind": "missing", "path": [*path, key], "reference": expected}
            else:
                yield from differences(expected, pred[key], [*path, key])
        for key, actual in pred.items():
            if key not in ref:
                yield {"kind": "extra", "path": [*path, key], "prediction": actual}
    elif isinstance(ref, list) and len(ref) == len(pred):
        for i, (expected, actual) in enumerate(zip(ref, pred, strict=True)):
            yield from differences(expected, actual, [*path, i])
    elif ref != pred:
        yield {"kind": "value", "path": path, "reference": ref, "prediction": pred}


def classify(ref, pred, row):
    """Assign exactly one class per sample. Never change the evaluator's stored scores."""
    diffs = [diff for i, (a, b) in enumerate(zip(ref, pred, strict=True))
             for diff in differences(a["arguments"], b["arguments"], [i])]
    kinds = {d["kind"] for d in diffs}
    if not kinds:
        # Both original texts must already have canonical spacing, escaping and numbers.
        if (row["reference"] == response(ref) and row["prediction"] == response(pred)
                and json.dumps(ref, sort_keys=True) == json.dumps(pred, sort_keys=True)):
            return "key_order", []
        return "serialization", []

    if len(ref) > 1:
        # Repeated calls to the same tool can trade places without changing the names.
        def signature(calls):
            return Counter(json.dumps(c, sort_keys=True, allow_nan=False) for c in calls)

        if signature(ref) == signature(pred):
            return "call_order", []
    category = next(iter(kinds)) if len(kinds) == 1 else "mixed"
    return category, diffs


def analyze_split(path, summary=None):
    counts = Counter()
    cases = []
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            where = f"{path.name}:{number}"
            if row["id"] in seen:
                raise ValueError(f"{where}: duplicate sample ID {row['id']}")
            seen.add(row["id"])
            ref = parse_response(row["reference"])
            if not ref:
                raise ValueError(f"{where}: expected a positive reference")
            try:
                pred = parse_response(row["prediction"])
            except (ValueError, RecursionError):
                pred = []
            names = [c["name"] for c in ref]
            exact = row["reference"] == row["prediction"]
            sequence = names == [c["name"] for c in pred]
            if (row["metrics"]["exact_match"], row["metrics"]["tool_sequence_match"]) != (exact, sequence):
                raise ValueError(f"{where}: text and saved scores disagree")
            counts["total"] += 1
            counts["exact"] += exact
            counts["sequence"] += sequence
            if exact or not sequence:
                continue
            category, diffs = classify(ref, pred, row)
            cases.append({
                "id": row["id"], "tools": names, "category": category, "differences": diffs,
                "argument_names_valid": row["metrics"].get("argument_names_valid"),
                "reference": row["reference"], "prediction": row["prediction"],
            })

    n = counts["total"]
    if not n:
        raise ValueError(f"{path.name}: empty split")
    if summary is not None:
        stats = summary["results"][path.stem]
        if (stats["count"] != n or not math.isclose(stats["exact_match"], counts["exact"] / n)
                or not math.isclose(stats["tool_sequence_match"], counts["sequence"] / n)):
            raise ValueError(f"{path.name}: predictions disagree with summary.json")
    histogram = Counter(r["category"] for r in cases)
    structured = counts["exact"] + histogram["key_order"] + histogram["serialization"]
    return {**counts, "structured": structured, "selected": len(cases),
            "categories": dict(histogram), "cases": cases}


def analyze(directory):
    summary = directory / "summary.json"
    stats = json.loads(summary.read_text(encoding="utf-8")) if summary.is_file() else None
    return {split: analyze_split(directory / f"{split}_test_0shot.jsonl", stats)
            for split in ("id", "ood")}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path, help="Directory containing both zero-shot prediction files")
    cli.add_argument("--json", action="store_true", help="Print all selected cases and field differences as JSON")
    args = cli.parse_args()
    try:
        results = analyze(args.directory)
    except (OSError, ValueError, KeyError, TypeError) as error:
        cli.error(str(error))
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))
        return
    for split, result in results.items():
        print(f"{split.upper()}  EM {result['exact']}/{result['total']}  "
              f"解析后相同 {result['structured']}/{result['total']}  "
              f"工具序列匹配 {result['sequence']}/{result['total']}  选中 {result['selected']}")
    print()
    for category, label in LABELS.items():
        a, b = (r["categories"].get(category, 0) for r in results.values())
        print(f"ID {a:3d}  OOD {b:3d}  合计 {a+b:3d}  {label}")


if __name__ == "__main__":
    main()
