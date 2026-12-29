"""Build the full Step 4 training set from the archived xLAM snapshot."""

import hashlib
import json
import math
import random
import re
from collections import Counter

from . import common
from .common import digest, load_split, read_json, write_json
from .no_call import no_call_test_rows, query_key, test_fingerprint
from .prepare import cached
from .progress import Progress
from .protocol import compact, sft_features
from .qa_pool import select_questions
from .splits import normalize
from .training_data import describe_mix, mix_rows

PILOT_SIZE = 10_000


def completed(name):
    local = common.run_path(name)
    for path in (local, common.DRIVE / "runs" / name):
        if (path / "_SUCCESS").is_file():
            return path
    raise FileNotFoundError(f"Missing completed run {name} in local runs or Drive")


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def baseline(config):
    """Keep both the archived source queries and the actual mixed examples out of the extension."""
    splits = {name: load_split(name, config) for name in config["data"]["sizes"]}
    tests = no_call_test_rows(splits["no_call_test"], config)
    fingerprint = test_fingerprint(tests)
    evaluation = completed(config["step4"]["evaluation_run"])
    if read_json(evaluation / "summary.json").get("no_call_test_sha256") != fingerprint:
        raise ValueError("The No-call test inputs have changed since v2")
    parent = completed(config["step4"]["warmup_run"])
    hashes = {
        "manifest_sha256": digest(common.DATA / "manifest.json"),
        "protocol_sha256": digest(common.ROOT / "toolforge/protocol.py"),
        "uv_lock_sha256": digest(common.HOME / "uv.lock"),
    }
    for run in (parent, evaluation):
        meta = read_json(run / "metadata.json")
        if any(meta.get(k) != v for k, v in hashes.items()):
            raise ValueError(f"{run.name}: v2 data, protocol or dependencies differ")
    negatives = parent / "no_call_train.jsonl"
    replacements = {}
    for row in read_rows(negatives):
        source_id = row.get("replaced_id", row["id"])
        if source_id in replacements or row["calls"] or not row["tools"]:
            raise ValueError("Invalid v2 No-call training records")
        replacements[source_id] = row
    warmup = [replacements.get(row["id"], row) for row in splits["sft_train"]]
    expected = {"positive": 1800, "unavailable": 100, "direct_qa": 100}
    if len(replacements) != 200 or describe_mix(warmup, log=False) != expected:
        raise ValueError("Expected the full v2 run with 1,800 + 100 + 100 examples")
    hashes.update(no_call_test_sha256=fingerprint, warmup_sha256=digest(negatives))
    return splits, tests, warmup, hashes


def inventory(source, splits, tests, warmup, held_out, features, limits):
    reserved = [r for rows in splits.values() for r in rows] + tests + warmup
    ids = {r["id"] for r in reserved}
    queries = {query_key(r["query"]) for r in reserved}
    counts, lengths, pool = Counter(), [], []
    progress = Progress("xLAM", len(source), "rows")
    for i, raw in enumerate(source):
        progress.update(1)
        try:
            row = normalize(raw, i)
        except (ValueError, TypeError, KeyError, AttributeError):
            counts["invalid"] += 1
            continue
        key = query_key(row["query"])
        if row["id"] in ids or key in queries:
            counts["reserved_or_duplicate"] += 1
            continue
        ids.add(row["id"])
        queries.add(key)
        if any(t["name"] in held_out for t in row["tools"]):
            counts["held_out_tool"] += 1
            continue
        encoded = features(row)
        length = len(encoded["input_ids"])
        target = sum(encoded["completion_mask"])
        if (length > limits["max_length"] or target > limits["max_new_tokens"]
                or length - target + limits["max_new_tokens"] > limits["max_model_len"]):
            counts["too_long"] += 1
            continue
        pool.append(row)
        lengths.append(length)
    lengths.sort()
    report = {"source_rows": len(source), "excluded": dict(counts), "new_candidates": len(pool),
              "available_total": len(pool) + len(warmup),
              "new_positive_tokens": {f"p{p}": lengths[math.ceil(len(pool) * p / 100) - 1]
                                      for p in (50, 95, 100) if lengths}}
    print("Inventory", compact(report), flush=True)
    return pool, queries, report


def donor_compatible(question, tools):
    """Reject obvious topical matches and general-purpose question-answering tools."""
    words = set(re.findall(r"[a-z]{4,}", question.lower()))
    words -= {"what", "which", "when", "where", "does", "with", "from", "that", "this", "would",
              "will", "have", "your", "about", "some", "please", "could", "into", "there", "they"}
    for tool in tools:
        text = f'{tool["name"]} {tool.get("description", "")}'.lower()
        if re.search(r"chatgpt|chat_gpt|question.answer|answer.any|web.search|google.search", text):
            return False
        if words.intersection(re.findall(r"[a-z]{4,}", text)):
            return False
    return True


def extend(warmup, pool, questions, seed, fits):
    """Preserve the v2 prefix and mix each subsequent block independently."""
    rows = warmup.copy()
    offset = 0
    boundary = PILOT_SIZE - len(warmup)
    for block in (pool[:boundary], pool[boundary:]):
        if not block:
            continue
        n = len(block) // 20
        prompts = questions[offset:offset + n]
        by_query = {q["query"]: q for q in prompts}
        if len(by_query) != n:
            raise ValueError("Insufficient unique QA prompts for the requested extension")

        def valid(row):
            if row["no_call_type"] == "direct_qa" and not donor_compatible(row["query"], row["tools"]):
                return False
            return fits(row)

        # ID coverage is guaranteed by the frozen v2 prefix, not by each new block.
        mixed = mix_rows(block, n, list(by_query), seed + offset, valid, preserve_targets=False)
        for row in mixed:
            if row.get("no_call_type") == "direct_qa":
                row["qa_origin"] = {k: v for k, v in by_query[row["query"]].items() if k != "query"}
        rows.extend(mixed)
        offset += n
    return rows


def validate(rows, splits, tests, held_out):
    reserved = [r for name, group in splits.items() if name != "sft_train" for r in group] + tests
    queries = {query_key(r["query"]) for r in reserved}
    ids = {r["id"] for r in reserved}
    targets = set()
    for row in rows:
        key = query_key(row["query"])
        if key in queries or row["id"] in ids:
            raise ValueError(f"Duplicate or reserved training example {row['id']}")
        queries.add(key)
        ids.add(row["id"])
        if any(t["name"] in held_out for t in row["tools"] + row["calls"]):
            raise ValueError(f"Reserved OOD tool in training example {row['id']}")
        targets.update(c["name"] for c in row["calls"])
    if any(c["name"] not in targets for r in splits["id_test"] for c in r["calls"]):
        raise ValueError("Missing ID test target coverage")
    return len(targets)


def prepare(config, name, use_all=True, audit=False):
    from transformers import AutoTokenizer

    if not audit:
        if not use_all and name == "step4-all":
            raise ValueError("The step4-all stage is reserved for the complete dataset")
        common.check_new_run(name)
    splits, tests, warmup, hashes = baseline(config)
    manifest = read_json(common.DATA / "manifest.json")
    held_out = set(manifest["stats"]["reserved_tool_names"])
    limits = common.data_settings(config)
    source, info = cached(limits)
    if info != manifest["sources"] or len(source) != manifest["source_rows"]:
        raise ValueError("xLAM snapshot differs from the archived split manifest")
    tokenizer = AutoTokenizer.from_pretrained(common.MODEL, local_files_only=True)

    def features(row):
        return sft_features(row, tokenizer)

    pool, blocked, stats = inventory(source, splits, tests, warmup, held_out, features, limits)
    if audit:
        return
    if not use_all and stats["available_total"] < PILOT_SIZE:
        raise ValueError(f"Insufficient eligible examples for {PILOT_SIZE} rows")
    random.Random(config["seed"]).shuffle(pool)
    if not use_all:
        pool = pool[:PILOT_SIZE - len(warmup)]
    questions, qa = select_questions(len(pool) // 20, blocked, config["seed"], config["step4"]["qa_sources"])
    rows = extend(warmup, pool, questions, config["seed"],
                  lambda row: len(features(row)["input_ids"]) <= limits["max_length"])
    if len(rows) != (stats["available_total"] if use_all else PILOT_SIZE):
        raise ValueError("Incomplete Step 4 training set")
    print(f"{name}: {len(rows):,} training examples", flush=True)
    stats["target_tools"] = validate(rows, splits, tests, held_out)
    stats["mix"] = describe_mix(rows, log=not use_all)
    stats["new_qa_topics"] = dict(Counter(q["topic"] for q in questions))
    print("New QA", compact(qa["counts"]), compact(stats["new_qa_topics"]), flush=True)
    pilot = hashlib.sha256()
    for row in rows[:PILOT_SIZE]:
        pilot.update((compact(row) + "\n").encode("utf-8"))
    print(f"First {min(PILOT_SIZE, len(rows))} rows: {pilot.hexdigest()}", flush=True)
    path = common.new_run(name, config)
    train_file = path / "train.jsonl"
    with train_file.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(compact(row) + "\n")
    with (path / "new_qa.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows[len(warmup):]:
            if row.get("qa_origin"):
                stream.write(compact({"query": row["query"], **row["qa_origin"], "donor_id": row["donor_id"],
                                      "tools": [t["name"] for t in row["tools"]]}) + "\n")
    write_json(path / "training_manifest.json", {
        **hashes, "warmup_run": config["step4"]["warmup_run"], "warmup_size": len(warmup),
        "count": len(rows), "sha256": digest(train_file), "pilot_sha256": pilot.hexdigest(),
        "stats": stats, "qa": qa,
    })
    common.finish_run(path)


def load_training(config, name, warm_start=False):
    path = completed(name)
    manifest_path = path / "training_manifest.json"
    meta = read_json(manifest_path)
    splits, tests, warmup, hashes = baseline(config)
    if meta["warmup_run"] != config["step4"]["warmup_run"] or any(meta[k] != v for k, v in hashes.items()):
        raise ValueError("Training data was prepared against a different v2 run or evaluation protocol")
    train_file = path / "train.jsonl"
    if digest(train_file) != meta["sha256"]:
        raise ValueError("Step 4 training file checksum mismatch")
    rows = read_rows(train_file)
    if len(rows) != meta["count"] or rows[:len(warmup)] != warmup:
        raise ValueError("Step 4 data is missing the original v2 prefix")
    full_dataset = len(rows) == meta["stats"]["available_total"]
    if name == "step4-all" and not full_dataset:
        raise ValueError("Expected all eligible training examples in step4-all")
    validate(rows, splits, tests, set(read_json(common.DATA / "manifest.json")["stats"]["reserved_tool_names"]))
    details = {"name": name, "manifest_sha256": digest(manifest_path), "warm_start": warm_start,
               "full_dataset": full_dataset and not warm_start,
               "sha256": meta["sha256"], "pilot_sha256": meta["pilot_sha256"]}
    adapter = None
    if warm_start:
        rows = rows[len(warmup):]
        adapter = completed(meta["warmup_run"]) / "export"
        cfg = read_json(adapter / "adapter_config.json")
        lora = config["sft"]["lora"]
        if (cfg["r"] != lora["r"] or cfg["lora_alpha"] != lora["alpha"]
                or cfg["lora_dropout"] != lora["dropout"]
                or set(cfg["target_modules"]) != set(lora["target_modules"])):
            raise ValueError("LoRA settings differ from the warm-up adapter")
        details["adapter"] = str(adapter)
    details["rows"] = len(rows)
    config["sft"]["training_data"] = details
    return rows, adapter


def main():
    cli = common.parser(__doc__)
    cli.add_argument("--name", help="Output stage name (default: step4-all)")
    size = cli.add_mutually_exclusive_group()
    size.add_argument("--all", action="store_true", dest="use_all", help="Include all eligible rows (default)")
    size.add_argument("--pilot", action="store_false", dest="use_all", help="Reproduce only the 10k data sample")
    cli.set_defaults(use_all=True)
    cli.add_argument("--audit-only", action="store_true", help="Count xLAM rows without fetching QA or writing files")
    args = cli.parse_args()
    name = args.name or ("step4-all" if args.use_all else "step4-10k")
    try:
        prepare(common.load_config(args.config), name, args.use_all, args.audit_only)
    except (ValueError, OSError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
