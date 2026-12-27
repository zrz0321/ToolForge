"""Normalize xLAM and build fixed, query-disjoint experimental splits."""

import random
from collections import Counter

from .protocol import compact, parse_json, valid_arguments


def _unpack(value, expected):
    if isinstance(value, str):
        value = parse_json(value)
    if not isinstance(value, expected):
        raise ValueError(f"Expected {expected.__name__}")
    return value


def _name(obj):
    name = obj["name"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Missing name")
    return name


def normalize(raw, index):
    query = raw["query"]
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Missing query")
    table = {}
    for item in _unpack(raw["tools"], list):
        tool = item["function"] if item.get("type") == "function" else item
        name = _name(tool)
        params = _unpack(tool.get("parameters") or {}, dict)
        if name in table:
            raise ValueError("Duplicate tool name")
        table[name] = {"name": name, "description": tool.get("description") or "", "parameters": params}

    calls = []
    for item in _unpack(raw["answers"], list):
        name = _name(item)
        args = _unpack(item["arguments"], dict)
        call = {"name": name, "arguments": args}
        if name not in table or not valid_arguments(call, table[name]):
            raise ValueError("Unknown tool or invalid argument names")
        calls.append(call)
    if not calls:
        raise ValueError("No positive reference")

    row = {"id": str(raw.get("id", index)), "query": query, "tools": list(table.values()), "calls": calls}
    text = compact(row)
    if any(t in text for t in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<tool_call>", "</tool_call>")):
        raise ValueError("Embedded control token")
    return row


def _names(row, key):
    return {obj["name"] for obj in row[key]}


def build_splits(source, settings, fits):
    counts = settings["data"]["sizes"]
    fraction = settings["data"]["ood_tool_fraction"]
    if not 0 < fraction < 1 or any(n <= 0 for n in counts.values()):
        raise ValueError("Expected positive split sizes and 0 < ood_tool_fraction < 1")

    rng = random.Random(settings["seed"])
    skipped = Counter()
    ids, queries = set(), set()
    rows = []
    for index, raw in enumerate(source):
        try:
            row = normalize(raw, index)
        except (ValueError, TypeError, KeyError, AttributeError):
            skipped["invalid"] += 1
            continue
        key = " ".join(row["query"].casefold().split())
        if row["id"] in ids or key in queries:
            skipped["duplicate"] += 1
            continue
        rows.append(row)
        queries.add(key)
        ids.add(row["id"])

    if not rows:
        raise ValueError("No usable xLAM rows. Check the source schema and the dataset revision.")
    names = sorted({call["name"] for row in rows for call in row["calls"]})
    held_out = set(rng.sample(names, max(1, round(len(names) * fraction))))
    rng.shuffle(rows)
    ood, pool = [], []
    for row in rows:
        if _names(row, "calls") <= held_out:
            ood.append(row)
        elif _names(row, "tools").isdisjoint(held_out):
            pool.append(row)

    def take(split, candidates):
        result = []
        for row in candidates:
            if not fits(row):
                skipped["too_long"] += 1
                continue
            result.append(row)
            if len(result) == counts[split]:
                return result
        raise ValueError(
            f"Only {len(result)}/{counts[split]} rows for {split}. "
            f"Check lengths or OOD fraction. Skipped: {dict(skipped)}"
        )

    pool = iter(pool)
    train = take("sft_train", pool)
    seen = {c["name"] for row in train for c in row["calls"]}
    splits = {
        "sft_train": train,
        "preference_pool": take("preference_pool", pool),
        "validation": take("validation", pool),
        "id_test": take("id_test", (row for row in pool if _names(row, "calls") <= seen)),
        "ood_test": take("ood_test", ood),
    }

    def negatives():
        for row in pool:
            original = _names(row, "tools")
            # A different training tool list avoids making an empty list a shortcut.
            start = rng.randrange(len(train))
            for offset in range(len(train)):
                donor = train[(start + offset) % len(train)]
                if original.isdisjoint(_names(donor, "tools")):
                    yield {
                        "id": row["id"], "query": row["query"], "tools": donor["tools"], "calls": [],
                        "synthetic": "disjoint_tools", "donor_id": donor["id"],
                        "original_tool_names": sorted(original),
                    }
                    break

    splits["no_call_test"] = take("no_call_test", negatives())
    return splits, {
        "unique_candidates": len(rows), "skipped": dict(skipped),
        "reserved_tool_names": sorted(held_out),
        "seen_target_count": len(seen),
    }
