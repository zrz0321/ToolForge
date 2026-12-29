"""Build the SFT mixture in memory from the immutable Colab splits."""

import random
import re
from collections import Counter

from .common import MODEL, ROOT, load_config, load_split, parser
from .no_call import held_out_questions, query_key, read_questions
from .protocol import compact, sft_features


def mix_counts(settings, size):
    spec = settings.get("no_call", {})
    if not isinstance(spec, dict) or set(spec) - {"unavailable", "direct_qa", "questions"}:
        raise ValueError("Expected sft.no_call with unavailable, direct_qa and optional questions")
    counts = spec.get("unavailable", 0), spec.get("direct_qa", 0)
    if any(type(n) is not int or n < 0 for n in counts) or sum(counts) >= size:
        raise ValueError("No-call counts must be non-negative integers leaving at least one positive row")
    if counts[1] and "questions" in spec and not (isinstance(spec["questions"], str) and spec["questions"].strip()):
        raise ValueError("sft.no_call.questions must be a path to a text file")
    return counts


def tool_terms(tools):
    # Also reject obvious aliases such as get_weather and weather_forecast.
    terms = {term for t in tools for term in re.findall(r"[a-z]{4,}", t["name"].casefold())
             if term not in {"find", "search", "list", "fetch", "data", "info", "details", "tool", "function"}}
    for tool in tools:
        description = tool.get("description")
        if isinstance(description, str) and description.strip():
            terms.add(query_key(description))
    return terms


def mix_rows(train, unavailable, questions, seed, fits, *, preserve_targets=True):
    count = unavailable + len(questions)
    if not count:
        return train
    rng = random.Random(seed)
    # Count rows, not calls. A repeated call in one row is a single training example.
    targets = [{call["name"] for call in row["calls"]} for row in train]
    remaining = Counter(name for names in targets for name in names)
    replace = []
    for i in rng.sample(range(len(train)), len(train)):
        if not preserve_targets or all(remaining[name] > 1 for name in targets[i]):
            replace.append(i)
            remaining.subtract(targets[i])
            if len(replace) == count:
                break
    if len(replace) < count:
        raise ValueError(f"Only {len(replace)}/{count} rows replaceable without losing ID tool coverage. "
                         "Reduce sft.no_call counts.")

    excluded = set(replace)
    donors = [r for i, r in enumerate(train) if i not in excluded and r["tools"]]
    rng.shuffle(donors)
    mixed = train.copy()
    for slot, i in enumerate(replace):
        source = train[i]
        if slot < unavailable:
            negative = {
                "id": source["id"], "query": source["query"], "calls": [],
                "no_call_type": "unavailable", "original_calls": source["calls"],
                "original_tool_names": sorted(t["name"] for t in source["tools"]),
            }
        else:
            negative = {
                "id": f"direct-qa-{source['id']}", "query": questions[slot - unavailable],
                "calls": [], "no_call_type": "direct_qa", "replaced_id": source["id"],
            }
        terms = tool_terms(source["tools"]) if slot < unavailable else set()
        for offset in range(len(donors)):
            donor = donors[(slot + offset) % len(donors)]
            tools = donor["tools"]
            if slot < unavailable and (
                any(t["name"] in negative["original_tool_names"] for t in tools)
                or terms.intersection(tool_terms(tools))
            ):
                continue
            row = dict(negative, tools=tools, donor_id=donor["id"])
            if fits(row):
                mixed[i] = row
                break
        else:
            raise ValueError(f"No suitable training tool list fits negative {negative['id']}")
    return mixed


def training_rows(config, tokenizer):
    train = load_split("sft_train", config)
    settings = config["sft"]
    unavailable, direct = mix_counts(settings, len(train))
    questions = []
    reserved = held_out_questions(config)
    if {query_key(q) for q in reserved}.intersection(query_key(r["query"]) for r in train):
        raise ValueError("A No-call test question duplicates a training query")
    if direct:
        # Use held-out text only for exact question de-duplication, never as examples or donors.
        blocked = reserved + [r["query"] for r in train]
        for split in config["data"]["sizes"]:
            if split != "sft_train":
                blocked.extend(r["query"] for r in load_split(split, config))
        path = ROOT / settings["no_call"].get("questions", "configs/no_call_qa.txt")
        questions = read_questions(path, direct, config["seed"], blocked)

    def fits(row):
        return len(sft_features(row, tokenizer)["input_ids"]) <= settings["max_length"]

    return mix_rows(train, unavailable, questions, config["seed"], fits)


def describe_mix(rows, *, log=True):
    counts = Counter(r.get("no_call_type", "positive") for r in rows)
    stats = {key: counts[key] for key in ("positive", "unavailable", "direct_qa")}
    if log:
        print("SFT examples:", compact(stats), flush=True)
    return stats


def main():
    cli = parser(__doc__)
    cli.add_argument("--examples", type=int, default=2, help="Preview N examples per No-call type")
    args = cli.parse_args()
    if args.examples < 0:
        cli.error("--examples must be non-negative")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    rows = training_rows(load_config(args.config), tokenizer)
    describe_mix(rows)
    for kind in ("unavailable", "direct_qa"):
        examples = [r for r in rows if r.get("no_call_type") == kind]
        for row in examples[:args.examples]:
            print(compact({**row, "tools": [t["name"] for t in row["tools"]]}))


if __name__ == "__main__":
    main()
