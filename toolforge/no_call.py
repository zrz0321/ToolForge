"""Shared question handling and deterministic No-call test construction."""

import hashlib
import random
from itertools import zip_longest

from .common import ROOT
from .protocol import compact


def query_key(query):
    return " ".join(query.casefold().split())


def read_questions(path, count, seed, excluded):
    blocked = {query_key(q) for q in excluded}
    questions = []
    for line in path.read_text(encoding="utf-8").splitlines():
        query = line.strip()
        if not query or query_key(query) in blocked:
            continue
        if any(token in query for token in ("<|", "<tool_call>", "</tool_call>", "<no_call/>")):
            raise ValueError(f"Unexpected protocol token in {path}")
        blocked.add(query_key(query))
        questions.append(query)
    if len(questions) < count:
        raise ValueError(f"Only {len(questions)}/{count} unique direct questions in {path}")
    random.Random(seed).shuffle(questions)
    return questions[:count]


def held_out_questions(config):
    spec = config["inference"].get("no_call_test", {})
    if not isinstance(spec, dict) or set(spec) - {"direct_qa", "questions"}:
        raise ValueError("Expected inference.no_call_test with direct_qa and optional questions")
    count = spec.get("direct_qa", 0)
    if type(count) is not int or count < 0 or (count and count > config["data"]["sizes"]["no_call_test"]):
        raise ValueError("inference.no_call_test.direct_qa must be between 0 and the No-call test size")
    if not count:
        return []
    path = spec.get("questions", "configs/no_call_qa_test.txt")
    if not isinstance(path, str) or not path.strip():
        raise ValueError("Expected a path for inference.no_call_test.questions")
    return read_questions(ROOT / path, count, config["seed"], [])


def no_call_test_rows(rows, config):
    """Keep the original prompts for one group and reuse the other group's nonempty tool lists."""
    questions = held_out_questions(config)
    if len(questions) > len(rows):
        raise ValueError("Not enough No-call tool lists for direct QA")
    if {query_key(q) for q in questions}.intersection(query_key(r["query"]) for r in rows):
        raise ValueError("A direct QA test question duplicates an archived No-call query")
    boundary = len(rows) - len(questions)
    unavailable = [dict(row, no_call_type="unavailable") for row in rows[:boundary]]
    direct = [{
        "id": f"test-qa-{source['id']}", "query": query, "tools": source["tools"], "calls": [],
        "no_call_type": "direct_qa", "donor_id": source["donor_id"],
    } for source, query in zip(rows[boundary:], questions, strict=True)]
    # Interleave before applying --limit so a two-row smoke run covers both behaviors.
    return [row for pair in zip_longest(unavailable, direct) for row in pair if row is not None]


def test_fingerprint(rows):
    # The archived manifest covers the old No-call pool, but not the replacement questions.
    payload = [[r["no_call_type"], r["id"], r["query"], r["tools"]] for r in rows]
    return hashlib.sha256(compact(payload).encode("utf-8")).hexdigest()
