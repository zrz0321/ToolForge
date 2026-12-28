"""Select standalone English user prompts for Step 4. Never copy assistant answers."""

import random
import re
from collections import Counter, defaultdict, deque
from itertools import zip_longest


SOURCES = {
    "dolly": ("databricks/databricks-dolly-15k", "train", "CC-BY-SA-3.0"),
    "no_robots": ("HuggingFaceH4/no_robots", "train", "CC-BY-NC-4.0"),
    "ultrachat": ("HuggingFaceH4/ultrachat_200k", "train_sft", "MIT"),
}
CATEGORIES = {
    "dolly": {"open_qa", "general_qa", "brainstorming", "creative_writing"},
    "no_robots": {"open qa", "chat", "brainstorm", "generation", "rewrite"},
}
TOPICS = ("knowledge", "advice", "writing", "language", "knowledge")

# Conservative filters for the routing task. They cannot prove semantic irrelevance.
EXTERNAL = re.compile(
    r"https?://|www\.|\S+@\S+|<\||</?(?:tools?|tool_call|no_call)|"
    r"\b(?:today|tomorrow|yesterday|tonight|current(?:ly)?|latest|recent(?:ly)?|upcoming|"
    r"this (?:week|month|year)|right now|near me|real[- ]time|live score|weather|forecast|"
    r"prices?|exchange rates?|stocks?|time zones?|stock market|traffic|flights?|"
    r"real time|now|last (?:night|week|month|year)|nearby|directions to|tickets?|"
    r"set (?:a |an )?(?:timer|alarm|reminder)|make (?:a |an )?(?:reservation|appointment)|"
    r"browse|look up|search|google|online|websites?|links?|urls?|citations?|sources?|"
    r"references?|download|upload|api|password|log ?in|my account|my location|"
    r"book (?:me|a|an|the)|reserve|schedule|remind|send|purchase|order (?:me|a|an)|"
    r"call (?:me|my|the)|run (?:the |this )?(?:code|script)|"
    r"attached|attachment|above|below|following|previous|provided|this (?:text|passage|image|article|file|document)|"
    r"ignore (?:all|previous|prior)|system prompt)\b", re.I,
)
LEAD = re.compile(
    r"^(?:(?:please|can you|could you|would you|please help me)\s+)*"
    r"(?:what|why|who|where|which|how|when|do|does|is|are|can|should|would|"
    r"tell|explain|describe|suggest|give|list|write|create|brainstorm|name|"
    r"translate|rewrite|rephrase|define|compare|provide|help|summarize|draft)\b", re.I,
)


def fingerprint(text):
    """Collapse punctuation, common filler words and simple word-order changes."""
    words = re.findall(r"\w+", text.casefold())
    stop = {"a", "an", "the", "can", "could", "you", "please", "tell", "me", "explain", "do", "does", "is"}
    return " ".join(sorted(w for w in words if w not in stop))


def candidate(source, row):
    category = str(row.get("category", "")).strip().casefold()
    if source in CATEGORIES and category not in CATEGORIES[source]:
        return None
    if source == "dolly":
        if (row.get("context") or "").strip():
            return None
        text = row.get("instruction")
    else:
        text = row.get("prompt")
        messages = row.get("messages") or []
        if messages:
            if messages[0].get("role") != "user":
                return None
            text = messages[0].get("content")
    if not isinstance(text, str):
        return None
    question = " ".join(text.split())
    if (not 16 <= len(question) <= 350 or not LEAD.search(question)
            or EXTERNAL.search(question) or question.endswith(":")
            or len(re.findall(r"[A-Za-z]+", question)) < 4):
        return None
    if re.search(r"\b(?:rewrite|translate|rephrase|summarize)\b", question, re.I):
        if not re.search(r"[:“\"]|\s'.+'", question):
            return None
    if re.search(r"\b(?:word|synonym|antonym|grammar|sentence|tense|meaning|noun|verb|"
                 r"adjective|riddle|logic|difference|compare|similarities|distinguish)\b", question, re.I):
        topic = "language"
    elif category in ("generation", "creative_writing", "rewrite") or re.search(
            r"\b(?:write|compose|rewrite|translate|rephrase|essay|poem|story|draft)\b", question, re.I):
        topic = "writing"
    elif category in ("chat", "brainstorm", "brainstorming") or re.search(
            r"\b(?:advice|tips|suggest|recommend|should I|how (?:do|can) I)\b", question, re.I):
        topic = "advice"
    else:
        topic = "knowledge"
    return {"query": question, "source": source, "category": category, "topic": topic}


def hf_rows(name, revision, provenance):
    from datasets import load_dataset
    from huggingface_hub import HfApi

    repo, split, license_id = SOURCES[name]
    sha = HfApi().dataset_info(repo, revision=revision).sha
    provenance[name] = {"repo": repo, "revision": sha, "split": split, "license": license_id}
    print(f"Reading {repo} ({split}, {sha})", flush=True)
    return load_dataset(repo, revision=sha, split=split, streaming=True)


def select_questions(count, blocked, seed, revisions, *, reader=hf_rows):
    """Prefer both human-written corpora, streaming UltraChat only for a shortfall."""
    if set(revisions) - SOURCES.keys():
        raise ValueError("Unknown Step 4 QA source")
    seen = {fingerprint(q) for q in blocked}
    provenance, stats = {}, Counter()

    def candidates(name):
        revision = revisions.get(name)
        if not revision:
            return
        for index, raw in enumerate(reader(name, revision, provenance)):
            stats[name + "_scanned"] += 1
            item = candidate(name, raw)
            if item:
                yield dict(item, source_index=index)

    def primary():
        queues = []
        for name in ("dolly", "no_robots"):
            items = list(candidates(name))
            random.Random(seed).shuffle(items)
            queues.append(items)
        for pair in zip_longest(*queues):
            yield from (q for q in pair if q is not None)

    def unique(stream):
        for item in stream:
            key = fingerprint(item["query"])
            if not key or key in seen:
                stats["duplicate"] += 1
                continue
            seen.add(key)
            yield item

    buckets = defaultdict(deque)
    for item in unique(primary()):
        buckets[item["topic"]].append(item)
    result = []
    while any(buckets.values()) and len(result) < count:
        for topic in TOPICS:
            if buckets[topic]:
                result.append(buckets[topic].popleft())
                if len(result) == count:
                    break
    if len(result) < count:
        # Preserve dataset order even when different sized runs need different supplements.
        for item in unique(candidates("ultrachat")):
            result.append(item)
            if len(result) == count:
                break
    if len(result) < count:
        raise ValueError(f"Only {len(result)}/{count} eligible direct QA prompts after filtering. "
                         f"Check step4.qa_sources. Scanned: {dict(stats)}")
    stats.update(item["source"] + "_used" for item in result)
    return result, {"sources": provenance, "counts": dict(stats)}
