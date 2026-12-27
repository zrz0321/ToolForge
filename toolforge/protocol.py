"""Shared Qwen3 prompt, supervision and response protocol."""

import json
import re

END = "<|im_end|>"
NO_CALL = "<no_call/>"
# Qwen3's enable_thinking=False generation prefix. It is input, never a label.
ASSISTANT = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
SYSTEM = """You are a function-calling assistant.
Return only the required calls, each formatted as:
<tool_call>
{"name":"function_name","arguments":{"key":"value"}}
</tool_call>
Use compact JSON without spaces between fields. Separate calls with one newline.
If no available tool can fulfill the request, return only <no_call/>."""
CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _object(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError("Duplicate JSON key")
    return result


def _invalid_number(value):
    raise ValueError(f"Non-JSON number: {value}")


def parse_json(text):
    return json.loads(text, object_pairs_hook=_object, parse_constant=_invalid_number)


def response(calls):
    if not calls:
        return NO_CALL
    return "\n".join(f"<tool_call>\n{compact(c)}\n</tool_call>" for c in calls)


def prompt(query, tools, demos=()):
    """Each shot is an independent completed dialogue with its own tools."""
    prefix = "".join(
        prompt(row["query"], row["tools"]) + response(row["calls"]) + END + "\n"
        for row in demos
    )
    definitions = "\n".join(compact(tool) for tool in tools)
    return (
        f"{prefix}<|im_start|>system\n{SYSTEM}\n\nAvailable tools:\n"
        f"<tools>\n{definitions}\n</tools>{END}\n"
        f"<|im_start|>user\n{query}{END}\n{ASSISTANT}"
    )


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def sft_features(row, tokenizer):
    context = encode(tokenizer, prompt(row["query"], row["tools"]))
    target = encode(tokenizer, response(row["calls"]) + END)
    return {
        "input_ids": context + target,
        "completion_mask": [0] * len(context) + [1] * len(target),
    }


def parse_response(text):
    if text.strip() == NO_CALL:
        return []
    calls = []
    pos = 0
    for match in CALL.finditer(text):
        if text[pos:match.start()].strip():
            raise ValueError("Unexpected text between calls")
        call = parse_json(match.group(1))
        if (
            not isinstance(call, dict) or call.keys() != {"name", "arguments"}
            or not isinstance(call["name"], str) or not call["name"]
            or not isinstance(call["arguments"], dict)
        ):
            raise ValueError("Expected name and arguments")
        calls.append(call)
        pos = match.end()
    if not calls or text[pos:].strip():
        raise ValueError("Missing or incomplete call or extra text")
    return calls


def valid_arguments(call, tool):
    """Check names and required keys in xLAM flat parameters or JSON Schema."""
    params = tool.get("parameters", {})
    if isinstance(params.get("properties"), dict) and (
        params.get("type") == "object" or "type" not in params
    ):
        fields = params["properties"]
        required = set(params.get("required", []))
    else:
        fields = params
        required = {
            k for k, v in fields.items()
            if isinstance(v, dict) and str(v.get("required", False)).lower() == "true"
        }
    keys = call["arguments"].keys()
    return required <= keys <= fields.keys()


def score(text, row):
    """Score the raw decoded text before any parsing or whitespace handling."""
    reference = row["calls"]
    metrics = {
        "exact_match": text == response(reference),
        "has_tool_call": "<tool_call>" in text and "</tool_call>" in text,
        "format_valid": False,
        "tool_names_valid": False,
        "argument_names_valid": False,
        "tool_sequence_match": False,
        "no_call": False,
    }
    try:
        calls = parse_response(text)
    except (ValueError, RecursionError):
        return metrics

    metrics["format_valid"] = True
    metrics["no_call"] = not calls
    metrics["tool_sequence_match"] = [c["name"] for c in calls] == [c["name"] for c in reference]
    tools = {t["name"]: t for t in row["tools"]}
    if calls and all(c["name"] in tools for c in calls):
        metrics["tool_names_valid"] = True
        metrics["argument_names_valid"] = all(valid_arguments(c, tools[c["name"]]) for c in calls)
    return metrics
