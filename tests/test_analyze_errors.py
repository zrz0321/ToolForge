"""Check offline error attribution independently of the model and the GPU."""

import json
import tempfile
import unittest
from pathlib import Path

from toolforge.analyze_errors import analyze, analyze_split, classify
from toolforge.protocol import parse_response, response, score


def calls(*args):
    return [{"name": "lookup", "arguments": a} for a in args]


def compare(expected, actual):
    row = {"reference": response(expected), "prediction": actual}
    return classify(expected, parse_response(actual), row)


class ErrorAnalysisTests(unittest.TestCase):
    def test_serialization_and_order_do_not_relax_em(self):
        ref = calls({"opts": {"a": 1, "b": 2}})
        text = response(ref)
        for pred, kind in (
            (response(calls({"opts": {"b": 2, "a": 1}})), "key_order"),
            (text + "\n", "serialization"),
            (text.replace('"a":1', '"a":1.0'), "serialization"),
            (text.replace('"a":1', '"a":true'), "type"),
            (text.replace('"a":1', '"a":0.1'), "value"),
        ):
            with self.subTest(pred=pred):
                self.assertNotEqual(text, pred)
                self.assertEqual(compare(ref, pred)[0], kind)

    def test_differences_preserve_positions_and_nulls(self):
        ref = calls({"a": 1}, {"items": [{"a": None, "b": 2}, "foo"]})
        pred = calls({"a": 1}, {"items": [{"c": None, "b": "2"}, "Foo"]})
        kind, changes = compare(ref, response(pred))
        self.assertEqual(kind, "mixed")
        self.assertEqual({d["kind"] for d in changes}, {"missing", "extra", "type", "value"})
        self.assertEqual(changes[0], {"kind": "missing", "path": [1, "items", 0, "a"], "reference": None})
        self.assertEqual(compare(calls({"a": [1]}), response(calls({"a": []})))[0], "value")

    def test_permutations_preserve_multiplicity(self):
        ref = calls({"a": 1}, {"a": 2}, {"a": 1})
        self.assertEqual(compare(ref, response([ref[1], ref[0], ref[2]])), ("call_order", []))
        self.assertEqual(compare(ref, response([ref[1], ref[1], ref[2]]))[0], "value")

    def test_select_only_positive_sequence_matches_that_fail_em(self):
        ref = calls({"a": 1})
        gold = response(ref)
        examples = [gold, "<no_call/>", "bad json", gold.replace("lookup", "unknown"),
                    response(calls({})), response(calls({"a": 1, "b": 2}))]
        tool = {"name": "lookup", "parameters": {"a": {}}}
        rows = [
            {"id": str(i), "reference": gold, "prediction": pred,
             "metrics": score(pred, {"calls": ref, "tools": [tool]})}
            for i, pred in enumerate(examples)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            text = "".join(json.dumps(r) + "\n" for r in rows)
            for split in ("id", "ood"):
                path = run / f"{split}_test_0shot.jsonl"
                path.write_text(text)
            stats = {"count": 6, "exact_match": 1 / 6, "tool_sequence_match": 3 / 6}
            summary = {"results": {f"{split}_test_0shot": stats for split in ("id", "ood")}}
            (run / "summary.json").write_text(json.dumps(summary))
            for result in analyze(run).values():
                self.assertEqual(result["selected"], 2)
                self.assertEqual(result["categories"], {"missing": 1, "extra": 1})
                self.assertEqual([case["id"] for case in result["cases"]], ["4", "5"])
            stats["count"] = 7
            with self.assertRaisesRegex(ValueError, "summary"):
                analyze_split(path, summary)
            path.write_text(text + text)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                analyze_split(path)
            rows[0]["metrics"]["exact_match"] = False
            path.write_text(json.dumps(rows[0]))
            with self.assertRaisesRegex(ValueError, "disagree"):
                analyze_split(path)
