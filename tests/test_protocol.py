import json
import tempfile
import unittest
from pathlib import Path

from toolforge.engine import Generation, decode_completion
from toolforge.evaluate import evaluate_split, select_demos
from toolforge.protocol import (
    ASSISTANT, END, NO_CALL, parse_response, prompt, response, score, sft_features,
)
from toolforge.splits import normalize


class Characters:
    eos_token_id = -1

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.row = normalize({
            "id": 7, "query": "上海天气如何？",
            "tools": '[{"name":"weather","parameters":{"city":{"type":"str","required":true},"unit":{}}}]',
            "answers": '[{"name":"weather","arguments":{"city":"上海","unit":"C"}}]',
        }, 0)
        self.answer = '<tool_call>\n{"name":"weather","arguments":{"city":"上海","unit":"C"}}\n</tool_call>'

    def test_literal_match_only(self):
        self.assertEqual(response(self.row["calls"]), self.answer)
        self.assertTrue(score(self.answer, self.row)["exact_match"])
        for text in (
            self.answer + "\n", " " + self.answer, self.answer.replace(":", ": "),
            self.answer.replace('"city":"上海","unit":"C"', '"unit":"C","city":"上海"'),
        ):
            with self.subTest(text=text):
                metrics = score(text, self.row)
                self.assertFalse(metrics["exact_match"])
                self.assertTrue(metrics["format_valid"])
                self.assertTrue(metrics["argument_names_valid"])

    def test_structural_errors_and_extraneous_text(self):
        for text in (
            "", "<tool_call>", self.answer + " ok", "preface " + self.answer,
            "<tool_call>[]</tool_call>", '<tool_call>{"name":"weather"}</tool_call>',
            self.answer.replace('"C"', 'NaN'), self.answer.replace('"C"', '"C","unit":"F"'),
            self.answer.replace('"C"', '"C","extra":5').replace("</tool_call>", ""),
        ):
            with self.subTest(text=text):
                self.assertFalse(score(text, self.row)["format_valid"])

    def test_call_names_and_required_arguments(self):
        unknown = score(self.answer.replace("weather", "forecast"), self.row)
        self.assertTrue(unknown["format_valid"])
        self.assertFalse(unknown["tool_names_valid"])
        for text in (self.answer.replace("city", "town"), self.answer.replace('"city":"上海",', "")):
            metrics = score(text, self.row)
            self.assertTrue(metrics["tool_names_valid"])
            self.assertFalse(metrics["argument_names_valid"])

    def test_multi_and_no_call(self):
        self.assertEqual(parse_response(self.answer + "\n" + self.answer), self.row["calls"] * 2)
        self.assertEqual(response([]), NO_CALL)
        negative = score(NO_CALL, {**self.row, "calls": []})
        self.assertTrue(negative["exact_match"] and negative["no_call"])
        self.assertFalse(negative["has_tool_call"])
        self.assertFalse(score(NO_CALL, self.row)["exact_match"])

    def test_completion_mask_and_prompt_boundary(self):
        context = prompt(self.row["query"], self.row["tools"])
        self.assertTrue(context.endswith(ASSISTANT))
        self.assertNotIn(self.answer, context)
        features = sft_features(self.row, Characters())
        mask = features["completion_mask"]
        self.assertEqual(mask, [0] * len(context) + [1] * len(self.answer + END))
        self.assertEqual(Characters().decode(features["input_ids"]), context + self.answer + END)
        self.assertEqual(decode_completion(Characters(), [32, 65, 10, -1]), " A\n")
        self.assertEqual(decode_completion(Characters(), [32, 65, 10]), " A\n")

    def test_demos_and_batch_scoring(self):
        training = [{**self.row, "query": "independent example", "id": "demo"}]
        demos = select_demos(training, Characters(), 1, 5000)
        with self.assertRaises(ValueError):
            select_demos(training, Characters(), 1, 1)
        self.assertEqual(select_demos(training, Characters(), 0, 0), [])
        captured = []

        def generate(prompts):
            captured.extend(prompts)
            return [Generation(self.answer, "stop", 123) for _ in prompts]

        engine = type("Engine", (), {"generate": staticmethod(generate)})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.jsonl"
            result = evaluate_split(engine, [self.row] * 3, demos, 2, path)
            self.assertEqual(result["count"], 3)
            self.assertEqual(result["exact_match"], 1.0)
            self.assertEqual(len(captured), 3)
            self.assertEqual(captured[0].count(self.answer), 1)
            self.assertNotIn(self.answer, captured[0].split(self.row["query"])[-1])
            self.assertEqual(json.loads(path.read_text().splitlines()[0])["prediction"], self.answer)
