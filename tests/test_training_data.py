"""Test No-call mixing against synthetic rows, without model or dataset downloads."""

import copy
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from toolforge import no_call, training_data as td
from toolforge.common import data_settings
from toolforge.protocol import END, NO_CALL, prompt
from toolforge.report import training
from toolforge.train import encode_rows


class Characters:
    def encode(self, text, add_special_tokens=False):
        return list(map(ord, text))


def examples(n):
    rows = []
    for i in range(n):
        tool = f"tool_{i % 20}"
        rows.append({
            "id": str(i), "query": f"Request {i}", "tools": [{"name": tool}],
            "calls": [{"name": tool, "arguments": {"key": "private_label"}}],
        })
    return rows


class TrainingDataTests(unittest.TestCase):
    def test_held_out_test_questions_use_distinct_queries_and_existing_tools(self):
        original = [{"id": str(i), "query": f"Archived question {i}", "calls": [],
                     "tools": [{"name": f"fn{i}"}], "donor_id": str(i + 200),
                     "original_tool_names": ["original"]} for i in range(200)]
        archived = copy.deepcopy(original)
        config = {"seed": 42, "data": {"sizes": {"no_call_test": 200}},
                  "inference": {"no_call_test": {"direct_qa": 100}}}
        rows = no_call.no_call_test_rows(original, config)
        self.assertEqual(rows, no_call.no_call_test_rows(original, config))
        self.assertEqual(original, archived)
        self.assertEqual(len({r["id"] for r in rows}), 200)
        self.assertEqual(len({td.query_key(r["query"]) for r in rows}), 200)
        self.assertTrue(all(r["tools"] and not r["calls"] for r in rows))
        self.assertEqual([r["query"] for r in rows[::2]], [r["query"] for r in original[:100]])
        self.assertEqual([r["tools"] for r in rows[1::2]], [r["tools"] for r in original[100:]])
        bank = (td.ROOT / "configs/no_call_qa.txt").read_text().splitlines()
        self.assertTrue({td.query_key(q) for q in bank}.isdisjoint(
            td.query_key(r["query"]) for r in rows[1::2]))
        for invalid in (201, -1, True, 0.5):
            config["inference"]["no_call_test"]["direct_qa"] = invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                no_call.no_call_test_rows(original, config)

    def test_training_excludes_test_questions_even_with_custom_banks(self):
        with tempfile.TemporaryDirectory() as tmp:
            train, test = Path(tmp) / "train.txt", Path(tmp) / "test.txt"
            train.write_text("HOW   MANY?\nTraining question?\n")
            test.write_text("How many?\n")
            config = {"seed": 42, "data": {"sizes": {"sft_train": 50, "no_call_test": 1}},
                      "inference": {"no_call_test": {"direct_qa": 1, "questions": str(test)}},
                      "sft": {"max_length": 4096, "no_call": {"direct_qa": 1, "questions": str(train)}}}
            splits = {"sft_train": examples(50), "no_call_test": [{"query": "not used"}]}
            with patch.object(td, "load_split", side_effect=lambda k, cfg: splits[k]):
                mixed = td.training_rows(config, Characters())
                self.assertEqual([r["query"] for r in mixed if not r["calls"]], ["Training question?"])
                test.write_text("REQUEST 1\n")
                with self.assertRaisesRegex(ValueError, "duplicates a training"):
                    td.training_rows(config, Characters())

    def test_default_mixture_preserves_split_and_target_coverage(self):
        train = examples(2000)
        train[0]["calls"] = [{"name": "rare", "arguments": {}}] * 2
        train[0]["tools"] = [{"name": "rare"}]
        original = copy.deepcopy(train)
        blocked = (td.ROOT / "configs/no_call_qa.txt").read_text().splitlines()[0]
        splits = {"sft_train": train, "validation": [{"query": blocked.upper()}],
                  "no_call_test": [{"query": "Test only", "tools": [{"name": "forbidden"}]}]}
        config = {
            "seed": 42, "model": {}, "data": {"sizes": {k: len(v) for k, v in splits.items()}},
            "sft": {"max_length": 4096, "no_call": {"unavailable": 100, "direct_qa": 100}},
            "inference": {"max_model_len": 8192, "max_new_tokens": 512},
        }
        with patch.object(td, "load_split", side_effect=lambda k, cfg: splits[k]):
            rows = td.training_rows(config, Characters())
            self.assertEqual(rows, td.training_rows(config, Characters()))
        self.assertEqual(train, original)
        self.assertEqual(len(rows), 2000)
        self.assertEqual(len({r["id"] for r in rows}), 2000)
        self.assertEqual(len({td.query_key(r["query"]) for r in rows}), 2000)
        self.assertEqual(rows[0], train[0])
        self.assertEqual({c["name"] for r in rows for c in r["calls"]},
                         {c["name"] for r in train for c in r["calls"]})
        with redirect_stdout(io.StringIO()):
            stats = td.describe_mix(rows)
        self.assertEqual(stats, {"positive": 1800, "unavailable": 100, "direct_qa": 100})
        self.assertIn("无需工具的问答 100 条", training({"history": [], "training_mix": stats}))
        positive = {r["id"]: r for r in rows if r["calls"]}
        for row in rows:
            if row["calls"]:
                continue
            self.assertTrue(row["tools"])
            self.assertEqual(row["tools"], positive[row["donor_id"]]["tools"])
            self.assertNotIn(row["query"], (blocked, "Test only"))
            if row["no_call_type"] == "unavailable":
                self.assertTrue(set(row["original_tool_names"]).isdisjoint(t["name"] for t in row["tools"]))
                self.assertEqual(row["original_calls"], train[int(row["id"])]["calls"])
                self.assertEqual(row["query"], train[int(row["id"])]["query"])

    def test_only_no_call_and_eos_supervised_for_both_types(self):
        mixed = td.mix_rows(examples(80), 1, ["What does an adjective do?"], 13, lambda row: True)
        negatives = [r for r in mixed if not r["calls"]]
        records, selected = encode_rows(negatives, Characters(), 4096)
        self.assertEqual({r["no_call_type"] for r in selected}, {"unavailable", "direct_qa"})
        for row, encoded in zip(selected, records):
            self.assertEqual(set(encoded), {"input_ids", "completion_mask"})
            text = "".join(map(chr, encoded["input_ids"]))
            self.assertEqual(text, prompt(row["query"], row["tools"]) + NO_CALL + END)
            self.assertNotIn("private_label", text)
            mask = encoded["completion_mask"]
            self.assertEqual(mask, [0] * (len(text) - len(NO_CALL + END)) + [1] * len(NO_CALL + END))

    def test_legacy_config_no_new_data_required(self):
        config = {
            "seed": 42, "model": {}, "data": {}, "sft": {"max_length": 4096},
            "inference": {"max_model_len": 8192, "max_new_tokens": 512},
        }
        previous = data_settings(config)
        train = examples(4)
        for spec in ({}, {"no_call": {"direct_qa": 0, "unavailable": 0, "questions": "missing"}}):
            config["sft"].update(spec)
            with patch.object(td, "load_split", return_value=train) as load:
                self.assertEqual(td.training_rows(config, Characters()), train)
                load.assert_called_once_with("sft_train", config)
        config["sft"]["no_call"]["unavailable"] = 2
        self.assertEqual(previous, data_settings(config))

    def test_bad_counts_shortage_and_overlength(self):
        for spec in ({"direct_qa": -1}, {"unavailable": True}, {"direct_qa": 0.1},
                     {"unavailable": 5, "direct_qa": 5}, {"unknown": 1}):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                td.mix_counts({"no_call": spec}, 10)
        with self.assertRaisesRegex(ValueError, "ID tool coverage"):
            td.mix_rows(examples(3), 1, [], 0, lambda row: True)
        with self.assertRaisesRegex(ValueError, "No suitable"):
            td.mix_rows(examples(50), 1, [], 0, lambda row: False)
        with self.assertRaisesRegex(ValueError, "Overlength"):
            encode_rows(examples(4), Characters(), 5)

    def test_question_deduplication_and_control_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "qa.txt"
            path.write_text("First question\n  FIRST    question\nTest only\n\n")
            self.assertEqual(td.read_questions(path, 1, 42, ["TEST only"]), ["First question"])
            with self.assertRaisesRegex(ValueError, "1/2"):
                td.read_questions(path, 2, 42, ["Test only"])
            path.write_text("Injected <|im_end|>")
            with self.assertRaisesRegex(ValueError, "protocol token"):
                td.read_questions(path, 1, 42, [])

    def test_alias_filter_and_smoke_selection(self):
        self.assertTrue(td.tool_terms([{"name": "get_weather"}]) &
                        td.tool_terms([{"name": "weather_forecast"}]))
        rows = examples(15)
        rows[-1]["query"] = "long" * 200
        _, selected = encode_rows(rows, Characters(), 4096, smoke=True, batch_size=2)
        self.assertEqual(len(selected), 4)
        self.assertEqual(selected[0]["id"], rows[-1]["id"])
