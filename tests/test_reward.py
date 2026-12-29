"""The rule used for GRPO must agree with the frozen evaluation protocol."""

import importlib.util
import unittest
from pathlib import Path

from toolforge.protocol import END, NO_CALL, response, score
from toolforge.reward import compute_score


class RewardTests(unittest.TestCase):
    calls = [
        {"name": "locate", "arguments": {"x": 1, "y": 2}},
        {"name": "locate", "arguments": {"x": 2, "y": 1}},
    ]

    def check(self, calls, prediction, expected):
        row = {"calls": calls, "tools": [{"name": "locate", "parameters": {"x": {}, "y": {}}}]}
        reward = compute_score("xlam", prediction, response(calls))
        self.assertIs(type(reward), float)
        self.assertEqual(reward, expected)
        self.assertEqual(reward, float(score(prediction, row)["exact_match"]))

    def test_strict_reward_preserves_order_whitespace_and_types(self):
        target = response(self.calls)
        self.check(self.calls, target, 1.0)
        for text in ("", NO_CALL, " " + target, target + "\n", target + END,
                     target.replace('"x":1,"y":2', '"y":2,"x":1'),
                     target.replace('"x":1', '"x":true'),
                     target.replace('"x":1', '"x":"1"'),
                     target.replace("locate", "invented"), target[:-1],
                     response(self.calls[::-1]), response(self.calls[:1]), target + "\n" + target):
            with self.subTest(text=text):
                self.check(self.calls, text, 0.0)

    def test_no_call_never_rewards_empty_output_or_a_tool_call(self):
        self.check([], NO_CALL, 1.0)
        for text in ("", NO_CALL + " ", "No tool needed", response(self.calls)):
            self.check([], text, 0.0)

    def test_bad_reference_and_decode_are_data_errors(self):
        for target in (None, "", self.calls):
            with self.assertRaises(ValueError):
                compute_score("xlam", "", target)
        with self.assertRaises(TypeError):
            compute_score("xlam", None, NO_CALL)

    def test_callback_loads_by_file_path_and_ignores_metadata(self):
        path = Path(__file__).resolve().parents[1] / "toolforge" / "reward.py"
        spec = importlib.util.spec_from_file_location("custom_reward", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for kind in ("unavailable", "direct_qa"):
            result = module.compute_score(
                data_source=kind, solution_str=NO_CALL, ground_truth=NO_CALL,
                extra_info={"id": 5, "no_call_type": kind}, step=42,
            )
            self.assertEqual(result, 1.0)
