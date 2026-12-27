import unittest

from toolforge.splits import build_splits, normalize


def source(count):
    for i in range(count):
        name = f"tool_{i % 40}"
        yield {
            "id": i, "query": f"question {i}", "tools": [{"name": name, "parameters": {}}],
            "answers": [{"name": name, "arguments": {}}],
        }


SETTINGS = {
    "seed": 42,
    "data": {
        "ood_tool_fraction": 0.15,
        "sizes": {"sft_train": 2000, "preference_pool": 1000, "validation": 200,
                  "id_test": 500, "ood_test": 500, "no_call_test": 200},
    },
}


class SplitTests(unittest.TestCase):
    def test_normalize_nested_schema_and_encoded_arguments(self):
        raw = {
            "query": "where?", "tools": [{"type": "function", "function": {
                "name": "geo", "parameters": {"type": "object", "properties": {"x": {}}, "required": ["x"]},
            }}],
            "answers": [{"arguments": '{"x":0}', "name": "geo"}],
        }
        row = normalize(raw, 1)
        self.assertEqual(row["calls"], [{"name": "geo", "arguments": {"x": 0}}])
        raw["answers"][0]["arguments"] = {}
        with self.assertRaises(ValueError):
            normalize(raw, 1)

    def test_fixed_sizes_no_leakage_and_reproducibility(self):
        rows = list(source(7000))
        rows.extend([{**rows[0], "id": "new", "query": " QUESTION   0 "}, {}, rows[1]])
        splits, stats = build_splits(rows, SETTINGS, lambda row: True)
        self.assertEqual(stats["skipped"], {"duplicate": 2, "invalid": 1})
        self.assertEqual({k: len(v) for k, v in splits.items()}, SETTINGS["data"]["sizes"])
        selected = [row for split in splits.values() for row in split]
        self.assertEqual(len({r["id"] for r in selected}), 4400)
        self.assertEqual(len({r["query"] for r in selected}), 4400)
        train = splits["sft_train"]
        offered = {t["name"] for row in train for t in row["tools"]}
        seen = {c["name"] for row in train for c in row["calls"]}
        for row in splits["id_test"]:
            self.assertTrue(all(c["name"] in seen for c in row["calls"]))
        for row in splits["ood_test"]:
            self.assertTrue(all(c["name"] not in offered for c in row["calls"]))
        train_ids = {row["id"] for row in train}
        for row in splits["no_call_test"]:
            self.assertFalse(row["calls"])
            self.assertIn(row["donor_id"], train_ids)
            self.assertTrue(all(t["name"] not in row["original_tool_names"] for t in row["tools"]))
        repeat, _ = build_splits(rows, SETTINGS, lambda row: True)
        self.assertEqual(repeat, splits)

    def test_insufficient_candidates_raise(self):
        with self.assertRaisesRegex(ValueError, "sft_train"):
            build_splits(source(80), SETTINGS, lambda row: True)
        with self.assertRaisesRegex(ValueError, "too_long"):
            build_splits(source(2100), SETTINGS, lambda row: False)
