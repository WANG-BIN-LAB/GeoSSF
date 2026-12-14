"""Run with python -m unittest discover -s tests from the project root."""

import json
import tempfile
import unittest
from pathlib import Path

from dataset.partitions import partition_indices


class PartitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = Path(__file__).resolve().parents[1] / "dataset"
        cls.ids = json.loads((folder / "spilit.json").read_text(encoding="utf-8"))["test"]
        cls.groups = json.loads((folder / "cath_test_subsets.json").read_text(encoding="utf-8"))

    def test_predefined_membership_survives_cache_reordering(self):
        ids = self.ids[::-1]
        groups = partition_indices(ids)
        self.assertEqual(groups["all"], list(range(1120)))
        for key, size in (("short", 94), ("single", 103)):
            self.assertEqual(len(groups[key]), size)
            self.assertEqual([ids[i] for i in groups[key]],
                             [name for name in ids if name in self.groups[key]])
        self.assertEqual(len(set(groups["short"]) & set(groups["single"])), 40)

    def test_mismatched_cache(self):
        for ids in (self.ids[:-1], self.ids[:-1] + self.ids[:1], self.ids[:-1] + ["unknown"]):
            with self.assertRaises(ValueError):
                partition_indices(ids)

    def test_explicit_chain_set(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "metadata.jsonl"
            rows = [{"name": "A", "seq": "X" * 100, "num_chains": 2},
                    {"name": "B", "seq": "X" * 101, "num_chains": 1}]
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            with self.assertWarnsRegex(UserWarning, "legacy"):
                result = partition_indices(["B", "A"], path)
            self.assertEqual(result, {"all": [0, 1], "short": [1], "single": [0]})
