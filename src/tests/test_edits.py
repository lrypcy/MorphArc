"""Transactional edit recipes and signature checks."""

import copy, json, unittest
from pathlib import Path
from morpharc import Graph
from morpharc_compiler.edit import edit


class GraphEdits(unittest.TestCase):
    def setUp(self):
        self.source = json.loads(Path("src/examples/mlp.json").read_text())

    def test_replace_and_rename(self):
        recipe = json.loads(Path("src/examples/edit.json").read_text())
        result = Graph(edit(self.source, recipe["changes"]))
        self.assertTrue(result.coalesce)
        self.assertIn(["activated", "relu", "pre_activation"], result.nodes)

    def test_insert_and_bypass(self):
        result = edit(
            self.source,
            [
                dict(
                    edit="insert",
                    name="temp",
                    op="relu",
                    args=["biased"],
                    before="activated",
                ),
                dict(edit="replace", name="activated", op="silu", args=["temp"]),
                dict(edit="bypass", name="temp", to="biased"),
            ],
        )
        self.assertEqual(result, self.source)

    def test_signature_and_rollback(self):
        original = copy.deepcopy(self.source)
        with self.assertRaises(ValueError):
            edit(
                self.source,
                [
                    dict(edit="rename", name="biased", to="b"),
                    dict(edit="replace", name="activated", op="matmul"),
                ],
            )
        self.assertEqual(self.source, original)
        changes = [dict(edit="output", name="activated")]
        with self.assertRaises(ValueError):
            edit(self.source, changes)
        self.assertEqual(
            edit(self.source, changes, allow_signature_change=True)["output"],
            "activated",
        )
