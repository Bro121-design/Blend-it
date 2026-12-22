#!/usr/bin/env python3
"""Tests for Tier 2 Blender Bridge recipe validation & Eval scorer (runs without Blender installed)."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
import blender_bridge as bb


class TestBlenderBridgeAndEvals(unittest.TestCase):
    def test_canonical_speaker_recipe_valid(self):
        recipe_path = os.path.join(REPO_ROOT, "examples", "07_subd_speaker.blender.json")
        res = subprocess.run(
            [sys.executable, os.path.join(REPO_ROOT, "scripts", "blender_bridge.py"), "validate", recipe_path],
            capture_output=True, text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        data = json.loads(res.stdout)
        self.assertTrue(data["valid"])
        self.assertGreaterEqual(data["object_count"], 5)

    def test_invalid_recipes_rejected(self):
        errs = bb.validate_recipe({"objects": [{"name": "a", "primitive": "teapot", "material": "unobtanium"}]})
        self.assertTrue(any("unsupported primitive" in e for e in errs))
        self.assertTrue(any("unknown material preset" in e for e in errs))

        errs2 = bb.validate_recipe({
            "objects": [
                {"name": "dup", "primitive": "cube", "modifiers": [{"type": "boolean"}]},
                {"name": "dup", "primitive": "cube"},
            ]
        })
        self.assertTrue(any("Duplicate object name" in e for e in errs2))
        self.assertTrue(any("missing `target`" in e for e in errs2))

    def test_eval_scorer_runs_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(REPO_ROOT, "evals", "benchmark_prompts.json")) as f:
                bench = json.load(f)
            for t in bench["tasks"]:
                sz = t["expected_size_mm"] or [100, 100, 100]
                qa = {"pass": True, "errors": [], "scene": {"part_count": t["min_parts"], "size_mm": sz}}
                with open(os.path.join(td, f"{t['id']}_qa.json"), "w") as out:
                    json.dump(qa, out)
            res = subprocess.run(
                [sys.executable, os.path.join(REPO_ROOT, "evals", "run_eval.py"), "--results-dir", td],
                capture_output=True, text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertIn("10/10 Passed", res.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
