"""Opt in with SCREENSPOT_TEST_HARBOR=docker and Harbor 0.28.0 on PATH."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from PIL import Image

from screenspot_pro.adapter import ScreenSpotProAdapter


@unittest.skipUnless(os.getenv("SCREENSPOT_TEST_HARBOR"), "requires Harbor and a container runtime")
class HarborTests(unittest.TestCase):
    def test_trial_status(self):
        cases = {
            "correct": ("[[0.5, 0.5]]", 1),
            "wrong": ("[[0.2,0.2]]", 0),
            "wrong_format": ("malformed", 0),
            "error": ("[[0.5,0.5]]", None),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = root / "tasks"
            adapter = ScreenSpotProAdapter(tasks)
            image = root / "screenshot.png"
            Image.new("RGB", (100, 100)).save(image)
            expected = {}
            for label, (reply, reward) in cases.items():
                slug = "en-" + label.replace("_", "-")
                expected[slug] = (label, reward)
                row = {
                    "id": label, "task_id": slug, "bbox": [40, 40, 60, 60],
                    "img_size": [100, 100], "instruction": "Click the center",
                    "application": "fixture", "platform": "linux", "ui_type": "icon", "group": "OS",
                }
                task = tasks / slug
                adapter.write_task(row, task, image)
                (task / "solution/answer.txt").write_text(reply)
                if label == "error":
                    (task / "tests" / f"expected-{slug}.json").write_text("{}")
                # The fixture oracle only copies a file. Skip the agent's apt install.
                dockerfile = task / "environment/Dockerfile"
                base = dockerfile.read_text().splitlines()[0]
                dockerfile.write_text(f"{base}\nWORKDIR /workspace\n")
            subprocess.run(
                ["harbor", "run", "-p", str(tasks), "-a", "oracle", "-n", "2",
                 "-e", os.environ["SCREENSPOT_TEST_HARBOR"], "--job-name", "check", "--yes",
                 "--cpus", "ignore", "--memory", "ignore"],
                cwd=root, check=True,
            )
            for path in (root / "jobs/check").glob("*/result.json"):
                trial = json.loads(path.read_bytes())
                slug = Path(trial["config"]["task"]["path"]).name
                label, reward = expected.pop(slug)
                self.assertEqual(trial["verifier_environment_mode"], "separate")
                details = json.loads((path.parent / "verifier/result.json").read_bytes())
                self.assertEqual(details["correctness"], label)
                self.assertEqual(trial["reward_valid"], reward is not None)
                if reward is None:
                    self.assertIsNone(trial["verifier_result"])
                    self.assertEqual(trial["exception_info"]["exception_type"], "RewardFileNotFoundError")
                else:
                    self.assertIsNone(trial["exception_info"])
                    self.assertEqual(trial["verifier_result"]["rewards"]["reward"], reward)
            self.assertFalse(expected)
