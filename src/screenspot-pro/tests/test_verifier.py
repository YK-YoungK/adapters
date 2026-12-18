"""Exercise the generated verifier's file-based reward contract."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from screenspot_pro.adapter import TEMPLATE_DIR


GOLD = {"img_size": [100, 100], "bbox": [40, 40, 60, 60]}
VERIFIER = TEMPLATE_DIR / "tests/verify.py"


class VerifierTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.gold = self.root / "expected-fixture.json"
        self.gold.write_text(json.dumps(GOLD))
        self.prediction = self.root / "prediction.txt"
        self.reward = self.root / "reward.txt"
        self.json_reward = self.root / "reward.json"
        self.reward.write_text("1\n")
        self.json_reward.write_text('{"reward": 1}')

    def check_score(self, text, label):
        if text is not None:
            self.prediction.write_text(text)
        proc = subprocess.run(
            [sys.executable, str(VERIFIER), "--prediction", str(self.prediction),
             "--expected", str(self.gold), "--reward-dir", str(self.root)],
            text=True, capture_output=True,
        )
        reward = None if label == "error" else int(label == "correct")
        self.assertEqual(proc.returncode, 2 if reward is None else 1 - reward, proc.stderr)
        detail = json.loads((self.root / "result.json").read_bytes(), parse_constant=self.fail)
        self.assertEqual(json.loads(proc.stdout, parse_constant=self.fail), detail)
        self.assertEqual(detail["correctness"], label)
        self.assertEqual(detail["reward"], reward)
        self.assertFalse(self.json_reward.exists())
        if reward is None:
            self.assertFalse(self.reward.exists())
        else:
            self.assertEqual(self.reward.read_text(), f"{reward}\n")
        return detail

    def test_spaces_boundaries_and_precedence(self):
        self.check_score("[[0.4,0.6]]", "correct")
        self.check_score("[[0.5,  0.5]]", "correct")
        self.check_score(json.dumps([[0.4, 0.4, 0.6, 0.6]]), "correct")
        self.check_score("[[0.4,0.4,0.6,0.6]] then [[0.2, 0.2]]", "wrong")

    def test_missing_or_malformed_prediction(self):
        self.check_score(None, "wrong_format")
        for text in ("", "[[0.5 ,0.5]]", "[[0.5,\t0.5]]", "[[-1,0]]", "[[5e-1,0.5]]"):
            with self.subTest(text=text):
                self.check_score(text, "wrong_format")

    def test_overflow_is_wrong_with_valid_json(self):
        detail = self.check_score("[[" + "9" * 5000 + ",0.3]]", "wrong")
        self.assertEqual(detail["point"], [None, 0.3])

    def test_broken_annotation_never_publishes_a_reward(self):
        self.gold.write_text("{}")
        detail = self.check_score("[[0.5,0.5]]", "error")
        self.assertEqual(detail["error"], "Ground truth bbox must contain 4 numbers")
        self.gold.unlink()
        self.check_score("[[0.5,0.5]]", "error")

    def test_failed_interpreter_start_clears_both_rewards(self):
        script = VERIFIER.with_name("test.sh").read_text()
        script = script.replace("/logs/verifier", ".").replace("exec python ", "exec false ")
        proc = subprocess.run(["bash", "-c", script], cwd=self.root)
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse(self.reward.exists())
        self.assertFalse(self.json_reward.exists())
