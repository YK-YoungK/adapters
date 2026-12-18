"""Exercise the adapter offline with tiny generated inputs."""

import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from screenspot_pro.adapter import ScreenSpotProAdapter


def sample(uid):
    return {
        "id": uid,
        "img_filename": f"{uid}.png",
        "img_size": [1920, 2],
        "bbox": [1, 0, 1, 2],
        "instruction": "Select X",
        "instruction_cn": "选择 X",
        "application": "app",
        "platform": "windows",
        "ui_type": "text",
        "group": "CAD",
    }


class AdapterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "tasks"
        (self.root / "annotations").mkdir()
        (self.root / "images").mkdir()
        self.annotations = self.root / "annotations/app.json"

    def adapter(self, **kwargs):
        return ScreenSpotProAdapter(self.output, dataset_dir=self.root, **kwargs)

    def test_parity_matches_frozen_english_ids(self):
        manifest = Path(__file__).resolve().parents[1] / "parity/manifest.json"
        ids = json.loads(manifest.read_text())["stages"]["full"]
        self.annotations.write_text(json.dumps([sample(i) for i in [*ids, "other"]]))
        self.assertEqual(len(self.adapter().load_samples()), 51)
        selected = self.adapter(split="parity").load_samples()
        self.assertEqual([s["id"] for s in selected], sorted(ids))
        with self.assertRaisesRegex(ValueError, "English"):
            self.adapter(split="parity", language="cn")
        with self.assertRaisesRegex(ValueError, "Unknown task IDs"):
            self.adapter(split="parity", task_ids=["other"]).load_samples()
        self.annotations.write_text(json.dumps([sample(ids[0])]))
        with self.assertRaisesRegex(ValueError, "Missing parity"):
            self.adapter(split="parity").load_samples()

    def test_unique_build_inputs_and_oracle_precision(self):
        rows = [sample("app_1"), sample("app_2")]
        self.annotations.write_text(json.dumps(rows))
        for row, color in zip(rows, ("red", "blue")):
            image = Image.new("RGB", row["img_size"], color)
            image.save(self.root / "images" / row["img_filename"], compress_level=0)
        self.adapter().run()

        for row in rows:
            slug = "en-" + row["id"].replace("_", "-")
            task = self.output / slug
            env = task / "environment"
            png = f"screenshot-{slug}.png"
            self.assertEqual({p.name for p in env.iterdir()}, {"Dockerfile", png})
            self.assertEqual((env / png).read_bytes(), (self.root / "images" / row["img_filename"]).read_bytes())
            self.assertIn(f"COPY {png} /workspace/screenshot.png", (env / "Dockerfile").read_text())
            gold = task / "tests" / f"expected-{slug}.json"
            self.assertEqual(list((task / "tests").glob("expected*.json")), [gold])
            self.assertEqual(json.loads(gold.read_text())["id"], row["id"])
            self.assertEqual(json.loads((task / "solution/answer.txt").read_text()), [[1 / 1920, 0.5]])
            instruction = (task / "instruction.md").read_text()
            self.assertIn("spaces after commas", instruction)
            self.assertTrue(instruction.endswith("1.The instruction is:\nSelect X\n"))
