"""Offline regressions for oracle staging and parity response validation."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from musique.adapter import MuSiQueAdapter, data_filename, group_id
from musique.audit import _load_verifier, audit_job
from parity import report
from parity.client import parse_response


def record(answerable):
    return {
        "id": "q", "question": "Where?", "answer": "Paris", "answer_aliases": [],
        "answerable": answerable,
        "paragraphs": [
            {"idx": i, "title": "City", "is_supporting": answerable,
             "paragraph_text": "Paris" if answerable else "Unknown"}
            for i in (3, 17)
        ],
    }


def make_job(root, agent):
    tasks, job, audit = root / "tasks", root / "job", root / "audit"
    for variant, labels in (("ans", [True]), ("full", [True, False])):
        (root / data_filename(variant)).write_text(
            "".join(json.dumps(record(label)) + "\n" for label in labels), encoding="utf-8")

    # Synthetic Harbor metadata, real generated tasks and verifier scores.
    verifier = _load_verifier()
    report.write_json(job / "result.json", {"finished_at": "done", "n_total_trials": 3})
    for task in MuSiQueAdapter(tasks, data_dir=root).run():
        prediction = report.read_json(task / "solution/prediction.json")
        gold = report.read_json(task / "tests/gold.json")
        scores = verifier.score_prediction(prediction, gold)
        rewards = verifier.public_metrics(scores)
        trial = job / task.name
        report.write_json(trial / "result.json", {
            "task_name": task.name, "finished_at": "done", "agent_info": agent,
            "verifier_result": {"rewards": rewards},
        })
        report.write_json(trial / "verifier/prediction.json", prediction)
        report.write_json(trial / "verifier/reward.json", rewards)
        report.write_json(trial / "verifier/diagnostics.json",
                          {"valid_prediction": True, "error": None, "scores": scores})
        (trial / "verifier/reward.txt").write_text("1.0\n", encoding="utf-8")
    audit_job(tasks, job, audit, require_perfect=agent["name"] == "oracle")
    return tasks, job, audit


class ParityTests(unittest.TestCase):
    def test_staging_rejects_prediction_lost_during_copy(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        tasks, job, audit = make_job(root, {"name": "oracle"})
        report.copy_oracle(job, audit, root / "ok/job", root / "ok/audit", 3)

        copy = report.copy_evidence

        def incomplete_copy(source, dest):
            copy(source, dest)
            if source == job:
                next(dest.glob("*/verifier/prediction.json")).unlink()

        with patch.object(report, "copy_evidence", side_effect=incomplete_copy):
            with self.assertRaisesRegex(ValueError, "Missing validated prediction export"):
                report.copy_oracle(job, audit, root / "bad/job", root / "bad/audit", 3)

    def test_tampered_verifier_logs(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        _, job, audit = make_job(root, {"name": "oracle"})
        verifier = next(job.glob("*/verifier"))
        for name, bad in [("diagnostics.json", "{}"), ("reward.txt", "0")]:
            with self.subTest(name=name):
                path = verifier / name
                original = path.read_bytes()
                path.write_text(bad, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, name):
                    report.verify_oracle(job, audit, 3)
                path.write_bytes(original)

    def test_parity_schema_and_upstream_support_f1(self):
        verifier = _load_verifier()
        gold = {"variant": "ans", "group_id": group_id("q"), "record": record(True)}
        for indices, accepted, f1 in [([3, 17], True, 1.0), ([3.5, 17.5], False, 1.0), ([], True, 0.0)]:
            with self.subTest(indices=indices):
                prediction = {
                    "id": "q", "predicted_answer": "Paris", "predicted_answerable": True,
                    "predicted_support_idxs": indices,
                }
                response = {"choices": [{
                    "finish_reason": "stop", "message": {"content": json.dumps(prediction)},
                }]}
                if accepted:
                    self.assertEqual(parse_response(response, "q"), prediction)
                else:
                    with self.assertRaises(ValueError):
                        parse_response(response, "q")
                self.assertEqual(verifier.score_prediction(prediction, gold)["support_f1"], f1)
