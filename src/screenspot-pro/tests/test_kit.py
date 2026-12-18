"""Parity regressions without a gateway, network, or Docker."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

from screenspot_pro.adapter import ScreenSpotProAdapter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "parity"))
import client
import report
import rescore


class ParityKitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_normalization(self):
        normalize = client.normalize_coordinates
        self.assertEqual(normalize("[[0.2, 0.3,   1,0]] [[1, 2]]"), "[[0.2,0.3,1,0]] [[1,2]]")
        for text in ("[[1 ,2]]", "[[1,\t2]]", "[[1,\n2]]", "[[ 1,2]]"):
            self.assertEqual(normalize(text), text)

    def test_floating_alias_and_mismatched_snapshot(self):
        alias = "deepseek-v4.1-flash"
        snapshot = "deepseek-v4-1-flash-261017"
        with patch.object(client, "PIN", self.root / "protocol.json"), patch.dict(
            os.environ, PARITY_MODEL=alias, PARITY_SNAPSHOT=alias
        ):
            with self.assertRaisesRegex(ValueError, "dated"):
                client.lock()
        self.assertTrue(client.dated(snapshot))
        report.write(self.root / "protocol.json", {"model": alias, "snapshot": snapshot})
        report.write(self.root / "returned-model.json", {"model": alias})
        with patch.object(report, "ROOT", self.root), self.assertRaisesRegex(ValueError, "snapshot"):
            report.locked_config()

    def test_report_uses_dated_response_id(self):
        report.stage_reproduction(self.root)
        self.root = self.root / "parity"
        snapshot = "deepseek-v4-1-flash-261017"
        cfg = {
            "model": client.TEAM_ROUTE, "snapshot": snapshot, "agent": client.AGENT,
            "runtime": {"harbor_version": "0.28.0", "harbor_sha": "7092ff0b"},
        }
        pair = {s: {"scores": {"en-test": 0}, "wrong_format": 0, "action_acc": 0} for s in report.SIDES}
        comparison = pair, {}, snapshot, ["2026-12-10"]
        out = self.root / "report"
        (self.root / "subsets").mkdir()
        report.write(self.root / "protocol.json", {**cfg, "kit_source_sha256": {}})
        report.write(self.root / "runtime.json", cfg["runtime"])
        report.write(self.root / "returned-model.json", {"model": snapshot})
        originals = {}
        for side, relative in report.NATIVE_RESULTS.items():
            (self.root / f"runs/smoke8/{side}-1").mkdir(parents=True)
            for n in (1, 2, 3):
                native = self.root / f"runs/full/{side}-{n}" / relative
                native.parent.mkdir(parents=True, exist_ok=True)
                # Deliberately unusual spacing to detect JSON reserialization.
                raw = f'{{ "side": "{side}",  "run": {n} }}\n'.encode()
                native.write_bytes(raw)
                originals[f"result_{side}_run{n}.json"] = raw
        with (
            patch.object(report, "ROOT", self.root),
            patch.object(report, "REPORT", out),
            patch.object(report, "locked_config", return_value=(cfg, "digest")),
            patch.object(report, "compare_pair", return_value=comparison),
        ):
            self.assertEqual(report.finish(), 0)
            self.assertEqual(report.stage_evidence(self.root / "upload", None), 0)
        staged = self.root / "upload/adapters/screenspot-pro"
        for folder in (out, staged):
            self.assertEqual({p.name: p.read_bytes() for p in (folder / "results_collection").iterdir()}, originals)
            self.assertEqual(len(list((folder / "score_summaries").glob("result_*_trial*.json"))), 6)
        self.assertEqual((staged / "config.yaml").read_bytes(), (self.root / "config.yaml").read_bytes())
        self.assertTrue((staged / "reproduction/parity/harbor_side.py").is_file())
        self.assertTrue((staged / "reproduction/src/screenspot_pro/adapter.py").is_file())
        self.assertTrue((staged / "reproduction/uv.lock").is_file())
        self.assertFalse(list(staged.rglob("__pycache__")))
        entry, = report.read(staged / "parity_experiment.json")
        self.assertEqual(entry["model"], snapshot)
        self.assertIn(f"| {client.AGENT} | {snapshot} |", (staged / "README.md").read_text())

    def test_staged_config_follows_locked_route(self):
        output = self.root / "config.yaml"
        report.stage_config(output, "alternate-route")
        job = yaml.safe_load(output.read_bytes())
        self.assertEqual(job["agents"][0]["model_name"], "alternate-route")
        self.assertEqual(job["agents"][0]["import_path"], "harbor_side:ScreenSpotAgent")
        self.assertEqual(job["datasets"], [{"path": "tasks/full"}])

    def test_archived_native_results_keep_original_bytes(self):
        files = {}
        for side, relative in report.NATIVE_RESULTS.items():
            for n in (1, 2, 3):
                native = self.root / f"{side}_parity/{side}-{n}" / relative
                report.write(native, {"run": n, "side": side, "stats": {"cost_usd": None}})
                files[f"result_{side}_run{n}.json"] = native.read_bytes()
        out = self.root / "replay"
        report.collect_native_results(out, archive=self.root)
        self.assertEqual({p.name: p.read_bytes() for p in (out / "results_collection").iterdir()}, files)

    def test_replay_counts_cached_tokens_once(self):
        counts = {"prompt_tokens": 110, "completion_tokens": 20, "total_tokens": 130}
        response = {"usage": {**counts, "prompt_tokens_details": {"cached_tokens": 100}}}
        self.assertEqual(rescore.token_usage(response), {**counts, "cached_prompt_tokens": 100})
        response["usage"]["total_tokens"] = 230
        with self.assertRaisesRegex(ValueError, "token counts"):
            rescore.token_usage(response)

    def test_harbor_job_total_matches_validated_grades(self):
        evaluation = {"n_trials": 1, "n_errors": 0, "metrics": [{"mean": 1.0}]}
        report.write(self.root / "result.json", {
            "n_total_trials": 1,
            "stats": {"n_completed_trials": 1, "n_errored_trials": 0, "evals": {"agent": evaluation}},
        })
        report.check_job_totals(self.root, {"en-test": 1})
        with self.assertRaisesRegex(ValueError, "totals"):
            report.check_job_totals(self.root, {"en-test": 0})

    def test_trial_audit_checks_classification_and_isolation(self):
        trial = self.root / "trial"
        result = {
            "finished_at": "done", "task_name": "screenspot-pro/en-test",
            "verifier_environment_mode": "separate", "reward_valid": True,
            "verifier_result": {"rewards": {"reward": 0}},
        }
        report.write(self.root / "result.json", {"finished_at": "done"})
        report.write(trial / "result.json", result)
        report.write(trial / "verifier/result.json", {"reward": 0, "correctness": "wrong"})
        (trial / "verifier/reward.txt").write_text("0\n")
        self.assertEqual(report.trial_results(self.root, audit_counts={"wrong": 1}), {"en-test": 0})
        with self.assertRaisesRegex(ValueError, "classification"):
            report.trial_results(self.root, audit_counts={"wrong_format": 1})
        report.write(trial / "result.json", {**result, "verifier_environment_mode": "shared"})
        with self.assertRaisesRegex(ValueError, "separate"):
            report.trial_results(self.root)
        report.write(trial / "result.json", {**result, "reward_valid": False})
        with self.assertRaisesRegex(ValueError, "unscored"):
            report.trial_results(self.root)

    def test_full_oracle_rejects_substituted_task(self):
        rows = [{"task_id": f"en-{i}"} for i in range(1581)]
        results = {row["task_id"]: 1 for row in rows}
        with patch.object(ScreenSpotProAdapter, "load_samples", return_value=rows), patch.object(
            report, "trial_results", return_value=results
        ):
            report.check_full_oracle(self.root)
            results["en-wrong"] = results.pop("en-1")
            with self.assertRaisesRegex(ValueError, "1,581"):
                report.check_full_oracle(self.root)
