"""Offline integrity checks for saved MuSiQue evidence."""

from contextlib import chdir
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from parity import report
from test_parity import make_job


class StagingTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(chdir(self.root))

    def test_staged_model_job_must_still_replay(self):
        agent = {"name": "musique-one-call", "version": "1.0.0", "model_info": {"name": "route"}}
        _, job, audit = make_job(self.root, agent)
        dest = Path("staged")
        report.copy_evidence(job, dest / "harbor-1")
        report.copy_evidence(audit, dest / "harbor-1-audit")
        report.verify_model_job(dest, "smoke3", 1, "route")
        next((dest / "harbor-1").glob("*/verifier/prediction.json")).unlink()
        with self.assertRaisesRegex(ValueError, "Missing validated prediction export"):
            report.verify_model_job(dest, "smoke3", 1, "route")

    def test_links_are_never_packaged(self):
        Path("source").mkdir()
        Path("private").touch()
        link = Path("source/link")
        link.symlink_to(self.root / "private")
        for source in (link, link.parent):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "Symlink"):
                report.copy_evidence(source, Path("copy"))
        self.assertFalse(Path("copy/link").exists())

    def test_legacy_alias_does_not_relax_dated_locks(self):
        snapshot = "deepseek-v4-1-flash-261017"
        report.write_json(Path("returned-model.json"), {"model": snapshot})
        alias = "deepseek-v4.1-flash"
        self.assertEqual(report.returned_model({"model": alias, "snapshot": alias}), snapshot)
        other = "deepseek-v4-1-flash-261018"
        with self.assertRaisesRegex(ValueError, "Recorded model differs"):
            report.returned_model({"model": other, "snapshot": other})

    def test_staging_refuses_stale_metadata_even_when_metrics_match(self):
        protocol = {
            "client": {"model": "route", "snapshot": "model-261017", "parameters": {},
                       "request_timeout_seconds": 480},
            "runtime": {"harbor_version": "0.28.0", "harbor_sha": "88861296"},
        }
        report.write_json(Path("protocol.json"), protocol)
        report.write_json(Path("returned-model.json"), {"model": "model-261017", "requested_model": "route"})
        pairs, finished = [{}] * 3, ["2026-12-09"] * 3
        entry, _ = report.report_entry(pairs, finished, protocol, [])
        report.write_json(Path("report/comparison.json"), [])
        for field in ("agent", "adapter_name", "adapted_benchmark_size", "parity_benchmark_size", "date"):
            report.write_json(Path("report/parity_experiment.json"), [{**entry, field: "stale"}])
            with (self.subTest(field=field), patch.object(report, "oracle_summary"),
                  patch.object(report, "load_runs", return_value=(pairs, finished)),
                  patch.object(report, "verified_metrics", return_value=[]),
                  self.assertRaisesRegex(ValueError, "Report differs")):
                report.stage_evidence(Path("upload"), Path("job"), Path("audit"))
        self.assertFalse(Path("upload").exists())
