from pathlib import Path
import gzip
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from services import weekly_training as weekly
from services.pregame import REGISTER
from ice_engine.core.files import atomic_write, digest, file_hash, json_bytes


class WeeklyTests(unittest.TestCase):
    def setUp(self):
        area = TemporaryDirectory(dir=weekly.ROOT)
        self.addCleanup(area.cleanup)
        self.root = Path(area.name)
        (self.root / REGISTER).parent.mkdir(parents=True)

    def version(self, run=None):
        path = self.root / ((run or "baseline") + ".json")
        atomic_write(path, json_bytes({"run": run}))
        reference = weekly.reference(self.root, path)
        return dict(run=run, season=2026, direct_fit=reference, monthly={"fit": reference, "cutoff": "2026-12-17"},
                    files={"model": reference})

    def report(self):
        run = "a" * 32
        comparison = {name: weekly.comparison({k: 1. for k in metrics}, {k: .99 for k in metrics})
                      for name, metrics in weekly.METRICS.items()}
        baseline = self.version()
        row = dict(direct_fit=baseline["direct_fit"], team_time_fits=[baseline["monthly"]["fit"]])
        atomic_write(self.root / REGISTER, json_bytes({"admissions": {"2026": row}}))
        return dict(run=run, baseline=baseline, candidate=self.version(run), season=2026, cutoff="2026-12-17",
                    state="REVIEW", smoke=False, comparison=comparison)

    def publish(self, report):
        path = weekly.report_path(self.root, report["run"])
        path.parent.mkdir(parents=True)
        atomic_write(path, json_bytes(report))
        atomic_write(self.root / weekly.WORK / "latest.json",
                     json_bytes(dict(run=report["run"], sha256=file_hash(path))))

    def test_calendar_boundary(self):
        rows = [dict(day=f"2026-12-{n:02}") for n in range(1, 13)] * 4
        self.assertEqual(weekly.split(rows), "2026-12-10")
        self.assertEqual(weekly.split(rows, after="2026-12-08"), "2026-12-12")
        with self.assertRaisesRegex(ValueError, "NEED_TWO_NEW_DATES"):
            weekly.split(rows, after="2026-12-11")

    def test_labels_strictly_before_cutoff(self):
        rows = [dict(day="2026-12-17", gid=2026020500)]
        for sample in (rows, rows * 2):
            with self.assertRaisesRegex(ValueError, "DIRECT_CUTOFF_OR_DUPLICATE"):
                weekly.direct_fit(sample, 2026, "2026-12-17" if len(sample) == 1 else "2026-12-18")

    def test_no_promotion_for_missing_or_tied_scores(self):
        for result in (None, 1., 1.1, float("nan")):
            self.assertFalse(weekly.comparison({"CRPS": 1.}, {"CRPS": result})["passed"])

    def test_incomplete_or_worse_comparison_cannot_promote(self):
        report = self.report()
        self.assertTrue(weekly.eligible(report))
        self.assertFalse(weekly.eligible(report | {"smoke": True}))
        self.assertFalse(weekly.eligible(report | {"state": "FAILED"}))
        omitted = self.report()
        omitted["comparison"].pop("time")
        self.assertFalse(weekly.eligible(omitted))
        report["comparison"]["goalies"]["candidate"]["start_nll"] = 1.01
        self.assertFalse(weekly.eligible(report))
        self.publish(report)
        with self.assertRaisesRegex(ValueError, "WEEKLY_COMPARISON_REJECTED"):
            weekly.activate(self.root, report["run"])
        self.assertIsNone(weekly.current(self.root, 2026))

    def test_only_exact_replica_can_be_used_in_smoke(self):
        run = "b" * 32
        path = weekly.report_path(self.root, run)
        path.parent.mkdir(parents=True)
        weights = {"tree": {"classes": [0, 1, 2, 3]}, "q": .45}
        predictor = path.parent / "predictor.json.gz"
        atomic_write(predictor, gzip.compress(json_bytes(weights)))
        reference = {"sha256": "a" * 64}
        proof = dict(direct_fit_sha256=reference["sha256"], predictor=weekly.reference(self.root, predictor),
                     weights_sha256=digest(weights))
        atomic_write(path, json_bytes(dict(state="SMOKE", smoke=True, production_replay=proof)))
        atomic_write(self.root / weekly.WORK / "smoke.json", json_bytes(dict(run=run, sha256=file_hash(path))))
        self.assertEqual(weekly.reproduced(self.root, run, weights, reference), weights)
        with self.assertRaisesRegex(ValueError, "DIFFERENT_DIRECT_BANK"):
            weekly.reproduced(self.root, run, weights, {"sha256": "b" * 64})
        with self.assertRaisesRegex(ValueError, "DIFFERENT_DIRECT_WEIGHTS"):
            weekly.reproduced(self.root, run, weights | {"q": .450000000000001}, reference)
        atomic_write(predictor, b"")
        with self.assertRaisesRegex(ValueError, "CHANGED_WEEKLY_ARTIFACT"):
            weekly.reproduced(self.root, run, weights, reference)

    def test_promotion_rollback_and_old_publication(self):
        report = self.report()
        self.publish(report)
        weekly.activate(self.root, report["run"])
        self.assertEqual(weekly.current(self.root, 2026), report["candidate"])
        self.assertIsNone(weekly.current(self.root, 2025))
        weekly.rollback(self.root)
        self.assertEqual(weekly.current(self.root, 2026), report["baseline"])
        self.assertEqual(weekly.admitted(self.root, report["run"]), report["candidate"])

    def test_changed_files_block_promotion(self):
        report = self.report()
        self.publish(report)
        atomic_write(self.root / report["candidate"]["direct_fit"]["file"], b"{}")
        with self.assertRaisesRegex(ValueError, "CHANGED_WEEKLY_ARTIFACT"):
            weekly.activate(self.root, report["run"])
        self.assertIsNone(weekly.current(self.root, 2026))

    def test_changed_receipt_blocks_reads(self):
        report = self.report()
        self.publish(report)
        weekly.activate(self.root, report["run"])
        path = weekly.report_path(self.root, report["run"])
        atomic_write(path, json_bytes(report | {"state": "FAILED"}))
        with self.assertRaisesRegex(ValueError, "WEEKLY_RECEIPT_MISMATCH"):
            weekly.current(self.root, 2026)

    def test_path_guard(self):
        for run in ("../weekly", "c:/abc", "", "a" * 33):
            with self.assertRaisesRegex(ValueError, "INVALID_WEEKLY_ID"):
                weekly.report_path(self.root, run)
