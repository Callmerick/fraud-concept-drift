"""
Tests for the simulation package.

    python -m unittest discover -s code/tests -t code
    python code/tests/test_pipeline.py          # from the package root

The suite keeps the expensive part small: the full grid lives in ``code/simulate.py``, while
these tests exercise one stream, one configuration and the aggregation logic.
"""

from __future__ import annotations

import json
import sys
import unittest
from unittest.mock import patch, Mock
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))

import numpy as np
import pandas as pd

from driftstudy import config as C
from driftstudy import detectors, metrics, pipeline, streams


class TestStreams(unittest.TestCase):
    def test_length_and_onset(self):
        for dataset in C.DATASET_ORDER:
            stream = streams.generate(dataset, "abrupt", 1)
            self.assertEqual(stream["n"], C.stream_length(dataset))
            self.assertEqual(stream["onset"], C.onset_index(dataset))
            self.assertEqual(stream["onset"], stream["n"] // 2)

    def test_fraud_rate_matches_dataset(self):
        for dataset in C.DATASET_ORDER:
            stream = streams.generate(dataset, "abrupt", 1)
            expected = C.DATASETS[dataset]["fraud_rate"]
            self.assertAlmostEqual(stream["fraud_rate"], expected, delta=expected * 0.25)

    def test_drift_changes_which_transactions_are_fraudulent(self):
        stream = streams.generate("IEEE-CIS", "abrupt", 1)
        latent_pre = stream["labels"][: stream["onset"]]
        latent_post = stream["labels"][stream["onset"]:]
        self.assertAlmostEqual(latent_pre.mean(), latent_post.mean(),
                               delta=0.25 * max(latent_pre.mean(), 1e-4))
        self.assertGreater(int(latent_post.sum()), 0)

    def test_drifting_subset_covers_the_boundary(self):
        stream = streams.generate("IEEE-CIS", "abrupt", 2)
        self.assertGreaterEqual(stream["n_drifting"], 1)
        self.assertLessEqual(stream["n_drifting"],
                             int(round(stream["n_features"] * C.DRIFT_FEATURE_FRACTION)))


class TestDetectors(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        stable = rng.binomial(1, 0.02, 4000)
        shifted = rng.binomial(1, 0.15, 4000)
        self.errors = np.concatenate([stable, shifted]).astype(float)

    def test_error_detectors_fire_after_the_change(self):
        for factory in (detectors.DDM, detectors.PageHinkley):
            detector = factory()
            alarms = [i for i, value in enumerate(self.errors)
                      if detector.update(float(value), i)]
            self.assertTrue(alarms, f"{factory.__name__} never alarmed")
            self.assertLess(min(alarms), 4000 + 3000)

    def test_baseline_never_alarms(self):
        detector = detectors.build("Baseline (no monitoring)")
        self.assertEqual([i for i, v in enumerate(self.errors) if detector.update(v, i)], [])

    def test_kswin_fires_on_a_score_shift(self):
        rng = np.random.default_rng(1)
        scores = np.concatenate([rng.normal(0.05, 0.02, 2000),
                                 rng.normal(0.20, 0.02, 2000)])
        detector = detectors.KSWIN()
        alarms = [i for i, value in enumerate(scores) if detector.update(float(value), i)]
        self.assertTrue(alarms)
        self.assertLess(min(alarms), 4000)


class TestMetrics(unittest.TestCase):
    def test_latency_is_measured_from_the_onset(self):
        self.assertEqual(metrics.detection_latency([900, 1100, 1400], 1000), 100)
        self.assertIsNone(metrics.detection_latency([900], 1000))

    def test_false_alarm_rate_normalises_per_thousand(self):
        rate = metrics.false_alarm_rate([2100, 2500, 3000, 11000], 2000, 10000, 8000)
        self.assertAlmostEqual(rate, 1000 * 3 / 8000)

    def test_cost_is_normalised_by_the_baseline(self):
        self.assertAlmostEqual(metrics.normalised_cost(300, 0, 300), 1.0)
        self.assertAlmostEqual(
            metrics.normalised_cost(0, 1, 300),
            C.COST_WEIGHT_RETRAIN / (C.COST_WEIGHT_MISS * 300))

    def test_auprc_handles_empty_windows(self):
        self.assertIsNone(metrics.auprc(np.zeros(10, dtype=int), np.zeros(10)))


class TestPipeline(unittest.TestCase):
    def test_alarm_preserves_issued_predictions_and_ends_the_lag(self):
        labels = np.array([0, 0, 1, 1, 1, 1, 0, 0], dtype=np.int8)
        features = np.arange(len(labels)).reshape(-1, 1)
        stream = {"features": features, "labels": labels, "n": len(labels),
                  "first_change": 2, "eval_start": 2, "history_labels": [],
                  "all_features": features, "all_labels": labels}
        signals = {}

        def alarm_on_four(signal, index):
            signals[index] = signal
            return index == 4

        detector = Mock()
        detector.update.side_effect = alarm_on_four
        model = Mock()
        model.scores.side_effect = lambda rows: np.full(len(rows), 0.9)
        with (patch.multiple(C, MONITOR_START=1, LABEL_DELAY=1, RETRAIN_WINDOW=2, EVAL_LENGTH=4),
              patch.object(detectors, "build", return_value=detector),
              patch.object(pipeline.FixedClassifier, "fit", return_value=model)):
            row = pipeline._replay(stream, "DDM", np.full(len(labels), 0.1), 0.5, {})
        self.assertEqual(row["latency"], 2)
        self.assertEqual(row["missed_frauds"], 2)  # indices 2 and 3, before the alarm
        self.assertEqual(signals[5], 1)  # index 4 was scored by the original model
        self.assertEqual(signals[6], 0)  # index 5 was scored by the retrained model

    def test_one_configuration_yields_every_detector(self):
        records = pipeline.run_configuration("Credit Card", "abrupt", 1)
        self.assertEqual([r["detector"] for r in records], list(C.DETECTOR_ORDER))
        for record in records:
            self.assertEqual(record["dataset"], "Credit Card")
            self.assertIn("latency", record)
            self.assertIsNotNone(record["cost"])
            self.assertGreaterEqual(record["cost"], 0.0)
        baseline = next(r for r in records if r["detector"].startswith("Baseline"))
        self.assertIsNone(baseline["latency"])
        self.assertEqual(baseline["retrains"], 0)
        self.assertGreater(baseline["missed_frauds"], 0)
        self.assertEqual(baseline["cost"], 1.0)
        for record in records:
            self.assertEqual(record["baseline_missed"], baseline["missed_frauds"])
            self.assertAlmostEqual(record["cost"], metrics.normalised_cost(
                record["missed_frauds"], record["retrains"], baseline["missed_frauds"]))


class TestArtefacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not C.RESULTS_JSON.exists():
            raise unittest.SkipTest("run code/simulate.py first")
        cls.payload = json.loads(C.RESULTS_JSON.read_text(encoding="utf-8"))
        cls.runs = pd.DataFrame(cls.payload["runs"])

    def test_grid_size(self):
        expected = (len(C.DATASET_ORDER) * len(C.REGIMES)
                    * len(C.DETECTOR_ORDER) * len(C.SEEDS))
        self.assertEqual(len(self.runs), expected)

    def test_cell_means_reproduce(self):
        for row in self.payload["summary"]:
            cell = self.runs[(self.runs["dataset"] == row["dataset"])
                             & (self.runs["regime"] == row["regime"])
                             & (self.runs["detector"] == row["detector"])]
            values = cell["cost"].dropna()
            if values.empty:
                continue
            self.assertAlmostEqual(float(values.mean()), float(row["cost_mean"]), delta=1e-3)

    def test_flat_csvs(self):
        self.assertTrue(C.RAW_CSV.exists() and C.SUMMARY_CSV.exists())
        self.assertEqual(len(pd.read_csv(C.RAW_CSV)), len(self.runs))

    def test_workbook_sheets(self):
        workbook = pd.ExcelFile(C.WORKBOOK)
        for name in ("raw_runs", "table2_latency", "table3_false_alarm", "table4_recovery",
                     "table5_cost", "dataset_specs", "detector_config", "stream_config",
                     "configuration"):
            self.assertIn(name, workbook.sheet_names)

    def test_figures(self):
        from PIL import Image
        for path in C.FIGURES.values():
            self.assertTrue(path.exists(), f"missing {path.name}")
            with Image.open(path) as image:
                self.assertGreater(image.size[0], 1000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
