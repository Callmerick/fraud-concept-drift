"""Fast boundary and parameter tests. No training or raw records required."""
import unittest
from unittest.mock import Mock, patch

import probe
from driftstudy import config as C, detectors, pipeline


class ProbeTests(unittest.TestCase):
    def test_fixed_bypasses_tuning(self):
        with (patch.object(detectors, "tune_sensitivity") as tune,
              patch.object(pipeline, "run_configuration", return_value=[]) as run,
              patch.object(probe.streams, "calibrate_signal", return_value=1.0)):
            report = probe.probe("IEEE-CIS", "abrupt", 1, "fixed")
        tune.assert_not_called()
        self.assertEqual(run.call_args.kwargs["parameters"], {})
        self.assertEqual(report["detector_settings"]["KS-WIN"]["alpha"], 0.005)
        self.assertEqual(report["detector_settings"]["ADWIN"]["delta"], 0.002)

    def test_tuned_separate_from_defaults(self):
        changes = {"KS-WIN": {"alpha": 0.0005}}
        with (patch.object(detectors, "tune_sensitivity", return_value=changes),
              patch.object(pipeline, "run_configuration", return_value=[]) as run,
              patch.object(probe.streams, "calibrate_signal", return_value=1.0)):
            report = probe.probe("IEEE-CIS", "abrupt", 1, "tuned")
        self.assertEqual(run.call_args.kwargs["parameters"], changes)
        self.assertEqual(report["detector_settings"]["KS-WIN"]["alpha"], 0.0005)
        self.assertEqual(C.DETECTORS["KS-WIN"]["params"]["alpha"], 0.005)

    def hybrid(self, triggers, alarms):
        fast, confirm = Mock(), Mock()
        fast.update.side_effect = lambda score, i: i in triggers
        confirm.update.side_effect = lambda error, i: i in alarms
        return detectors.Hybrid(fast, confirm)

    def test_inclusive_deadline_and_single_use(self):
        h = self.hybrid({10}, {9, 210, 211})
        self.assertEqual([i for i in range(212) if h.update_pair(0, 0, i)], [210])
        self.assertEqual((h.triggers, h.ddm_alarms, h.confirmations), (1, 3, 1))

    def test_expired_window(self):
        h = self.hybrid({10}, {211})
        self.assertFalse(any(h.update_pair(0, 0, i) for i in range(212)))
        self.assertEqual(h.ddm_alarms, 1)

    def test_overlapping_triggers_refresh_window(self):
        h = self.hybrid({10, 100}, {250, 251})
        self.assertEqual([i for i in range(252) if h.update_pair(0, 0, i)], [250])
        self.assertEqual((h.triggers, h.confirmations), (2, 1))
