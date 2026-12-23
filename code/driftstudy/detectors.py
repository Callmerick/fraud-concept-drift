"""Stream detectors. River supplies DDM, EDDM, Page-Hinkley and ADWIN.

KS-WIN uses River's seeded sampling, full sliding window and reset convention.
For equal sample sizes its exact two-sided p-value depends only on the integer
distance between the empirical CDFs. Cache the rejection threshold once.
"""
from __future__ import annotations

import random
from collections import deque
from functools import lru_cache

import numpy as np
from scipy.stats import ks_2samp
from river import drift

from . import config as C
from .calibration_cache import read_entries, save_entry


class Detector:
    def update(self, value: float, index: int) -> bool:
        self.monitor.update(value)
        return bool(self.monitor.drift_detected)


class DDM(Detector):
    def __init__(self, warning_z=2.0, drift_z=3.0, min_instances=30):
        self.monitor = drift.binary.DDM(warm_start=min_instances, warning_threshold=warning_z,
                                        drift_threshold=drift_z)


class EDDM(Detector):
    def __init__(self, warning_ratio=0.95, drift_ratio=0.90, min_instances=30):
        self.monitor = drift.binary.EDDM(warm_start=min_instances, alpha=warning_ratio,
                                         beta=drift_ratio)


class PageHinkley(Detector):
    def __init__(self, delta=0.005, threshold=50.0, alpha=0.9999):
        self.monitor = drift.PageHinkley(delta=delta, threshold=threshold, alpha=alpha, mode="up")


class ADWIN(Detector):
    def __init__(self, delta=0.002, max_buckets=5, min_window=5):
        self.monitor = drift.ADWIN(delta=delta, max_buckets=max_buckets,
                                   min_window_length=min_window)


@lru_cache
def _critical_distance(size: int, alpha: float) -> int:
    # These two unit-spaced samples have two-sample KS statistic exactly k/size.
    reference = np.arange(size)
    for k in range(1, size + 1):
        if k / size > 0.1 and ks_2samp(reference, reference + k, method="exact").pvalue <= alpha:
            return k
    return size + 1


class KSWIN(Detector):
    def __init__(self, window=100, stat_window=30, alpha=0.005):
        self.buffer = deque(maxlen=window)
        self.stat_window = stat_window
        self.cutoff = _critical_distance(stat_window, alpha)
        self.seed = 0
        self.rng = random.Random(self.seed)
        self.population = range(window - stat_window)

    def update(self, value: float, index: int) -> bool:
        self.buffer.append(value)
        if len(self.buffer) < self.buffer.maxlen:
            return False
        older = sorted(self.buffer[i] for i in self.rng.sample(self.population, self.stat_window))
        recent = sorted(list(self.buffer)[-self.stat_window:])
        # Group ties so the CDF difference is evaluated after all equal values.
        i = j = 0
        while i < self.stat_window and j < self.stat_window:
            if older[i] < recent[j]:
                i += 1
            elif recent[j] < older[i]:
                j += 1
            else:
                value = older[i]
                while i < self.stat_window and older[i] == value:
                    i += 1
                while j < self.stat_window and recent[j] == value:
                    j += 1
            if abs(i - j) >= self.cutoff:
                self.buffer.clear()
                self.rng.seed(self.seed)
                return True
        return False


class Hybrid:
    """An ADWIN alarm opens a 200-transaction window for DDM drift confirmation."""
    def __init__(self, fast: ADWIN, confirm: DDM):
        self.fast = fast
        self.confirm = confirm
        self.expires = -1
        self.triggers = self.ddm_alarms = self.confirmations = 0

    def update_pair(self, score: float, error: float, index: int) -> bool:
        if self.fast.update(score, index):
            self.triggers += 1
            self.expires = index + C.CORROBORATION_WINDOW
        # DDM observes every delayed error, including those outside a window.
        if not self.confirm.update(error, index):
            return False
        self.ddm_alarms += 1
        if index <= self.expires:
            self.confirmations += 1
            self.expires = -1
            return True
        return False


class _NullDetector:
    def update(self, value: float, index: int) -> bool:
        return False


def build(name: str, params: dict | None = None):
    settings = dict(C.DETECTORS[name]["params"])
    if params:
        settings.update(params)
    if name == "Baseline (no monitoring)":
        return _NullDetector()
    if name == "Hybrid (ADWIN+DDM)":
        return Hybrid(ADWIN(**{k: settings[k] for k in ("delta", "max_buckets", "min_window")}),
                      DDM(drift_z=settings.get("drift_z", 3.0)))
    return {"DDM": DDM, "EDDM": EDDM, "Page-Hinkley": PageHinkley, "ADWIN": ADWIN,
            "KS-WIN": KSWIN}[name](**settings)


# Choose on stable data only. The reference parameter is first for deterministic tie-breaking.
CANDIDATES = {
    "DDM": ("drift_z", [3.0, 2.5, 3.5]),
    "EDDM": ("drift_ratio", [0.90, 0.85, 0.925]),
    "Page-Hinkley": ("threshold", [50.0, 25.0, 75.0]),
    "ADWIN": ("delta", [0.002, 0.001, 0.004]),
    "KS-WIN": ("alpha", [0.005, 0.001, 0.0005]),
}


def tune_sensitivity(dataset: str) -> dict:
    """Return per-detector parameter overrides from an independent stable stream."""
    from . import streams
    from .classifier import FixedClassifier

    path = C.DETECTOR_TUNING_JSON
    cache = read_entries(path)
    signal = streams.calibrate_signal(dataset)
    entry = cache.get(dataset, {})
    if entry.get("version") == C.VERSION and entry.get("signal") == signal:
        return entry["selected"]
    stream = streams.generate(dataset, "abrupt", 20007, signal)
    train = C.INITIAL_TRAIN
    model = FixedClassifier().fit(stream["history_features"][:train], stream["history_labels"][:train])
    threshold = np.quantile(model.scores(stream["history_features"][train:]), C.CLASSIFIER["alert_quantile"])
    length = 8000
    scores = model.scores(stream["features"][:length + C.LABEL_DELAY])
    errors = (scores[:length] >= threshold) != stream["labels"][:length]
    target = 0.25   # design budget: one false alarm per 4000 stable transactions
    audit, selected = {}, {}
    for name, (parameter, choices) in CANDIDATES.items():
        observations = errors if C.DETECTORS[name]["family"] == "error" else scores[C.LABEL_DELAY:]
        rates = []
        for value in choices:
            detector = build(name, {parameter: value})
            alarms = sum(detector.update(float(x), i) for i, x in enumerate(observations))
            rates.append(1000 * alarms / length)
        winner = min(range(len(choices)), key=lambda i: abs(rates[i] - target))
        selected[name] = {parameter: choices[winner]}
        audit[name] = {"parameter": parameter, "values": choices, "false_alarms_per_1000": rates}
    selected["Hybrid (ADWIN+DDM)"] = {**selected["ADWIN"], **selected["DDM"]}
    entry = {"version": C.VERSION, "signal": signal, "seed": 20007, "stable_rows": length,
                      "target_false_alarms_per_1000": target, "candidates": audit, "selected": selected}
    save_entry(path, dataset, entry)
    return selected
