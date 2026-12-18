"""The four evaluation metrics of Section 3.3.

Definitions follow the manuscript:

    detection latency     transactions between the known onset and the first alarm
    false-alarm rate      alarms raised in the stable segment, per 1,000 stable transactions
    post-drift recovery   AUPRC of the pipeline on the post-drift evaluation window
    operational cost      C = a*F + b*R, normalised by the unmonitored baseline

``F`` counts the frauds that escape because the model in force scored them as legitimate, ``R``
the retrains the detector triggered. F covers the interval from drift until the first subsequent alarm (exclusive), or
stream end if undetected. R counts all triggered retrains.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from . import config as C


def auprc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """Area under the precision-recall curve; ``None`` when the window has no fraud."""
    labels = np.asarray(labels)
    if labels.size == 0 or labels.sum() == 0:
        return None
    return float(average_precision_score(labels, np.asarray(scores)))


def false_alarm_rate(alarms: list[int], start: int, stop: int,
                     stable_transactions: int) -> float:
    """Alarms raised in ``[start, stop)``, expressed per 1,000 stable transactions."""
    raised = sum(1 for index in alarms if start <= index < stop)
    return 1000.0 * raised / max(1, stable_transactions)


def detection_latency(alarms: list[int], onset: int) -> int | None:
    """Transactions from the onset to the first alarm at or after it."""
    for index in alarms:
        if index >= onset:
            return int(index - onset)
    return None


def normalised_cost(missed_frauds: int, retrains: int, baseline_missed: int) -> float:
    """C = a*F + b*R, divided by the baseline's missed-fraud term (which fixes it at 1.00)."""
    if baseline_missed <= 0:
        return float("nan")
    numerator = C.COST_WEIGHT_MISS * missed_frauds + C.COST_WEIGHT_RETRAIN * retrains
    return float(numerator / (C.COST_WEIGHT_MISS * baseline_missed))
