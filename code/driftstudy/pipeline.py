"""Replay identical dated decisions under each monitoring policy.

History before deployment is split chronologically into fitting and threshold calibration.
A transaction is scored before its detector updates. A model fitted in response to an
alarm first scores the next transaction; delayed labels always evaluate the original decision.
"""
from __future__ import annotations

import numpy as np

from . import config as C
from . import detectors, metrics, streams
from .classifier import FixedClassifier


def _replay(stream: dict, detector_name: str, base_scores: np.ndarray, threshold: float,
            params: dict) -> dict:
    features, labels = stream["features"], stream["labels"]
    n, onset = stream["n"], stream["first_change"]
    eval_start = stream["eval_start"]
    scores = base_scores.copy()
    predictions = scores >= threshold

    detector = detectors.build(detector_name, params)
    family = C.DETECTORS[detector_name]["family"]
    alarms = []
    model = None
    scored_until = n
    history = len(stream["history_labels"])
    for index in range(C.MONITOR_START, n) if family != "none" else ():
        if index == scored_until:
            scored_until = min(n, index + 1024)
            scores[index:scored_until] = model.scores(features[index:scored_until])
            predictions[index:scored_until] = scores[index:scored_until] >= threshold

        error = float(predictions[index - C.LABEL_DELAY] != labels[index - C.LABEL_DELAY])
        if family == "hybrid":
            fired = detector.update_pair(float(scores[index]), error, index)
        else:
            signal = error if family == "error" else float(scores[index])
            fired = detector.update(signal, index)
        if fired:
            alarms.append(index)
            # The label of transaction i-delay has just arrived.
            stop = history + index - C.LABEL_DELAY + 1
            window = slice(stop - C.RETRAIN_WINDOW, stop)
            model = FixedClassifier().fit(stream["all_features"][window], stream["all_labels"][window])
            # Recent unlabeled traffic supplies a causal threshold sample outside the fitting set.
            threshold = float(np.quantile(model.scores(features[index-C.LABEL_DELAY+1:index+1]),
                                          C.CLASSIFIER["alert_quantile"]))
            scored_until = index + 1

    latency = metrics.detection_latency(alarms, onset)
    lag_end = n if latency is None else onset + latency
    eval_window = slice(eval_start, min(eval_start + C.EVAL_LENGTH, n))
    diagnostics = {}
    if family == "hybrid":
        diagnostics = dict(adwin_triggers=detector.triggers, ddm_alarms=detector.ddm_alarms,
                           hybrid_confirmations=detector.confirmations)
    return {
        **diagnostics,
        "detector": detector_name, "family": family, "latency": latency,
        "latency_censored": n - onset if latency is None else latency,
        "detected": latency is not None,
        "false_alarm_rate": metrics.false_alarm_rate(alarms, C.MONITOR_START, onset,
                                                    onset - C.MONITOR_START),
        "recovery_auprc": metrics.auprc(labels[eval_window], scores[eval_window]),
        "retrains": len(alarms), "alarms": len(alarms),
        "missed_frauds": int(np.count_nonzero(labels[onset:lag_end] & ~predictions[onset:lag_end])),
        "n_alarms_before_onset": sum(i < onset for i in alarms),
        "first_change": onset, "stable_transactions": onset - C.MONITOR_START,
    }


def run_configuration(dataset: str, regime: str, seed: int, *,
                      parameters: dict | None = None) -> list[dict]:
    """Omitted parameters retain automatic tuning. An empty dict uses fixed defaults."""
    if parameters is None:
        parameters = detectors.tune_sensitivity(dataset)
    stream = streams.generate(dataset, regime, seed)
    model = FixedClassifier().fit(stream["history_features"][:C.INITIAL_TRAIN],
                                  stream["history_labels"][:C.INITIAL_TRAIN])
    threshold = float(np.quantile(model.scores(stream["history_features"][C.INITIAL_TRAIN:]),
                                  C.CLASSIFIER["alert_quantile"]))
    base_scores = model.scores(stream["features"])
    records = [_replay(stream, name, base_scores, threshold, parameters.get(name, {}))
               for name in C.DETECTOR_ORDER]
    denominator = next(r["missed_frauds"] for r in records if r["family"] == "none")
    for record in records:
        record.update({
            "dataset": dataset, "regime": regime, "seed": seed, "baseline_missed": denominator,
            "cost": (metrics.normalised_cost(record["missed_frauds"], record["retrains"], denominator)
                     if denominator else None),
            "fraud_rate_post": stream["fraud_rate_post"], "n_drifting_features": stream["n_drifting"],
        })
    return records
