"""The evaluation panel: every configuration, every seed, every detector.

``run_panel`` drives ``pipeline.run_configuration`` over the grid of the study and aggregates the
per-seed metrics over ten simulated deployments per cell. Latency summaries
include both detected-only and observation-horizon-censored means.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import config as C
from . import detectors, pipeline

METRICS = (
    ("latency", "latency", 0),
    ("false_alarm_rate", "false_alarm_rate", 2),
    ("recovery_auprc", "recovery_auprc", 3),
    ("cost", "cost", 3),
)


def _run_one(task: tuple[str, str, int]) -> list[dict]:
    """Worker: one (dataset, regime, seed) configuration."""
    dataset, regime, seed = task
    return pipeline.run_configuration(dataset, regime, seed)


def run_panel(datasets: tuple[str, ...] | None = None,
              regimes: tuple[str, ...] | None = None,
              seeds: tuple[int, ...] | None = None,
              progress: bool = False,
              workers: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the grid and return (per-seed panel, per-cell summary).

    Configurations are independent, so they are spread over processes when more than one worker
    is requested; the results do not depend on the order they finish in.
    """
    datasets = datasets or C.DATASET_ORDER
    regimes = regimes or C.REGIMES
    seeds = seeds or C.SEEDS

    tasks = [(dataset, regime, seed)
             for dataset in datasets for regime in regimes for seed in seeds]
    if workers is None:
        workers = int(os.environ.get("DRIFT_WORKERS", 1))
    workers = min(max(1, workers), len(tasks), 61 if os.name == "nt" else len(tasks))
    if workers > 1:
        # Each child receives ready-to-read cache entries on a cold parallel run.
        for dataset in datasets:
            detectors.tune_sensitivity(dataset)

    rows: list[dict] = []
    if workers == 1:
        for index, task in enumerate(tasks, start=1):
            if progress:
                print(f"  [{index:3d}/{len(tasks)}] {task[0]:20s} {task[1]:10s} seed {task[2]:2d}",
                      flush=True)
            rows.extend(_flatten(_run_one(task)))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for index, records in enumerate(pool.map(_run_one, tasks), start=1):
                if progress:
                    print(f"  [{index:3d}/{len(tasks)}] done", flush=True)
                rows.extend(_flatten(records))

    panel = pd.DataFrame(rows)
    return panel, summarise(panel)


def _flatten(records: list[dict]) -> list[dict]:
    """Turn pipeline records into panel rows."""
    out = []
    for record in records:
        out.append({
            "dataset": record["dataset"],
            "regime": record["regime"],
            "detector": record["detector"],
            "family": record["family"],
            "seed": record["seed"],
            "latency": record["latency"],
            "latency_censored": record["latency_censored"],
            "detected": record["detected"],
            "false_alarm_rate": record["false_alarm_rate"],
            "recovery_auprc": record["recovery_auprc"],
            "cost": record["cost"],
            "retrains": record["retrains"],
            "alarms": record["alarms"],
            "first_change": record["first_change"],
            "stable_transactions": record["stable_transactions"],
            "n_alarms_before_onset": record["n_alarms_before_onset"],
            "missed_frauds": record["missed_frauds"],
            "baseline_missed": record["baseline_missed"],
            "fraud_rate_post": record["fraud_rate_post"],
        })
    return out


def summarise(panel: pd.DataFrame) -> pd.DataFrame:
    """Across-seed mean and dispersion per cell, in a stable row order."""
    rows = []
    for dataset in C.DATASET_ORDER:
        for regime in C.REGIMES:
            for detector in C.DETECTOR_ORDER:
                cell = panel[(panel["dataset"] == dataset)
                             & (panel["regime"] == regime)
                             & (panel["detector"] == detector)]
                if cell.empty:
                    continue
                row = {"dataset": dataset, "regime": regime, "detector": detector}
                for metric, column, dp in METRICS:
                    values = cell[column].dropna().to_numpy(dtype=float)
                    if values.size == 0:
                        row[f"{metric}_mean"] = None
                        row[f"{metric}_sd"] = None
                    else:
                        row[f"{metric}_mean"] = round(float(values.mean()), dp)
                        row[f"{metric}_sd"] = (round(float(values.std(ddof=1)), dp)
                                               if values.size > 1 else None)
                censored = cell["latency_censored"].dropna().to_numpy(dtype=float)
                row["latency_mean_censored"] = (round(float(censored.mean()), 0)
                                                if censored.size else None)
                row["n_seeds"] = int(cell.shape[0])
                row["n_detected"] = int(cell["latency"].notna().sum())
                row["detected_share"] = round(
                    row["n_detected"] / max(1, row["n_seeds"]), 2)
                row["retrains_mean"] = round(float(cell["retrains"].mean()), 2)
                row["missed_frauds_mean"] = round(float(cell["missed_frauds"].mean()), 2)
                row["baseline_missed_mean"] = round(float(cell["baseline_missed"].mean()), 2)
                rows.append(row)
    return pd.DataFrame(rows)
