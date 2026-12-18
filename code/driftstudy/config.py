"""Simulation protocol, synthetic dataset profiles and detector reference settings.

The held-out calibration estimates signal strength against each configured stable
AUPRC target. A separate stable sample selects one sensitivity per base detector.
"""

from __future__ import annotations

from pathlib import Path

VERSION = "3.0.0"

PAPER_TITLE = (
    "Comparing Concept-Drift Detection Strategies for Financial Fraud Detection: "
    "A Controlled Simulation Study of Detection Latency, False Alarms, and Recovery "
    "Across Drift Regimes"
)

# ---------------------------------------------------------------------------
# 1. Stream protocol (Section 3.1)
# ---------------------------------------------------------------------------

SEEDS = tuple(range(1, 11))          # ten seeds per configuration
MONITOR_START = 2_000                # monitoring begins after the warm-up
# Dataset-specific lengths accommodate four full recurring cycles after the midpoint.
STREAM_SIZE = {
    "IEEE-CIS": 40_000,              # accommodates four full post-midpoint cycles
    "Credit Card": 80_000,           # 0.17% -> ~136 frauds
    "Bank Account Fraud": 48_000,    # 1.1%  -> ~528 frauds
}
THRESHOLD_HISTORY = 2_000            # held out after initial training, before deployment

DRIFT_FEATURE_FRACTION = 0.20        # share of features that drift
DRIFT_SHIFT_SD = 0.75                # shift applied to that subset, in standard deviations
DRIFT_ROTATION_DEG = 35.0            # rotation of the latent fraud boundary

GRADUAL_WINDOW = 2_000               # linear old/new blend, centred on the onset
RECURRING_PERIOD = 5_000             # alternation period
RECURRING_CYCLES = 4                 # four full cycles over the post-drift segment

REGIMES = ("abrupt", "gradual", "recurring")
PRIMARY_DATASET = "IEEE-CIS"

# ---------------------------------------------------------------------------
# 2. Fixed classifier and retraining protocol (Section 3.2)
# ---------------------------------------------------------------------------

CLASSIFIER = {
    "estimator": "lightgbm.LGBMClassifier",
    # Fixed shallow trees and one CPU thread for all configurations.
    "params": {
        "n_estimators": 80,
        "learning_rate": 0.05,
        "num_leaves": 7,
        "min_child_samples": 5,
        "max_bin": 63,
        "subsample": 1.0,
        "colsample_bytree": 0.9,
        "reg_lambda": 1.0,
        "deterministic": True,
        "force_row_wise": True,
        "n_jobs": 1,
        "random_state": 0,
        "verbose": -1,
    },
    # Quantile of historical scores used to set each deployed model's alert threshold.
    "alert_quantile": 0.99,
}

INITIAL_TRAIN = 12_000               # stable transactions used to fit the first model
LABEL_DELAY = 200                    # confirmed labels arrive this many transactions late
RETRAIN_WINDOW = 10_000              # retrain on the most recent confirmed labels
CORROBORATION_WINDOW = 200           # hybrid: DDM must confirm ADWIN within this window

# ---------------------------------------------------------------------------
# 3. Evaluation windows and cost model (Section 3.3)
# ---------------------------------------------------------------------------

# Recovery uses the same fixed observation window relative to the midpoint for every policy.
EVAL_OFFSET = 6_000
EVAL_LENGTH = 4_000

# F counts missed frauds in [first drift, first subsequent alarm); R counts all retrains.
# Each stream is normalised by its unmonitored model's actual missed frauds.
COST_WEIGHT_MISS = 1.0
COST_WEIGHT_RETRAIN = 5.0
MIN_COST_DENOMINATOR = 1   # zero-denominator costs are undefined

# ---------------------------------------------------------------------------
# 4. Datasets (Table 1) and their stable-segment difficulty
# ---------------------------------------------------------------------------

DATASETS: dict[str, dict] = {
    "IEEE-CIS": {
        "transactions": 590_540,
        "fraud_rate": 0.035,
        "features": 433,
        "time_span": "~6 months",
        "stream_basis": "TransactionDT",
        "license": "Kaggle competition terms",
        "stable_auprc": 0.62,        # design target for the stable synthetic sample
        "feature_correlation": 0.15,  # mild covariance among transaction features
    },
    "Credit Card": {
        "transactions": 284_807,
        "fraud_rate": 0.0017,
        "features": 30,
        "time_span": "2 days",
        "stream_basis": "Time (s)",
        "license": "ODbL 1.0",
        "stable_auprc": 0.45,
        "feature_correlation": 0.30,
    },
    "Bank Account Fraud": {
        "transactions": 1_000_000,
        "fraud_rate": 0.011,
        "features": 32,
        "time_span": "8 months",
        "stream_basis": "month index",
        "license": "CC-BY-NC-SA",
        "stable_auprc": 0.61,
        "feature_correlation": 0.20,
    },
}

DATASET_ORDER = tuple(DATASETS)

# ---------------------------------------------------------------------------
# 5. Drift detectors (Section 3.3), reference hyper-parameters as in the paper
# ---------------------------------------------------------------------------

DETECTORS: dict[str, dict] = {
    "Baseline (no monitoring)": {
        "implementation": "none",
        "family": "none",
        "signal": "none",
        "retrains": False,
        "params": {},
    },
    "DDM": {
        "implementation": "DDM",
        "family": "error",
        "signal": "delayed correctness stream",
        "retrains": True,
        "params": {"warning_z": 2.0, "drift_z": 3.0, "min_instances": 30},
    },
    "EDDM": {
        "implementation": "EDDM",
        "family": "error",
        "signal": "delayed correctness stream",
        "retrains": True,
        "params": {"warning_ratio": 0.95, "drift_ratio": 0.90, "min_instances": 30},
    },
    "Page-Hinkley": {
        "implementation": "PageHinkley",
        "family": "error",
        "signal": "delayed correctness stream",
        "retrains": True,
        "params": {"delta": 0.005, "threshold": 50.0, "alpha": 0.9999},
    },
    "ADWIN": {
        "implementation": "ADWIN",
        "family": "distribution",
        "signal": "immediate fraud-score stream",
        "retrains": True,
        "params": {"delta": 0.002, "max_buckets": 5, "min_window": 32},
    },
    "KS-WIN": {
        "implementation": "KSWIN",
        "family": "distribution",
        "signal": "immediate fraud-score stream",
        "retrains": True,
        "params": {"window": 100, "stat_window": 30, "alpha": 0.005},
    },
    "Hybrid (ADWIN+DDM)": {
        "implementation": "ADWIN",
        "family": "hybrid",
        "signal": "score stream + delayed correctness stream",
        "retrains": True,
        "params": {
            "delta": 0.002,
            "max_buckets": 5,
            "min_window": 32,
            "corroboration": "DDM",
            "corroboration_window": CORROBORATION_WINDOW,
        },
    },
}

DETECTOR_ORDER = tuple(DETECTORS)

# ---------------------------------------------------------------------------
# 6. Paths
# ---------------------------------------------------------------------------

CODE_DIR = Path(__file__).resolve().parent.parent
ROOT = CODE_DIR.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"

RESULTS_JSON = DATA_DIR / "results.json"
WORKBOOK = DATA_DIR / "simulation_results.xlsx"
RAW_CSV = DATA_DIR / "raw_runs.csv"
SUMMARY_CSV = DATA_DIR / "summary.csv"
CALIBRATION_JSON = DATA_DIR / "stream_calibration.json"
DETECTOR_TUNING_JSON = DATA_DIR / "detector_tuning.json"
ENVIRONMENT_JSON = DATA_DIR / "environment.json"
PAPER_COMPARISON = DATA_DIR / "paper_comparison.csv"
MANIFEST = DATA_DIR / "manifest.sha256"
RUN_LOG = DATA_DIR / "run_log.txt"

FIGURES = {
    "fig1": FIG_DIR / "fig1_latency_gradual.png",
    "fig2": FIG_DIR / "fig2_ieee_trajectories.png",
    "fig3": FIG_DIR / "fig3_cost_heatmap.png",
}


def ensure_utf8_console() -> None:
    """Make console output encoding-safe on legacy Windows code pages."""
    import sys

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):        # pragma: no cover
            pass


def stream_length(dataset: str) -> int:
    """Transactions in the stream for ``dataset`` (half of them before the drift onset)."""
    return STREAM_SIZE[dataset]


def onset_index(dataset: str) -> int:
    """Drift onset: the midpoint of that dataset's stream."""
    return STREAM_SIZE[dataset] // 2


def eval_start(dataset: str) -> int:
    """First transaction of the post-drift recovery window."""
    return min(onset_index(dataset) + EVAL_OFFSET,
               STREAM_SIZE[dataset] - EVAL_LENGTH)


def protocol_summary() -> dict:
    return {
        "stream_size": dict(STREAM_SIZE),
        "onset_index": {name: onset_index(name) for name in STREAM_SIZE},
        "monitor_start": MONITOR_START,
        "threshold_history": THRESHOLD_HISTORY,
        "training_history": "initial training and threshold calibration precede evaluation",
        "alarm_reference": "midpoint except gradual: start of transition, midpoint minus 1000",
        "stable_window": "from monitoring start up to (excluding) the first transition",
        "cost_window": "missed fraud from first transition up to (excluding) first subsequent alarm, or end",
        "recurring_schedule": "four 5000-transaction cycles (2500 new, 2500 old), then old",
        "latency_mean": "mean among detected runs, with detection share and end-censored mean also provided",
        "retraining": "each alarm triggers one fit on 10000 confirmed transactions; effective next transaction",
        "eval_length": EVAL_LENGTH,
        "eval_offset": EVAL_OFFSET,
        "initial_train": INITIAL_TRAIN,
        "label_delay": LABEL_DELAY,
        "retrain_window": RETRAIN_WINDOW,
        "drift_feature_fraction": DRIFT_FEATURE_FRACTION,
        "drift_shift_sd": DRIFT_SHIFT_SD,
        "drift_rotation_deg": DRIFT_ROTATION_DEG,
        "gradual_window": GRADUAL_WINDOW,
        "recurring_period": RECURRING_PERIOD,
        "recurring_cycles": RECURRING_CYCLES,
        "corroboration_window": CORROBORATION_WINDOW,
        "eval_start": {name: eval_start(name) for name in STREAM_SIZE},
        "cost_weight_miss": COST_WEIGHT_MISS,
        "cost_weight_retrain": COST_WEIGHT_RETRAIN,
        "seeds": list(SEEDS),
    }
