"""Controlled synthetic streams parameterized by public fraud dataset profiles.

The generator uses correlated Gaussian features and a sparse latent boundary.
Both the feature shift and boundary interpolation follow the regime's timing.
Blockwise label quotas keep the marginal prevalence close to the configured
rate as the feature-label relationship changes.
"""

from __future__ import annotations

import numpy as np

from . import config as C
from .calibration_cache import read_entries, save_entry


def stream_seed(dataset: str, regime: str, seed: int) -> int:
    """Stable per-stream seed, independent of dict ordering and hash randomisation."""
    return (
        1_000_003 * (C.DATASET_ORDER.index(dataset) + 1)
        + 10_007 * (C.REGIMES.index(regime) + 1)
        + 101 * seed
    )


def _correlated_normal(rng: np.random.Generator, n: int, d: int,
                       correlation: float) -> np.ndarray:
    """Gaussian features with a shared factor, so columns are mildly correlated."""
    shared = rng.normal(size=(n, 1))
    individual = rng.normal(size=(n, d))
    mix = np.sqrt(correlation)
    return (mix * shared + np.sqrt(1.0 - correlation) * individual).astype(np.float32)


def _boundary(rng: np.random.Generator, d: int, density: float = 0.03) -> np.ndarray:
    """Draw a sparse unit-length fraud boundary for this simulated stream."""
    w = np.zeros(d, dtype=np.float32)
    active = max(4, int(round(d * density)))
    chosen = rng.choice(d, size=min(active, d), replace=False)
    w[chosen] = rng.normal(size=chosen.size)
    return (w / np.linalg.norm(w)).astype(np.float32)


def _rotated_boundary(w: np.ndarray, drifting: np.ndarray,
                      rng: np.random.Generator) -> np.ndarray:
    """Rotate the latent boundary inside the drifting subspace."""
    u = np.zeros_like(w)
    u[drifting] = rng.normal(size=drifting.size)
    u -= (u @ w) * w
    norm = np.linalg.norm(u)
    if norm < 1e-9:                                  # degenerate draw
        u = np.zeros_like(w)
        u[drifting[0]] = 1.0
        u -= (u @ w) * w
        norm = np.linalg.norm(u)
    u /= norm
    theta = np.deg2rad(C.DRIFT_ROTATION_DEG)
    return (np.cos(theta) * w + np.sin(theta) * u).astype(np.float32)


def concept_weight(regime: str, t: np.ndarray, onset: int) -> np.ndarray:
    """Weight of the *new* concept at each index: 0 = old, 1 = new."""
    t = np.asarray(t)
    if regime == "abrupt":
        return (t >= onset).astype(np.float64)
    if regime == "gradual":
        half = C.GRADUAL_WINDOW / 2
        weight = (t - (onset - half)) / C.GRADUAL_WINDOW
        weight = np.clip(weight, 0.0, 1.0)
        weight[t >= onset + half] = 1.0
        return weight
    if regime == "recurring":
        elapsed = t - onset
        return ((elapsed >= 0) & (elapsed < C.RECURRING_PERIOD * C.RECURRING_CYCLES)
                & (elapsed % C.RECURRING_PERIOD < C.RECURRING_PERIOD // 2)).astype(float)
    raise ValueError(f"unknown regime: {regime}")


def _labels(latent: np.ndarray, rate: float, block: int = 2_000) -> np.ndarray:
    """Mark the largest latent scores in each block as fraud.

    In this controlled experiment each block ends at the nearest whole number
    of positives consistent with cumulative target prevalence.
    """
    latent = np.asarray(latent, dtype=float)
    labels = np.zeros(latent.size, dtype=np.int8)
    for start in range(0, latent.size, block):
        stop = min(start + block, latent.size)
        window = latent[start:stop]
        count = round(stop * rate) - round(start * rate)
        if count:
            top = np.argpartition(window, -count)[-count:]
            labels[start + top] = 1
    return labels


def generate(dataset: str, regime: str, seed: int, signal: float | None = None) -> dict:
    """Build one deployment stream: features, drifting-concept labels, and its meta-data."""
    spec = C.DATASETS[dataset]
    if signal is None:
        signal = calibrate_signal(dataset)

    rng = np.random.default_rng(stream_seed(dataset, regime, seed))
    n = C.stream_length(dataset)
    onset = C.onset_index(dataset)
    d = spec["features"]

    history = C.INITIAL_TRAIN + C.THRESHOLD_HISTORY
    x = _correlated_normal(rng, history + n, d, spec["feature_correlation"])
    w_old = _boundary(rng, d)

    # the drifting subset covers the features the fraud pattern depends on, plus filler
    active = np.flatnonzero(w_old)
    target_size = max(1, int(round(d * C.DRIFT_FEATURE_FRACTION)))
    if active.size > target_size:
        active = rng.choice(active, size=target_size, replace=False)
    pool = np.setdiff1d(np.arange(d), active)
    filler = rng.choice(pool, size=max(0, target_size - active.size), replace=False)
    drifting = np.union1d(active, filler).astype(int)
    w_new = _rotated_boundary(w_old, drifting, rng)

    shift = np.zeros(d, dtype=np.float32)
    shift[drifting] = C.DRIFT_SHIFT_SD
    t = np.arange(-history, n)
    alpha = concept_weight(regime, t, onset)
    x[:, drifting] += alpha.astype(np.float32)[:, None] * shift[drifting]

    noise = rng.normal(size=history + n).astype(np.float32)
    z_old = signal * (x @ w_old) + noise
    z_new = signal * (x @ w_new) + noise

    latent = (1.0 - alpha) * z_old + alpha * z_new
    all_labels = _labels(latent, spec["fraud_rate"])
    y = all_labels[history:]

    return {
        "dataset": dataset,
        "regime": regime,
        "seed": seed,
        "features": x[history:],
        "all_features": x,
        "all_labels": all_labels,
        "history_features": x[:history],
        "history_labels": all_labels[:history],
        "first_change": onset - C.GRADUAL_WINDOW // 2 if regime == "gradual" else onset,
        "labels": y,
        "n": n,
        "onset": onset,
        "eval_start": C.eval_start(dataset),
        "n_features": d,
        "n_drifting": int(drifting.size),
        "signal": float(signal),
        "fraud_rate": float(y.mean()),
        "fraud_rate_pre": float(y[:onset].mean()),
        "fraud_rate_post": float(y[onset - (C.GRADUAL_WINDOW // 2 if regime == "gradual" else 0):].mean()),
        "n_frauds_post": int(y[onset:].sum()),
    }


# ---------------------------------------------------------------------------
# stable-segment difficulty calibration
# ---------------------------------------------------------------------------

def _stable_auprc(dataset: str, signal: float, seed: int = 10007) -> float:
    """Fit on 42,000 synthetic stable rows and measure average precision on the next 18,000."""
    from sklearn.metrics import average_precision_score

    from .classifier import FixedClassifier

    spec = C.DATASETS[dataset]
    rng = np.random.default_rng(stream_seed(dataset, "abrupt", seed))
    n, d = 60_000, spec["features"]
    x = _correlated_normal(rng, n, d, spec["feature_correlation"])
    w = _boundary(rng, d)
    latent = signal * (x @ w) + rng.normal(size=n)
    y = _labels(latent, spec["fraud_rate"])

    split = int(n * 0.7)
    model = FixedClassifier().fit(x[:split], y[:split])
    return float(average_precision_score(y[split:], model.scores(x[split:])))


def calibrate_signal(dataset: str, tolerance: float = 0.01, iterations: int = 16) -> float:
    """Search signal strengths by bisection and cache the closest observed AUPRC.

    Finite-sample model performance may be nonmonotonic. The cache records the
    measured value and whether the requested tolerance was reached.
    """
    cache = read_entries(C.CALIBRATION_JSON)
    entry = cache.get(dataset)
    if (entry and entry.get("version") == C.VERSION and entry.get("tolerance") == tolerance
            and entry.get("stable_auprc_target") == C.DATASETS[dataset]["stable_auprc"]):
        return float(entry["signal"])

    target = C.DATASETS[dataset]["stable_auprc"]
    low, high = 0.2, 40.0
    best = low
    best_error = float("inf")
    measured = None
    for _ in range(iterations):
        mid = 0.5 * (low + high)
        score = _stable_auprc(dataset, mid)
        error = abs(score - target)
        if error < best_error:
            best, best_error, measured = mid, error, score
        if abs(score - target) <= tolerance:
            break
        if score < target:
            low = mid
        else:
            high = mid

    entry = {
        "version": C.VERSION,
        "signal": float(best),
        "calibration_seed": 10007,
        "within_tolerance": bool(best_error <= tolerance),
        "stable_auprc_target": target,
        "stable_auprc_measured": float(measured),
        "tolerance": tolerance,
    }
    save_entry(C.CALIBRATION_JSON, dataset, entry)
    return float(best)
