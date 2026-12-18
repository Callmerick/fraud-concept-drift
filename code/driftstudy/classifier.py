"""The fixed gradient-boosted classifier of Section 3.2.

One architecture and one hyper-parameter set is reused for every dataset, regime and detector,
so that no detector can gain an advantage by reshaping the scoring function. The wrapper adds
two things the protocol needs: a guard for label windows that contain no fraud at all, and a
deterministic single-threaded configuration so that repeated runs are identical.
"""

from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier

from . import config as C


class FixedClassifier:
    """LightGBM with the frozen configuration of ``config.CLASSIFIER``."""

    def __init__(self, overrides: dict | None = None):
        params = dict(C.CLASSIFIER["params"])
        if overrides:
            params.update(overrides)
        self.params = params
        self.model: LGBMClassifier | None = None
        self.constant: float | None = None

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "FixedClassifier":
        labels = np.asarray(labels).astype(int)
        if labels.sum() == 0 or labels.sum() == labels.size:
            # a window with a single class carries no information: predict that class
            self.constant = float(labels.mean())
            self.model = None
            return self
        self.constant = None
        self.model = LGBMClassifier(**self.params)
        self.model.fit(features, labels)
        return self

    def scores(self, features: np.ndarray) -> np.ndarray:
        if features.shape[0] == 0:
            return np.empty(0, dtype=float)
        if self.model is None:
            return np.full(features.shape[0], self.constant or 0.0, dtype=float)
        return self.model.booster_.predict(features, num_threads=1).astype(float)

    def labels(self, features: np.ndarray, threshold: float) -> np.ndarray:
        return (self.scores(features) >= threshold).astype(np.int8)
