from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
from sklearn.linear_model import Ridge

class GlobalHumorPrior:
    """Population-level starting reward learned from humour annotations."""

    def __init__(self, alpha=10.0):
        self.model = Ridge(
            alpha=float(alpha),
            fit_intercept=True,
        )
        self.excluded_indices = []

    def fit(
        self,
        X,
        humour_intensity,
        exclude_indices=None,
    ):
        X_fit = np.asarray(
            X,
            dtype=float,
        ).copy()
        self.excluded_indices = sorted(
            set(int(i) for i in (exclude_indices or []))
        )
        if self.excluded_indices:
            X_fit[:, self.excluded_indices] = 0.0

        self.model.fit(
            X_fit,
            np.asarray(
                humour_intensity,
                dtype=float,
            ),
        )
        return self

    def score(self, X):
        X_score = np.asarray(
            X,
            dtype=float,
        ).copy()
        if self.excluded_indices:
            X_score[:, self.excluded_indices] = 0.0
        return self.model.predict(X_score)

    @property
    def weights(self):
        return np.asarray(
            self.model.coef_,
            dtype=float,
        )

    def save(self, path):
        Path(path).parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        joblib.dump(self, path)

    @classmethod
    def load(cls, path):
        return joblib.load(path)
