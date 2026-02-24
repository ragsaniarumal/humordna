from __future__ import annotations

import numpy as np

def sigmoid(x):
    x = np.clip(x, -30, 30)
    return 1.0 / (1.0 + np.exp(-x))

class PersonalizedPreferenceModel:
    """Linear pairwise reward model regularized toward a global prior."""

    def __init__(
        self,
        prior_weights,
        learning_rate=0.08,
        prior_strength=0.04,
        steps_per_feedback=8,
    ):
        self.prior = np.asarray(prior_weights, dtype=float).copy()
        self.w = self.prior.copy()
        self.learning_rate = float(learning_rate)
        self.prior_strength = float(prior_strength)
        self.steps_per_feedback = int(steps_per_feedback)
        self.feedback_count = 0

    def reward(self, X):
        return np.asarray(X) @ self.w

    def preference_probability(self, x_a, x_b):
        diff = np.asarray(x_a) - np.asarray(x_b)
        return float(sigmoid(diff @ self.w))

    def update(self, x_a, x_b, preferred="a"):
        diff = np.asarray(x_a, dtype=float) - np.asarray(x_b, dtype=float)
        y = 1.0 if preferred == "a" else 0.0
        for _ in range(self.steps_per_feedback):
            p = sigmoid(diff @ self.w)
            grad = (
                (p - y) * diff
                + 2.0 * self.prior_strength * (self.w - self.prior)
            )
            self.w -= self.learning_rate * grad
        self.feedback_count += 1
        return self

    def rank(self, X):
        return np.argsort(-self.reward(X), kind="stable")
