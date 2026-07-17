"""Dependency-light ML: logistic regression (numpy) + ROC-AUC. No sklearn.

Kept intentionally simple: the point of this repo is the *evaluation methodology*
(purged/embargoed backtest), not squeezing the last AUC point out of a fancy model.
"""
from __future__ import annotations

import numpy as np


def _standardize(X: np.ndarray, mean=None, std=None):
    if mean is None:
        mean = X.mean(axis=0)
        std = X.std(axis=0) + 1e-9
    return (X - mean) / std, mean, std


class LogisticRegression:
    def __init__(self, lr: float = 0.1, epochs: int = 300, l2: float = 1e-3, seed: int = 0):
        self.lr, self.epochs, self.l2, self.seed = lr, epochs, l2, seed
        self.w = None
        self.b = 0.0
        self._mean = self._std = None

    @staticmethod
    def _sigmoid(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))

    def fit(self, X: np.ndarray, y: np.ndarray):
        Xs, self._mean, self._std = _standardize(X)
        n, d = Xs.shape
        rng = np.random.default_rng(self.seed)
        self.w = rng.normal(0, 0.01, d)
        self.b = 0.0
        for _ in range(self.epochs):
            p = self._sigmoid(Xs @ self.w + self.b)
            g = p - y
            gw = Xs.T @ g / n + self.l2 * self.w
            gb = g.mean()
            self.w -= self.lr * gw
            self.b -= self.lr * gb
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs, _, _ = _standardize(X, self._mean, self._std)
        return self._sigmoid(Xs @ self.w + self.b)


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based AUC (Mann–Whitney U). Handles ties. Returns 0.5 if degenerate."""
    y_true = np.asarray(y_true)
    pos = y_true == 1
    neg = ~pos
    n_pos, n_neg = pos.sum(), neg.sum()
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    auc = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)
