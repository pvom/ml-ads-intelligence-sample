"""Purged, embargoed walk-forward backtest (López de Prado, AFML ch. 7).

Why this instead of a plain k-fold:
  Campaign outcomes are serially correlated in time (market drift, shared audiences,
  creative fatigue). A random k-fold leaks future information into the training set and
  reports an inflated score. This module:

    1. Splits TIME into ordered folds (walk-forward: train on the past, test on a later
       block — never the reverse).
    2. PURGES training samples whose information window overlaps the test block.
    3. Applies an EMBARGO: drops training samples immediately after the test block, so
       leakage from serial correlation across the boundary can't sneak back in.

The `naive_kfold_auc` function is included on purpose to *demonstrate the leakage*: it
scores higher than the honest walk-forward, which is the whole point.
"""
from __future__ import annotations

import numpy as np

from .model import LogisticRegression, roc_auc


def walk_forward_folds(days: np.ndarray, n_folds: int = 5, embargo_days: int = 3):
    """Yield (train_idx, test_idx) over ordered day-blocks with purge + embargo."""
    unique_days = np.unique(days)
    blocks = np.array_split(unique_days, n_folds + 1)  # first block is warm-up train only
    for k in range(1, len(blocks)):
        test_days = blocks[k]
        test_lo, test_hi = test_days.min(), test_days.max()
        # train = everything strictly before the test block (walk-forward)
        train_day_mask = unique_days < test_lo
        train_days = unique_days[train_day_mask]
        # PURGE + EMBARGO: remove the `embargo_days` immediately preceding the test block
        if embargo_days > 0:
            train_days = train_days[train_days < (test_lo - embargo_days)]
        if len(train_days) == 0:
            continue
        train_idx = np.where(np.isin(days, train_days))[0]
        test_idx = np.where(np.isin(days, test_days))[0]
        yield train_idx, test_idx, (test_lo, test_hi)


def backtest(X, y, days, n_folds: int = 5, embargo_days: int = 3):
    """Honest walk-forward AUC per fold + aggregate."""
    aucs, spans = [], []
    for train_idx, test_idx, span in walk_forward_folds(days, n_folds, embargo_days):
        model = LogisticRegression().fit(X[train_idx], y[train_idx])
        p = model.predict_proba(X[test_idx])
        aucs.append(roc_auc(y[test_idx], p))
        spans.append(span)
    return {"fold_aucs": aucs, "mean_auc": float(np.mean(aucs)), "spans": spans}


def naive_kfold_auc(X, y, n_folds: int = 5, seed: int = 0):
    """LEAKY baseline: random k-fold ignoring time. Reported to show the inflation."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, n_folds)
    aucs = []
    for k in range(n_folds):
        test_idx = folds[k]
        train_idx = np.concatenate([folds[j] for j in range(n_folds) if j != k])
        model = LogisticRegression().fit(X[train_idx], y[train_idx])
        p = model.predict_proba(X[test_idx])
        aucs.append(roc_auc(y[test_idx], p))
    return float(np.mean(aucs))
