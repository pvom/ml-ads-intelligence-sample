"""Dependency-light tests (no pytest needed): python test/test_backtest.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.gen import generate
from src.features import build_features
from src.model import LogisticRegression, roc_auc
from src.backtest import walk_forward_folds, backtest, naive_kfold_auc

passed = 0


def check(name, cond):
    global passed
    assert cond, f"FAILED: {name}"
    passed += 1
    print(f"  ✓ {name}")


# roc_auc sanity
y = np.array([0, 0, 1, 1])
check("roc_auc perfect ranking = 1.0", roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0)
check("roc_auc inverted ranking = 0.0", roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0)
check("roc_auc degenerate = 0.5", roc_auc(np.array([1, 1, 1]), np.array([0.1, 0.2, 0.3])) == 0.5)

# model learns a separable toy problem
rng = np.random.default_rng(0)
Xp = np.vstack([rng.normal(2, 0.5, (100, 2)), rng.normal(-2, 0.5, (100, 2))])
yp = np.array([1] * 100 + [0] * 100)
m = LogisticRegression().fit(Xp, yp)
check("model AUC on separable data > 0.95", roc_auc(yp, m.predict_proba(Xp)) > 0.95)

# walk-forward folds never let a test day appear in its own training set
df = generate()
X, ys, days = build_features(df)
for tr, te, span in walk_forward_folds(days, n_folds=5, embargo_days=3):
    train_days = set(days[tr].tolist())
    test_days = set(days[te].tolist())
    check(f"no overlap train/test for fold ending {span[1]}", train_days.isdisjoint(test_days))
    check(f"all train days precede test block {span[0]}", max(train_days) < min(test_days))

# embargo actually removes days right before the test block
tr_no, _, span = next(iter(walk_forward_folds(days, n_folds=5, embargo_days=0)))
tr_emb, _, _ = next(iter(walk_forward_folds(days, n_folds=5, embargo_days=3)))
check("embargo shrinks the training set", len(tr_emb) < len(tr_no))

# the honest backtest is (almost always) not higher than the leaky one
res = backtest(X, ys, days)
leaky = naive_kfold_auc(X, ys)
check("honest mean AUC beats random (0.5)", res["mean_auc"] > 0.5)
check("leaky k-fold >= honest walk-forward (leakage inflates)", leaky >= res["mean_auc"] - 0.02)

print(f"\n{passed} passed")
