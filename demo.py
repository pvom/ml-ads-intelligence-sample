"""End-to-end demo: generate synthetic campaigns, run the honest purged/embargoed
walk-forward backtest, contrast it with the leaky random k-fold, and write a plot.

Run: python demo.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless, no display needed
import matplotlib.pyplot as plt

from data.gen import generate
from src.features import build_features
from src.backtest import backtest, naive_kfold_auc

ROOT = Path(__file__).resolve().parent


def main() -> None:
    df = generate()
    X, y, days = build_features(df)

    honest = backtest(X, y, days, n_folds=5, embargo_days=5)
    leaky = naive_kfold_auc(X, y, n_folds=5)

    print(f"Dataset: {len(y)} campaign-days · base rate {y.mean():.3f}")
    print("\nHonest walk-forward (purged + embargoed) AUC per fold:")
    for i, (auc, span) in enumerate(zip(honest["fold_aucs"], honest["spans"]), 1):
        print(f"  fold {i}: days {span[0]:>3}–{span[1]:<3}  AUC {auc:.3f}")
    print(f"  mean AUC: {honest['mean_auc']:.3f}")
    print(f"\nLeaky random k-fold AUC (ignores time): {leaky:.3f}")
    inflation = leaky - honest["mean_auc"]
    print(f"Leakage inflation: {inflation:+.3f}  <-- the reason to backtest properly")

    # --- plot ---
    fig, ax = plt.subplots(figsize=(7, 4))
    folds = list(range(1, len(honest["fold_aucs"]) + 1))
    ax.plot(folds, honest["fold_aucs"], "o-", label="honest walk-forward", color="#2f81f7")
    ax.axhline(honest["mean_auc"], ls="--", color="#2f81f7", alpha=0.5, label=f"honest mean {honest['mean_auc']:.3f}")
    ax.axhline(leaky, ls="--", color="#f0883e", label=f"leaky k-fold {leaky:.3f}")
    ax.axhline(0.5, ls=":", color="gray", alpha=0.6, label="random (0.5)")
    ax.set_xlabel("walk-forward fold (time →)")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Ad-profitability model: honest vs leaky evaluation")
    ax.set_ylim(0.45, 1.0)
    ax.set_xticks(folds)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = ROOT / "backtest.png"
    fig.savefig(out, dpi=120)
    print(f"\nPlot -> {out}")


if __name__ == "__main__":
    main()
