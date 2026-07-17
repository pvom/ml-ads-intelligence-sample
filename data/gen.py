"""DATA-1 — deterministic synthetic ad-campaign generator. No real/scraped data.

Produces data/campaigns.csv: one row per campaign-day, time-ordered, with plausible
features and a FORWARD-LOOKING binary label.

Why forward-looking: the label for a campaign is whether the market is favourable over
the NEXT `HORIZON` days (`label = 1` if the cumulative market signal over [t+1, t+H] is
positive, tilted by the campaign's own features). Consecutive campaigns therefore have
**overlapping label windows** — their outcomes share future days. That serial overlap is
exactly the leakage a purged/embargoed backtest is designed to remove, and it's what
makes a naive random k-fold look better than it really is.

The features carry a genuine (noisy) signal about the future via short-term momentum of a
persistent market process, so the task is learnable — but only if you don't cheat on the
evaluation.

Run: python data/gen.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 20260717
N_DAYS = 420
CAMPAIGNS_PER_DAY = 6
HORIZON = 5  # label looks 5 days forward -> label windows overlap -> purge/embargo needed
CHANNELS = ["search", "social", "display", "video"]

rng = np.random.default_rng(SEED)


def generate() -> pd.DataFrame:
    # persistent daily market signal (AR(1)); past momentum weakly predicts the future
    mret = np.zeros(N_DAYS)
    for t in range(1, N_DAYS):
        mret[t] = 0.86 * mret[t - 1] + rng.normal(0, 1.0)

    # forward cumulative signal over the horizon (the thing the label is built from)
    fwd = np.array([mret[t + 1 : t + 1 + HORIZON].sum() for t in range(N_DAYS)])

    rows = []
    for day in range(N_DAYS - HORIZON):  # drop last H days (no full forward window)
        # observable momentum: mean of the last 3 days (past only) + noise
        past = mret[max(0, day - 5) : day]
        momentum = float(past.mean()) if len(past) else 0.0
        for _ in range(CAMPAIGNS_PER_DAY):
            channel = CHANNELS[rng.integers(len(CHANNELS))]
            impressions = int(rng.lognormal(9.5, 0.6))
            ctr = float(np.clip(rng.beta(2, 60) + 0.005, 0.001, 0.2))
            cpc = float(np.clip(rng.gamma(2.0, 0.25), 0.05, 5.0))
            audience = int(rng.lognormal(11, 0.5))
            creative = float(np.clip(rng.normal(0.5, 0.18), 0, 1))
            spend = round(impressions * ctr * cpc, 2)

            ch_bonus = {"search": 0.4, "social": 0.15, "display": -0.25, "video": 0.1}[channel]
            # label logit: mostly the FORWARD market signal (overlapping across rows),
            # plus a stable, small campaign-feature effect, plus noise.
            logit = (
                0.9 * fwd[day]
                + 0.8 * creative
                + ch_bonus
                - 0.4 * (cpc - 1.0)
                + rng.normal(0, 0.6)
            )
            label = int(logit > 0)
            rows.append(
                dict(
                    day=day,
                    channel=channel,
                    impressions=impressions,
                    ctr=round(ctr, 5),
                    cpc=round(cpc, 3),
                    audience=audience,
                    creative_score=round(creative, 3),
                    spend=spend,
                    momentum=round(momentum, 4),
                    label=label,
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate()
    out = Path(__file__).resolve().parent / "campaigns.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} campaign-days -> {out}")
    print(f"Base positive rate: {df['label'].mean():.3f} · days: {df['day'].nunique()} · horizon overlap: 5d")
