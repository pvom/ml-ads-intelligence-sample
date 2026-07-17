"""Feature engineering for the ad-campaign profitability model."""
from __future__ import annotations

import numpy as np
import pandas as pd

CHANNELS = ["search", "social", "display", "video"]


def build_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (X, y, day_index). `day` is kept separate to drive the time-aware split.

    Note: we deliberately do NOT use `roas` as a feature (it defines the label).
    """
    df = df.sort_values("day").reset_index(drop=True)
    feats = pd.DataFrame(
        {
            "momentum": df["momentum"],  # past-only signal about the forward window
            "ctr": df["ctr"],
            "cpc": df["cpc"],
            "log_impressions": np.log1p(df["impressions"]),
            "log_audience": np.log1p(df["audience"]),
            "creative_score": df["creative_score"],
            "log_spend": np.log1p(df["spend"]),
        }
    )
    # one-hot the channel
    for ch in CHANNELS:
        feats[f"ch_{ch}"] = (df["channel"] == ch).astype(float)

    X = feats.to_numpy(dtype=float)
    y = df["label"].to_numpy(dtype=float)
    day = df["day"].to_numpy(dtype=int)
    return X, y, day
