"""SIMULATED drift. The dataset has no timestamps, so real production drift cannot be measured.

Each function takes a clean batch of customers and returns a modified copy. Labels stay
unchanged, so these are covariate-shift simulations only (P(X) moves, the true
relationship P(y|X) does not). Results must never be presented as real production drift.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def no_drift(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    return df.copy()


def mild_drift(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = df.copy()
    out["Age"] = (out["Age"] + 3).clip(upper=100)
    out["Balance"] = out["Balance"] * 1.10
    return out


def strong_drift(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Older customers, bigger balances, more Germans, fewer active members."""
    out = df.copy()
    out["Age"] = (out["Age"] + 10).clip(upper=100)
    out["Balance"] = out["Balance"] * 1.30
    germans = out[out["Geography"] == "Germany"]
    others = out[out["Geography"] != "Germany"]
    n = len(out)
    take_g = rng.choice(germans.index, size=int(n * 0.50), replace=True)
    take_o = rng.choice(others.index, size=n - len(take_g), replace=True)
    out = out.loc[np.concatenate([take_g, take_o])].reset_index(drop=True)
    flip = rng.random(len(out)) < 0.30
    out.loc[flip, "IsActiveMember"] = 0
    return out


def schema_break(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Upstream data problems: nulls, an unseen country, an impossible age."""
    out = df.copy().reset_index(drop=True)
    out.loc[out.sample(frac=0.05, random_state=1).index, "Balance"] = np.nan
    out.loc[out.sample(frac=0.10, random_state=2).index, "Geography"] = "Italy"
    out.loc[out.sample(n=5, random_state=3).index, "Age"] = 250
    return out


SCENARIOS = {
    "no_drift": no_drift,
    "mild_drift": mild_drift,
    "strong_drift": strong_drift,
    "schema_break": schema_break,
}
