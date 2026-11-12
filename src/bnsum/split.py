"""Leakage-aware data splits.

Two complementary splits are produced:

1. ``temporal``  -- every article published after a cut-off date is held out
   as an out-of-time test pool (never used for training). This tests temporal
   robustness and removes same-event leakage at the boundary.
2. ``random``    -- the remaining (pre-cut-off) articles are split into
   train / validation / test by *groups* (event clusters approximated by
   near-duplicate titles), stratified by source, so that two reports of the
   same story never straddle train and test.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


def auto_cutoff(dates: pd.Series, quantile: float = 0.95) -> str:
    """First day of the month containing the given date quantile."""
    d = pd.to_datetime(dates.dropna()).sort_values()
    q = d.iloc[int(quantile * (len(d) - 1))]
    return pd.Timestamp(year=q.year, month=q.month, day=1).date().isoformat()


def grouped_stratified_split(
    df: pd.DataFrame,
    group_col: str,
    strata_col: str,
    val_size: int,
    test_size: int,
    seed: int = 42,
) -> pd.Series:
    """Assign 'train'/'validation'/'test' by whole groups.

    Target sizes are allocated to strata proportionally to stratum size; groups
    are visited in a seeded random order and added to test, then validation,
    until each stratum quota is met.
    """
    rng = np.random.RandomState(seed)
    split = pd.Series("train", index=df.index, dtype=object)
    sizes = df[strata_col].value_counts()
    total = sizes.sum()
    for stratum, n_s in sizes.items():
        q_test = int(round(test_size * n_s / total))
        q_val = int(round(val_size * n_s / total))
        sub = df[df[strata_col] == stratum]
        groups = sub.groupby(group_col).size()
        order = groups.index.values.copy()
        rng.shuffle(order)
        n_t = n_v = 0
        for g in order:
            g_n = groups[g]
            if n_t < q_test:
                split[sub.index[sub[group_col] == g]] = "test"
                n_t += g_n
            elif n_v < q_val:
                split[sub.index[sub[group_col] == g]] = "validation"
                n_v += g_n
            else:
                break
    return split


def fast_grouped_stratified_split(
    df: pd.DataFrame, group_col: str, strata_col: str, val_size: int, test_size: int, seed: int = 42
) -> pd.Series:
    """Vectorised equivalent of :func:`grouped_stratified_split` for ~1M rows."""
    rng = np.random.RandomState(seed)
    out = np.array(["train"] * len(df), dtype=object)
    sizes = df[strata_col].value_counts()
    total = sizes.sum()
    pos = pd.Series(np.arange(len(df)), index=df.index)
    for stratum, n_s in sizes.items():
        q_test = int(round(test_size * n_s / total))
        q_val = int(round(val_size * n_s / total))
        mask = (df[strata_col] == stratum).values
        g = df.loc[mask, group_col]
        gsize = g.value_counts()
        order = gsize.index.values.copy()
        rng.shuffle(order)
        cum = np.cumsum(gsize.loc[order].values)
        test_groups = set(order[: np.searchsorted(cum, q_test, side="left") + 1]) if q_test > 0 else set()
        rest_cum = cum - (cum[len(test_groups) - 1] if test_groups else 0)
        start = len(test_groups)
        val_groups = (
            set(order[start : start + np.searchsorted(rest_cum[start:], q_val, side="left") + 1]) if q_val > 0 else set()
        )
        idx = pos[df.index[mask]].values
        gv = g.values
        out[idx[np.isin(gv, list(test_groups))]] = "test"
        out[idx[np.isin(gv, list(val_groups))]] = "validation"
    return pd.Series(out, index=df.index)


def make_splits(
    df: pd.DataFrame,
    date_col: str = "date",
    group_col: str = "event_group",
    strata_col: str = "source",
    cutoff: Optional[str] = "auto",
    val_size: int = 10000,
    test_size: int = 10000,
    temporal_test_size: Optional[int] = 10000,
    seed: int = 42,
) -> Dict:
    """Return dict(split=Series, cutoff=str, notes=...)."""
    split = pd.Series("train", index=df.index, dtype=object)
    if cutoff == "auto":
        cutoff = auto_cutoff(df[date_col])
    dates = pd.to_datetime(df[date_col])
    late = dates >= pd.Timestamp(cutoff) if cutoff else pd.Series(False, index=df.index)
    no_date = dates.isna()
    # undated articles cannot be placed in time: kept out of the temporal pool
    split[late] = "temporal_pool"
    split[no_date] = "train"
    early = ~late
    sub = fast_grouped_stratified_split(df[early], group_col, strata_col, val_size, test_size, seed)
    split[sub.index] = sub
    # groups that straddle the cut-off: move their early members out of eval
    late_groups = set(df.loc[late, group_col])
    straddle = early & df[group_col].isin(late_groups) & split.isin(["validation", "test"])
    split[straddle] = "train"
    if temporal_test_size:
        pool = df.index[split == "temporal_pool"]
        rng = np.random.RandomState(seed)
        n = min(temporal_test_size, len(pool))
        chosen = rng.choice(pool, size=n, replace=False) if n else []
        split[chosen] = "test_temporal"
        split[(split == "temporal_pool")] = "temporal_unused"
    else:
        split[split == "temporal_pool"] = "test_temporal"
    # training must not contain members of event groups used in temporal test
    tt_groups = set(df.loc[split == "test_temporal", group_col])
    leak = (split == "train") & df[group_col].isin(tt_groups)
    split[leak] = "excluded_leak"
    return {"split": split, "cutoff": cutoff, "n_straddle_moved": int(straddle.sum()), "n_excluded_leak": int(leak.sum())}
