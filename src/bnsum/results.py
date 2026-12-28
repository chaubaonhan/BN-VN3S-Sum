"""Aggregate per-document scores into the paper's result tables (E3-E7).

Expected layout (written by run_benchmark.py)::

    runs/<preset>/<system>__<train>/scores_<test>.parquet

with one row per test document and columns
``id, rouge1, rouge2, rougeL, rougeLsum, bertscore_f1, has_novel_number,
has_novel_entity, pred_syllables, pred_novel_2gram`` (+ ``nli_support`` on a
subset, NaN elsewhere) and metadata columns ``source, year, article_syllables``.
"""
from __future__ import annotations

import glob
import os
import re
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .metrics import bootstrap_ci, holm_bonferroni, paired_bootstrap

METRICS = ["rouge1", "rouge2", "rougeL", "bertscore_f1", "has_novel_number", "has_novel_entity", "nli_support",
           "pred_syllables", "pred_novel_2gram"]
_RX = re.compile(r"(?P<system>[^/]+?)__(?P<train>[^/]+)/scores_(?P<test>.+)\.(?:parquet|csv)$")


def load_scores(run_root: str) -> pd.DataFrame:
    frames = []
    paths = glob.glob(os.path.join(run_root, "*", "scores_*.parquet")) + glob.glob(os.path.join(run_root, "*", "scores_*.csv"))
    for p in paths:
        m = _RX.search(p.replace(os.sep, "/"))
        if not m:
            continue
        df = pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p)
        df["system"], df["train"], df["test"] = m["system"], m["train"], m["test"]
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def summary_table(scores: pd.DataFrame, metrics: Sequence[str] = METRICS, n_boot: int = 1000) -> pd.DataFrame:
    rows = []
    for (sys_, tr, te), g in scores.groupby(["system", "train", "test"]):
        r = {"system": sys_, "train": tr, "test": te, "n": len(g)}
        for m in metrics:
            if m not in g or g[m].notna().sum() == 0:
                continue
            v = g[m].dropna().values.astype(float)
            mean, lo, hi = bootstrap_ci(v, n_boot=n_boot)
            scale = 100.0 if m.startswith("has_") or m == "bertscore_f1" else 1.0
            r[m], r[m + "_lo"], r[m + "_hi"] = mean * scale, lo * scale, hi * scale
            r[m + "_n"] = len(v)
        rows.append(r)
    return pd.DataFrame(rows)


def significance_vs_best(scores: pd.DataFrame, test: str, train: str, metric: str = "rouge2",
                         systems: Optional[Sequence[str]] = None, n_boot: int = 1000) -> pd.DataFrame:
    """Paired bootstrap of every system against the best one on the same
    documents; Holm-adjusted p-values."""
    sub = scores[(scores["test"] == test) & (scores["train"] == train)]
    if systems:
        sub = sub[sub["system"].isin(systems)]
    piv = sub.pivot_table(index="id", columns="system", values=metric)
    piv = piv.dropna()
    best = piv.mean().idxmax()
    rows, ps = [], []
    for s in piv.columns:
        if s == best:
            continue
        r = paired_bootstrap(piv[best].values, piv[s].values, n_boot=n_boot)
        rows.append({"best": best, "system": s, **r})
        ps.append(r["p_value"])
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm_bonferroni(ps)
    return out


def cross_matrix(table: pd.DataFrame, system: str, metric: str = "rouge2", order: Sequence[str] = ()) -> pd.DataFrame:
    t = table[table["system"] == system].pivot_table(index="train", columns="test", values=metric)
    if order:
        t = t.reindex(index=[o for o in order if o in t.index], columns=[o for o in order if o in t.columns])
    return t


def relative_drop(matrix: pd.DataFrame) -> pd.DataFrame:
    """(in-domain - cross) / in-domain per test column, in %."""
    out = matrix.copy() * np.nan
    for te in matrix.columns:
        if te in matrix.index:
            ref = matrix.loc[te, te]
            out[te] = 100.0 * (ref - matrix[te]) / ref
    return out


def bucketize(scores: pd.DataFrame, col: str, q: int = 3, labels: Optional[List[str]] = None) -> pd.Series:
    return pd.qcut(scores[col].rank(method="first"), q=q, labels=labels or [f"Q{i + 1}" for i in range(q)])


def robustness(scores: pd.DataFrame, by: str, metric: str = "rouge2") -> pd.DataFrame:
    g = scores.groupby(["system", by], observed=True)[metric]
    t = g.agg(["mean", "count"]).reset_index()
    return t.pivot_table(index="system", columns=by, values="mean")
