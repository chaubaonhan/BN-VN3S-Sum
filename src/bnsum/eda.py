"""Corpus characterisation used for Table 1 / Figure 2 (E1)."""
from __future__ import annotations

import multiprocessing as mp
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .stats import describe, lead_oracle_stats, pair_stats

PAIR_COLS = ["article_syllables", "summary_syllables", "article_sents", "summary_sents", "compression",
             "coverage", "density", "novel_1gram", "novel_2gram", "novel_3gram", "novel_4gram", "title_summary_r1"]


def _pair_chunk(rows: List[tuple]) -> List[Dict]:
    return [pair_stats(a, s, t) for a, s, t in rows]


def _lo_chunk(rows: List[tuple]) -> List[Dict]:
    return [lead_oracle_stats(a, s) for a, s in rows]


def _parallel(fn, rows, n_jobs: int, chunk: int = 2000):
    chunks = [rows[i : i + chunk] for i in range(0, len(rows), chunk)]
    if n_jobs > 1 and len(chunks) > 1:
        with mp.Pool(n_jobs) as p:
            parts = p.map(fn, chunks)
    else:
        parts = [fn(c) for c in chunks]
    return [r for p in parts for r in p]


def per_pair_stats(df: pd.DataFrame, n_jobs: int = 1) -> pd.DataFrame:
    rows = list(zip(df["article"], df["summary"], df["title"].fillna("")))
    st = pd.DataFrame(_parallel(_pair_chunk, rows, n_jobs), index=df.index)
    return st


def lead_oracle_sample(df: pd.DataFrame, n: int, seed: int = 0, n_jobs: int = 1) -> pd.DataFrame:
    s = df.sample(n=min(n, len(df)), random_state=seed)
    return pd.DataFrame(_parallel(_lo_chunk, list(zip(s["article"], s["summary"])), n_jobs, chunk=500), index=s.index)


def summarize_corpus(df: pd.DataFrame, st: pd.DataFrame, lo: Optional[pd.DataFrame] = None) -> Dict:
    out: Dict = {"n_pairs": int(len(df))}
    out["split_counts"] = {k: int(v) for k, v in df["split"].value_counts().items()}
    for c in PAIR_COLS:
        if c in st:
            out[c] = describe(st[c].values)
    if lo is not None and len(lo):
        out["lead_oracle"] = {c: describe(lo[c].values) for c in lo.columns}
        out["lead_oracle"]["oracle_first_sentence_share"] = float((lo["oracle_first_pos"] == 0).mean())
    return out


def by_group(df: pd.DataFrame, st: pd.DataFrame, col: str, cols=("article_syllables", "summary_syllables",
             "compression", "coverage", "density", "novel_2gram")) -> pd.DataFrame:
    g = pd.concat([df[[col]], st[list(cols)]], axis=1).groupby(col, dropna=False)
    t = g.agg(["mean", "median"])
    t.columns = [f"{a}_{b}" for a, b in t.columns]
    t.insert(0, "n", g.size())
    return t.reset_index()
