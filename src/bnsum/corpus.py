"""Corpus-level steps of the BN-VN3S-Sum construction pipeline.

    raw shards --clean_shard--> cleaned records (+drop_reason)
               --mark_boilerplate--> template sapos removed
               --deduplicate--> exact / near duplicates removed
               --event_groups--> grouping used for leakage-aware splits
               --split.make_splits--> train / validation / test / test_temporal
"""
from __future__ import annotations

import multiprocessing as mp
from functools import partial
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .clean import FUNNEL_ORDER, FilterConfig, clean_record
from .dedup import MinHasher, exact_key, near_dup_clusters, pick_representatives


def _clean_chunk(records: List[Dict], cfg: FilterConfig) -> List[Dict]:
    return [clean_record(r, cfg) for r in records]


def clean_shard(df_raw: pd.DataFrame, cfg: FilterConfig, n_jobs: int = 1, chunk: int = 2000) -> pd.DataFrame:
    recs = df_raw.to_dict("records")
    chunks = [recs[i : i + chunk] for i in range(0, len(recs), chunk)]
    if n_jobs > 1:
        with mp.Pool(n_jobs) as pool:
            parts = pool.map(partial(_clean_chunk, cfg=cfg), chunks)
    else:
        parts = [_clean_chunk(c, cfg) for c in chunks]
    return pd.DataFrame([r for p in parts for r in p])


def mark_boilerplate(df: pd.DataFrame, min_count: int = 5) -> pd.Series:
    """Flag summaries that occur verbatim in >= min_count *different-titled*
    kept articles (template sapos such as recurring column intros)."""
    keep = df["drop_reason"].isna()
    key = df.loc[keep, "summary"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    n_titles = df.loc[keep].assign(k=key).groupby("k")["title"].nunique()
    bad = set(n_titles[n_titles >= min_count].index)
    flag = pd.Series(False, index=df.index)
    flag.loc[keep] = key.isin(bad).values
    return flag


def _sig_chunk(texts: List[str], hasher: MinHasher) -> np.ndarray:
    return hasher.signatures(texts)


def signatures(texts: List[str], hasher: MinHasher, n_jobs: int = 1, chunk: int = 5000) -> np.ndarray:
    chunks = [texts[i : i + chunk] for i in range(0, len(texts), chunk)]
    if n_jobs > 1:
        with mp.Pool(n_jobs) as pool:
            parts = pool.map(partial(_sig_chunk, hasher=hasher), chunks)
    else:
        parts = [_sig_chunk(c, hasher) for c in chunks]
    parts = [p for p in parts if len(p)]
    return np.concatenate(parts) if parts else np.zeros((0, hasher.num_perm), np.uint32)


def deduplicate(
    df: pd.DataFrame,
    threshold: float = 0.8,
    num_perm: int = 128,
    bands: int = 16,
    rows: int = 8,
    n_jobs: int = 1,
) -> Dict:
    """Exact then near-duplicate removal among currently kept records.

    Representative = earliest publication date, then longest article.
    Returns dict with 'reason' (Series of new drop reasons), 'cluster'
    (near-dup cluster id per kept row), and the signatures (for re-use).
    """
    keep_idx = df.index[df["drop_reason"].isna()]
    sub = df.loc[keep_idx]
    reason = pd.Series(None, index=df.index, dtype=object)

    # stable ordering key: (date or far future, -length)
    date_key = pd.to_datetime(sub["date"]).fillna(pd.Timestamp("2100-01-01")).values.astype("int64")
    order_key = list(zip(date_key, -sub["article_syllables"].values))

    ek = sub["article"].map(exact_key)
    codes = pd.factorize(ek)[0]
    rep = pick_representatives(codes, order_key)
    reason.loc[keep_idx[~rep]] = "exact_duplicate"

    idx2 = keep_idx[rep]
    texts = df.loc[idx2, "article"].tolist()
    sigs = signatures(texts, MinHasher(num_perm=num_perm), n_jobs=n_jobs)
    clus = near_dup_clusters(sigs, threshold=threshold, bands=bands, rows=rows)
    ok2 = [order_key[i] for i in np.where(rep)[0]]
    rep2 = pick_representatives(clus, ok2)
    reason.loc[idx2[~rep2]] = "near_duplicate"
    cluster = pd.Series(clus, index=idx2)
    # cross-source duplicate statistic
    srcs = df.loc[idx2, "source"].values
    multi = pd.DataFrame({"c": clus, "s": srcs}).groupby("c")["s"].nunique()
    return {
        "reason": reason,
        "cluster": cluster,
        "n_exact": int((~rep).sum()),
        "n_near": int((~rep2).sum()),
        "n_cross_source_clusters": int((multi > 1).sum()),
    }


def event_groups(
    df: pd.DataFrame, threshold: float = 0.5, num_perm: int = 64, bands: int = 16, rows: int = 4, n_jobs: int = 1
) -> pd.Series:
    """Approximate same-story groups from title+summary similarity.

    Used only to keep related reports on the same side of a split; never to
    remove data.
    """
    texts = (df["title"].fillna("") + " . " + df["summary"].fillna("")).tolist()
    sigs = signatures(texts, MinHasher(num_perm=num_perm, shingle=3, max_tokens=200), n_jobs=n_jobs)
    clus = near_dup_clusters(sigs, threshold=threshold, bands=bands, rows=rows)
    return pd.Series(clus, index=df.index)


def funnel(df: pd.DataFrame, n_raw: Optional[int] = None) -> pd.DataFrame:
    """Rows: filtering step; columns: removed and remaining counts."""
    n = n_raw if n_raw is not None else len(df)
    rows = [{"step": "raw records", "removed": 0, "remaining": n}]
    remaining = n
    counts = df["drop_reason"].value_counts()
    for r in FUNNEL_ORDER:
        c = int(counts.get(r, 0))
        remaining -= c
        rows.append({"step": r, "removed": c, "remaining": remaining})
    return pd.DataFrame(rows)


def overlap_flags(sig_ref: np.ndarray, sig_query: np.ndarray, threshold: float = 0.8, bands: int = 16,
                  rows: int = 8) -> np.ndarray:
    """For each query row: does a near-duplicate exist among the reference rows?
    Used for train-test overlap within a corpus and contamination across corpora."""
    from collections import defaultdict

    from .dedup import est_jaccard

    n_ref = sig_ref.shape[0]
    allsig = np.concatenate([sig_ref, sig_query])
    flag = np.zeros(sig_query.shape[0], dtype=bool)
    for b in range(bands):
        buckets = defaultdict(lambda: ([], []))
        block = np.ascontiguousarray(allsig[:, b * rows : (b + 1) * rows])
        for i in range(block.shape[0]):
            buckets[block[i].tobytes()][0 if i < n_ref else 1].append(i)
        for refs, qs in buckets.values():
            if not refs or not qs:
                continue
            for q in qs:
                if flag[q - n_ref]:
                    continue
                for r in refs[:200]:
                    if est_jaccard(allsig, r, q) >= threshold:
                        flag[q - n_ref] = True
                        break
    return flag
