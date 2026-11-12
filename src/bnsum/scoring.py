"""Scoring of prediction files, split into a CPU part and a GPU part.

CPU part (ROUGE, length, novel bigrams, number/name proxies, metadata) is
embarrassingly parallel and runs in a background process with all CPU cores
while the GPU trains the next model:

    python -m bnsum.scoring --preds RUN/preds_bn.jsonl --split DATA/bn_vn3s_sum/test.parquet

It writes ``cpuscore_<test>.parquet`` next to the predictions. The GPU part
(BERTScore, NLI support) is added later and the final per-document table is
written as ``scores_<test>.parquet`` (the file the analysis notebook reads).
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
from typing import Callable, List, Optional, Sequence

import numpy as np
import pandas as pd

from .metrics import faithfulness_proxies, rouge_scores
from .stats import novel_ngram_pct
from .text import syllables

META_COLS = ("source", "source_name", "year", "label")


def _cpu_chunk(rows: List[tuple]) -> List[dict]:
    out = []
    for hyp, ref, art in rows:
        hyp = hyp or ""
        r = rouge_scores(hyp, ref)
        h_s, a_s = syllables(hyp), syllables(art)
        out.append({**r, **faithfulness_proxies(hyp, art), "pred_syllables": len(h_s),
                    "pred_novel_2gram": novel_ngram_pct(h_s, a_s, 2), "article_syllables": len(a_s)})
    return out


def cpu_path(preds_path: str) -> str:
    return preds_path.replace("preds_", "cpuscore_").replace(".jsonl", ".parquet")


def final_path(preds_path: str) -> str:
    return preds_path.replace("preds_", "scores_").replace(".jsonl", ".parquet")


def _atomic_parquet(df: pd.DataFrame, path: str) -> None:
    tmp = os.path.join(os.path.dirname(path), "." + os.path.basename(path) + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def load_articles(split_path: str, ids: Sequence[str]) -> pd.DataFrame:
    cols = ["id", "article"] + list(META_COLS)
    d = pd.read_parquet(split_path)
    d = d[[c for c in cols if c in d.columns]].drop_duplicates("id").set_index("id")
    return d.loc[list(ids)]


def score_cpu(preds_path: str, split_path: str, n_jobs: Optional[int] = None, chunk: int = 250) -> str:
    out = cpu_path(preds_path)
    if os.path.exists(out):
        return out
    p = pd.read_json(preds_path, lines=True)
    m = load_articles(split_path, p.id)
    rows = list(zip(p.prediction.fillna("").tolist(), p.reference.tolist(), m.article.tolist()))
    chunks = [rows[i : i + chunk] for i in range(0, len(rows), chunk)]
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 2)
    if n_jobs > 1 and len(chunks) > 1:
        with mp.get_context("spawn").Pool(n_jobs) as pool:
            parts = pool.map(_cpu_chunk, chunks)
    else:
        parts = [_cpu_chunk(c) for c in chunks]
    sc = pd.DataFrame([r for part in parts for r in part])
    sc.insert(0, "id", p.id.values)
    for c in META_COLS:
        if c in m.columns:
            sc[c] = m[c].values
    _atomic_parquet(sc, out)
    return out


def score_gpu(preds_path: str, split_path: str, bertscore_fn: Callable[[List[str], List[str]], np.ndarray],
              nli_fn: Optional[Callable] = None, nli_n: int = 500, seed: int = 0) -> str:
    """Add BERTScore (all documents) and NLI support (random subset) to the
    CPU scores and write the final ``scores_<test>.parquet``."""
    from .metrics import nli_support

    out = final_path(preds_path)
    if os.path.exists(out):
        return out
    cp = cpu_path(preds_path)
    if not os.path.exists(cp):
        score_cpu(preds_path, split_path)
    sc = pd.read_parquet(cp)
    p = pd.read_json(preds_path, lines=True)
    assert (sc.id.values == p.id.values).all()
    hyp = p.prediction.fillna("").tolist()
    sc["bertscore_f1"] = bertscore_fn(hyp, p.reference.tolist())
    sc["nli_support"] = np.nan
    if nli_fn is not None and nli_n:
        art = load_articles(split_path, p.id).article.tolist()
        sub = np.random.RandomState(seed).choice(len(p), size=min(nli_n, len(p)), replace=False)
        sc.loc[sub, "nli_support"] = [nli_support(hyp[i], art[i], nli_fn) for i in sub]
    _atomic_parquet(sc, out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--split", nargs="+", required=True, help="one split parquet per preds file")
    ap.add_argument("--jobs", type=int, default=0)
    a = ap.parse_args()
    for pr, sp in zip(a.preds, a.split):
        try:
            print("cpu-scored", score_cpu(pr, sp, n_jobs=a.jobs or None), flush=True)
        except Exception as e:  # keep going; the GPU scoring step recomputes missing files
            print("cpu-score failed", pr, repr(e)[:200], flush=True)


if __name__ == "__main__":
    main()
