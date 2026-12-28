"""Load the three corpora into one schema.

Common schema (one row per article-summary pair)::

    id, dataset, split, title, article, summary, source, date, year, label, url

External benchmarks (VietNews, XL-Sum vi) keep their *official* splits so
results remain comparable with prior work; we only apply the same
normalisation (desegmentation, NFC, tone canonicalisation). Our quality
filters are run on them in *audit* mode (flags, no removal).
"""
from __future__ import annotations

import json
import os
import tarfile
from typing import Dict, Iterator, Optional

import pandas as pd

from . import text as T
from .clean import FilterConfig, decide, unigram_support
from .dedup import exact_key

COLUMNS = ["id", "dataset", "split", "title", "article", "summary", "source", "date", "year", "label", "url"]


def normalize_external(title: str, article: str, summary: str, tone: bool = True) -> Dict[str, str]:
    seg = T.looks_word_segmented(article)
    f = (lambda s: T.desegment(s)) if seg else (lambda s: s)
    return {
        "title": T.basic_normalize(f(title or ""), tone),
        "article": T.basic_normalize(f(article or ""), tone),
        "summary": T.basic_normalize(f(summary or ""), tone),
        "was_segmented": seg,
    }


def audit_flags(row: Dict, cfg: FilterConfig) -> Optional[str]:
    """Apply the BN-VN3S-Sum quality rules to an external pair (audit only)."""
    a, s, t = T.syllables(row["article"]), T.syllables(row["summary"]), T.syllables(row["title"])
    r = {
        "article": row["article"],
        "summary": row["summary"],
        "title": row["title"],
        "vi_ratio": T.vi_diacritic_ratio(row["article"][:5000]),
        "article_syllables": len(a),
        "summary_syllables": len(s),
        "summary_eq_title": bool(t) and t == s,
        "summary_support": unigram_support(s, a),
    }
    return decide(r, cfg)


def load_vietnews(parquet_dir_or_repo: str, tone: bool = True) -> pd.DataFrame:
    """VietNews-Abs-Sum (ithieund/VietNews-Abs-Sum): guid,title,abstract,article."""
    from datasets import load_dataset  # imported lazily (optional dependency)

    ds = load_dataset(parquet_dir_or_repo)
    frames = []
    for split in ds:
        df = ds[split].to_pandas()
        norm = [normalize_external(t, a, s, tone) for t, a, s in zip(df["title"], df["article"], df["abstract"])]
        nd = pd.DataFrame(norm)
        nd["id"] = "vietnews-" + split + "-" + df["guid"].astype(str)
        nd["dataset"] = "VietNews"
        nd["split"] = split
        nd["source"] = "VietNews"  # per-outlet source is not provided in this release
        nd["date"] = None
        nd["year"] = None
        nd["label"] = None
        nd["url"] = None
        frames.append(nd)
    return pd.concat(frames, ignore_index=True)


def iter_xlsum_tar(tar_path: str, lang: str = "vietnamese") -> Iterator[Dict]:
    with tarfile.open(tar_path, "r:bz2") as tf:
        for m in tf.getmembers():
            name = os.path.basename(m.name)
            for split, suffix in (("train", "_train.jsonl"), ("validation", "_val.jsonl"), ("test", "_test.jsonl")):
                if name == f"{lang}{suffix}":
                    fh = tf.extractfile(m)
                    for line in fh:
                        d = json.loads(line)
                        d["split"] = split
                        yield d


def load_xlsum_vi(tar_path: str, tone: bool = True) -> pd.DataFrame:
    rows = []
    for d in iter_xlsum_tar(tar_path):
        n = normalize_external(d["title"], d["text"], d["summary"], tone)
        n.update(id="xlsum-" + d["id"], dataset="XL-Sum-vi", split=d["split"], source="BBC Vietnamese",
                 date=None, year=None, label=None, url=d.get("url"))
        rows.append(n)
    return pd.DataFrame(rows)


def _audit_chunk(rows, cfg):
    return [audit_flags(r, cfg) for r in rows]


def audit_frame(df: pd.DataFrame, cfg: FilterConfig, n_jobs: int = 1, chunk: int = 2000) -> pd.Series:
    """Audit-mode quality flags for an external corpus (no rows removed)."""
    import multiprocessing as mp
    from functools import partial

    rows = df[["title", "article", "summary"]].to_dict("records")
    chunks = [rows[i : i + chunk] for i in range(0, len(rows), chunk)]
    if n_jobs > 1:
        with mp.Pool(n_jobs) as p:
            parts = p.map(partial(_audit_chunk, cfg=cfg), chunks)
    else:
        parts = [_audit_chunk(c, cfg) for c in chunks]
    return pd.Series([r for p in parts for r in p], index=df.index)


EXTERNAL_VERSION = 2   # v2: exact duplicates removed within each official split


def prepare_externals(data_dir: str, cfg: FilterConfig, n_jobs: int = 1, force: bool = False) -> Dict[str, pd.DataFrame]:
    """Build (or reuse) the normalised VietNews and XL-Sum (vi) splits on Drive.

    Safe to call from two sessions at once: files are written to a temporary
    name and atomically renamed, and a ``_DONE.json`` marker is written last.
    """
    from huggingface_hub import hf_hub_download

    out: Dict[str, pd.DataFrame] = {}
    for name in ("vietnews", "xlsum_vi"):
        d = os.path.join(data_dir, name)
        os.makedirs(d, exist_ok=True)
        done = os.path.join(d, "_DONE.json")
        if os.path.exists(done) and not force and json.load(open(done)).get("version") == EXTERNAL_VERSION:
            out[name] = pd.concat([pd.read_parquet(os.path.join(d, f"{s}.parquet")) for s in ("train", "validation", "test")],
                                  ignore_index=True)
            continue
        if name == "vietnews":
            df = load_vietnews("ithieund/VietNews-Abs-Sum")
        else:
            df = load_xlsum_vi(hf_hub_download("csebuetnlp/xlsum", "data/vietnamese_XLSum_v2.0.tar.bz2", repo_type="dataset"))
        # exact duplicates inside a split (the HF copy of VietNews repeats articles): keep one copy
        n_before = df["split"].value_counts().to_dict()
        key = df["article"].map(exact_key)
        df = df[~pd.DataFrame({"s": df["split"], "k": key}).duplicated()].reset_index(drop=True)
        n_after = df["split"].value_counts().to_dict()
        df["audit_reason"] = audit_frame(df, cfg, n_jobs=n_jobs)
        for s in ("train", "validation", "test"):
            tmp = os.path.join(d, f".{s}.tmp.parquet")
            df[df["split"] == s].reset_index(drop=True).to_parquet(tmp, index=False)
            os.replace(tmp, os.path.join(d, f"{s}.parquet"))
        with open(done, "w") as f:
            json.dump({"version": EXTERNAL_VERSION, "n_before_dedup": {k: int(v) for k, v in n_before.items()},
                       "n_after_dedup": {k: int(v) for k, v in n_after.items()}}, f)
        out[name] = df
    return out
