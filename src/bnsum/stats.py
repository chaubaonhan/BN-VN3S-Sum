"""Corpus characterisation (EDA) metrics computed identically for all corpora.

Definitions
-----------
* compression      = |article| / |summary| in syllables.
* novel n-grams    = % of summary n-grams (n = 1..4) absent from the article.
* coverage/density = extractive-fragment statistics of Grusky et al. (2018):
                     coverage = sum|f| / |S|, density = sum|f|^2 / |S|,
                     where f are greedy longest shared fragments.
* lead overlap     = ROUGE of the first k article sentences vs. the summary.
* oracle           = greedy sentence selection maximising R1+R2 F1 (upper
                     bound of sentence extraction), and the positions of the
                     selected sentences (lead bias).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence

import numpy as np

from .metrics import rouge_n, rouge_scores
from .text import iter_ngrams, split_sentences, syllables


def fragments(summary: Sequence[str], article: Sequence[str]) -> List[int]:
    """Lengths of greedy extractive fragments (Grusky et al., 2018)."""
    pos = defaultdict(list)
    for j, t in enumerate(article):
        pos[t].append(j)
    out, i, S, A = [], 0, summary, article
    while i < len(S):
        best = 0
        for j in pos.get(S[i], ()):
            k = 0
            while i + k < len(S) and j + k < len(A) and S[i + k] == A[j + k]:
                k += 1
            if k > best:
                best = k
        if best > 0:
            out.append(best)
            i += best
        else:
            i += 1
    return out


def coverage_density(summary: Sequence[str], article: Sequence[str]) -> Dict[str, float]:
    f = fragments(summary, article)
    n = max(1, len(summary))
    return {"coverage": sum(f) / n, "density": sum(x * x for x in f) / n}


def novel_ngram_pct(summary: Sequence[str], article: Sequence[str], n: int) -> float:
    s = list(iter_ngrams(list(summary), n))
    if not s:
        return float("nan")
    a = set(iter_ngrams(list(article), n))
    return 100.0 * sum(g not in a for g in s) / len(s)


def lead_k(article: str, k: int) -> str:
    return " ".join(split_sentences(article)[:k])


def greedy_oracle(article: str, summary: str, max_sents: int = 5) -> Dict:
    sents = split_sentences(article)
    toks = [syllables(s) for s in sents]
    ref = syllables(summary)
    chosen: List[int] = []
    best = 0.0
    cur: List[str] = []
    while len(chosen) < max_sents:
        cand = None
        for i, t in enumerate(toks):
            if i in chosen:
                continue
            h = cur + t
            sc = rouge_n(h, ref, 1)[2] + rouge_n(h, ref, 2)[2]
            if sc > best + 1e-9:
                best, cand = sc, i
        if cand is None:
            break
        chosen.append(cand)
        cur = [x for i in sorted(chosen) for x in toks[i]]
    text = " ".join(sents[i] for i in sorted(chosen))
    return {"oracle": text, "positions": sorted(chosen), "n_sents": len(sents)}


def pair_stats(article: str, summary: str, title: str = "") -> Dict[str, float]:
    a, s = syllables(article), syllables(summary)
    cd = coverage_density(s, a)
    out = {
        "article_syllables": len(a),
        "summary_syllables": len(s),
        "article_sents": len(split_sentences(article)),
        "summary_sents": len(split_sentences(summary)),
        "compression": len(a) / max(1, len(s)),
        "coverage": cd["coverage"],
        "density": cd["density"],
    }
    for n in (1, 2, 3, 4):
        out[f"novel_{n}gram"] = novel_ngram_pct(s, a, n)
    if title:
        t = syllables(title)
        out["title_summary_r1"] = 100 * rouge_n(t, s, 1)[2]
    return out


def lead_oracle_stats(article: str, summary: str, ks=(1, 2, 3)) -> Dict[str, float]:
    out = {}
    for k in ks:
        r = rouge_scores(lead_k(article, k), summary)
        out.update({f"lead{k}_{m}": v for m, v in r.items() if m in ("rouge1", "rouge2", "rougeL")})
    o = greedy_oracle(article, summary)
    r = rouge_scores(o["oracle"], summary)
    out.update({f"oracle_{m}": v for m, v in r.items() if m in ("rouge1", "rouge2", "rougeL")})
    pos = o["positions"]
    n = max(1, o["n_sents"])
    out["oracle_first_pos"] = pos[0] if pos else np.nan
    out["oracle_mean_relpos"] = float(np.mean([p / n for p in pos])) if pos else np.nan
    out["oracle_n_sents"] = len(pos)
    return out


def describe(values: Sequence[float]) -> Dict[str, float]:
    v = np.asarray([x for x in values if x == x], dtype=float)  # drop NaN
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
        "median": float(np.median(v)),
        "p05": float(np.percentile(v, 5)),
        "p95": float(np.percentile(v, 95)),
    }
