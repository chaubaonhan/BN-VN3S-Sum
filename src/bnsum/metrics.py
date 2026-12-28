"""Evaluation metrics for Vietnamese summarisation.

ROUGE
-----
The widely used ``rouge_score`` package tokenises with ``[a-z0-9]+`` by
default, which silently deletes every Vietnamese syllable carrying a
diacritic. All scores in this project are therefore computed with our own
syllable tokeniser (:func:`bnsum.text.syllables`): lower-cased, punctuation
removed, no stemming, numbers kept as single tokens. ROUGE-N/L F1 follow
Lin (2004); ROUGE-Lsum uses sentence-level union-LCS. run_benchmark.py
cross-checks these numbers against ``rouge_score`` run with the same
tokeniser.

Faithfulness proxies
--------------------
There is no validated factual-consistency metric for Vietnamese. We report
three *proxies* and validate them against human faithfulness judgements in
the annotation study (Section 4 of the paper):
  * novel-number rate  -- numbers in the summary absent from the source;
  * novel-entity rate  -- capitalised name spans absent from the source;
  * NLI support score  -- SummaC-ZS style max-over-source-sentences
    entailment minus contradiction, averaged over summary sentences, using a
    multilingual NLI model (callable injected by the caller).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .text import iter_ngrams, split_sentences, syllables


# ---------------------------------------------------------------------------
# ROUGE
# ---------------------------------------------------------------------------
def _prf(overlap: float, n_hyp: int, n_ref: int) -> Tuple[float, float, float]:
    p = overlap / n_hyp if n_hyp else 0.0
    r = overlap / n_ref if n_ref else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def rouge_n(hyp: Sequence[str], ref: Sequence[str], n: int) -> Tuple[float, float, float]:
    h, r = Counter(iter_ngrams(list(hyp), n)), Counter(iter_ngrams(list(ref), n))
    return _prf(sum((h & r).values()), sum(h.values()), sum(r.values()))


def lcs_len(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(hyp: Sequence[str], ref: Sequence[str]) -> Tuple[float, float, float]:
    return _prf(lcs_len(hyp, ref), len(hyp), len(ref))


def _lcs_table_hits(r: Sequence[str], c: Sequence[str]) -> set:
    """Indices of r that belong to one LCS of (r, c)."""
    m, n = len(r), len(c)
    t = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m):
        for j in range(n):
            t[i + 1][j + 1] = t[i][j] + 1 if r[i] == c[j] else max(t[i][j + 1], t[i + 1][j])
    hits, i, j = set(), m, n
    while i > 0 and j > 0:
        if r[i - 1] == c[j - 1]:
            hits.add(i - 1)
            i, j = i - 1, j - 1
        elif t[i - 1][j] >= t[i][j - 1]:
            i -= 1
        else:
            j -= 1
    return hits


def rouge_lsum(hyp_sents: List[List[str]], ref_sents: List[List[str]]) -> Tuple[float, float, float]:
    """Summary-level ROUGE-L (union LCS), with clipped token counts as in
    rouge_score's implementation."""
    h_cnt = Counter(t for s in hyp_sents for t in s)
    r_cnt = Counter(t for s in ref_sents for t in s)
    n_h, n_r = sum(h_cnt.values()), sum(r_cnt.values())
    hits = 0
    for rs in ref_sents:
        union = set()
        for hs in hyp_sents:
            union |= _lcs_table_hits(rs, hs)
        for i in sorted(union):
            tok = rs[i]
            if h_cnt[tok] > 0 and r_cnt[tok] > 0:
                hits += 1
                h_cnt[tok] -= 1
                r_cnt[tok] -= 1
    return _prf(hits, n_h, n_r)


def rouge_scores(hyp: str, ref: str) -> Dict[str, float]:
    """F1 of ROUGE-1/2/L/Lsum on Vietnamese syllables (x100)."""
    h, r = syllables(hyp), syllables(ref)
    hs = [syllables(s) for s in split_sentences(hyp)] or [h]
    rs = [syllables(s) for s in split_sentences(ref)] or [r]
    return {
        "rouge1": 100 * rouge_n(h, r, 1)[2],
        "rouge2": 100 * rouge_n(h, r, 2)[2],
        "rougeL": 100 * rouge_l(h, r)[2],
        "rougeLsum": 100 * rouge_lsum(hs, rs)[2],
    }


def corpus_rouge(hyps: Sequence[str], refs: Sequence[str]) -> Dict[str, np.ndarray]:
    """Per-document scores (arrays) -- aggregate with mean / bootstrap."""
    rows = [rouge_scores(h, r) for h, r in zip(hyps, refs)]
    return {k: np.array([x[k] for x in rows]) for k in ("rouge1", "rouge2", "rougeL", "rougeLsum")}


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def bootstrap_ci(x: np.ndarray, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> Tuple[float, float, float]:
    rng = np.random.RandomState(seed)
    x = np.asarray(x, dtype=float)
    idx = rng.randint(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 0) -> Dict[str, float]:
    """Koehn (2004)-style paired bootstrap on per-document scores.

    Returns the observed mean difference (a-b), its 95% CI and a two-sided
    p-value estimated as 2*min(P(diff<=0), P(diff>=0)).
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(d), size=(n_boot, len(d)))
    bd = d[idx].mean(axis=1)
    p = 2 * min((bd <= 0).mean(), (bd >= 0).mean())
    return {
        "diff": float(d.mean()),
        "ci_low": float(np.percentile(bd, 2.5)),
        "ci_high": float(np.percentile(bd, 97.5)),
        "p_value": float(min(1.0, p)),
    }


def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values (same order as input)."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj.tolist()


# ---------------------------------------------------------------------------
# Faithfulness proxies
# ---------------------------------------------------------------------------
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")


def _norm_num(s: str) -> str:
    """Vietnamese convention: '.' groups thousands, ',' marks decimals.
    "4.500" -> "4500", "2,2" -> "2.2", "9.0" (not a thousands group) -> "9.0"."""
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", s):
        s = s.replace(".", "")
    s = s.replace(",", ".")
    ip, _, fp = s.partition(".")
    ip = ip.lstrip("0") or "0"
    return ip + ("." + fp if fp else "")


def numbers(s: str) -> set:
    return {_norm_num(x) for x in _NUM_RE.findall(s)}


def novel_numbers(summary: str, source: str) -> set:
    return numbers(summary) - numbers(source)


def entity_spans(s: str) -> set:
    """Heuristic proper-name spans: >=2 consecutive capitalised syllables, or a
    single capitalised syllable that is not sentence-initial."""
    spans = set()
    for sent in split_sentences(s):
        toks = sent.split()
        i = 0
        while i < len(toks):
            t = toks[i].strip("\"“”'‘’(),.:;!?")
            if t[:1].isupper() and t[:1].isalpha():
                j = i
                parts = []
                while j < len(toks):
                    tj = toks[j].strip("\"“”'‘’(),.:;!?")
                    if tj[:1].isupper() and tj[:1].isalpha():
                        parts.append(tj)
                        j += 1
                        if toks[j - 1][-1:] in ",.;:!?)\"”":
                            break
                    else:
                        break
                if len(parts) >= 2 or (i > 0 and parts):
                    spans.add(" ".join(parts).lower())
                i = max(j, i + 1)
            else:
                i += 1
    return spans


def novel_entities(summary: str, source: str) -> set:
    src = " ".join(syllables(source))
    return {e for e in entity_spans(summary) if " ".join(syllables(e)) not in src}


def nli_support(
    summary: str,
    source: str,
    nli_fn: Callable[[List[str], List[str]], np.ndarray],
    max_source_sents: int = 60,
) -> float:
    """SummaC-ZS style score in [-1, 1].

    ``nli_fn(premises, hypotheses)`` must return an array of shape (k, 3)
    with probabilities ordered (entailment, neutral, contradiction).
    """
    hyp_sents = split_sentences(summary) or [summary]
    src_sents = split_sentences(source)[:max_source_sents] or [source]
    scores = []
    for h in hyp_sents:
        probs = np.asarray(nli_fn(src_sents, [h] * len(src_sents)))
        scores.append(float((probs[:, 0] - probs[:, 2]).max()))
    return float(np.mean(scores))


def faithfulness_proxies(summary: str, source: str) -> Dict[str, float]:
    nn = novel_numbers(summary, source)
    ne = novel_entities(summary, source)
    n_num = len(numbers(summary))
    n_ent = len(entity_spans(summary))
    return {
        "has_novel_number": float(len(nn) > 0),
        "novel_number_frac": len(nn) / n_num if n_num else 0.0,
        "has_novel_entity": float(len(ne) > 0),
        "novel_entity_frac": len(ne) / n_ent if n_ent else 0.0,
    }


# ---------------------------------------------------------------------------
# Inter-annotator agreement
# ---------------------------------------------------------------------------
def krippendorff_alpha(data: Sequence[Sequence[Optional[float]]], level: str = "nominal") -> float:
    """Krippendorff's alpha. ``data`` is coders x units, ``None``/NaN = missing.

    Levels: nominal, ordinal, interval, ratio. Implementation follows
    Krippendorff (2011), "Computing Krippendorff's alpha-reliability".
    """
    arr = [[None if (v is None or (isinstance(v, float) and math.isnan(v))) else v for v in row] for row in data]
    n_units = len(arr[0])
    units = []
    for u in range(n_units):
        vals = [row[u] for row in arr if row[u] is not None]
        if len(vals) >= 2:
            units.append(vals)
    values = sorted({v for vals in units for v in vals})
    vi = {v: i for i, v in enumerate(values)}
    k = len(values)
    o = np.zeros((k, k))
    for vals in units:
        m = len(vals)
        c = Counter(vals)
        for a, ca in c.items():
            for b, cb in c.items():
                o[vi[a], vi[b]] += ca * (cb - (1 if a == b else 0)) / (m - 1)
    n_c = o.sum(axis=1)
    n = n_c.sum()
    if n <= 1:
        return float("nan")

    def delta(i: int, j: int) -> float:
        a, b = values[i], values[j]
        if level == "nominal":
            return 0.0 if i == j else 1.0
        if level == "interval":
            return float(a - b) ** 2
        if level == "ratio":
            return ((a - b) / (a + b)) ** 2 if (a + b) else 0.0
        if level == "ordinal":
            lo, hi = min(i, j), max(i, j)
            s = n_c[lo : hi + 1].sum() - (n_c[lo] + n_c[hi]) / 2.0
            return s ** 2
        raise ValueError(level)

    d = np.array([[delta(i, j) for j in range(k)] for i in range(k)])
    d_o = (o * d).sum() / n
    d_e = (np.outer(n_c, n_c) * d).sum() / (n * (n - 1))
    return float(1.0 - d_o / d_e) if d_e > 0 else 1.0


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    a, b = list(a), list(b)
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in labels) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0
