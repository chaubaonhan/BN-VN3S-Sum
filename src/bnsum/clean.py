"""Record-level cleaning and quality filtering with explicit reason codes.

The output of :func:`clean_record` is a flat dict that keeps (i) the cleaned
fields, (ii) per-step counters (what was changed), and (iii) the first failing
filter (``drop_reason``) or ``None`` if the pair is kept. Keeping counters and
reasons per record lets the paper report an exact filtering funnel instead of
a single "after cleaning" number.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Dict, Optional

from . import text as T


@dataclass
class FilterConfig:
    min_article_syllables: int = 80
    min_summary_syllables: int = 10
    max_summary_syllables: int = 150
    min_compression: float = 2.0          # article_len / summary_len
    min_vi_diacritic_ratio: float = 0.10  # letters carrying Vietnamese diacritics
    min_summary_support: float = 0.30     # share of summary syllables found in article
    title_overlap_max: float = 0.95       # summary == title (after normalisation)
    canonical_tone: bool = True

    def to_dict(self) -> Dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Dates: three outlet-specific formats are present in the raw data, e.g.
#   VnExpress : "Thứ tư, 29/3/2023, 08:37 (GMT+7)"
#   Dân Trí   : "Thứ ba, 06/02/2024 - 05:30"
#   VietNamNet: "Thứ Ba, 15/04/2025 - 15:08"
# ---------------------------------------------------------------------------
_DATE_RE = re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4})")


def parse_date(raw: Optional[str]) -> Optional[date]:
    if not raw:
        return None
    m = _DATE_RE.search(str(raw))
    if not m:
        return None
    d, mo, y = (int(x) for x in m.groups())
    try:
        return date(y, mo, d)
    except ValueError:
        return None


def unigram_support(summary_toks, article_toks) -> float:
    if not summary_toks:
        return 0.0
    a = set(article_toks)
    return sum(t in a for t in summary_toks) / len(summary_toks)


def clean_record(rec: Dict, cfg: FilterConfig, source_key: str = "source") -> Dict:
    """Clean one BN-VN3S raw record and decide whether to keep it."""
    tone = cfg.canonical_tone
    raw_text = rec.get("text") or ""
    raw_sapo = rec.get("description") or ""
    title = T.basic_normalize(rec.get("title"), tone)
    author = T.basic_normalize(rec.get("author"), False)

    out = {
        "url": rec.get("url"),
        "source": rec.get(source_key),
        "label": rec.get("label"),
        "date_raw": rec.get("date"),
        "raw_id": rec.get("__index_level_0__"),
    }
    d = parse_date(rec.get("date"))
    out["date"] = d.isoformat() if d else None
    out["year"] = d.year if d else None

    # tone-variant statistics are computed on the *un-canonicalised* text
    pre_text = T.normalize_whitespace(T.nfc(raw_text))
    pre_sapo = T.normalize_whitespace(T.nfc(raw_sapo))
    out["tone_variants_per_1k"] = (
        1000.0 * T.count_tone_variants(pre_text) / max(1, T.n_syllables(pre_text))
    )
    out["glued_caps_per_1k"] = T.glued_capital_rate(pre_text)

    sapo, out["had_source_prefix"] = T.strip_source_prefix(pre_sapo)
    body, out["had_author_tail"] = T.strip_author_tail(pre_text, author)
    body, out["n_captions_removed"] = T.remove_captions(body)
    body, out["n_dup_sentences_removed"] = T.dedupe_sentences(body)
    if tone:
        sapo, body = T.canonical_tone(sapo), T.canonical_tone(body)
    body, out["had_leading_sapo"] = T.strip_leading_sapo(body, sapo)
    out["sapo_in_body"] = T.sapo_in_body(body, sapo)

    out.update(title=title, summary=sapo, article=body)

    a_toks, s_toks = T.syllables(body), T.syllables(sapo)
    out["article_syllables"] = len(a_toks)
    out["summary_syllables"] = len(s_toks)
    out["summary_support"] = unigram_support(s_toks, a_toks)
    out["vi_ratio"] = T.vi_diacritic_ratio(body[:5000])
    t_toks = T.syllables(title)
    out["summary_eq_title"] = bool(t_toks) and t_toks == s_toks
    out["summary_starts_with_title"] = bool(t_toks) and s_toks[: len(t_toks)] == t_toks

    out["drop_reason"] = decide(out, cfg)
    return out


def decide(r: Dict, cfg: FilterConfig) -> Optional[str]:
    """First failing quality rule, in a fixed order (the funnel order)."""
    if not r["article"] or not r["summary"] or not r["title"]:
        return "missing_field"
    if r["vi_ratio"] < cfg.min_vi_diacritic_ratio:
        return "non_vietnamese"
    if r["article_syllables"] < cfg.min_article_syllables:
        return "short_article"
    if r["summary_syllables"] < cfg.min_summary_syllables:
        return "short_summary"
    if r["summary_syllables"] > cfg.max_summary_syllables:
        return "long_summary"
    if r["article_syllables"] / max(1, r["summary_syllables"]) < cfg.min_compression:
        return "low_compression"
    if r["summary_eq_title"]:
        return "summary_equals_title"
    if r["summary_support"] < cfg.min_summary_support:
        return "low_support"
    return None


FUNNEL_ORDER = [
    "missing_field",
    "non_vietnamese",
    "short_article",
    "short_summary",
    "long_summary",
    "low_compression",
    "summary_equals_title",
    "low_support",
    "boilerplate_summary",   # assigned at corpus level (see corpus.py)
    "exact_duplicate",       # assigned at corpus level
    "near_duplicate",        # assigned at corpus level
]
