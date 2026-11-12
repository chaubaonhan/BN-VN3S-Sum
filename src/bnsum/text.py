"""Vietnamese text normalisation, cleaning and tokenisation utilities.

Every function here is deterministic and dependency-free (stdlib only) so that
the exact same transformations are applied to all three corpora
(BN-VN3S-Sum, VietNews, XL-Sum Vietnamese) and can be unit-tested offline.

Design notes
------------
* Unicode is normalised to NFC first. Vietnamese text scraped from the web can
  mix pre-composed and decomposed diacritics, which silently breaks exact
  matching (ROUGE, de-duplication, sapo-in-body checks).
* Tone-mark placement differs between outlets ("hoà" vs "hòa", "thuỷ" vs
  "thủy"). We canonicalise the open diphthongs oa/oe/uy to the classic
  placement (tone on the first vowel) so that ROUGE does not penalise a
  system for an orthographic convention of a different outlet. This matters in
  the cross-dataset experiments.
* Tokenisation for evaluation is syllable-level (Vietnamese writes one syllable
  per space-separated token). Word-segmented corpora (underscore-joined,
  e.g. VietNews) are converted back to syllables first.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Basic normalisation
# ---------------------------------------------------------------------------
_ZERO_WIDTH = re.compile(r"[​‌‍⁠﻿]")
_WS = re.compile(r"\s+")
_TONE_MARKS = {"̀", "́", "̃", "̉", "̣"}  # grave acute tilde hook dot-below
_OTHER_VI_MARKS = {"̂", "̆", "̛"}  # circumflex breve horn

VI_DIACRITIC_LETTERS = set(
    "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
)


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def normalize_whitespace(s: str) -> str:
    s = s.replace("\xa0", " ")
    s = _ZERO_WIDTH.sub("", s)
    return _WS.sub(" ", s).strip()


def _canon_tone_word(word: str) -> str:
    """Move the tone mark of word-final oa/oe/uy onto the first vowel."""
    d = unicodedata.normalize("NFD", word)
    # split into base letters each followed by its combining marks
    clusters: List[List[str]] = []
    for ch in d:
        if unicodedata.combining(ch) and clusters:
            clusters[-1].append(ch)
        else:
            clusters.append([ch])
    if len(clusters) < 2:
        return word
    bases = "".join(c[0] for c in clusters).lower()
    if not (bases.endswith("oa") or bases.endswith("oe") or bases.endswith("uy")):
        return word
    # "qua"/"quy"/"quý": u belongs to the onset "qu" -> not a diphthong
    if len(bases) >= 3 and bases[-3] == "q":
        return word
    v1, v2 = clusters[-2], clusters[-1]
    if any(m in _OTHER_VI_MARKS for m in v1[1:] + v2[1:]):
        return word
    tone2 = [m for m in v2[1:] if m in _TONE_MARKS]
    if not tone2:
        return word
    v2[:] = [v2[0]] + [m for m in v2[1:] if m not in _TONE_MARKS]
    v1[:] = [v1[0]] + [m for m in v1[1:] if m not in _TONE_MARKS] + tone2
    return unicodedata.normalize("NFC", "".join("".join(c) for c in clusters))


_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def canonical_tone(s: str) -> str:
    """Canonicalise tone placement ("hoà"->"hòa", "thuỷ"->"thủy", "quý" kept)."""
    return _WORD_RE.sub(lambda m: _canon_tone_word(m.group(0)), s)


def count_tone_variants(s: str) -> int:
    """Number of syllables whose tone placement would be changed."""
    return sum(1 for m in _WORD_RE.finditer(s) if _canon_tone_word(m.group(0)) != m.group(0))


def basic_normalize(s: Optional[str], tone: bool = True) -> str:
    if s is None:
        return ""
    s = normalize_whitespace(nfc(str(s)))
    return canonical_tone(s) if tone else s


# ---------------------------------------------------------------------------
# Word-segmented corpora (VietNews) -> plain syllables
# ---------------------------------------------------------------------------
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?…%)\]}])")
_SPACE_AFTER_OPEN = re.compile(r"([(\[{])\s+")


def desegment(s: str) -> str:
    """Undo underscore word segmentation and tokenised punctuation spacing."""
    s = s.replace("_", " ")
    s = _SPACE_BEFORE_PUNCT.sub(r"\1", s)
    s = _SPACE_AFTER_OPEN.sub(r"\1", s)
    # straight quotes were split from words: ` " nổ " ` -> ` "nổ" `
    s = re.sub(r'"\s+([^"]*?)\s+"', r'"\1"', s)
    return normalize_whitespace(s)


def looks_word_segmented(s: str, threshold: float = 0.05) -> bool:
    toks = s.split()
    if not toks:
        return False
    return sum("_" in t for t in toks) / len(toks) >= threshold


# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------
# numbers with internal separators are one token ("3,2", "4.500", "1/2025")
_TOKEN_RE = re.compile(r"\d+(?:[.,/:]\d+)*|[^\W_]+", re.UNICODE)


def syllables(s: str, lower: bool = True) -> List[str]:
    """Syllable tokens for evaluation; punctuation dropped."""
    s = s.replace("_", " ")
    if lower:
        s = s.lower()
    return _TOKEN_RE.findall(s)


def n_syllables(s: str) -> int:
    return len(_TOKEN_RE.findall(s.replace("_", " ")))


# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------
_ABBREV = {
    "tp", "ts", "ths", "gs", "pgs", "bs", "ks", "th", "ông", "bà", "st", "q", "p",
    "tt", "mr", "mrs", "ms", "dr", "no", "vs", "etc", "tr", "ttxvn", "sn", "ubnd",
}
_SENT_END = re.compile(r"([.!?…]+[\"”’)\]]*)\s+(?=[\"“‘(\[]?(\w))")


def split_sentences(text: str) -> List[str]:
    """Rule-based sentence splitter tuned for Vietnamese news prose.

    Splits after . ! ? … when the next token starts with an upper-case letter or
    digit, except after common abbreviations (TP., TS., ông H.) and single-letter
    initials.
    """
    text = normalize_whitespace(text)
    if not text:
        return []
    out, start = [], 0
    for m in _SENT_END.finditer(text):
        nxt = m.group(2)
        if not (nxt.isupper() or nxt.isdigit()):
            continue
        end = m.end(1)
        prev = text[start:end]
        last_tok = prev.rstrip(".!?…\"”’)]").split(" ")[-1] if prev.strip() else ""
        lt = last_tok.lower()
        if m.group(1).startswith(".") and (lt in _ABBREV or (len(last_tok) == 1 and last_tok.isalpha())):
            continue
        sent = text[start:end].strip()
        if sent:
            out.append(sent)
        start = m.end()
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


# ---------------------------------------------------------------------------
# Corpus-specific cleaning of the BN-VN3S raw records
# ---------------------------------------------------------------------------
_SOURCE_PREFIX = re.compile(
    r"^\s*[\(\[]?\s*(?:dân\s*trí|dantri|vietnamnet|vnexpress|vne|vnn|dtrí)\s*[\)\]]?\s*[-–—:]+\s*",
    re.IGNORECASE,
)


def strip_source_prefix(sapo: str) -> Tuple[str, bool]:
    """Remove outlet tags such as "(Dân trí) - " that leak the source."""
    new = _SOURCE_PREFIX.sub("", sapo, count=1)
    return new.strip(), new != sapo


_CAPTION_PAREN = re.compile(
    r"\((?:\s*(?:ảnh|ảnh minh họa|ảnh minh hoạ|ảnh chụp màn hình|nguồn|video|clip|đồ họa|đồ hoạ|infographic)\s*[:：][^()]{0,120})\)",
    re.IGNORECASE,
)


def remove_captions(text: str) -> Tuple[str, int]:
    new, n = _CAPTION_PAREN.subn("", text)
    return normalize_whitespace(re.sub(r"\s+([.,;:])", r"\1", new)), n


def strip_author_tail(text: str, author: Optional[str]) -> Tuple[str, bool]:
    """Remove a trailing byline (the `author` field, or "Name (Theo X)")."""
    t = text.rstrip()
    a = normalize_whitespace(author or "")
    if a and len(a) <= 120 and t.endswith(a):
        return t[: -len(a)].rstrip(), True
    m = re.search(r"(?:^|(?<=[.!?\"”]))\s*[^.!?]{0,60}\(\s*[Tt]heo\s*[^()]{1,80}\)\s*$", t)
    if m and m.start() > 0:
        return t[: m.start()].rstrip(), True
    return text, False


def _norm_key(s: str) -> str:
    return " ".join(syllables(s))


def dedupe_sentences(text: str, min_chars: int = 20) -> Tuple[str, int]:
    """Drop exact repeats of sentences (e.g. duplicated photo-story captions)."""
    seen, kept, dropped = set(), [], 0
    for s in split_sentences(text):
        k = _norm_key(s)
        if len(s) >= min_chars and k in seen:
            dropped += 1
            continue
        seen.add(k)
        kept.append(s)
    return " ".join(kept), dropped


def strip_leading_sapo(text: str, sapo: str) -> Tuple[str, bool]:
    """If the body starts by repeating the sapo verbatim, remove that copy."""
    ks, kt = _norm_key(sapo), _norm_key(text)
    if ks and kt.startswith(ks):
        # remove the same number of leading sentences that make up the sapo
        sents = split_sentences(text)
        acc, i = "", 0
        while i < len(sents) and len(_norm_key(acc)) < len(ks):
            acc = (acc + " " + sents[i]).strip()
            i += 1
        if _norm_key(acc) == ks:
            return " ".join(sents[i:]), True
    return text, False


def sapo_in_body(text: str, sapo: str) -> bool:
    ks = _norm_key(sapo)
    return bool(ks) and ks in _norm_key(text)


def glued_capital_rate(text: str) -> float:
    """Occurrences per 1k syllables of lower->Upper joins ("viênDân"), a proxy
    for missing spaces around stripped hyperlinks. (Unicode-aware: Vietnamese
    upper/lower letters interleave in the code chart, so no regex ranges.)"""
    n = n_syllables(text)
    k = sum(1 for a, b in zip(text, text[1:]) if a.islower() and b.isupper())
    return 1000.0 * k / n if n else 0.0


def vi_diacritic_ratio(s: str) -> float:
    letters = [c for c in s.lower() if c.isalpha()]
    if not letters:
        return 0.0
    return sum(c in VI_DIACRITIC_LETTERS for c in letters) / len(letters)


def iter_ngrams(tokens: List[str], n: int) -> Iterable[Tuple[str, ...]]:
    return zip(*[tokens[i:] for i in range(n)])
