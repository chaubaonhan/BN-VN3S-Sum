#!/usr/bin/env python3
"""Reference-support filter of the paper (f_both), computed on rebuilt pairs.

A pair passes f_both if its sapo contains no number absent from the article and at least 80% of its syllables
occur in the article (Section 4.4 of the paper). Input: the output of rebuild_pairs.py (or any table with id,
article and summary columns). Output: id, novel_num, support, f_num, f_sup, f_both.

    python scripts/rebuild/support_filter.py rebuilt_test.parquet filter_flags.csv
"""
from __future__ import annotations

import sys

import pandas as pd

from bnsum.clean import unigram_support
from bnsum.metrics import novel_numbers
from bnsum.text import syllables

SUPPORT_MIN = 0.80


def flags(article: str, summary: str) -> dict:
    a, s = syllables(article or ''), syllables(summary or '')
    return {'novel_num': len(novel_numbers(summary or '', article or '')), 'support': unigram_support(s, a)}


def support_filter(df: pd.DataFrame, support_min: float = SUPPORT_MIN) -> pd.DataFrame:
    df = df[df['summary'].notna() & df['article'].notna()]
    out = pd.DataFrame([flags(a, s) for a, s in zip(df['article'], df['summary'])])
    out.insert(0, 'id', df['id'].astype(str).values)
    out['f_num'] = out.novel_num.eq(0)
    out['f_sup'] = out.support.ge(support_min)
    out['f_both'] = out.f_num & out.f_sup
    return out


def main(argv=None):
    argv = argv or sys.argv[1:]
    if len(argv) != 2:
        sys.exit(__doc__)
    src, dst = argv
    df = pd.read_csv(src) if src.endswith('.csv') else pd.read_parquet(src)
    out = support_filter(df)
    out.to_csv(dst, index=False) if dst.endswith('.csv') else out.to_parquet(dst, index=False)
    print(f'{int(out.f_both.sum())} of {len(out)} pairs pass f_both ({100 * out.f_both.mean():.1f}%)')


if __name__ == '__main__':
    main()
