#!/usr/bin/env python3
"""Rebuild BN-VN3S-Sum article--sapo pairs from the released metadata and verify them against the released hashes.

The public release (https://huggingface.co/datasets/BaoNhan/BN-VN3S-Sum) contains no publisher text. This script
re-downloads the listed URLs, extracts title, sapo and body with the outlet selectors used for the paper, applies the
cleaning code of the paper (bnsum.clean.clean_record), and compares the MD5 of the cleaned sapo and article with the
released `summary_md5` / `article_md5` columns.

Politeness: robots.txt is respected, at most one request per second per site (three seconds for dantri.com.vn), and
HTTP 428/429/503 answers are honoured with Retry-After or exponential back-off. Do not lower these limits. If a site
refuses your network, use archived copies (e.g. the Wayback Machine) instead; see README.md in this folder.

The rebuilt text remains subject to the publishers' copyright and terms of use: keep it for your own research and do
not redistribute it.

Example (test split, 300 pairs per outlet):
    python scripts/rebuild/rebuild_pairs.py --metadata metadata.parquet --split test --per-outlet 300 --out rebuilt_test.parquet
Without --metadata the file is downloaded from the Hugging Face Hub (needs `pip install huggingface_hub`).
"""
from __future__ import annotations

import argparse
import hashlib
import time
import urllib.parse
import urllib.robotparser
from collections import defaultdict

import pandas as pd

from bnsum.clean import FilterConfig, clean_record

UA = 'BN-VN3S-Sum-research-recrawl/1.0 (+https://github.com/chaubaonhan/BN-VN3S-Sum)'
# cleaning configuration of the paper (Section 3)
FCFG = FilterConfig(min_article_syllables=80, min_summary_syllables=10, max_summary_syllables=150,
                    min_compression=2.0, min_vi_diacritic_ratio=0.10, min_summary_support=0.30, canonical_tone=True)
# CSS selectors per outlet (layout of December 2026); the page description is used if the sapo selector finds nothing
SEL = {
    'VNExpress': dict(title='h1.title-detail', sapo='p.description', body='article.fck_detail p.Normal',
                      author='p.author_mail strong, p.Normal[style*="right"] strong'),
    'DanTri': dict(title='h1.title-page, h1.e-magazine__title', sapo='h2.singular-sapo, .e-magazine__sapo',
                   body='div.singular-content p, .e-magazine__body p', author='div.author-name, .author-wrap .author-name'),
    'VietNamNet': dict(title='h1.content-detail-title', sapo='h2.content-detail-sapo, div.content-detail-sapo',
                       body='div.maincontent p, #maincontent p',
                       author='p.article-detail-author__info span.name, .newsFeature__author-info .name'),
}
GAP = {'dantri.com.vn': 3.0}   # seconds between requests; default 1.0


def md5(t: str) -> str:
    return hashlib.md5(str(t).encode('utf-8')).hexdigest()


class Robots:
    def __init__(self, ua: str = UA):
        self.ua, self.cache = ua, {}

    def allowed(self, url: str) -> bool:
        host = urllib.parse.urlparse(url).netloc
        if host not in self.cache:
            rp = urllib.robotparser.RobotFileParser(); rp.set_url(f'https://{host}/robots.txt')
            try:
                rp.read()
            except Exception:
                rp = None
            self.cache[host] = rp
        rp = self.cache[host]
        return True if rp is None else rp.can_fetch(self.ua, url)


def get_polite(session, url: str, last: dict, min_gap: float = 1.0, tries: int = 4):
    import requests
    host = urllib.parse.urlparse(url).netloc
    gap = max(GAP.get(host, min_gap), min_gap)
    r = None
    for k in range(tries):
        time.sleep(max(0.0, gap - (time.time() - last[host]))); last[host] = time.time()
        try:
            r = session.get(url, timeout=30, allow_redirects=True)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
            if k == tries - 1:
                raise
            time.sleep(30 * 2 ** k); continue
        if r.status_code not in (428, 429, 503):
            return r
        wait = r.headers.get('Retry-After')
        time.sleep(float(wait) if wait and wait.isdigit() else 30 * 2 ** k)
    return r


def _txt(soup, css, join=' '):
    return join.join(e.get_text(' ', strip=True) for e in (soup.select(css) if css else [])).strip()


def _meta_desc(soup):
    for sel in ('meta[property="og:description"]', 'meta[name="description"]'):
        m = soup.select_one(sel)
        if m and m.get('content', '').strip():
            return m['content'].strip()
    return ''


def parse_page(html: str, url: str, source: str) -> dict:
    """Extract and clean one page; returns cleaned summary/article and where the sapo came from."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, 'lxml'); s = SEL.get(source, {})
    body = _txt(soup, s.get('body'), '\n')
    if not body:
        try:
            import trafilatura                      # optional fallback for unknown layouts
            body = trafilatura.extract(html) or ''
        except ImportError:
            body = ''
    sapo_sel, sapo_meta = _txt(soup, s.get('sapo')), _meta_desc(soup)
    raw = {'title': _txt(soup, s.get('title')), 'description': sapo_sel or sapo_meta, 'text': body,
           'author': _txt(soup, s.get('author')), 'url': url, 'source': source, 'date': None, 'label': None}
    rec = clean_record(raw, FCFG)
    return {'summary': rec['summary'], 'article': rec['article'], 'title': rec.get('title'),
            'sapo_src': 'selector' if sapo_sel else ('meta' if sapo_meta else 'none')}


def rebuild(meta: pd.DataFrame, session=None, robots=None, min_gap: float = 1.0, log_every: int = 50) -> pd.DataFrame:
    """Fetch, clean and verify every row of `meta` (needs id, url, source, summary_md5, article_md5)."""
    if session is None:
        import requests
        session = requests.Session(); session.headers['User-Agent'] = UA
    robots = robots or Robots()
    last, fails, rows = defaultdict(float), defaultdict(int), []
    for k, r in enumerate(meta.itertuples(index=False)):
        rec = {'id': r.id, 'source': r.source, 'url': r.url, 'robots_ok': robots.allowed(r.url)}
        host = urllib.parse.urlparse(r.url).netloc
        if not rec['robots_ok']:
            rec['error'] = 'disallowed by robots.txt'
        elif fails[host] >= 15:
            rec['error'] = 'skipped: site unreachable (15 consecutive connection failures)'
        else:
            try:
                resp = get_polite(session, r.url, last, min_gap)
                rec['http_status'] = resp.status_code
                if resp.status_code == 200:
                    rec.update(parse_page(resp.text, r.url, r.source))
                fails[host] = 0
            except Exception as e:                       # network errors are recorded, not raised
                rec['error'] = repr(e)[:200]; fails[host] += 1
        if rec.get('summary') is not None:
            rec['summary_hash_ok'] = md5(rec['summary']) == r.summary_md5
            rec['article_hash_ok'] = md5(rec['article']) == r.article_md5
        rows.append(rec)
        if log_every and (k + 1) % log_every == 0:
            print(f'{k + 1}/{len(meta)} pages', flush=True)
    return pd.DataFrame(rows)


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    """Per-outlet counts: requested, online (HTTP 200), sapo and article hash matches."""
    res = res.copy()
    for c in ('http_status', 'summary_hash_ok', 'article_hash_ok'):
        if c not in res:
            res[c] = pd.NA
    g = res.groupby('source')
    out = pd.DataFrame({'requested': g.size(), 'online': g.http_status.apply(lambda s: int((s == 200).sum())),
                        'sapo_hash_match': g.summary_hash_ok.apply(lambda s: int(s.fillna(False).astype(bool).sum())),
                        'article_hash_match': g.article_hash_ok.apply(lambda s: int(s.fillna(False).astype(bool).sum()))})
    out.loc['all'] = out.sum()
    return out


def _read(path: str) -> pd.DataFrame:
    return pd.read_csv(path) if path.endswith('.csv') else pd.read_parquet(path)


def _write(df: pd.DataFrame, path: str):
    df.to_csv(path, index=False) if path.endswith('.csv') else df.to_parquet(path, index=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--metadata', help='metadata.parquet (or .csv) of the release; downloaded from the Hub if omitted')
    ap.add_argument('--split', default='test', help="split to rebuild (train, validation, test, test_temporal) or 'all'")
    ap.add_argument('--ids', help='optional text file with one article id per line (overrides --split)')
    ap.add_argument('--per-outlet', type=int, default=0, help='random sample of this many pairs per outlet (0 = all)')
    ap.add_argument('--seed', type=int, default=21)
    ap.add_argument('--min-gap', type=float, default=1.0, help='seconds between requests per site (minimum 1.0)')
    ap.add_argument('--out', required=True, help='output file (.parquet or .csv); contains publisher text, do not share')
    a = ap.parse_args(argv)
    path = a.metadata
    if not path:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download('BaoNhan/BN-VN3S-Sum', 'metadata.parquet', repo_type='dataset')
    meta = _read(path); meta['id'] = meta['id'].astype(str)
    if a.ids:
        want = {l.strip() for l in open(a.ids, encoding='utf-8') if l.strip()}
        meta = meta[meta.id.isin(want)]
    elif a.split != 'all':
        meta = meta[meta['split'] == a.split]
    if a.per_outlet:
        meta = pd.concat([g.sample(min(len(g), a.per_outlet), random_state=a.seed) for _, g in meta.groupby('source')])
    print(f'rebuilding {len(meta)} pairs', flush=True)
    res = rebuild(meta, min_gap=max(1.0, a.min_gap))
    _write(res, a.out)
    print(summarize(res).to_string())
    print('For strict comparability, evaluate on the pairs with summary_hash_ok and article_hash_ok, and report their number.')


if __name__ == '__main__':
    main()
