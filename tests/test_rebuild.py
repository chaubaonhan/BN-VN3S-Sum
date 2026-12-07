"""Offline tests of scripts/rebuild (no network): a synthetic page with invented text stands in for an outlet page."""
import importlib.util
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1] / 'scripts' / 'rebuild'


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f'{name}.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


R = _load('rebuild_pairs')
F = _load('support_filter')

SAPO = 'Thành phố khánh thành cây cầu mới dài 500 mét bắc qua sông lớn sau hai năm xây dựng.'
BODY = ['Sáng nay thành phố khánh thành cây cầu mới dài 500 mét bắc qua sông lớn sau hai năm xây dựng.',
        'Cây cầu có bốn làn xe và hai làn dành cho người đi bộ, giúp giảm ùn tắc ở khu vực trung tâm.',
        'Theo ban quản lý dự án, công trình được hoàn thành sớm hơn kế hoạch ba tháng nhờ thời tiết thuận lợi.',
        'Người dân địa phương cho biết họ đã chờ đợi cây cầu này từ lâu vì trước đây phải đi đò qua sông.',
        'Chính quyền dự kiến xây thêm một tuyến đường nối cây cầu với khu công nghiệp ở phía bắc trong năm tới.']
HTML = ('<html><head><meta property="og:description" content="{s}"></head><body>'
        '<h1 class="title-detail">Khánh thành cầu mới</h1><p class="description">{s}</p>'
        '<article class="fck_detail">{b}</article></body></html>').format(
    s=SAPO, b=''.join(f'<p class="Normal">{p}</p>' for p in BODY))


class _Resp:
    def __init__(self, text, status=200):
        self.text, self.status_code, self.url, self.headers = text, status, 'https://example.invalid/a', {}


class _Session:
    def __init__(self, pages):
        self.pages = pages

    def get(self, url, **kw):
        return _Resp(*self.pages[url])


class _Robots:
    def allowed(self, url):
        return 'blocked' not in url


def test_parse_and_verify_hashes():
    clean = R.parse_page(HTML, 'https://example.invalid/a', 'VNExpress')
    assert clean['sapo_src'] == 'selector' and clean['summary'] and clean['article']
    meta = pd.DataFrame([
        {'id': 'a', 'url': 'https://example.invalid/a', 'source': 'VNExpress',
         'summary_md5': R.md5(clean['summary']), 'article_md5': R.md5(clean['article'])},
        {'id': 'b', 'url': 'https://example.invalid/b', 'source': 'VNExpress',
         'summary_md5': 'x' * 32, 'article_md5': R.md5(clean['article'])},          # edited sapo
        {'id': 'c', 'url': 'https://example.invalid/c', 'source': 'VNExpress', 'summary_md5': '', 'article_md5': ''},
        {'id': 'd', 'url': 'https://example.invalid/blocked', 'source': 'VNExpress', 'summary_md5': '', 'article_md5': ''},
    ])
    pages = {'https://example.invalid/a': (HTML,), 'https://example.invalid/b': (HTML,), 'https://example.invalid/c': ('', 404)}
    res = R.rebuild(meta, session=_Session(pages), robots=_Robots(), min_gap=0.0, log_every=0).set_index('id')
    assert bool(res.loc['a', 'summary_hash_ok']) and bool(res.loc['a', 'article_hash_ok'])
    assert not bool(res.loc['b', 'summary_hash_ok']) and bool(res.loc['b', 'article_hash_ok'])
    assert res.loc['c', 'http_status'] == 404 and pd.isna(res.loc['c', 'summary_hash_ok'])
    assert res.loc['d', 'error'] == 'disallowed by robots.txt'
    s = R.summarize(res.reset_index())
    assert s.loc['all', 'requested'] == 4 and s.loc['all', 'online'] == 2 and s.loc['all', 'sapo_hash_match'] == 1


def test_meta_description_fallback():
    html = HTML.replace('<p class="description">' + SAPO + '</p>', '')
    assert R.parse_page(html, 'https://example.invalid/a', 'VNExpress')['sapo_src'] == 'meta'


def test_support_filter():
    df = pd.DataFrame({'id': ['ok', 'num', 'low'],
                       'article': [' '.join(BODY)] * 3,
                       'summary': [SAPO, SAPO.replace('500', '700'), 'Một bài viết hoàn toàn khác về bóng đá và thời trang.']})
    out = F.support_filter(df).set_index('id')
    assert bool(out.loc['ok', 'f_both'])
    assert not bool(out.loc['num', 'f_num']) and not bool(out.loc['num', 'f_both'])
    assert not bool(out.loc['low', 'f_sup'])
