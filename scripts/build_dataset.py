"""Build BN-VN3S-Sum and compute the corpus statistics (CPU, high memory).

    export HF_TOKEN=...            # read access to the BN-VN3S full-text repository
    export BNSUM_HOME=outputs      # shared by the three scripts
    python scripts/build_dataset.py

Finished shards are skipped, so the script can be started again after an interruption.
"""
import gc
import glob
import json
import os
import time

import numpy as np
import pandas as pd

PROJECT = os.environ.get('BNSUM_HOME', 'outputs')      # shared by the three scripts
DATA = f'{PROJECT}/data'; OUT = f'{PROJECT}/paper_out'; FIG = f'{OUT}/figures'; TAB = f'{OUT}/tables'
for d in (PROJECT, DATA, OUT, FIG, TAB):
    os.makedirs(d, exist_ok=True)
N_JOBS = os.cpu_count()


# %% settings
from bnsum.clean import FilterConfig
FCFG = FilterConfig(min_article_syllables=80, min_summary_syllables=10, max_summary_syllables=150,
                    min_compression=2.0, min_vi_diacritic_ratio=0.10, min_summary_support=0.30, canonical_tone=True)

DEDUP = dict(threshold=0.8, num_perm=128, bands=16, rows=8)    # near-duplicate articles
EVENT = dict(threshold=0.5, num_perm=64, bands=16, rows=4)     # same-story grouping (title + sapo)
BOILERPLATE_MIN = 5
SPLIT = dict(cutoff='auto', val_size=10000, test_size=10000, temporal_test_size=10000, seed=42)
EDA_LEAD_ORACLE_N = 20000
E2_SIZES = dict(bn=200, vietnews=50, xlsum=50)                 # phiếu chấm nhãn: 300 mẫu / người
E2_ANNOTATORS = ['nguoi_cham_1', 'nguoi_cham_2']
SOURCE_NAMES = {'VNExpress': 'VnExpress', 'DanTri': 'Dân Trí', 'VietNamNet': 'VietNamNet'}
LABEL_NAMES = None    # TODO: {0: '...', 1: '...', ...} tên 10 chủ đề
WORK = f'{PROJECT}/work'; BN = f'{DATA}/bn_vn3s_sum'
for d in (WORK, BN, f'{PROJECT}/human_eval/E2'):
    os.makedirs(d, exist_ok=True)
from bnsum.report import save_json
save_json(dict(filter=FCFG.to_dict(), dedup=DEDUP, event=EVENT, boilerplate_min=BOILERPLATE_MIN, split=SPLIT,
               e2=E2_SIZES), f'{OUT}/config_A.json')


# %% download the raw articles
from huggingface_hub import snapshot_download, HfApi
REPO = 'BaoNhan/Vietnam_News_3_Sources_Full'
REVISION = HfApi().dataset_info(REPO, token=os.environ['HF_TOKEN']).sha
snapshot_download(REPO, repo_type='dataset', revision=REVISION, allow_patterns=['data/*.parquet'],
                  local_dir=f'{PROJECT}/raw_bn', token=os.environ['HF_TOKEN'])
shards = sorted(glob.glob(f'{PROJECT}/raw_bn/data/*.parquet'))
print(REVISION, len(shards), 'shards')


# %% cleaning and quality rules, shard by shard
import pyarrow.parquet as pq
from bnsum.corpus import clean_shard
n_raw, t0 = 0, time.time()
for i, p in enumerate(shards):
    out = f'{WORK}/clean_{i:02d}.parquet'
    n_raw += pq.ParquetFile(p).metadata.num_rows
    if os.path.exists(out):
        continue
    raw = pd.read_parquet(p)
    d_ = clean_shard(raw, FCFG, n_jobs=N_JOBS); d_['shard'] = i
    d_.to_parquet(out, index=False)
    print(f'shard {i}: {len(raw):,} rows, {time.time()-t0:.0f}s'); del raw, d_; gc.collect()
df = pd.concat([pd.read_parquet(f'{WORK}/clean_{i:02d}.parquet') for i in range(len(shards))], ignore_index=True)
assert len(df) == n_raw, (len(df), n_raw)
df['id'] = 'bn-' + df['shard'].astype(str) + '-' + df['raw_id'].astype(str)
assert df['id'].is_unique
df['source_name'] = df['source'].map(SOURCE_NAMES).fillna(df['source'])
print('raw rows:', n_raw); print(df['drop_reason'].value_counts(dropna=False))


# %% template sapos, de-duplication, story groups, splits
from bnsum.corpus import mark_boilerplate, deduplicate, event_groups, funnel
from bnsum.split import make_splits
bp = mark_boilerplate(df, BOILERPLATE_MIN); df.loc[bp, 'drop_reason'] = 'boilerplate_summary'
dd = deduplicate(df, n_jobs=N_JOBS, **DEDUP)
m = dd['reason'].notna(); df.loc[m, 'drop_reason'] = dd['reason'][m]
kept = df[df['drop_reason'].isna()].copy()
kept['event_group'] = event_groups(kept, n_jobs=N_JOBS, **EVENT)
sp = make_splits(kept, **SPLIT); kept['split'] = sp['split']
FUNNEL = funnel(df, n_raw=n_raw); FUNNEL.to_csv(f'{OUT}/funnel.csv', index=False)
COLS = ['id', 'title', 'summary', 'article', 'source', 'source_name', 'date', 'year', 'label', 'url', 'split', 'event_group']
for s in ['train', 'validation', 'test', 'test_temporal']:
    kept.loc[kept['split'] == s, COLS].reset_index(drop=True).to_parquet(f'{BN}/{s}.parquet', index=False)
import hashlib
md5 = lambda t: hashlib.md5(t.encode('utf-8')).hexdigest()
META_COLS = ['id', 'url', 'date', 'source', 'label', 'split', 'event_group', 'had_source_prefix', 'had_author_tail',
             'had_leading_sapo', 'n_captions_removed', 'n_dup_sentences_removed', 'article_syllables', 'summary_syllables']
kept[META_COLS].assign(article_md5=kept['article'].map(md5), summary_md5=kept['summary'].map(md5)).to_parquet(
    f'{BN}/metadata_only.parquet', index=False)                      # public release: no publisher text
df[['id', 'url', 'source', 'date', 'drop_reason', 'article_syllables', 'summary_syllables', 'summary_support']].to_parquet(
    f'{BN}/audit_all_records.parquet', index=False)
save_json({'counts': kept['split'].value_counts().to_dict(), 'cutoff': sp['cutoff'], 'revision': REVISION}, f'{BN}/_DONE.json')
print(FUNNEL); print(kept['split'].value_counts()); print('temporal cut-off:', sp['cutoff'], '-> run_benchmark.py may now use BN-VN3S-Sum')


# %% VietNews and XL-Sum (vi)
from bnsum.loaders import prepare_externals
EXT = prepare_externals(DATA, FCFG, n_jobs=N_JOBS)
vn, xl = EXT['vietnews'], EXT['xlsum_vi']
for n_, d_ in (('vietnews', vn), ('xlsum', xl)):
    print(n_, d_['split'].value_counts().to_dict()); print(d_['audit_reason'].value_counts(dropna=False).head(10))


# %% overlap checks
from bnsum.dedup import MinHasher, exact_key
from bnsum.corpus import signatures, overlap_flags
mh = MinHasher(num_perm=DEDUP['num_perm'])
CORP = {'bn': kept, 'vietnews': vn, 'xlsum': xl}
SIG = {n_: signatures(d_['article'].tolist(), mh, n_jobs=N_JOBS) for n_, d_ in CORP.items()}
OVL, FLAGROWS = {}, []
def flags(check, ids, fl):
    FLAGROWS.append(pd.DataFrame({'id': np.asarray(ids), 'check': check, 'flagged': fl}))
    return 100 * fl.mean()
for name in ('vietnews', 'xlsum'):
    d_ = CORP[name]
    mk_ = json.load(open(f"{DATA}/{'vietnews' if name == 'vietnews' else 'xlsum_vi'}/_DONE.json"))
    nb_, na_ = sum(mk_['n_before_dedup'].values()), sum(mk_['n_after_dedup'].values())
    OVL[f'{name}.exact_dup_rate_pct'] = 100 * (nb_ - na_) / nb_          # duplicates removed inside official splits
    OVL[f'{name}.n_before_dedup'] = nb_; OVL[f'{name}.n_after_dedup'] = na_
    tr = (d_['split'] == 'train').values; te = (d_['split'] == 'test').values
    OVL[f'{name}.test_in_train_pct'] = flags(f'{name}_test_in_own_train', d_['id'][te],
                                             overlap_flags(SIG[name][tr], SIG[name][te], DEDUP['threshold']))
trb, teb = (kept['split'] == 'train').values, kept['split'].isin(['test', 'test_temporal']).values
OVL['bn.test_in_train_pct'] = flags('bn_test_in_own_train', kept['id'][teb], overlap_flags(SIG['bn'][trb], SIG['bn'][teb], DEDUP['threshold']))
for a, b in (('vietnews', 'bn'), ('bn', 'vietnews'), ('xlsum', 'bn'), ('bn', 'xlsum')):
    ref = SIG[a][(CORP[a]['split'] == 'train').values]
    q = CORP[b]['split'].isin(['test', 'test_temporal']).values if b == 'bn' else (CORP[b]['split'] == 'test').values
    OVL[f'{b}_test_in_{a}_train_pct'] = flags(f'{b}_test_in_{a}_train', CORP[b]['id'][q], overlap_flags(ref, SIG[b][q], DEDUP['threshold']))
pd.concat(FLAGROWS, ignore_index=True).to_parquet(f'{DATA}/overlap_flags.parquet', index=False)
print(json.dumps(OVL, indent=1))


# %% corpus statistics
from bnsum import eda
ST, LO, SUMM = {}, {}, {}
for name, d_ in CORP.items():
    ST[name] = eda.per_pair_stats(d_, n_jobs=N_JOBS)
    LO[name] = eda.lead_oracle_sample(d_, EDA_LEAD_ORACLE_N, n_jobs=N_JOBS)
    SUMM[name] = eda.summarize_corpus(d_, ST[name], LO[name])
BY_SOURCE = eda.by_group(kept, ST['bn'], 'source_name')
BY_YEAR = eda.by_group(kept, ST['bn'], 'year')
BY_LABEL = eda.by_group(kept.assign(label=kept['label'].map(LABEL_NAMES) if LABEL_NAMES else kept['label']), ST['bn'], 'label')
ops_cols = ['had_source_prefix', 'had_author_tail', 'had_leading_sapo', 'sapo_in_body', 'summary_starts_with_title']
g = df.groupby('source')
CLEAN_OPS = {'pct_records': (g[ops_cols].mean() * 100).round(2).to_dict(),
             'captions_removed_per_record': g['n_captions_removed'].mean().round(3).to_dict(),
             'dup_sentences_removed_per_record': g['n_dup_sentences_removed'].mean().round(3).to_dict(),
             'tone_variants_per_1k_syllables': g['tone_variants_per_1k'].mean().round(2).to_dict(),
             'glued_capitals_per_1k_syllables': g['glued_caps_per_1k'].mean().round(2).to_dict(),
             'date_parse_fail_pct': (g['date'].apply(lambda s: s.isna().mean()) * 100).round(3).to_dict()}
print(BY_SOURCE.round(2)); print(BY_YEAR.round(2)); print(json.dumps(CLEAN_OPS, indent=1, ensure_ascii=False))


# %% token budget per tokenizer
# ---- token budget per tokenizer (paper appendix) ------------------------------------
from bnsum.train import MODEL_REGISTRY, build_segmenter, truncation_stats
from transformers import AutoTokenizer
seg_fn, SEGMENTER = build_segmenter()
TRUNC = {}
for name, d_ in CORP.items():
    s_ = d_[d_['split'] == 'test'].sample(n=min(3000, int((d_['split'] == 'test').sum())), random_state=0)
    for mk, reg in MODEL_REGISTRY.items():
        tok = AutoTokenizer.from_pretrained(reg['hf'], **(dict(src_lang='vi_VN', tgt_lang='vi_VN') if reg['family'] == 'mbart' else {}))
        arts, sums = s_['article'].tolist(), s_['summary'].tolist()
        if reg['segment']:
            arts, sums = [seg_fn(x) for x in arts], [seg_fn(x) for x in sums]
        TRUNC[f'{name}.{mk}'] = truncation_stats(tok, arts, sums, 1024, 128)
TT = pd.DataFrame(TRUNC).T
from bnsum.report import latex_table
latex_table(TT[['src_tokens_mean', 'src_over_1024_pct', 'tgt_tokens_mean', 'tgt_over_128_pct']].round(1)
            .reset_index().rename(columns={'index': 'Corpus.Model'}), f'{TAB}/table_truncation.tex', decimals=1)
print('segmenter:', SEGMENTER); print(TT.round(1))


# %% figures
from bnsum import plots
NAMES = {'bn': 'BN-VN3S-Sum', 'vietnews': 'VietNews', 'xlsum': 'XL-Sum (vi)'}
plots.year_source_bars(kept, f'{FIG}/fig_year_source.pdf', source_col='source_name', order=['VnExpress', 'Dân Trí', 'VietNamNet'])
plots.length_distributions({NAMES[k]: ST[k] for k in NAMES}, f'{FIG}/fig_lengths.pdf')
plots.coverage_density_grid({NAMES[k]: ST[k] for k in NAMES}, f'{FIG}/fig_coverage_density.pdf')
plots.novel_ngrams({NAMES[k]: {f'novel_{n}gram': SUMM[k][f'novel_{n}gram']['mean'] for n in (1, 2, 3, 4)} for k in NAMES}, f'{FIG}/fig_novel_ngrams.pdf')
plots.oracle_positions({NAMES[k]: LO[k] for k in NAMES}, f'{FIG}/fig_oracle_position.pdf')
plots.funnel_chart(FUNNEL, f'{FIG}/fig_funnel.pdf')
print(sorted(os.listdir(FIG)))


# %% numbers and tables
from bnsum.report import write_macros, latex_table
dates = pd.to_datetime(kept['date'])
EDA = {'revision': REVISION, 'n_raw': n_raw, 'n_final': len(kept), 'n_final_by_split': kept['split'].value_counts().to_dict(),
       'n_final_by_source': kept['source_name'].value_counts().to_dict(), 'date_min': str(dates.min().date()),
       'date_max': str(dates.max().date()), 'temporal_cutoff': sp['cutoff'], 'split_notes': {k: v for k, v in sp.items() if k != 'split'},
       'funnel': FUNNEL.to_dict('records'), 'dedup': {k: v for k, v in dd.items() if k.startswith('n_')}, 'cleaning_ops': CLEAN_OPS,
       'overlap': OVL, 'truncation': TRUNC, 'segmenter': SEGMENTER, 'corpora': SUMM,
       'external_audit': {n_: d_['audit_reason'].value_counts(dropna=False).to_dict() for n_, d_ in (('vietnews', vn), ('xlsum', xl))},
       'by_source': BY_SOURCE.to_dict('records'), 'by_year': BY_YEAR.to_dict('records'), 'by_label': BY_LABEL.to_dict('records')}
save_json(EDA, f'{OUT}/eda_summary.json')
mac = {'bn': {'n_raw': n_raw, 'n_final': len(kept), 'date_min': EDA['date_min'], 'date_max': EDA['date_max'], 'cutoff': sp['cutoff'],
              'pct_kept': 100 * len(kept) / n_raw, 'n_exact_dup': dd['n_exact'], 'n_near_dup': dd['n_near'],
              'n_cross_source_clusters': dd['n_cross_source_clusters']},
       'split': {k.replace('_', ''): int(v) for k, v in kept['split'].value_counts().items()},
       'ovl': {k.replace('.', '').replace('_', ''): v for k, v in OVL.items()}}
for k in NAMES:
    s_ = SUMM[k]
    mac[k + 'split'] = {kk.replace('_', ''): int(vv) for kk, vv in s_['split_counts'].items()}
    mac[k + 'stat'] = {'npairs': s_['n_pairs'], 'artlen': s_['article_syllables']['mean'], 'sumlen': s_['summary_syllables']['mean'],
                       'artlenmed': s_['article_syllables']['median'], 'sumlenmed': s_['summary_syllables']['median'],
                       'comp': s_['compression']['median'], 'cov': s_['coverage']['mean'], 'dens': s_['density']['mean'],
                       'novone': s_['novel_1gram']['mean'], 'novtwo': s_['novel_2gram']['mean'],
                       'leadonertwo': s_['lead_oracle']['lead1_rouge2']['mean'], 'oraclertwo': s_['lead_oracle']['oracle_rouge2']['mean'],
                       'oraclefirst': 100 * s_['lead_oracle']['oracle_first_sentence_share']}
write_macros(mac, f'{OUT}/numbers_data.tex')
def row(lbl, key, stat='mean'):
    return [lbl] + [SUMM[k][key][stat] for k in NAMES]
T1 = pd.DataFrame([['Pairs'] + [SUMM[k]['n_pairs'] for k in NAMES],
    row('Article length (syll., mean)', 'article_syllables'), row('Article length (syll., median)', 'article_syllables', 'median'),
    row('Summary length (syll., mean)', 'summary_syllables'), row('Summary sentences (mean)', 'summary_sents'),
    row('Compression ratio (median)', 'compression', 'median'), row('Novel unigrams (%)', 'novel_1gram'),
    row('Novel bigrams (%)', 'novel_2gram'), row('Novel trigrams (%)', 'novel_3gram'), row('Coverage', 'coverage'), row('Density', 'density')],
    columns=['Statistic'] + [NAMES[k] for k in NAMES])
latex_table(T1, f'{TAB}/table1_corpora.tex')
latex_table(FUNNEL.rename(columns={'step': 'Step', 'removed': 'Removed', 'remaining': 'Remaining'}), f'{TAB}/table_funnel.tex')
latex_table(BY_SOURCE[['source_name', 'n', 'article_syllables_median', 'summary_syllables_median', 'compression_median',
                       'coverage_mean', 'novel_2gram_mean']].rename(columns={'source_name': 'Outlet'}), f'{TAB}/table_by_source.tex')
ex = pd.concat([g_.sample(min(15, len(g_)), random_state=0) for _, g_ in df[df['drop_reason'].notna()].groupby('drop_reason')])
ex[['id', 'source', 'drop_reason', 'title', 'summary', 'article']].assign(article=lambda d: d['article'].str[:400]).to_csv(
    f'{OUT}/drop_reason_examples.csv', index=False)
kept[kept.split == 'test'].sample(30, random_state=1)[['id', 'source_name', 'title', 'summary', 'article']].assign(
    article=lambda d: d['article'].str[:600]).to_csv(f'{OUT}/kept_examples.csv', index=False)
print(T1)


# %% sheets for the reference audit
import re
from bnsum.annotation import stratified_sample, make_sheet, write_sheet_xlsx
E2DIR = f'{PROJECT}/human_eval/E2'
if not os.path.exists(f'{E2DIR}/_key.xlsx'):
    ok = lambda d: d[(d['split'] == 'test') & (d['article'].str.len() < 30000)].copy()
    kb = ok(kept)
    kb['len_bin'] = pd.qcut(kb['article'].str.split().str.len().rank(method='first'), 3, labels=['short', 'medium', 'long'])
    s_bn = stratified_sample(kb, ['source_name', 'year', 'len_bin'], E2_SIZES['bn'])
    s_vn = ok(vn).sample(E2_SIZES['vietnews'], random_state=7)
    s_xl = ok(xl).sample(E2_SIZES['xlsum'], random_state=7)
    items = pd.concat([d_.assign(dataset=n_) for n_, d_ in (('BN-VN3S-Sum', s_bn), ('VietNews', s_vn), ('XL-Sum-vi', s_xl))])
    items = items.rename(columns={'summary': 'reference'})[['id', 'dataset', 'source', 'year', 'title', 'article', 'reference']]
    sheets = make_sheet(items, E2_ANNOTATORS, with_output=False)
    for k, v in sheets.items():
        if k == '_key':
            (v.map if hasattr(v, "map") else v.applymap)(lambda x: re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', x) if isinstance(x, str) else x).to_excel(f'{E2DIR}/_key.xlsx', index=False)
        else:
            write_sheet_xlsx(v, f'{E2DIR}/{k}.xlsx', 'E2')
print(sorted(os.listdir(E2DIR)))
