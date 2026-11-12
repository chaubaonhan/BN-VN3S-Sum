"""Build the three self-contained Colab notebooks (library embedded, no zip).

    A_build_dataset_EDA_CPU.ipynb   CPU High-RAM  -- runs in parallel with B
    B_benchmark_A100.ipynb          GPU A100      -- starts on VietNews/XL-Sum, waits for A's BN files
    C_analysis_human_eval_CPU.ipynb CPU           -- after B (and again after annotation)
"""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}


def code(src, collapsed=False):
    meta = {"cellView": "form"} if collapsed else {}
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


def write(path, cells, gpu=False):
    meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}, "colab": {"provenance": [], "machine_shape": "hm"}}
    if gpu:
        meta["accelerator"] = "GPU"
        meta["colab"]["gpuType"] = "A100"
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"nbformat": 4, "nbformat_minor": 0, "metadata": meta, "cells": cells}, f, ensure_ascii=False, indent=1)


def library_cells():
    cells = [md("## 0 · Thư viện `bnsum` (nhúng sẵn trong notebook — chỉ cần chạy, không sửa)"),
             code("!mkdir -p /content/lib/bnsum")]
    for p in sorted(glob.glob(os.path.join(ROOT, "src", "bnsum", "*.py"))):
        name = os.path.basename(p)
        cells.append(code(f"%%writefile /content/lib/bnsum/{name}\n" + open(p, encoding="utf-8").read(), collapsed=True))
    return cells


SETUP = r'''
# ---- Drive, dependencies, HF token --------------------------------------------------
import os, sys, subprocess, glob, json, time, gc, shutil
from google.colab import drive, userdata
drive.mount('/content/drive')
PROJECT = '/content/drive/MyDrive/BN-VN3S-Sum'      # shared by notebooks A, B, C
DATA = f'{PROJECT}/data'; OUT = f'{PROJECT}/paper_out'; FIG = f'{OUT}/figures'; TAB = f'{OUT}/tables'
for d in (PROJECT, DATA, OUT, FIG, TAB):
    os.makedirs(d, exist_ok=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers>=4.46,<5', 'datasets>=2.19', 'accelerate',
                'sentencepiece', 'protobuf', 'bert-score', 'rouge-score', 'openpyxl', 'scipy', 'pyarrow'], check=True)
sys.path.insert(0, '/content/lib')
os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')    # Colab > Secrets > HF_TOKEN (read access to BaoNhan/...)
N_JOBS = os.cpu_count()
import numpy as np, pandas as pd
import bnsum; print('bnsum', bnsum.__version__, '| CPUs:', N_JOBS)
'''

FCFG = r'''
from bnsum.clean import FilterConfig
FCFG = FilterConfig(min_article_syllables=80, min_summary_syllables=10, max_summary_syllables=150,
                    min_compression=2.0, min_vi_diacritic_ratio=0.10, min_summary_support=0.30, canonical_tone=True)
'''

# =========================================================================== A
A = [
md(r'''
# A · Dựng BN-VN3S-Sum + EDA (CPU) — chạy **song song** với notebook B

**Runtime:** *Runtime → Change runtime type → CPU*, bật **High-RAM**. Thời gian ước tính 1–2 giờ (8 vCPU).

**Trước khi chạy:** Colab → biểu tượng 🔑 *Secrets* → thêm `HF_TOKEN` (token có quyền đọc repo private `BaoNhan/Vietnam_News_3_Sources_Full`), bật *Notebook access*.

**Chạy:** *Runtime → Run all*. Bị ngắt kết nối thì *Run all* lại — bước nào xong rồi sẽ được bỏ qua.

**Song song với B:** ngay khi bước 4 xong, notebook này ghi file `data/bn_vn3s_sum/_DONE.json` trên Drive; notebook B đang chạy GPU sẽ thấy file này và bắt đầu dùng BN-VN3S-Sum. Các bước EDA phía sau vẫn tiếp tục ở đây.

**Kết quả (Drive `MyDrive/BN-VN3S-Sum/`):** `data/…` (dataset), `paper_out/` (số liệu, bảng, hình cho paper), `human_eval/E2/` (phiếu chấm).
'''),
*library_cells(),
md("## 1 · Cài đặt và cấu hình"),
code(SETUP),
code(FCFG + r'''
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
'''),
md("## 2 · Tải dữ liệu thô BN-VN3S (ghi lại revision)"),
code(r'''
from huggingface_hub import snapshot_download, HfApi
REPO = 'BaoNhan/Vietnam_News_3_Sources_Full'
REVISION = HfApi().dataset_info(REPO, token=os.environ['HF_TOKEN']).sha
snapshot_download(REPO, repo_type='dataset', revision=REVISION, allow_patterns=['data/*.parquet'],
                  local_dir='/content/raw_bn', token=os.environ['HF_TOKEN'])
shards = sorted(glob.glob('/content/raw_bn/data/*.parquet'))
print(REVISION, len(shards), 'shards')
'''),
md("## 3 · Làm sạch + luật lọc theo từng shard (có thể chạy tiếp khi bị ngắt)"),
code(r'''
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
'''),
md("## 4 · Sapo khuôn mẫu, lọc trùng, nhóm tin, chia tập → ghi dataset và báo cho notebook B"),
code(r'''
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
drive.flush_and_unmount(); drive.mount('/content/drive')          # push files to Drive before the signal
save_json({'counts': kept['split'].value_counts().to_dict(), 'cutoff': sp['cutoff'], 'revision': REVISION}, f'{BN}/_DONE.json')
drive.flush_and_unmount(); drive.mount('/content/drive')
print(FUNNEL); print(kept['split'].value_counts()); print('temporal cut-off:', sp['cutoff'], '-> notebook B may now use BN-VN3S-Sum')
'''),
md("## 5 · Hai bộ đối chiếu (dùng chung với B: ai chạy trước thì dựng, ai sau thì đọc lại) + kiểm tra trùng lặp"),
code(r'''
from bnsum.loaders import prepare_externals
EXT = prepare_externals(DATA, FCFG, n_jobs=N_JOBS)
vn, xl = EXT['vietnews'], EXT['xlsum_vi']
for n_, d_ in (('vietnews', vn), ('xlsum', xl)):
    print(n_, d_['split'].value_counts().to_dict()); print(d_['audit_reason'].value_counts(dropna=False).head(10))
'''),
code(r'''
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
'''),
md("## 6 · Thống kê đặc trưng (cùng định nghĩa cho cả ba bộ)"),
code(r'''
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
'''),
code(r'''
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
'''),
md("## 7 · Hình"),
code(r'''
from bnsum import plots
NAMES = {'bn': 'BN-VN3S-Sum', 'vietnews': 'VietNews', 'xlsum': 'XL-Sum (vi)'}
plots.year_source_bars(kept, f'{FIG}/fig_year_source.pdf', source_col='source_name', order=['VnExpress', 'Dân Trí', 'VietNamNet'])
plots.length_distributions({NAMES[k]: ST[k] for k in NAMES}, f'{FIG}/fig_lengths.pdf')
plots.coverage_density_grid({NAMES[k]: ST[k] for k in NAMES}, f'{FIG}/fig_coverage_density.pdf')
plots.novel_ngrams({NAMES[k]: {f'novel_{n}gram': SUMM[k][f'novel_{n}gram']['mean'] for n in (1, 2, 3, 4)} for k in NAMES}, f'{FIG}/fig_novel_ngrams.pdf')
plots.oracle_positions({NAMES[k]: LO[k] for k in NAMES}, f'{FIG}/fig_oracle_position.pdf')
plots.funnel_chart(FUNNEL, f'{FIG}/fig_funnel.pdf')
print(sorted(os.listdir(FIG)))
'''),
md("## 8 · Xuất số liệu và bảng cho paper"),
code(r'''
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
'''),
md(r'''
## 9 · Phiếu chấm E2 cho 2 người chấm (Excel có tab hướng dẫn tiếng Việt + ô chọn)

Mỗi người nhận **một** file `nguoi_cham_X.xlsx` từ `human_eval/E2/`. Giữ riêng `_key.xlsx` (bảng khóa, không gửi cho người chấm). Khi chấm xong, đặt lại file vào đúng thư mục với tên cũ rồi chạy notebook C.
'''),
code(r'''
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
'''),
md("**Xong.** Số liệu, bảng và hình cho paper nằm trong `paper_out/` trên Drive."),
]

# =========================================================================== B
B = [
md(r'''
# B · Benchmark Seq2Seq trên GPU — chạy **song song nhiều phiên** (và song song với A)

**Runtime:** GPU (A100 / H100 / RTX PRO 6000…), High-RAM.

**Chạy song song nhiều phiên GPU (nhanh gấp ~N lần)**
1. Đặt `N_WORKERS` = số phiên GPU bạn mở (ví dụ 2 hoặc 3). Mở notebook này ở N tab/phiên Colab, mỗi phiên đặt một `WORKER_ID` khác nhau (0, 1, …) rồi *Run all*. Các lượt huấn luyện được chia cố định, cân tải theo độ nặng mô hình, nên các phiên không bao giờ làm trùng việc.
2. (Tùy chọn) Mở thêm một phiên GPU nhỏ (L4/T4) với `ROLE='score'`: phiên này chấm điểm (BERTScore, NLI) ngay khi mỗi file dự đoán xuất hiện, thay vì đợi đến cuối.
3. Trong mỗi phiên huấn luyện, phần chấm điểm chạy trên CPU (ROUGE, độ trùng, proxy trung thực) được tách ra **tiến trình nền dùng toàn bộ CPU** trong lúc GPU huấn luyện mô hình kế tiếp.
4. Batch tự chỉnh theo bộ nhớ GPU (batch hiệu dụng luôn = 32, nên giao thức không đổi); hết bộ nhớ thì tự giảm batch và chạy tiếp.

**Bị ngắt?** Mở lại đúng phiên đó (cùng `WORKER_ID`) → *Run all*: mọi lượt đã xong được bỏ qua.
'''),
*library_cells(),
md("## 1 · Cài đặt, kiểm tra GPU, cấu hình"),
code(SETUP),
code(r'''
import torch
from bnsum.train import auto_batch, quiet_known_warnings
quiet_known_warnings()      # ẩn 2 thông báo vô hại (BufferError khi gc; 'missing keys' của trọng số dùng chung)
assert torch.cuda.is_available(), 'Runtime > Change runtime type > GPU'
GPU = torch.cuda.get_device_name(0); GPU_GIB = torch.cuda.get_device_properties(0).total_memory / 2**30
print(GPU, f'{GPU_GIB:.0f} GiB |', 'CPU:', N_JOBS)
if GPU_GIB < 39:
    print('Lưu ý: GPU < 40 GB -> batch nhỏ + gradient checkpointing (chậm hơn, kết quả như nhau)')
'''),
code(FCFG + r'''
PRESET = 'matched'          # 'matched' (mọi bộ cùng cỡ = cỡ train XL-Sum, 3 epoch) | 'pilot' (thử nhanh) | 'capped'
N_WORKERS = 1               # số phiên GPU chạy song song
WORKER_ID = 0               # 0 .. N_WORKERS-1 (mỗi phiên một số khác nhau)
ROLE = 'train'              # 'train' = huấn luyện phần của mình rồi chấm | 'score' = chỉ chấm điểm (phiên phụ)
MODELS = ['vit5-base', 'vit5-large', 'bartpho-syllable', 'bartpho-word', 'mt5-base', 'mbart-large-50']
TRAIN_ORDER = ['xlsum', 'vietnews', 'bn']
TEST_SETS = ['xlsum', 'vietnews', 'bn', 'bn_temporal']
EVAL_TEST_N = 10000; VAL_N = 2000; NLI_N = 500
SEEDS = [42]; SEED_VARIANCE = {'vit5-base': [43, 44]}       # thêm seed trên BN (độ ổn định)
RUN_SCALE = False; SCALE_FRACTIONS = [0.1, 0.25, 0.5, 1.0]
KEEP_MODELS = False         # xóa trọng số sau khi decode xong (tiết kiệm Drive)
MAX_SRC = 1024; MAX_TGT = 'auto'
assert 0 <= WORKER_ID < N_WORKERS and ROLE in ('train', 'score')
RUNS = f'{PROJECT}/runs/{PRESET}'; CKPT = '/content/ckpt'; LOGS = f'{RUNS}/_logs'
os.makedirs(RUNS, exist_ok=True); os.makedirs(LOGS, exist_ok=True)
BN = f'{DATA}/bn_vn3s_sum'
print(f'PRESET={PRESET} | worker {WORKER_ID}/{N_WORKERS} | role={ROLE}')
'''),
md("## 2 · Dữ liệu: dựng VietNews/XL-Sum ngay; BN-VN3S-Sum lấy khi notebook A xong"),
code(r'''
from bnsum.loaders import prepare_externals
EXT = prepare_externals(DATA, FCFG, n_jobs=N_JOBS)
def wait_for_bn(poll_min=5):
    flag, t0, k = f'{BN}/_DONE.json', time.time(), 0
    while not os.path.exists(flag):
        k += 1
        if k % 3 == 0:
            drive.mount('/content/drive', force_remount=True)   # pick up files written by the other Colab VM
        print(f'… waiting for notebook A ({(time.time()-t0)/60:.0f} min)'); time.sleep(poll_min * 60)
SPLITFILE = {'xlsum': f'{DATA}/xlsum_vi/{{}}.parquet', 'vietnews': f'{DATA}/vietnews/{{}}.parquet', 'bn': f'{BN}/{{}}.parquet'}
_cache = {}
def get(name, split):
    """Lazy loader; BN waits for notebook A. Test sets are fixed seeded subsets (IDs saved)."""
    key = (name, split)
    if key in _cache:
        return _cache[key]
    base = 'bn' if name == 'bn_temporal' else name
    if base == 'bn':
        wait_for_bn()
    d_ = pd.read_parquet(SPLITFILE[base].format('test_temporal' if name == 'bn_temporal' else split))
    if split == 'test':
        d_ = d_.sample(n=min(EVAL_TEST_N, len(d_)), random_state=12345).reset_index(drop=True)
        d_[['id']].to_csv(f'{RUNS}/test_ids_{name}.csv', index=False)
    _cache[key] = d_
    return d_
print({n_: d_['split'].value_counts().to_dict() for n_, d_ in EXT.items()})
'''),
code(r'''
# ---- output token budget: measured on XL-Sum, VietNews and a raw BN shard (sapo) ---------
from bnsum.train import MODEL_REGISTRY, build_segmenter, truncation_stats
from bnsum.clean import clean_record
from transformers import AutoTokenizer
from huggingface_hub import hf_hub_download
SEG = None
BUDGET_F = f'{RUNS}/budget.json'
if os.path.exists(BUDGET_F):            # đã đo ở phiên khác / lần chạy trước -> dùng lại (mọi phiên dùng cùng giá trị)
    MAX_TGT = json.load(open(BUDGET_F))['MAX_TGT']; print('MAX_TGT =', MAX_TGT, '(budget.json)')
else:
    raw0 = pd.read_parquet(hf_hub_download('BaoNhan/Vietnam_News_3_Sources_Full', 'data/train-00000-of-00009.parquet',
                                           repo_type='dataset', token=os.environ['HF_TOKEN']))
    raw0 = raw0.sample(min(3000, len(raw0)), random_state=0)
    bn_probe = pd.DataFrame([clean_record(r, FCFG) for r in raw0.to_dict('records')]).query('drop_reason.isna()', engine='python')
    probe = {'bn(raw sample)': bn_probe, 'vietnews': get('vietnews', 'test').head(3000), 'xlsum': get('xlsum', 'test').head(3000)}
    rows = []
    for mk, reg in MODEL_REGISTRY.items():
        tok = AutoTokenizer.from_pretrained(reg['hf'], **(dict(src_lang='vi_VN', tgt_lang='vi_VN') if reg['family'] == 'mbart' else {}))
        for pn, d_ in probe.items():
            sums = d_['summary'].tolist(); arts = d_['article'].tolist()[:500]
            if reg['segment']:
                SEG = SEG or build_segmenter(); sums = [SEG[0](x) for x in sums]; arts = [SEG[0](x) for x in arts]
            rows.append({'model': mk, 'corpus': pn, **truncation_stats(tok, arts, sums, MAX_SRC, 128)})
    BUDGET = pd.DataFrame(rows)
    print(BUDGET[['model', 'corpus', 'src_over_1024_pct', 'tgt_tokens_p99', 'tgt_over_128_pct', 'tgt_over_192_pct', 'tgt_over_256_pct']].round(1).to_string())
    if MAX_TGT == 'auto':
        MAX_TGT = next((b for b in (128, 192, 256) if BUDGET[f'tgt_over_{b}_pct'].max() <= 2.0), 256)
    print('MAX_TGT =', MAX_TGT); json.dump({'MAX_SRC': MAX_SRC, 'MAX_TGT': MAX_TGT}, open(f'{RUNS}/budget.json', 'w'))
'''),
md("## 3 · Baseline trích xuất (Lead-1/2/3, Lead-k*, Oracle) — tự chạy khi mỗi tập test sẵn sàng"),
code(r'''
from bnsum.stats import lead_k, greedy_oracle
from bnsum.metrics import corpus_rouge
def write_preds(path, ids, preds, refs):
    tmp = os.path.join(os.path.dirname(path), '.' + os.path.basename(path) + '.tmp')
    pd.DataFrame({'id': ids, 'prediction': preds, 'reference': refs}).to_json(tmp, orient='records', lines=True, force_ascii=False)
    os.replace(tmp, path)
DO_BASELINES = (WORKER_ID == 0 and ROLE == 'train')    # chỉ một phiên tạo baseline
KSTAR = {}
def baselines(te):
    if not DO_BASELINES:
        return
    base = 'bn' if te == 'bn_temporal' else te
    if base not in KSTAR:
        v = get(base, 'validation').sample(n=min(2000, len(get(base, 'validation'))), random_state=0)
        KSTAR[base] = max((1, 2, 3), key=lambda k: corpus_rouge([lead_k(a, k) for a in v.article], v.summary.tolist())['rouge2'].mean())
    d_ = get(te, 'test')
    systems = {'lead-1': lambda a: lead_k(a, 1), 'lead-2': lambda a: lead_k(a, 2), 'lead-3': lambda a: lead_k(a, 3),
               'lead-kstar': lambda a: lead_k(a, KSTAR[base])}
    for s_, fn in systems.items():
        o = f'{RUNS}/{s_}__none'; os.makedirs(o, exist_ok=True)
        if not os.path.exists(f'{o}/preds_{te}.jsonl'):
            write_preds(f'{o}/preds_{te}.jsonl', d_.id, [fn(a) for a in d_.article], d_.summary)
    o = f'{RUNS}/oracle__none'; os.makedirs(o, exist_ok=True)
    if not os.path.exists(f'{o}/preds_{te}.jsonl'):
        write_preds(f'{o}/preds_{te}.jsonl', d_.id, [greedy_oracle(a, s)['oracle'] for a, s in zip(d_.article, d_.summary)], d_.summary)
for te in ('xlsum', 'vietnews'):
    baselines(te)
print('k* =', KSTAR)
'''),
md("## 4 · Chia việc cho các phiên GPU (cố định, cân tải) → fine-tune → decode → chấm CPU chạy nền"),
code(r'''
from datasets import Dataset
from bnsum.train import TrainConfig, DecodeConfig, train_safely, generate, load_model_and_tokenizer, unsegment
import hashlib
N_MATCHED = len(get('xlsum', 'train'))
PRESETS = {'pilot': dict(max_train={n_: 20000 for n_ in TRAIN_ORDER}, epochs=1, eval_steps=500),
           'matched': dict(max_train={n_: N_MATCHED for n_ in TRAIN_ORDER}, epochs=3, eval_steps=1000),
           'capped': dict(max_train={'bn': 200000, 'vietnews': 200000, 'xlsum': None}, epochs=2, eval_steps=2000)}
P = PRESETS[PRESET]
# ---- danh sách lượt chạy + chia cố định cho N phiên (thuật toán LPT, không phụ thuộc thời điểm chạy) ----
JOBS = [(mk, ts, SEEDS[0], '', P['max_train'][ts]) for ts in TRAIN_ORDER for mk in MODELS]
JOBS += [(mk, 'bn', s_, f'-s{s_}', P['max_train']['bn']) for mk, ss in SEED_VARIANCE.items() for s_ in ss]
if RUN_SCALE:
    cap = P['max_train']['bn'] or len(get('bn', 'train'))
    JOBS += [('vit5-base', 'bn', SEEDS[0], f'-frac{int(f_ * 100)}', int(f_ * cap)) for f_ in SCALE_FRACTIONS]
# giờ GPU tương đối / lượt (đo ở pilot trên RTX PRO 6000: train + decode 4 tập test)
COST = {'vit5-base': 1.0, 'bartpho-syllable': 1.6, 'bartpho-word': 1.7, 'mt5-base': 1.8, 'vit5-large': 2.6, 'mbart-large-50': 2.6}
job_name = lambda j: f'{j[0]}{j[3]}__{j[1]}'
load, OWNER = [0.0] * N_WORKERS, {}
for j in sorted(JOBS, key=lambda j: (-COST[j[0]] * (j[4] or 1) / (P['max_train'][j[1]] or 1), job_name(j))):
    w = min(range(N_WORKERS), key=lambda k: (load[k], k)); OWNER[job_name(j)] = w; load[w] += COST[j[0]]
MY_JOBS = [j for j in JOBS if OWNER[job_name(j)] == WORKER_ID] if ROLE == 'train' else []
print('tải tương đối theo phiên:', [round(x, 1) for x in load])
print(f'phiên {WORKER_ID}:', [job_name(j) for j in MY_JOBS])

def split_file(te):
    base = 'bn' if te == 'bn_temporal' else te
    return SPLITFILE[base].format('test_temporal' if te == 'bn_temporal' else 'test')
BG = []          # tiến trình chấm CPU chạy nền
def bg_score(preds_path, te):
    """ROUGE + proxy trung thực trên toàn bộ CPU, chạy nền trong lúc GPU làm lượt kế tiếp."""
    log = open(f'{LOGS}/cpuscore_w{WORKER_ID}.log', 'a')
    BG.append(subprocess.Popen([sys.executable, '-m', 'bnsum.scoring', '--preds', preds_path, '--split', split_file(te),
                                '--jobs', str(max(1, N_JOBS - 6))], stdout=log, stderr=log,
                               env={**os.environ, 'PYTHONPATH': '/content/lib'}))

def maybe_segment(d_, model_key):
    global SEG
    if not MODEL_REGISTRY[model_key]['segment']:
        return d_
    SEG = SEG or build_segmenter()
    cache = f'{DATA}/_seg_{SEG[1]}_{hashlib.md5("|".join(d_.id.astype(str)).encode()).hexdigest()[:12]}.parquet'
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    o = d_.copy(); o['article'] = [SEG[0](x) for x in d_.article]; o['summary'] = [SEG[0](x) for x in d_.summary]
    tmp = cache + '.tmp'; o.to_parquet(tmp, index=False); os.replace(tmp, cache); return o

def run(job):
    model_key, train_set, seed, tag, max_train = job
    name = job_name(job); out = f'{RUNS}/{name}'; os.makedirs(out, exist_ok=True)
    if all(os.path.exists(f'{out}/preds_{te}.jsonl') for te in TEST_SETS):
        return
    AB = auto_batch(model_key, GPU_GIB)
    final = f'{out}/model'
    if not os.path.exists(f'{final}/train_info.json'):
        tr = get(train_set, 'train')
        if max_train and len(tr) > max_train:
            tr = tr.sample(n=max_train, random_state=seed)
        va = get(train_set, 'validation').sample(n=min(VAL_N, len(get(train_set, 'validation'))), random_state=seed)
        tr, va = maybe_segment(tr, model_key), maybe_segment(va, model_key)
        cfg = TrainConfig(model_key=model_key, train_dataset=train_set, output_dir=f'{CKPT}/{name}', seed=seed,
                          num_train_epochs=P['epochs'], eval_steps=P['eval_steps'], max_source_tokens=MAX_SRC,
                          max_target_tokens=MAX_TGT, max_eval_samples=VAL_N,
                          per_device_batch=AB['per_device_batch'], grad_ckpt=AB['grad_ckpt'])
        info = train_safely(cfg, Dataset.from_pandas(tr[['article', 'summary']], preserve_index=False),
                            Dataset.from_pandas(va[['article', 'summary']], preserve_index=False), final_dir=final)
        print(f"{name}: trained in {info['train_seconds'] / 3600:.2f} h (batch {info['per_device_batch']}x{info['grad_accum']})")
    model, tok = load_model_and_tokenizer(model_key, final)
    for te in TEST_SETS:
        pf = f'{out}/preds_{te}.jsonl'
        if os.path.exists(pf):
            continue
        baselines(te)                       # (chờ notebook A nếu là tập test BN)
        d_ = get(te, 'test'); x = maybe_segment(d_, model_key); t0 = time.time()
        preds = generate(model, tok, x.article.tolist(), DecodeConfig(max_new_tokens=MAX_TGT, batch_size=AB['decode_batch']),
                         max_src=MAX_SRC)
        preds = [unsegment(p) for p in preds] if MODEL_REGISTRY[model_key]['segment'] else preds
        write_preds(pf, d_.id, preds, d_.summary)
        json.dump({'decode_seconds': time.time() - t0, 'n': len(d_)}, open(f'{out}/decode_{te}.json', 'w'))
        bg_score(pf, te)
    del model; gc.collect(); torch.cuda.empty_cache()
    if not KEEP_MODELS:
        for f in os.listdir(final):
            if f != 'train_info.json':
                p = os.path.join(final, f); shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)

import traceback, datetime
def status(msg):
    """Nhật ký tiến độ trên Drive (xem từ xa được)."""
    with open(f'{LOGS}/status_w{WORKER_ID}.log', 'a') as f_:
        f_.write(f"{datetime.datetime.utcnow():%Y-%m-%d %H:%M:%S} UTC {msg}\n")
FAILED = []
for job in MY_JOBS:
    status(f'start {job_name(job)}')
    try:
        run(job)
        status(f'done  {job_name(job)}')
    except Exception as e:                      # một mô hình lỗi không làm dừng các lượt còn lại
        FAILED.append(job_name(job)); tb = traceback.format_exc()
        status(f'FAIL  {job_name(job)}: {e!r}')
        open(f'{LOGS}/errors_w{WORKER_ID}.log', 'a').write(f"\n=== {job_name(job)} ===\n{tb}")
        print(f'LỖI ở {job_name(job)} -> ghi vào _logs/errors_w{WORKER_ID}.log, chuyển sang lượt kế tiếp'); print(tb[-1500:])
        gc.collect(); torch.cuda.empty_cache()
if FAILED:
    print('Các lượt lỗi:', FAILED, '-> sửa rồi Run all lại (các lượt đã xong được bỏ qua)')
if DO_BASELINES:
    for te in TEST_SETS:
        baselines(te)
        for b in ('lead-1', 'lead-2', 'lead-3', 'lead-kstar', 'oracle'):
            if not os.path.exists(f'{RUNS}/{b}__none/cpuscore_{te}.parquet'):
                bg_score(f'{RUNS}/{b}__none/preds_{te}.jsonl', te)
if ROLE == 'train' and not FAILED:
    json.dump({'worker': WORKER_ID, 'jobs': [job_name(j) for j in MY_JOBS], 'time': time.time()},
              open(f'{RUNS}/_worker{WORKER_ID}_of{N_WORKERS}_done.json', 'w'))
    print(f'phiên {WORKER_ID}: huấn luyện xong {len(MY_JOBS)} lượt')
'''),
code(r'''
# ---- Ước tính thời gian từ tốc độ đã đo (mọi preset; chỉ để tham khảo) --------------------
rows = []
for f in glob.glob(f'{PROJECT}/runs/*/*/model/train_info.json'):
    i = json.load(open(f))
    dec = sum(json.load(open(g))['decode_seconds'] for g in glob.glob(os.path.dirname(os.path.dirname(f)) + '/decode_*.json'))
    rows.append({'model': i['model_key'], 'samples_per_s': i['global_steps'] * i['per_device_batch'] * i['grad_accum'] / i['train_seconds'],
                 'decode_h': dec / 3600})
if rows:
    thr = pd.DataFrame(rows).groupby('model').median()
    print(thr.round(2))
    per = {job_name(j): (min(j[4] or 1e12, len(get(j[1], 'train'))) * P['epochs'] / thr.samples_per_s.get(j[0], np.nan) / 3600
                         + thr.decode_h.get(j[0], np.nan)) for j in JOBS}
    for w in range(N_WORKERS):
        print(f'phiên {w}: ~{np.nansum([h for n_, h in per.items() if OWNER[n_] == w]):.1f} giờ GPU (ước tính)')
'''),
md("## 5 · Chấm điểm trên GPU (BERTScore, NLI) — ghép với phần CPU đã chạy nền"),
code(r'''
from bnsum.scoring import score_cpu, score_gpu, final_path
from bnsum.metrics import corpus_rouge
from bnsum.text import syllables
import bert_score
from transformers import AutoModelForSequenceClassification
for p_ in BG:
    p_.wait()                                  # đợi các tiến trình chấm CPU của phiên này
NLI_NAME = 'MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7'
nli_tok = AutoTokenizer.from_pretrained(NLI_NAME)
nli_model = AutoModelForSequenceClassification.from_pretrained(NLI_NAME).cuda().eval()
lab = {v.lower(): k for k, v in nli_model.config.id2label.items()}
ORDER = [lab['entailment'], lab['neutral'], lab['contradiction']]
@torch.no_grad()
def nli_fn(prem, hyp):
    enc = nli_tok(prem, hyp, truncation=True, max_length=512, padding=True, return_tensors='pt').to('cuda')
    return torch.softmax(nli_model(**enc).logits.float(), -1)[:, ORDER].cpu().numpy()
BS = bert_score.BERTScorer(model_type='xlm-roberta-large', batch_size=256 if GPU_GIB >= 39 else 64, device='cuda')
bs_fn = lambda h, r: BS.score(h, r)[2].numpy()

def mine(f):
    run_ = f.split('/')[-2]
    if ROLE == 'score':
        return True
    if run_.endswith('__none'):
        return DO_BASELINES
    return OWNER.get(run_, -1) == WORKER_ID
def score_pending():
    n = 0
    for f in sorted(glob.glob(f'{RUNS}/*/preds_*.jsonl')):
        te = os.path.basename(f)[6:-6]
        if not mine(f) or os.path.exists(final_path(f)):
            continue
        score_gpu(f, split_file(te), bs_fn, nli_fn, nli_n=NLI_N); n += 1
        print('scored', f.split('/runs/')[1])
    return n
score_pending()
if ROLE == 'score':            # phiên phụ: chấm liên tục cho đến khi mọi phiên huấn luyện xong
    expected = {f'{RUNS}/{job_name(j)}/preds_{te}.jsonl' for j in JOBS for te in TEST_SETS}
    k = 0
    while True:
        done = all(os.path.exists(f'{RUNS}/_worker{w}_of{N_WORKERS}_done.json') for w in range(N_WORKERS))
        if done and all(os.path.exists(final_path(f)) for f in expected) and score_pending() == 0:
            break
        k += 1
        if k % 2 == 0:
            drive.mount('/content/drive', force_remount=True)   # thấy file do phiên khác ghi
        if score_pending() == 0:
            print(f'… chờ file dự đoán mới ({time.strftime("%H:%M")})'); time.sleep(600)
print('chấm điểm xong cho phiên này')
'''),
code(r'''
# ---- kiểm tra: ROUGE tiếng Việt của bnsum == rouge-score dùng cùng tokenizer ----------
from rouge_score import rouge_scorer
class Tok:
    def tokenize(self, s): return syllables(s)
rs = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], tokenizer=Tok())
fs = sorted(glob.glob(f'{RUNS}/*__xlsum/preds_xlsum.jsonl'))
if fs:
    p = pd.read_json(fs[0], lines=True).head(500); ours = corpus_rouge(p.prediction.tolist(), p.reference.tolist())
    ref = [rs.score(r_, h) for h, r_ in zip(p.prediction, p.reference)]
    for k in ('rouge1', 'rouge2', 'rougeL'):
        diff = np.abs(ours[k] - 100 * np.array([x[k].fmeasure for x in ref])).max(); print(k, 'max abs diff', diff); assert diff < 1e-6
'''),
code(r'''
# ---- tiến độ chung của mọi phiên ----------------------------------------------------------
st = []
for j in JOBS:
    o = f'{RUNS}/{job_name(j)}'
    st.append({'run': job_name(j), 'worker': OWNER[job_name(j)], 'trained': os.path.exists(f'{o}/model/train_info.json'),
               'decoded': sum(os.path.exists(f'{o}/preds_{te}.jsonl') for te in TEST_SETS),
               'scored': sum(os.path.exists(f'{o}/scores_{te}.parquet') for te in TEST_SETS)})
ST_ = pd.DataFrame(st); print(ST_.to_string(index=False))
print('XONG TOÀN BỘ' if (ST_.scored == len(TEST_SETS)).all() else 'chưa xong — các phiên khác vẫn đang chạy')
'''),
md("**Khi bảng tiến độ báo XONG TOÀN BỘ:** chạy notebook C (CPU) để ra bảng kết quả và phiếu chấm E5."),
]

# =========================================================================== C
C_SRC = open(os.path.join(ROOT, "scripts", "build_nb03.py"), encoding="utf-8").read()
C = [
md(r"""
# C · Bảng kết quả, kiểm định, đánh giá của người chấm (CPU)

**Runtime:** CPU (High-RAM). *Run all* được **bất cứ lúc nào**:
- §0 chạy ngay (không cần B): phân tích E2 (độ đồng thuận, chất lượng sapo, kiểm định) và vẽ lại hình độ dài.
- Các mục kết quả (§1–§7) tự bỏ qua nếu notebook B chưa có điểm; chạy lại C khi B báo *XONG TOÀN BỘ*.
"""),
*library_cells(),
md("## Cài đặt"),
code(SETUP),
md("## §0a · E2 — đánh giá sapo bởi 2 người chấm (Bảng chất lượng tham chiếu + Bảng đồng thuận)"),
code(r"""
from bnsum.annotation import read_sheet_xlsx
from bnsum.human_eval import e2_report, e2_examples
OUT = f'{PROJECT}/paper_out'; TAB = f'{OUT}/tables'; FIG = f'{OUT}/figures'
E2DIR = f'{PROJECT}/human_eval/E2'
SHEETS = sorted(f for f in glob.glob(f'{E2DIR}/*.xlsx') if not os.path.basename(f).startswith('_'))
if len(SHEETS) >= 2 and os.path.exists(f'{E2DIR}/_key.xlsx'):
    a_, b_ = read_sheet_xlsx(SHEETS[0]), read_sheet_xlsx(SHEETS[1]); key_ = pd.read_excel(f'{E2DIR}/_key.xlsx')
    S2 = e2_report(a_, b_, key_, TAB, OUT)
    print('mục đủ điểm:', S2['n_items'], '| bỏ do thiếu điểm:', S2['n_incomplete_dropped'])
    print('Krippendorff alpha:', {k: round(v['alpha'], 3) for k, v in S2['agreement'].items()})
    for d_, r_ in S2['by_corpus'].items():
        print(f"{d_:12s} n={r_['n']:3d} | cả 2 chấp nhận {100*r_['both_suitable'][0]:.1f}% "
              f"[{100*r_['both_suitable'][1]:.1f}-{100*r_['both_suitable'][2]:.1f}] | cả 2 loại {100*r_['both_rejected'][0]:.1f}% "
              f"| inform {r_['informativeness'][0]:.2f} faith {r_['faithfulness'][0]:.2f} coher {r_['coherence'][0]:.2f}")
    print(json.dumps(S2['tests'], indent=1)); print(json.dumps(S2.get('bn_by_outlet', {}), indent=1))
    for t_ in ('clickbait_teaser', 'hallucination', 'missing_subject'):
        print('\n#', t_); [print(' ', e['item_id'], e['source'], '|', e['reference'][:160]) for e in e2_examples(a_, b_, key_, t_)]
else:
    print('Chưa đủ 2 phiếu E2 đã chấm trong', E2DIR)
"""),
md("## §0b · Hoàn thiện gói metadata phát hành: cờ làm sạch, số âm tiết, mã hash, story group (thay cho việc chạy lại A)"),
code(r"""
import hashlib, pyarrow.parquet as pq
META = f'{DATA}/bn_vn3s_sum/metadata_only.parquet'; WORK = f'{PROJECT}/work'
WANT = ['had_source_prefix', 'had_author_tail', 'had_leading_sapo', 'n_captions_removed', 'n_dup_sentences_removed',
        'article_syllables', 'summary_syllables', 'article_md5', 'summary_md5', 'event_group']
if os.path.exists(META):
    have = set(pq.ParquetFile(META).schema.names)
    miss = [c for c in WANT if c not in have]
    if miss:
        print('bổ sung cột:', miss)
        M = pd.read_parquet(META)
        md5 = lambda t: hashlib.md5(str(t).encode('utf-8')).hexdigest()
        H = []
        for f in sorted(glob.glob(f'{WORK}/clean_*.parquet')):            # thứ tự shard = thứ tự notebook A đã dùng
            i_ = int(os.path.basename(f)[6:8])
            cols = pq.ParquetFile(f).schema.names
            d = pd.read_parquet(f, columns=[c for c in ['raw_id', 'drop_reason', 'article', 'summary'] + WANT if c in cols])
            d = d[d.drop_reason.isna()]
            h = pd.DataFrame({'id': 'bn-' + str(i_) + '-' + d.raw_id.astype(str)})
            for c in miss:
                if c == 'article_md5': h[c] = d.article.map(md5).values
                elif c == 'summary_md5': h[c] = d.summary.map(md5).values
                elif c in d: h[c] = d[c].values
            H.append(h); print(os.path.basename(f), len(h))
        H = pd.concat(H, ignore_index=True)
        M = M.merge(H, on='id', how='left')
        assert M['article_md5' if 'article_md5' in miss else 'id'].notna().all(), 'id không khớp với shard'
        if 'event_group' in miss:                                         # story group nằm trong các file split của A
            EG = pd.concat([pd.read_parquet(f'{DATA}/bn_vn3s_sum/{s_}.parquet', columns=['id', 'event_group'])
                            for s_ in ('train', 'validation', 'test', 'test_temporal')])
            M = M.merge(EG, on='id', how='left')
            print('event_group có cho', int(M.event_group.notna().sum()), '/', len(M), 'cặp (thiếu ở các cặp không thuộc split nào:',
                  M.loc[M.event_group.isna(), 'split'].value_counts().to_dict(), ')')
        t = pd.read_parquet(f'{DATA}/bn_vn3s_sum/test.parquet', columns=['id', 'article']).head(500)
        assert (t.article.map(md5).values == M.set_index('id').loc[t.id, 'article_md5'].values).all(), 'hash không khớp'
        tmp = META + '.tmp'; M.to_parquet(tmp, index=False); os.replace(tmp, META)
        print('metadata_only.parquet:', len(M), 'cặp,', len(M.columns), 'cột')
    else:
        print('metadata_only.parquet đã đủ cột')
else:
    print('Chưa có metadata_only.parquet (chạy notebook A trước)')
"""),
md("## §0e · Công bố metadata + nhãn người chấm lên Hugging Face (yêu cầu dữ liệu Option C của tạp chí)\n\nCần token **write**: Colab → Secrets → thêm `HF_TOKEN_WRITE`. Ô này tự loại mọi cột văn bản bài báo/sapo/ghi chú."),
code(r"""
from huggingface_hub import HfApi
PUBLISH = True                       # đặt False nếu chưa muốn công bố
DS_REPO = 'BaoNhan/BN-VN3S-Sum'
TEXT_COLS = {'article', 'reference', 'summary', 'sapo', 'title', 'body', 'text', 'comment', 'content', 'prediction'}
def drop_text(df):                                     # bỏ cột văn bản: theo tên, hoặc chuỗi dài (trung vị > 120 ký tự)
    long_ = [c for c in df.columns if df[c].dtype == object and df[c].astype(str).str.len().median() > 120]
    return df[[c for c in df.columns if c.lower() not in TEXT_COLS and c not in long_]]
REL = f'{OUT}/release'; os.makedirs(REL, exist_ok=True)
M = drop_text(pd.read_parquet(f'{DATA}/bn_vn3s_sum/metadata_only.parquet'))
assert not any(c in M.columns for c in ('article', 'summary', 'title')), 'metadata còn cột văn bản'
M.to_parquet(f'{REL}/metadata.parquet', index=False); print('metadata:', M.shape, list(M.columns))
if len(SHEETS) >= 2 and os.path.exists(f'{E2DIR}/_key.xlsx'):
    K = drop_text(pd.read_excel(f'{E2DIR}/_key.xlsx'))
    for i_, f_ in enumerate(SHEETS[:2], 1):
        A_ = drop_text(read_sheet_xlsx(f_)).merge(K, on='item_id', how='left')
        A_.insert(1, 'annotator', f'A{i_}')                               # ẩn danh
        A_.to_csv(f'{REL}/reference_audit_annotator{i_}.csv', index=False); print('annotator', i_, A_.shape, list(A_.columns))
CARD = '\n'.join([
    '---', 'license: cc-by-4.0', 'language: [vi]', 'task_categories: [summarization]',
    'pretty_name: BN-VN3S-Sum (metadata and annotations)', '---',
    '# BN-VN3S-Sum: metadata and human annotations', '',
    'Metadata package of the BN-VN3S-Sum Vietnamese news summarization dataset (identifiers, URLs, outlets, dates, '
    'topic labels, split and story-group assignments, cleaning and overlap flags, content hashes) and the anonymized '
    'labels of the two annotators of the reference audit.', '',
    '**No article or sapo text is included**: the texts belong to VnExpress, Dân Trí and VietNamNet. '
    'The code that rebuilds the pairs is at https://github.com/chaubaonhan/BN-VN3S-Sum.', ''])
open(f'{REL}/README.md', 'w').write(CARD)
if PUBLISH:
    api = HfApi(token=userdata.get('HF_TOKEN_WRITE'))
    api.create_repo(DS_REPO, repo_type='dataset', exist_ok=True, private=False)
    api.upload_folder(folder_path=REL, repo_id=DS_REPO, repo_type='dataset', commit_message='Release metadata and annotations')
    print('Đã công bố: https://huggingface.co/datasets/' + DS_REPO)
"""),
md("## §0d · Kiểm chứng các proxy trung thực trên 286 sapo đã được người chấm (cần GPU/CPU, ~5–10 phút)"),
code(r"""
from bnsum.human_eval import proxy_validation
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
if len(SHEETS) >= 2:
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    NLI_NAME = 'MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7'
    nli_tok = AutoTokenizer.from_pretrained(NLI_NAME)
    nli_model = AutoModelForSequenceClassification.from_pretrained(NLI_NAME).to(dev).eval()
    lab_ = {v.lower(): k for k, v in nli_model.config.id2label.items()}; ORDER_ = [lab_['entailment'], lab_['neutral'], lab_['contradiction']]
    print('id2label:', nli_model.config.id2label)
    @torch.no_grad()
    def nli_fn(prem, hyp):
        enc = nli_tok(prem, hyp, truncation=True, max_length=512, padding=True, return_tensors='pt').to(dev)
        return torch.softmax(nli_model(**enc).logits.float(), -1)[:, ORDER_].cpu().numpy()
    # kiểm tra nhanh: một câu so với chính nó phải được 'entailment' rất cao
    from bnsum.text import split_sentences
    s_ = [x for a in a_.article.head(20) for x in split_sentences(a)][:40]
    pr_ = nli_fn(s_, s_); print('câu giống hệt nhau: P(entail) TB = %.3f, P(entail)-P(contra) TB = %.3f' % (pr_[:, 0].mean(), (pr_[:, 0] - pr_[:, 2]).mean()))
    PV = proxy_validation(a_, b_, TAB, nli_fn=nli_fn)
    PV.to_csv(f'{OUT}/proxy_validation.csv', index=False); print(PV.round(3))
"""),
md("## §0c · Vẽ lại hình độ dài (chú thích đặt trên, không che dữ liệu)"),
code(r"""
from bnsum import plots
from bnsum.text import syllables
def _len_frame(path_glob):
    d = pd.concat([pd.read_parquet(f, columns=['article', 'summary']) for f in sorted(glob.glob(path_glob))], ignore_index=True)
    return pd.DataFrame({'article_syllables': [len(syllables(x)) for x in d.article],
                         'summary_syllables': [len(syllables(x)) for x in d.summary]})
META = f'{DATA}/bn_vn3s_sum/metadata_only.parquet'
if os.path.exists(META):
    FR = {'BN-VN3S-Sum': pd.read_parquet(META, columns=['article_syllables', 'summary_syllables']),
          'VietNews': _len_frame(f'{DATA}/vietnews/[tv]*.parquet'), 'XL-Sum (vi)': _len_frame(f'{DATA}/xlsum_vi/[tv]*.parquet')}
    plots.length_distributions(FR, f'{FIG}/fig_lengths.pdf')
    print({k: len(v) for k, v in FR.items()}, '->', f'{FIG}/fig_lengths.pdf / .png')
else:
    print('Chưa có metadata_only.parquet (chạy notebook A trước)')
"""),
]
# reuse the analysis cells of the former notebook 03 (dry-run tested); result cells are skipped until B has scores
exec(compile(C_SRC.replace("from nb_common import SETUP, code, md, write", "").replace('write("notebooks/03_analysis_tables_CPU.ipynb", cells)', "").replace('print("ok", len(cells))', ""), "nb03", "exec"), globals())
import textwrap as _tw
for k_, c in enumerate(cells[2:]):   # skip old title + old setup
    if c["cell_type"] == "code" and k_ > 0:      # k_ == 0 is the config cell that defines HAVE_RESULTS
        body = "".join(c["source"])
        c = code("if HAVE_RESULTS:\n" + _tw.indent(body, "    ", lambda l: True) + "\nelse:\n    print('bỏ qua: chưa có kết quả B')")
    C.append(c)

if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True)
    for f in glob.glob(os.path.join(ROOT, "notebooks", "*.ipynb")):
        os.remove(f)
    write(os.path.join(ROOT, "notebooks", "A_build_dataset_EDA_CPU.ipynb"), A)
    write(os.path.join(ROOT, "notebooks", "B_benchmark_A100.ipynb"), B, gpu=True)
    write(os.path.join(ROOT, "notebooks", "C_analysis_human_eval_CPU.ipynb"), C)
    print("A", len(A), "B", len(B), "C", len(C))
