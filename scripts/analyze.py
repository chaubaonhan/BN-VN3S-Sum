"""Result tables, bootstrap intervals, paired tests and the reference audit (CPU).

    python scripts/analyze.py

The result sections are skipped until run_benchmark.py has written its scores.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

PROJECT = os.environ.get('BNSUM_HOME', 'outputs')      # shared by the three scripts
DATA = f'{PROJECT}/data'; OUT = f'{PROJECT}/paper_out'; FIG = f'{OUT}/figures'; TAB = f'{OUT}/tables'
for d in (PROJECT, DATA, OUT, FIG, TAB):
    os.makedirs(d, exist_ok=True)
N_JOBS = os.cpu_count()


# %% reference audit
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


# %% metadata package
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
        for f in sorted(glob.glob(f'{WORK}/clean_*.parquet')):            # thứ tự shard = thứ tự build_dataset.py đã dùng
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
    print('Chưa có metadata_only.parquet (chạy build_dataset.py trước)')


# %% validation of the faithfulness proxies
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


# %% length figure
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
    print('Chưa có metadata_only.parquet (chạy build_dataset.py trước)')


# %% benchmark scores
import pandas as pd, numpy as np
from bnsum import results, plots
from bnsum.report import latex_table, write_macros, save_json, fmt_ci
PRESET = 'matched'                 # must match run_benchmark.py
RUNS = f'{PROJECT}/runs/{PRESET}'
OUT = f'{PROJECT}/paper_out'; TAB = f'{OUT}/tables'; FIG = f'{OUT}/figures'
DS = {'bn': 'BN-VN3S-Sum', 'bn_temporal': 'BN-VN3S-Sum (temporal)', 'vietnews': 'VietNews', 'xlsum': 'XL-Sum (vi)'}
SYS = {'lead-3': 'Lead-3', 'lead-kstar': 'Lead-$k^*$', 'oracle': 'Oracle (upper bound)', 'vit5-base': 'ViT5-base',
       'vit5-large': 'ViT5-large', 'bartpho-syllable': 'BARTpho-syllable', 'bartpho-word': 'BARTpho-word',
       'mt5-base': 'mT5-base', 'mbart-large-50': 'mBART-large-50'}
VI_MODELS = ['vit5-base', 'vit5-large', 'bartpho-syllable', 'bartpho-word']
ML_MODELS = ['mt5-base', 'mbart-large-50']
MAC = {}
HAVE_RESULTS = len(glob.glob(f'{RUNS}/*/scores_*.parquet')) > 0
if HAVE_RESULTS:
    SC = results.load_scores(RUNS)
    TABLE = results.summary_table(SC)
    TABLE.to_csv(f'{OUT}/all_results_with_ci.csv', index=False)
    print(SC.groupby(['system', 'train', 'test']).size().unstack())
else:
    print('Chưa có kết quả của run_benchmark.py -> bỏ qua các mục kết quả (§1–§5, §7); §0 (E2, hình) vẫn chạy.')


# %% in-domain results with intervals and paired tests
if HAVE_RESULTS:
    rows, sig_all = [], []
    for te in ['bn', 'vietnews', 'xlsum']:
        ind = TABLE[(TABLE.test == te) & ((TABLE.train == te) | (TABLE.train == 'none'))]
        ind = ind[ind.system.isin(SYS)]
        neural = SC[(SC.test == te) & (SC.train == te) & SC.system.isin(VI_MODELS + ML_MODELS)]
        sig = results.significance_vs_best(neural, te, te, 'rouge2')
        sig['test'] = te; sig_all.append(sig)
        best = sig['best'].iloc[0] if len(sig) else None
        tied = set(sig.loc[sig.p_holm >= 0.05, 'system']) if len(sig) else set()
        for _, r in ind.sort_values('system', key=lambda s: s.map(list(SYS).index)).iterrows():
            mark = r'$^\star$' if r.system == best else (r'$^\dagger$' if r.system in tied else '')
            rows.append({'Dataset': DS[te], 'System': SYS[r.system] + mark,
                         'R-1': r.rouge1, 'R-2': r.rouge2, 'R-L': r.rougeL, 'BERTScore': r.get('bertscore_f1', np.nan),
                         'Novel num. (%)': r.get('has_novel_number', np.nan), 'Novel ent. (%)': r.get('has_novel_entity', np.nan),
                         'NLI': r.get('nli_support', np.nan), 'Len.': r.get('pred_syllables', np.nan)})
        if best:
            b = ind[ind.system == best].iloc[0]
            MAC[f'res.{te}.best'] = SYS[best]; MAC[f'res.{te}.bestrtwo'] = b.rouge2
            MAC[f'res.{te}.bestrtwolo'] = b.rouge2_lo; MAC[f'res.{te}.bestrtwohi'] = b.rouge2_hi
            l3 = ind[ind.system == 'lead-3']
            if len(l3): MAC[f'res.{te}.leadthreertwo'] = l3.rouge2.iloc[0]
            orc = ind[ind.system == 'oracle']
            if len(orc): MAC[f'res.{te}.oraclertwo'] = orc.rouge2.iloc[0]
    T3 = pd.DataFrame(rows)
    latex_table(T3, f'{TAB}/table3_indomain.tex', decimals=2, col_format='llrrrrrrrr')
    pd.concat(sig_all).to_csv(f'{OUT}/significance_indomain.csv', index=False)
    T3
else:
    print('bỏ qua: chưa có kết quả benchmark')


# %% cross-dataset results
if HAVE_RESULTS:
    order = ['bn', 'bn_temporal', 'vietnews', 'xlsum']
    cm_rows = []
    for m in VI_MODELS + ML_MODELS:
        mat = results.cross_matrix(TABLE, m, 'rouge2', order)
        drop = results.relative_drop(mat[[c for c in mat.columns if c in mat.index]])
        for tr in mat.index:
            cm_rows.append({'Model': SYS[m], 'Train': DS[tr], **{DS[c]: mat.loc[tr, c] for c in mat.columns}})
            for c in drop.columns:
                if tr != c and pd.notna(drop.loc[tr, c]):
                    MAC[f'xd.{m}.{tr}.{c}.drop'] = drop.loc[tr, c]
    T4 = pd.DataFrame(cm_rows)
    latex_table(T4, f'{TAB}/table4_cross_dataset.tex', col_format='ll' + 'r' * (T4.shape[1] - 2))
    # temporal gap on BN: in-time test vs. out-of-time test, same model
    for m in VI_MODELS + ML_MODELS:
        a = TABLE[(TABLE.system == m) & (TABLE.train == 'bn') & (TABLE.test == 'bn')]
        b = TABLE[(TABLE.system == m) & (TABLE.train == 'bn') & (TABLE.test == 'bn_temporal')]
        if len(a) and len(b):
            MAC[f'tmp.{m}.gap'] = a.rouge2.iloc[0] - b.rouge2.iloc[0]
    T4
else:
    print('bỏ qua: chưa có kết quả benchmark')


# %% results by outlet, year and length
if HAVE_RESULTS:
    bn = SC[SC.train.isin(['bn', 'none']) & SC.test.isin(['bn', 'bn_temporal'])].copy()
    bn['len_bin'] = results.bucketize(bn, 'article_syllables', 3, ['short', 'medium', 'long'])
    top = (TABLE[(TABLE.train == 'bn') & (TABLE.test == 'bn') & TABLE.system.isin(VI_MODELS + ML_MODELS)]
           .sort_values('rouge2', ascending=False).system.head(3).tolist())
    sub = bn[bn.system.isin(top + ['lead-3'])]
    by_src = results.robustness(sub[sub.test == 'bn'], 'source_name')
    sub = sub.assign(year=pd.to_numeric(sub['year'], errors='coerce').astype('Int64'))
    by_year = results.robustness(sub, 'year')
    by_len = results.robustness(sub[sub.test == 'bn'], 'len_bin')
    T5 = pd.concat({'Outlet': by_src, 'Year': by_year, 'Length': by_len}, axis=1)
    T5.columns = [f'{a}: {b}' for a, b in T5.columns]
    T5 = T5.reset_index().rename(columns={'system': 'System'}); T5['System'] = T5['System'].map(SYS)
    latex_table(by_src.reset_index().rename(columns={'system': 'System'}).assign(System=lambda d: d.System.map(SYS)), f'{TAB}/table5a_by_outlet.tex')
    latex_table(by_year.reset_index().rename(columns={'system': 'System'}).assign(System=lambda d: d.System.map(SYS)), f'{TAB}/table5b_by_year.tex')
    latex_table(by_len.reset_index().rename(columns={'system': 'System'}).assign(System=lambda d: d.System.map(SYS)), f'{TAB}/table5c_by_length.tex')
    plots.score_by_bucket(sub[sub.system.isin(top)].assign(system=lambda d: d.system.map(SYS)), f'{FIG}/fig_rouge2_by_year.pdf',
                          'year', 'rouge2', xlabel='Publication year')
    T5
else:
    print('bỏ qua: chưa có kết quả benchmark')


# %% test documents without a near-duplicate in training
if HAVE_RESULTS:
    OVF = f'{PROJECT}/data/overlap_flags.parquet'
    if os.path.exists(OVF):
        FL = pd.read_parquet(OVF)
        own = FL[FL.check.str.endswith('_in_own_train')]
        dirty = set(own.loc[own.flagged, 'id'])
        rows = []
        for te in ['bn', 'vietnews', 'xlsum']:
            s_ = SC[(SC.test == te) & (SC.train == te) & SC.system.isin(VI_MODELS + ML_MODELS)]
            for sysn, g in s_.groupby('system'):
                clean = g[~g.id.isin(dirty)]
                rows.append({'Test set': DS[te], 'System': SYS[sysn], 'R-2 (all)': g.rouge2.mean(),
                             'R-2 (no overlap)': clean.rouge2.mean(), 'Docs removed': len(g) - len(clean)})
                MAC[f'ovlclean.{te}.{sysn}.diff'] = g.rouge2.mean() - clean.rouge2.mean()
        TO = pd.DataFrame(rows)
        latex_table(TO, f'{TAB}/table_overlap_clean.tex', col_format='llrrr')
        print(TO)
    else:
        print('overlap_flags.parquet not found (run build_dataset.py)')
else:
    print('bỏ qua: chưa có kết quả benchmark')


# %% seed variance, learning curve, compute
if HAVE_RESULTS:
    seed = TABLE[TABLE.system.str.match(r'vit5-base(-s\d+)?$') & (TABLE.train == 'bn') & (TABLE.test == 'bn')]
    if len(seed) > 1:
        MAC['seed.vitfivebase.rtwo.mean'] = seed.rouge2.mean(); MAC['seed.vitfivebase.rtwo.std'] = seed.rouge2.std(ddof=1)
        MAC['seed.vitfivebase.n'] = len(seed)
    lc = TABLE[TABLE.system.str.contains('-frac') & (TABLE.test == 'bn')].copy()
    if len(lc):
        lc['fraction'] = lc.system.str.extract(r'frac(\d+)').astype(float)[0] / 100
        lc['system'] = 'ViT5-base'
        plots.learning_curve(lc, f'{FIG}/fig_learning_curve.pdf')
    info = []
    for f in glob.glob(f'{RUNS}/*/model/train_info.json'):
        i = json.load(open(f)); run = f.split('/')[-3]
        dec = sum(json.load(open(g))['decode_seconds'] for g in glob.glob(f'{RUNS}/{run}/decode_*.json'))
        info.append({'Model': SYS.get(i['model_key'], i['model_key']), 'Train set': DS[i['train_dataset']], 'Params (M)': i['n_params'] / 1e6,
                     'LR': i['lr'], 'Batch (eff.)': i['per_device_batch'] * i['grad_accum'], 'Train pairs': i['n_train'],
                     'Steps': i['global_steps'], 'Train h': i['train_seconds'] / 3600, 'Decode h': dec / 3600, 'GPU': i['gpu']})
    T7 = pd.DataFrame(info)
    if len(T7):
        T7 = T7.sort_values(['Model', 'Train set'])
        latex_table(T7, f'{TAB}/table7_compute.tex', col_format='llrrrrrrrl')
        MAC['compute.total.train.hours'] = T7['Train h'].sum(); MAC['compute.total.decode.hours'] = T7['Decode h'].sum()
    T7
else:
    print('bỏ qua: chưa có kết quả benchmark')


# %% error-analysis sheets
if HAVE_RESULTS:
    from bnsum.annotation import make_sheet, write_sheet_xlsx
    E5_PER_CELL, E5_ANNOTATORS = 30, ['nguoi_cham_1', 'nguoi_cham_2']   # 3 tập x 2 hệ thống x 30 = 180 mẫu / người
    E5DIR = f'{PROJECT}/human_eval/E5'; os.makedirs(E5DIR, exist_ok=True)
    items = []
    for te in ['bn', 'vietnews', 'xlsum']:
        t = TABLE[(TABLE.test == te) & (TABLE.train == te)]
        pick = [t[t.system.isin(g)].sort_values('rouge2').system.iloc[-1] for g in (VI_MODELS, ML_MODELS) if t.system.isin(g).any()]
        ids = SC[(SC.test == te) & (SC.train == te) & (SC.system == pick[0])].id.sample(E5_PER_CELL, random_state=3)
        for s in pick:
            p = pd.read_json(f'{RUNS}/{s}__{te}/preds_{te}.jsonl', lines=True).set_index('id').loc[ids]
            items.append(p.reset_index().assign(system=s, test=te))
    items = pd.concat(items)
    arts = pd.concat([pd.read_parquet(f'{PROJECT}/data/{d}/test.parquet')[['id', 'article']]
                      for d in ('bn_vn3s_sum', 'vietnews', 'xlsum_vi')]).drop_duplicates('id').set_index('id')
    items['article'] = arts.loc[items.id, 'article'].values
    items = items.rename(columns={'prediction': 'output'})
    if not os.path.exists(f'{E5DIR}/_key.xlsx'):
        for k, v in make_sheet(items[['id', 'system', 'test', 'article', 'reference', 'output']], E5_ANNOTATORS, with_output=True).items():
            if k == '_key':
                v.to_excel(f'{E5DIR}/_key.xlsx', index=False)
            else:
                write_sheet_xlsx(v, f'{E5DIR}/{k}.xlsx', 'E5')
    print(len(items), 'items ->', E5DIR)
else:
    print('bỏ qua: chưa có kết quả benchmark')


# %% annotated sheets: agreement and error taxonomy
if HAVE_RESULTS:
    from bnsum.annotation import agreement, ERROR_TAGS, LIKERT, read_sheet_xlsx
    from scipy.stats import spearmanr
    def load_sheets(d):
        s = {os.path.basename(f)[:-5]: (pd.read_excel(f) if os.path.basename(f).startswith('_') else read_sheet_xlsx(f))
             for f in glob.glob(f'{d}/*.xlsx')}
        ann_ = [k for k in s if not k.startswith('_')]
        if len(ann_) < 2 or '_key' not in s:
            return None
        return s if all(s[k][LIKERT[0]].notna().any() for k in ann_) else None
    for study, d in (('E5', f'{PROJECT}/human_eval/E5'),):   # E2 is reported in §0 (bnsum.human_eval)
        sh = load_sheets(d)
        if sh is None:
            print(study, 'not annotated yet'); continue
        ag = agreement(sh); ag.to_csv(f'{OUT}/agreement_{study}.csv', index=False)
        latex_table(ag.round(3), f'{TAB}/table_agreement_{study}.tex')
        ann = [k for k in sh if not k.startswith('_')]
        num = lambda x: pd.to_numeric(x, errors='coerce')
        avg = sum(sh[a].set_index('item_id')[LIKERT + [c for c in ERROR_TAGS] + (['suitable'] if study == 'E2' else [])].apply(num)
                  for a in ann) / len(ann)
        key = sh['_key'].set_index('item_id')
        m = avg.join(key)
        grp = 'dataset' if study == 'E2' else ['test', 'system']
        agg = m.groupby(grp)[LIKERT + (['suitable'] if study == 'E2' else [])].mean()
        tags = (m[ERROR_TAGS].fillna(0) >= 0.5).groupby(m[grp] if isinstance(grp, str) else [m[g] for g in grp]).mean() * 100
        tab = agg.join(tags.add_suffix(' (%)')).reset_index()
        if study == 'E5':
            tab['test'] = tab['test'].map(DS); tab['system'] = tab['system'].map(SYS)
            tab = tab.rename(columns={'test': 'Test set', 'system': 'System'})
        tab.columns = [c.replace('_', ' ') for c in tab.columns]
        latex_table(tab.round(2), f'{TAB}/table{"2_reference_quality" if study == "E2" else "6_error_taxonomy"}.tex')
        if study == 'E2':
            for _, r in tab.iterrows():
                MAC[f'etwo.{r["dataset"]}.suitable'] = 100 * r['suitable']; MAC[f'etwo.{r["dataset"]}.faith'] = r['faithfulness']
        if study == 'E5':   # do the automatic faithfulness proxies agree with humans?
            sc = SC.set_index(['system', 'test', 'id'])
            mm = m.reset_index().set_index(['system', 'test', 'id']).join(sc[['has_novel_number', 'has_novel_entity', 'nli_support']], how='left')
            val = {c: spearmanr(mm['faithfulness'], mm[c], nan_policy='omit') for c in ('has_novel_number', 'has_novel_entity', 'nli_support')}
            PROXY = {'has_novel_number': 'Novel number (binary)', 'has_novel_entity': 'Novel name (binary)', 'nli_support': 'NLI support score'}
            pv = pd.DataFrame([{'Proxy': PROXY[c], 'Spearman rho': v.statistic, 'p': v.pvalue, 'n': int(mm[c].notna().sum())}
                               for c, v in val.items()])
            pv.to_csv(f'{OUT}/proxy_validation.csv', index=False); latex_table(pv.round(3), f'{TAB}/table_proxy_validation.tex', decimals=3)
            for c, v in val.items():
                MAC[f'proxy.{c}.rho'] = v.statistic
        print(study, 'done'); print(tab)
else:
    print('bỏ qua: chưa có kết quả benchmark')


# %% numbers, tables and figures
if HAVE_RESULTS:
    clean = {k.replace('_', '').replace('-', ''): v for k, v in MAC.items()}
    write_macros(clean, f'{OUT}/numbers_results.tex')
    save_json(MAC, f'{OUT}/results_summary.json')
    # 20 example outputs per in-domain system (for the qualitative discussion) -- plain files, no zip
    EXD = f'{OUT}/examples'; os.makedirs(EXD, exist_ok=True)
    for f in glob.glob(f'{RUNS}/*__*/preds_*.jsonl'):
        run_, te = f.split('/')[-2], os.path.basename(f)[6:-6]
        if run_.endswith('__' + te) or run_.endswith('__none'):
            pd.read_json(f, lines=True).head(20).to_json(f'{EXD}/{run_}_{te}.jsonl', orient='records', lines=True, force_ascii=False)
    print('Xong. Kết quả nằm trong', OUT)
else:
    print('bỏ qua: chưa có kết quả benchmark')
