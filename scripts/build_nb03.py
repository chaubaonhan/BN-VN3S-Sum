from nb_common import SETUP, code, md, write

cells = [
md(r'''
# 03 · Results tables, significance, robustness, human-evaluation sheets and agreement

**Runtime:** Colab CPU (High-RAM). Re-run §6 after the annotators return their sheets.
Writes `paper_out/numbers_results.tex`, `paper_out/tables/table{2..7}*.tex`, figures, and **`paper_out/for_claude_02.zip`**.
'''),
code(SETUP),
code(r'''
import pandas as pd, numpy as np
from bnsum import results, plots
from bnsum.report import latex_table, write_macros, save_json, fmt_ci
PRESET = 'matched'                 # must match notebook 02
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
    print('Chưa có kết quả của notebook B -> bỏ qua các mục kết quả (§1–§5, §7); §0 (E2, hình) vẫn chạy.')
'''),
md("## 1 · Table 3 — in-domain benchmark with 95% bootstrap CIs and paired tests against the best system"),
code(r'''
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
'''),
md("## 2 · Table 4 — cross-dataset matrix (train on A, test on B) and relative drop"),
code(r'''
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
'''),
md("## 3 · Table 5 — robustness on BN-VN3S-Sum by outlet, year and input length"),
code(r'''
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
'''),
md("## 3b · Does train–test overlap inflate scores? (same systems, test documents without a near-duplicate in training)"),
code(r'''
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
    display(TO)
else:
    print('overlap_flags.parquet not found (re-run notebook 01 §5)')
'''),
md("## 4 · Seed variance, learning curve, training/compute table"),
code(r'''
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
'''),
md("## 5 · E5 — blinded error-analysis sheets (best Vietnamese and best multilingual model per dataset)"),
code(r'''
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
'''),
md("## 6 · After annotation: Table 2 (reference quality), Table 6 (error taxonomy), agreement, proxy validation"),
code(r'''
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
    print(study, 'done'); display(tab)
'''),
md("## 7 · Xuất số liệu, bảng và hình cho paper"),
code(r'''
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
'''),
]

write("notebooks/03_analysis_tables_CPU.ipynb", cells)
print("ok", len(cells))
