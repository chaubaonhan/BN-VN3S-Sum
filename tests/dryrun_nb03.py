import json, sys, types, os, pickle, glob
import os
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd, numpy as np
sys.path.insert(0, os.path.join(REPO, 'src'))
pd.DataFrame.to_parquet = lambda self, p, index=True, **k: pickle.dump(self, open(p, 'wb'))
pd.read_parquet = lambda p, **k: pickle.load(open(p, 'rb'))
import builtins; builtins.display = print
PROJECT = '/tmp/bnsum_dry/proj3'; RUNS = f'{PROJECT}/runs/matched'
rng = np.random.RandomState(0)
systems = ['lead-3','lead-kstar','oracle','vit5-base','vit5-large','bartpho-syllable','bartpho-word','mt5-base','mbart-large-50','vit5-base-s43','vit5-base-s44']
tests = ['bn','bn_temporal','vietnews','xlsum']
ids = {t: [f'{t}-{i}' for i in range(120)] for t in tests}
for d, t in (('bn_vn3s_sum','bn'),('vietnews','vietnews'),('xlsum_vi','xlsum')):
    os.makedirs(f'{PROJECT}/data/{d}', exist_ok=True)
    pd.DataFrame({'id': ids[t], 'article': ['Bài viết dài. Câu hai.']*120}).to_parquet(f'{PROJECT}/data/{d}/test.parquet')
for s in systems:
    trains = ['none'] if s in ('lead-3','lead-kstar','oracle') else (['bn'] if '-s4' in s else ['bn','vietnews','xlsum'])
    for tr in trains:
        d = f'{RUNS}/{s}__{tr}'; os.makedirs(d, exist_ok=True)
        for te in tests:
            base = 20 + (5 if tr in (te, 'none') or (tr=='bn' and te=='bn_temporal') else 0) + rng.rand()*3
            n=120
            pd.DataFrame({'id': ids[te], 'rouge1': rng.normal(base+20,5,n), 'rouge2': rng.normal(base,5,n), 'rougeL': rng.normal(base+10,5,n),
              'rougeLsum': rng.normal(base+10,5,n), 'bertscore_f1': rng.uniform(.7,.8,n), 'has_novel_number': rng.binomial(1,.1,n),
              'has_novel_entity': rng.binomial(1,.2,n), 'nli_support': np.where(rng.rand(n)<.5, rng.uniform(-1,1,n), np.nan),
              'pred_syllables': rng.randint(20,40,n), 'pred_novel_2gram': rng.uniform(0,30,n), 'source': 'VNExpress',
              'source_name': rng.choice(['VnExpress','Dân Trí','VietNamNet'], n), 'year': rng.choice([2023,2024,2025], n),
              'article_syllables': rng.randint(100,1500,n)}).to_parquet(f'{d}/scores_{te}.parquet')
            pd.DataFrame({'id': ids[te], 'prediction': 'Tóm tắt.', 'reference': 'Tham chiếu.'}).to_json(f'{d}/preds_{te}.jsonl', orient='records', lines=True, force_ascii=False)
pd.DataFrame({'id': ids['bn'] + ids['vietnews'], 'check': ['bn_test_in_own_train'] * 120 + ['vietnews_test_in_own_train'] * 120,
              'flagged': rng.rand(240) < 0.1}).to_parquet(f'{PROJECT}/data/overlap_flags.parquet')
nb = json.load(open(os.path.join(REPO, 'notebooks', 'C_analysis_human_eval_CPU.ipynb')))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
ns = {}
for i, src in enumerate(cells):
    if src.startswith('%%writefile') or src.startswith('!mkdir'): continue
    if 'drive.mount' in src:
        src = f"import os, sys, glob, json, time, gc, shutil\nPROJECT='{PROJECT}'\nos.makedirs(PROJECT+'/paper_out/tables', exist_ok=True); os.makedirs(PROJECT+'/paper_out/figures', exist_ok=True)"
    if '## after' in src: pass
    print('--- cell', i); exec(compile(src, f'cell{i}', 'exec'), ns)
    if 'make_sheet(items' in src:
        # simulate annotators filling E5 sheets, and E2 sheets
        from bnsum.annotation import make_sheet, ERROR_TAGS, LIKERT, read_sheet_xlsx, write_sheet_xlsx
        for k in ('nguoi_cham_1','nguoi_cham_2'):
            f = f'{PROJECT}/human_eval/E5/{k}.xlsx'; df = read_sheet_xlsx(f)
            for c in LIKERT: df[c] = rng.randint(1,6,len(df))
            for c in ERROR_TAGS: df[c] = rng.binomial(1,.2,len(df))
            write_sheet_xlsx(df, f, 'E5')
        os.makedirs(f'{PROJECT}/human_eval/E2', exist_ok=True)
        items = pd.DataFrame({'id': ids['bn'][:40], 'dataset': ['BN-VN3S-Sum']*20+['VietNews']*20, 'article':'a', 'reference':'r'})
        for k, v in make_sheet(items, ['nguoi_cham_1','nguoi_cham_2'], with_output=False).items():
            if not k.startswith('_'):
                for c in LIKERT: v[c] = rng.randint(3,6,len(v))
                v['suitable'] = rng.binomial(1,.8,len(v))
                for c in ERROR_TAGS: v[c] = rng.binomial(1,.1,len(v))
                write_sheet_xlsx(v, f'{PROJECT}/human_eval/E2/{k}.xlsx', 'E2')
            else:
                v.to_excel(f'{PROJECT}/human_eval/E2/{k}.xlsx', index=False)
print('DRY RUN 03 OK'); print(open(f'{PROJECT}/paper_out/numbers_results.tex').read()[:3000])
