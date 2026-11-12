"""Dry run of notebook 01 on synthetic data (parquet->pickle shim, no network)."""
import os
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
import json, sys, types, os, pickle
import pandas as pd, numpy as np
sys.path.insert(0, os.path.join(REPO, 'src')); sys.path.insert(0, os.path.join(REPO, 'tests'))
# parquet shim
pd.DataFrame.to_parquet = lambda self, p, index=True, **k: pickle.dump(self, open(p, 'wb'))
pd.read_parquet = lambda p, **k: pickle.load(open(p, 'rb'))
pa = types.ModuleType('pyarrow'); pq = types.ModuleType('pyarrow.parquet')
class PF:
    def __init__(self, p): self.metadata = types.SimpleNamespace(num_rows=len(pickle.load(open(p, 'rb'))))
pq.ParquetFile = PF; pa.parquet = pq; sys.modules['pyarrow'] = pa; sys.modules['pyarrow.parquet'] = pq
from test_pipeline import _synthetic_corpus
nb = json.load(open(os.path.join(REPO, 'notebooks', 'A_build_dataset_EDA_CPU.ipynb')))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
ns = {}
SETUP = """
import os, sys, glob, json, time, gc, shutil, types
drive = types.SimpleNamespace(mount=lambda *a, **k: None, flush_and_unmount=lambda *a, **k: None)
import numpy as np, pandas as pd
PROJECT='/tmp/bnsum_dry/proj'; N_JOBS=2
DATA = f'{PROJECT}/data'; OUT = f'{PROJECT}/paper_out'; FIG = f'{OUT}/figures'; TAB = f'{OUT}/tables'
for d in (PROJECT, DATA, OUT, FIG, TAB): os.makedirs(d, exist_ok=True)
"""
DOWNLOAD = """
os.makedirs('/tmp/bnsum_dry/raw', exist_ok=True)
raw = _synthetic_corpus(900)
# a few realistic defects
raw.loc[0:20, 'description'] = '(Dân trí) - ' + raw.loc[0:20, 'description']
raw.loc[30:40, 'description'] = 'Mời quý độc giả theo dõi bản tin thời sự tổng hợp mỗi ngày trên báo điện tử của chúng tôi.'
raw.loc[30:40, 'text'] = raw.loc[30:40, 'text'] + ' Mời quý độc giả theo dõi bản tin thời sự tổng hợp mỗi ngày trên báo điện tử.'
raw.loc[50:55, 'text'] = 'Quá ngắn.'
shards = []
for i, part in enumerate([raw.iloc[j::3] for j in range(3)]):
    p = f'/tmp/bnsum_dry/raw/s{i}.parquet'; part.to_parquet(p); shards.append(p)
REVISION = 'dry'
"""
EXTERNAL = """
os.makedirs(f'{DATA}/vietnews', exist_ok=True); os.makedirs(f'{DATA}/xlsum_vi', exist_ok=True)
from bnsum.loaders import audit_frame, normalize_external
def fake(n, name, seed):
    r = _synthetic_corpus(n, seed)
    rows = [dict(normalize_external(t, a, s), id=f'{name}-{i}', dataset=name, split=['train','validation','test'][i%3],
                 source=name, date=None, year=None, label=None, url=None) for i,(t,a,s) in enumerate(zip(r.title, r.text, r.description))]
    return pd.DataFrame(rows)
vn = fake(300, 'vietnews', 1); xl = fake(150, 'xlsum', 2)
for name, d in (('vietnews', vn), ('xlsum_vi', xl)):
    d['audit_reason'] = audit_frame(d, FCFG, n_jobs=1)
    for s in d['split'].unique():
        d[d['split'] == s].reset_index(drop=True).to_parquet(f'{DATA}/{name}/{s}.parquet', index=False)
EXT = {'vietnews': vn, 'xlsum_vi': xl}
for name, d in (('vietnews', vn), ('xlsum_vi', xl)):
    cnt = {k: int(v) for k, v in d['split'].value_counts().items()}
    json.dump({'version': 2, 'n_before_dedup': cnt, 'n_after_dedup': cnt}, open(f'{DATA}/{name}/_DONE.json', 'w'))
for n_, d_ in (('vietnews', vn), ('xlsum', xl)): print(n_, d_['split'].value_counts().to_dict())
"""
TRUNC = "TRUNC, SEGMENTER = {}, 'n/a'"
for i, src in enumerate(cells):
    if src.startswith('%%writefile') or src.startswith('!mkdir'): continue
    if 'drive.mount' in src and 'subprocess' in src: src = SETUP
    elif 'snapshot_download' in src: src = DOWNLOAD
    elif 'prepare_externals(DATA' in src: src = EXTERNAL
    elif 'truncation_stats' in src: src = TRUNC
    src = src.replace("SPLIT = dict(cutoff='auto', val_size=10000, test_size=10000, temporal_test_size=10000, seed=42)",
                      "SPLIT = dict(cutoff='auto', val_size=60, test_size=60, temporal_test_size=30, seed=42)")
    src = src.replace('min_article_syllables=80', 'min_article_syllables=50').replace('EDA_LEAD_ORACLE_N = 20000', 'EDA_LEAD_ORACLE_N = 100')
    src = src.replace('E2_SIZES = dict(bn=200, vietnews=50, xlsum=50)', 'E2_SIZES = dict(bn=30, vietnews=10, xlsum=10)')
    ns['_synthetic_corpus'] = _synthetic_corpus
    print(f'--- cell {i}'); exec(compile(src, f'cell{i}', 'exec'), ns)
print('DRY RUN OK')
