import json, os, pickle, sys, types
import pandas as pd, numpy as np
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(REPO, 'src'))
pd.DataFrame.to_parquet = lambda self, p, index=True, **k: pickle.dump(self, open(p, 'wb'))
pd.read_parquet = lambda p, columns=None, **k: (lambda d: d[columns] if columns else d)(pickle.load(open(p, 'rb')))
import builtins; builtins.display = print
nb = json.load(open(os.path.join(REPO, 'notebooks', 'C_analysis_human_eval_CPU.ipynb')))
ns = {}
for i, c in enumerate(nb['cells']):
    if c['cell_type'] != 'code': continue
    src = ''.join(c['source'])
    if src.startswith('%%writefile') or src.startswith('!mkdir'): continue
    if 'subprocess' in src:
        src = "import os, sys, glob, json, time, gc, shutil\nPROJECT='/tmp/bnsum_dry/projB'; DATA=f'{PROJECT}/data'; N_JOBS=2\nimport numpy as np, pandas as pd\nfor d in ('paper_out/tables','paper_out/figures'): os.makedirs(f'{PROJECT}/{d}', exist_ok=True)"
    src = src.replace("PRESET = 'matched'", "PRESET = 'pilot'")
    exec(compile(src, f'C{i}', 'exec'), ns)
print('C on B outputs OK'); print(sorted(os.listdir('/tmp/bnsum_dry/projB/paper_out/tables')))
