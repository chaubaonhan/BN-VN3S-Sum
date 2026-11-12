"""Dry run of notebook B with fake torch/transformers/datasets/bert_score.

Checks the control flow: externals ready first, BN files appear later (as if
written by notebook A on another VM), lazy waiting, baselines, train->decode for
every test set, scoring. Run after tests/dryrun_nb01.py (re-uses its outputs).
"""
import json, os, pickle, shutil, sys, threading, time as _time, types
import numpy as np, pandas as pd
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
pd.DataFrame.to_parquet = lambda self, p, index=True, **k: pickle.dump(self, open(p, "wb"))
pd.read_parquet = lambda p, **k: pickle.load(open(p, "rb"))
SRC = "/tmp/bnsum_dry/proj"; PROJECT = "/tmp/bnsum_dry/projB"
shutil.rmtree(PROJECT, ignore_errors=True)
os.makedirs(f"{PROJECT}/data", exist_ok=True)
for d in ("vietnews", "xlsum_vi"):
    shutil.copytree(f"{SRC}/data/{d}", f"{PROJECT}/data/{d}")
    if not os.path.exists(f"{PROJECT}/data/{d}/_DONE.json"):
        json.dump({"version": 2}, open(f"{PROJECT}/data/{d}/_DONE.json", "w"))
raw_path = "/tmp/bnsum_dry/raw/s0.parquet"

def deliver_bn():   # notebook A finishing later on another machine
    _time.sleep(3)
    shutil.copytree(f"{SRC}/data/bn_vn3s_sum", f"{PROJECT}/data/bn_vn3s_sum")
threading.Thread(target=deliver_bn, daemon=True).start()

# ---------------- fakes
class Arr(np.ndarray):
    def numpy(self): return np.asarray(self)
def mod(name, **kw):
    m = types.ModuleType(name); m.__dict__.update(kw); sys.modules[name] = m; return m
class FakeTok:
    def __call__(self, texts=None, text_target=None, **k):
        t = text_target if text_target is not None else texts
        return {"input_ids": [s.split() for s in t]}
class Auto:
    @staticmethod
    def from_pretrained(*a, **k): return FakeTok()
class FakeNLI:
    config = types.SimpleNamespace(id2label={0: "entailment", 1: "neutral", 2: "contradiction"})
    def cuda(self): return self
    def eval(self): return self
class _OOM(RuntimeError): pass
mod("torch", cuda=types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda i: "NVIDIA RTX PRO 6000 (fake)",
    get_device_properties=lambda i: types.SimpleNamespace(total_memory=96 * 2**30), empty_cache=lambda: None,
    OutOfMemoryError=_OOM),
    no_grad=lambda: (lambda f: f))
mod("transformers", AutoTokenizer=Auto, AutoModelForSequenceClassification=types.SimpleNamespace(from_pretrained=lambda *a, **k: FakeNLI()))
mod("datasets", Dataset=types.SimpleNamespace(from_pandas=lambda df, preserve_index=False: df))
mod("huggingface_hub", hf_hub_download=lambda *a, **k: raw_path)
class _BS:
    def __init__(self, **k): pass
    def score(self, c, r): return (None, None, np.full(len(c), 0.75).view(Arr))
mod("bert_score", score=lambda c, r, **k: (None, None, np.full(len(c), 0.75).view(Arr)), BERTScorer=_BS, __version__="fake")
import bnsum.train as BT, bnsum.metrics as BM
def fake_train(cfg, tr, va, final_dir=None, **k):
    os.makedirs(final_dir, exist_ok=True)
    info = {"model_key": cfg.model_key, "train_dataset": cfg.train_dataset, "train_seconds": 10.0, "global_steps": 100,
            "per_device_batch": 8, "grad_accum": 4, "n_train": len(tr), "max_target_tokens": cfg.max_target_tokens,
            "n_params": 2.5e8, "lr": 1e-4, "gpu": "A100 (fake)"}
    json.dump(info, open(f"{final_dir}/train_info.json", "w")); open(f"{final_dir}/weights.bin", "w").write("x")
    return info
BT.train = fake_train
BT.train_safely = fake_train
TRAINED = []
_ft = fake_train
def fake_train2(cfg, tr, va, final_dir=None, **k):
    TRAINED.append(cfg.model_key + ':' + str(cfg.per_device_batch)); return _ft(cfg, tr, va, final_dir)
BT.train_safely = fake_train2
BT.load_model_and_tokenizer = lambda mk, path=None: (None, None)
BT.generate = lambda model, tok, arts, dc, max_src=1024, device="cuda", **k: [a.split(".")[0] + "." for a in arts]
BT.build_segmenter = lambda *a, **k: (lambda s: s.replace(" ", "_"), "fake-seg")
BM.nli_support = lambda *a, **k: 0.5

nb = json.load(open(os.path.join(REPO, "notebooks", "B_benchmark_A100.ipynb")))
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
fake_time = types.SimpleNamespace(time=_time.time, sleep=lambda s: _time.sleep(0.5))
SETUP = f"""
import os, sys, glob, json, gc, shutil, types, subprocess
time = FAKE_TIME
drive = types.SimpleNamespace(mount=lambda *a, **k: None, flush_and_unmount=lambda *a, **k: None)
PROJECT = '{PROJECT}'; DATA = f'{{PROJECT}}/data'; OUT = f'{{PROJECT}}/paper_out'
N_JOBS = 2
import numpy as np, pandas as pd
os.environ['HF_TOKEN'] = 'x'
"""
def run_nb(worker, n_workers, role='train'):
    ns = {}
    for i, src in enumerate(cells):
        if src.startswith("%%writefile") or src.startswith("!mkdir"):
            continue
        if "drive.mount('/content/drive')" in src and "subprocess" in src:
            src = SETUP
        if "rouge_scorer" in src:
            continue
        src = (src.replace("RUN_SCALE = False", "RUN_SCALE = True").replace("PRESET = 'matched'", "PRESET = 'pilot'")
                  .replace("N_WORKERS = 1", f"N_WORKERS = {n_workers}").replace("WORKER_ID = 0", f"WORKER_ID = {worker}")
                  .replace("ROLE = 'train'", f"ROLE = '{role}'").replace("'/content/lib'", repr(os.path.join(REPO, 'src') + ':/tmp/pqshim')))
        ns["FAKE_TIME"] = fake_time
        print(f"--- [w{worker}/{n_workers} {role}] cell {i}"); exec(compile(src, f"B{i}", "exec"), ns)
    return ns
ns0 = run_nb(0, 2)
ns1 = run_nb(1, 2)
ns = ns1
assert set(ns0['MY_JOBS']).isdisjoint(ns1['MY_JOBS']) and len(ns0['MY_JOBS']) + len(ns1['MY_JOBS']) == len(ns0['JOBS'])
print('trained (model:per-device batch):', TRAINED)
runs = f"{PROJECT}/runs/pilot"
systems = sorted(d for d in os.listdir(runs) if os.path.isdir(f"{runs}/{d}") and not d.startswith("_"))
print(systems)
n_preds = len([p for s in systems for p in os.listdir(f"{runs}/{s}") if p.startswith("preds_")])
n_scores = len([p for s in systems for p in os.listdir(f"{runs}/{s}") if p.startswith("scores_")])
assert n_preds == n_scores and n_preds > 0, (n_preds, n_scores)
for s in systems:
    if "__none" in s or s.startswith("_"): continue
    assert sorted(p for p in os.listdir(f"{runs}/{s}") if p.startswith("preds_")) == \
        sorted(f"preds_{t}.jsonl" for t in ("xlsum", "vietnews", "bn", "bn_temporal")), s
    assert not os.path.exists(f"{runs}/{s}/model/weights.bin"), "weights should be deleted"
print("DRY RUN B OK:", n_preds, "prediction files scored; MAX_TGT =", ns["MAX_TGT"])
# ---- scoring-only session picks up files whose GPU scores are missing
import glob as _g
gone = sorted(_g.glob(f"{runs}/*/scores_bn.parquet"))[:3]
for f in gone:
    os.remove(f)
run_nb(0, 2, role='score')
assert all(os.path.exists(f) for f in gone)
print("DRY RUN B (score role) OK")
