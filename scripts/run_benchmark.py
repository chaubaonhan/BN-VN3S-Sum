"""Fine-tune, decode and score the six models on the three corpora (GPU).

    python scripts/run_benchmark.py                                  # one GPU
    python scripts/run_benchmark.py --n-workers 2 --worker-id 0      # split over two GPUs (ids 0 and 1)
    python scripts/run_benchmark.py --role score                     # scoring only

Existing checkpoints, predictions and scores are skipped. All sessions share the folder $BNSUM_HOME.
"""
import argparse
import gc
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

import bnsum

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--preset', choices=['matched', 'pilot', 'capped'], default='matched')
p.add_argument('--n-workers', type=int, default=1)
p.add_argument('--worker-id', type=int, default=0)
p.add_argument('--role', choices=['train', 'score'], default='train')
ARGS = p.parse_args()

PROJECT = os.environ.get('BNSUM_HOME', 'outputs')      # shared by the three scripts
DATA = f'{PROJECT}/data'; OUT = f'{PROJECT}/paper_out'; FIG = f'{OUT}/figures'; TAB = f'{OUT}/tables'
for d in (PROJECT, DATA, OUT, FIG, TAB):
    os.makedirs(d, exist_ok=True)
N_JOBS = os.cpu_count()
LIB = os.path.dirname(os.path.dirname(os.path.abspath(bnsum.__file__)))


# %% GPU
import torch
from bnsum.train import auto_batch, quiet_known_warnings
quiet_known_warnings()      # ẩn 2 thông báo vô hại (BufferError khi gc; 'missing keys' của trọng số dùng chung)
assert torch.cuda.is_available(), 'a GPU is required'
GPU = torch.cuda.get_device_name(0); GPU_GIB = torch.cuda.get_device_properties(0).total_memory / 2**30
print(GPU, f'{GPU_GIB:.0f} GiB |', 'CPU:', N_JOBS)
if GPU_GIB < 39:
    print('Lưu ý: GPU < 40 GB -> batch nhỏ + gradient checkpointing (chậm hơn, kết quả như nhau)')


# %% settings
from bnsum.clean import FilterConfig
FCFG = FilterConfig(min_article_syllables=80, min_summary_syllables=10, max_summary_syllables=150,
                    min_compression=2.0, min_vi_diacritic_ratio=0.10, min_summary_support=0.30, canonical_tone=True)

PRESET = ARGS.preset        # 'matched' (mọi bộ cùng cỡ = cỡ train XL-Sum, 3 epoch) | 'pilot' (thử nhanh) | 'capped'
N_WORKERS = ARGS.n_workers  # số phiên GPU chạy song song
WORKER_ID = ARGS.worker_id  # 0 .. N_WORKERS-1 (mỗi phiên một số khác nhau)
ROLE = ARGS.role            # 'train' = huấn luyện phần của mình rồi chấm | 'score' = chỉ chấm điểm (phiên phụ)
MODELS = ['vit5-base', 'vit5-large', 'bartpho-syllable', 'bartpho-word', 'mt5-base', 'mbart-large-50']
TRAIN_ORDER = ['xlsum', 'vietnews', 'bn']
TEST_SETS = ['xlsum', 'vietnews', 'bn', 'bn_temporal']
EVAL_TEST_N = 10000; VAL_N = 2000; NLI_N = 500
SEEDS = [42]; SEED_VARIANCE = {'vit5-base': [43, 44]}       # thêm seed trên BN (độ ổn định)
RUN_SCALE = False; SCALE_FRACTIONS = [0.1, 0.25, 0.5, 1.0]
KEEP_MODELS = False         # xóa trọng số sau khi decode xong (tiết kiệm Drive)
MAX_SRC = 1024; MAX_TGT = 'auto'
assert 0 <= WORKER_ID < N_WORKERS and ROLE in ('train', 'score')
RUNS = f'{PROJECT}/runs/{PRESET}'; CKPT = f'{PROJECT}/ckpt'; LOGS = f'{RUNS}/_logs'
os.makedirs(RUNS, exist_ok=True); os.makedirs(LOGS, exist_ok=True)
BN = f'{DATA}/bn_vn3s_sum'
print(f'PRESET={PRESET} | worker {WORKER_ID}/{N_WORKERS} | role={ROLE}')


# %% data
from bnsum.loaders import prepare_externals
EXT = prepare_externals(DATA, FCFG, n_jobs=N_JOBS)
def wait_for_bn(poll_min=5):
    flag, t0 = f'{BN}/_DONE.json', time.time()
    while not os.path.exists(flag):
        print(f'… waiting for build_dataset.py ({(time.time()-t0)/60:.0f} min)'); time.sleep(poll_min * 60)
SPLITFILE = {'xlsum': f'{DATA}/xlsum_vi/{{}}.parquet', 'vietnews': f'{DATA}/vietnews/{{}}.parquet', 'bn': f'{BN}/{{}}.parquet'}
_cache = {}
def get(name, split):
    """Lazy loader; BN waits for build_dataset.py. Test sets are fixed seeded subsets (IDs saved)."""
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


# %% output length budget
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


# %% extractive baselines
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


# %% fine-tuning and decoding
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
                               env={**os.environ, 'PYTHONPATH': LIB}))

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
        baselines(te)                       # (chờ build_dataset.py nếu là tập test BN)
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


# %% BERTScore and NLI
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
    while True:
        done = all(os.path.exists(f'{RUNS}/_worker{w}_of{N_WORKERS}_done.json') for w in range(N_WORKERS))
        if done and all(os.path.exists(final_path(f)) for f in expected) and score_pending() == 0:
            break
        if score_pending() == 0:
            print(f'… chờ file dự đoán mới ({time.strftime("%H:%M")})'); time.sleep(600)
print('chấm điểm xong cho phiên này')


# %% check of the ROUGE implementation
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


# %% progress
# ---- tiến độ chung của mọi phiên ----------------------------------------------------------
st = []
for j in JOBS:
    o = f'{RUNS}/{job_name(j)}'
    st.append({'run': job_name(j), 'worker': OWNER[job_name(j)], 'trained': os.path.exists(f'{o}/model/train_info.json'),
               'decoded': sum(os.path.exists(f'{o}/preds_{te}.jsonl') for te in TEST_SETS),
               'scored': sum(os.path.exists(f'{o}/scores_{te}.parquet') for te in TEST_SETS)})
ST_ = pd.DataFrame(st); print(ST_.to_string(index=False))
print('XONG TOÀN BỘ' if (ST_.scored == len(TEST_SETS)).all() else 'chưa xong — các phiên khác vẫn đang chạy')
