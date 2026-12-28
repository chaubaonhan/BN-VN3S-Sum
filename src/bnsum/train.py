"""Seq2Seq fine-tuning and decoding (Hugging Face Transformers).

Same protocol for every model: identical data, identical input/output token
budgets, identical decoding; only the optimiser learning rate and per-device
batch size differ by model family/size (documented in MODEL_REGISTRY and in
Table "Training configuration" of the paper). Checkpoint selection uses the
validation loss (no test data are touched before final decoding).
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional

MODEL_REGISTRY: Dict[str, Dict] = {
    # family: t5 | bart | mbart ; lr follows common practice per family (no tuning on test)
    "vit5-base":        dict(hf="VietAI/vit5-base",        family="t5",    lr=1e-4, bsz=16, grad_ckpt=False, segment=False),
    "vit5-large":       dict(hf="VietAI/vit5-large",       family="t5",    lr=1e-4, bsz=8,  grad_ckpt=True,  segment=False),
    "bartpho-syllable": dict(hf="vinai/bartpho-syllable",  family="bart",  lr=3e-5, bsz=8,  grad_ckpt=True,  segment=False),
    "bartpho-word":     dict(hf="vinai/bartpho-word",      family="bart",  lr=3e-5, bsz=8,  grad_ckpt=True,  segment=True),
    "mt5-base":         dict(hf="google/mt5-base",         family="t5",    lr=1e-4, bsz=8,  grad_ckpt=True,  segment=False),
    "mbart-large-50":   dict(hf="facebook/mbart-large-50", family="mbart", lr=3e-5, bsz=8,  grad_ckpt=True,  segment=False,
                             src_lang="vi_VN", tgt_lang="vi_VN"),
}


@dataclass
class TrainConfig:
    model_key: str
    train_dataset: str
    output_dir: str
    max_source_tokens: int = 1024
    max_target_tokens: int = 128
    effective_batch_size: int = 32
    num_train_epochs: float = 3.0
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    eval_steps: int = 2000
    save_total_limit: int = 2
    early_stopping_patience: int = 3
    seed: int = 42
    lr: Optional[float] = None          # None -> registry default
    per_device_batch: Optional[int] = None
    max_train_samples: Optional[int] = None
    max_eval_samples: int = 2000        # validation-loss subset for checkpoint selection
    grad_ckpt: Optional[bool] = None    # None -> registry default (auto_batch may switch it off on big GPUs)
    num_proc: int = 0                   # tokenisation processes (0 -> os.cpu_count(), capped at 16)
    dataloader_workers: int = 0         # 0 -> min(8, os.cpu_count() // 4)

    def resolved(self) -> Dict:
        reg = MODEL_REGISTRY[self.model_key]
        d = asdict(self)
        d["hf"] = reg["hf"]
        d["lr"] = self.lr or reg["lr"]
        d["per_device_batch"] = self.per_device_batch or reg["bsz"]
        d["grad_accum"] = max(1, self.effective_batch_size // d["per_device_batch"])
        d["grad_ckpt"] = reg["grad_ckpt"] if self.grad_ckpt is None else self.grad_ckpt
        d["segment"] = reg["segment"]
        cpu = os.cpu_count() or 2
        d["num_proc"] = self.num_proc or max(1, min(16, cpu))
        d["dataloader_workers"] = self.dataloader_workers or max(1, min(8, cpu // 4))
        return d


@dataclass
class DecodeConfig:
    num_beams: int = 4
    max_new_tokens: int = 128
    no_repeat_ngram_size: int = 3
    length_penalty: float = 1.0
    early_stopping: bool = True
    batch_size: int = 32


# ---------------------------------------------------------------------------
# Word segmentation for BARTpho-word
# ---------------------------------------------------------------------------
def build_segmenter(vncorenlp_dir: str = "/content/vncorenlp") -> (Callable[[str], str], str):
    """Return (segment_fn, name). Prefers VnCoreNLP RDRSegmenter (used to
    pre-train BARTpho-word); falls back to underthesea if Java is missing."""
    import subprocess
    import sys

    def _pip(pkg: str) -> None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)

    try:
        try:
            import py_vncorenlp  # type: ignore
        except ImportError:
            _pip("py_vncorenlp")
            import py_vncorenlp  # type: ignore

        if not os.path.exists(os.path.join(vncorenlp_dir, "VnCoreNLP-1.2.jar")):
            os.makedirs(vncorenlp_dir, exist_ok=True)
            py_vncorenlp.download_model(save_dir=vncorenlp_dir)
        cwd = os.getcwd()  # py_vncorenlp changes the working directory on load
        seg = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=vncorenlp_dir)
        os.chdir(cwd)
        return (lambda s: " ".join(seg.word_segment(s))), "VnCoreNLP-RDRSegmenter"
    except Exception as e:  # pragma: no cover - environment dependent
        print("VnCoreNLP unavailable (", repr(e)[:120], ") -> underthesea fallback")
        try:
            from underthesea import word_tokenize  # type: ignore
        except ImportError:
            _pip("underthesea")
            from underthesea import word_tokenize  # type: ignore

        return (lambda s: word_tokenize(s, format="text")), "underthesea"


def unsegment(s: str) -> str:
    return s.replace("_", " ")


# ---------------------------------------------------------------------------
# Model / tokenizer
# ---------------------------------------------------------------------------
def load_model_and_tokenizer(model_key: str, path: Optional[str] = None):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    reg = MODEL_REGISTRY[model_key]
    name = path or reg["hf"]
    kw = {}
    if reg["family"] == "mbart":
        kw = dict(src_lang=reg["src_lang"], tgt_lang=reg["tgt_lang"])
    tok = AutoTokenizer.from_pretrained(name, **kw)
    model = AutoModelForSeq2SeqLM.from_pretrained(name, torch_dtype=torch.float32)
    if reg["family"] == "mbart":
        model.config.forced_bos_token_id = tok.lang_code_to_id[reg["tgt_lang"]] if hasattr(tok, "lang_code_to_id") \
            else tok.convert_tokens_to_ids(reg["tgt_lang"])
        model.generation_config.forced_bos_token_id = model.config.forced_bos_token_id
    model.tie_weights()
    return model, tok


def tokenize_fn(tok, max_src: int, max_tgt: int):
    def f(batch):
        enc = tok(batch["article"], max_length=max_src, truncation=True)
        lab = tok(text_target=batch["summary"], max_length=max_tgt, truncation=True)
        enc["labels"] = lab["input_ids"]
        return enc
    return f


def truncation_stats(tok, articles: List[str], summaries: List[str], max_src: int, max_tgt: int,
                     src_budgets=(512, 1024), tgt_budgets=(64, 128, 192, 256)) -> Dict[str, float]:
    """Mean token lengths and % of texts longer than several budgets (used to
    choose MAX_SRC / MAX_TGT in run_benchmark.py from the statistics of build_dataset.py)."""
    a = tok(articles, add_special_tokens=True, truncation=False)["input_ids"]
    s = tok(text_target=summaries, add_special_tokens=True, truncation=False)["input_ids"]
    la = [len(x) for x in a]
    ls = [len(x) for x in s]
    out = {
        "src_tokens_mean": sum(la) / len(la),
        "src_truncated_pct": 100 * sum(x > max_src for x in la) / len(la),
        "tgt_tokens_mean": sum(ls) / len(ls),
        "tgt_tokens_p99": sorted(ls)[int(0.99 * (len(ls) - 1))],
        "tgt_truncated_pct": 100 * sum(x > max_tgt for x in ls) / len(ls),
    }
    for b in src_budgets:
        out[f"src_over_{b}_pct"] = 100 * sum(x > b for x in la) / len(la)
    for b in tgt_budgets:
        out[f"tgt_over_{b}_pct"] = 100 * sum(x > b for x in ls) / len(ls)
    return out


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(cfg: TrainConfig, train_ds, val_ds, final_dir: Optional[str] = None, cleanup_ckpt: bool = True,
          report_to: str = "none") -> Dict:
    """Fine-tune; checkpoints go to cfg.output_dir (resumable), the selected
    (lowest validation loss) model is saved to ``final_dir`` and, by default,
    intermediate checkpoints are deleted to save Drive space."""
    import torch
    from transformers import (DataCollatorForSeq2Seq, EarlyStoppingCallback, Seq2SeqTrainer,
                              Seq2SeqTrainingArguments, set_seed)

    r = cfg.resolved()
    set_seed(cfg.seed)
    model, tok = load_model_and_tokenizer(cfg.model_key)
    if r["grad_ckpt"]:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    if cfg.max_train_samples and len(train_ds) > cfg.max_train_samples:
        train_ds = train_ds.shuffle(seed=cfg.seed).select(range(cfg.max_train_samples))
    if len(val_ds) > cfg.max_eval_samples:
        val_ds = val_ds.shuffle(seed=cfg.seed).select(range(cfg.max_eval_samples))

    fn = tokenize_fn(tok, cfg.max_source_tokens, cfg.max_target_tokens)
    cols = train_ds.column_names
    tr = train_ds.map(fn, batched=True, remove_columns=cols, num_proc=r["num_proc"], desc="tokenise train")
    va = val_ds.map(fn, batched=True, remove_columns=val_ds.column_names, num_proc=min(r["num_proc"], 4), desc="tokenise val")

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    args = Seq2SeqTrainingArguments(
        output_dir=cfg.output_dir,
        per_device_train_batch_size=r["per_device_batch"],
        per_device_eval_batch_size=r["per_device_batch"],
        gradient_accumulation_steps=r["grad_accum"],
        learning_rate=r["lr"],
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type="linear",
        num_train_epochs=cfg.num_train_epochs,
        bf16=bf16,
        tf32=bf16,
        eval_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_strategy="steps",
        save_steps=cfg.eval_steps,
        save_total_limit=1,  # with load_best_model_at_end, best + last are kept
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=100,
        predict_with_generate=False,
        dataloader_num_workers=r["dataloader_workers"],
        dataloader_pin_memory=True,
        group_by_length=True,
        report_to=report_to,
        seed=cfg.seed,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=tr,
        eval_dataset=va,
        data_collator=DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100),
        processing_class=tok,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience)],
    )
    t0 = time.time()
    out = trainer.train(resume_from_checkpoint=_last_checkpoint(cfg.output_dir))
    secs = time.time() - t0
    trainer.model.tie_weights()   # BART/mBART/T5 share embeddings; the reloaded checkpoint stores them once
    best = final_dir or os.path.join(cfg.output_dir, "best")
    trainer.save_model(best)
    tok.save_pretrained(best)
    info = {
        **r,
        "n_train": len(tr),
        "n_val": len(va),
        "train_seconds": secs,
        "train_loss": out.training_loss,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_eval_loss": trainer.state.best_metric,
        "global_steps": trainer.state.global_step,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "bf16": bf16,
        "n_params": sum(p.numel() for p in model.parameters()),
    }
    os.makedirs(best, exist_ok=True)
    with open(os.path.join(best, "train_info.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)
    if cleanup_ckpt:
        import shutil
        for x in os.listdir(cfg.output_dir):
            if x.startswith("checkpoint-"):
                shutil.rmtree(os.path.join(cfg.output_dir, x), ignore_errors=True)
    return info


def train_safely(cfg: TrainConfig, train_ds, val_ds, final_dir: Optional[str] = None, **kw) -> Dict:
    """``train`` with an out-of-memory fallback: first switch on gradient
    checkpointing at the same batch, then halve the per-device batch (doubling
    accumulation, so the effective batch is unchanged); resumes from the last
    checkpoint."""
    import gc

    import torch

    while True:
        try:
            return train(cfg, train_ds, val_ds, final_dir=final_dir, **kw)
        except torch.cuda.OutOfMemoryError:
            r = cfg.resolved()
            gc.collect()
            torch.cuda.empty_cache()
            if not r["grad_ckpt"]:          # cheapest fix first: keep the batch, recompute activations
                cfg.grad_ckpt = True
                print(f"  train OOM -> gradient checkpointing on (per-device batch {r['per_device_batch']})")
                continue
            if r["per_device_batch"] <= 1:
                raise
            cfg.per_device_batch = max(1, r["per_device_batch"] // 2)
            print(f"  train OOM -> per-device batch {cfg.per_device_batch}")


def _last_checkpoint(d: str) -> Optional[str]:
    if not os.path.isdir(d):
        return None
    cks = [x for x in os.listdir(d) if x.startswith("checkpoint-")]
    if not cks:
        return None
    return os.path.join(d, max(cks, key=lambda x: int(x.split("-")[1])))


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------
def generate(model, tok, articles: List[str], dc: DecodeConfig, max_src: int = 1024, device: str = "cuda",
             progress: bool = True) -> List[str]:
    """Beam-search decoding, longest inputs first. The batch size adapts to the
    GPU: on CUDA out-of-memory it is halved and the batch retried, so a large
    initial ``dc.batch_size`` is safe on big GPUs. Outputs do not depend on the
    batch size (only padding changes)."""
    import torch

    model.eval().to(device)
    model.config.use_cache = True
    order = sorted(range(len(articles)), key=lambda i: -len(articles[i]))
    preds: List[Optional[str]] = [None] * len(articles)
    bs, s, t0, nb = max(1, dc.batch_size), 0, time.time(), 0
    while s < len(order):
        ids = order[s : s + bs]
        enc = None
        try:
            enc = tok([articles[i] for i in ids], max_length=max_src, truncation=True, padding=True,
                      return_tensors="pt")
            enc.pop("token_type_ids", None)   # PhoBERT-style tokenizer (BARTpho-word) returns them; BART rejects them
            enc = enc.to(device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                out = model.generate(
                    **enc,
                    num_beams=dc.num_beams,
                    max_new_tokens=dc.max_new_tokens,
                    no_repeat_ngram_size=dc.no_repeat_ngram_size,
                    length_penalty=dc.length_penalty,
                    early_stopping=dc.early_stopping,
                )
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
            del enc
            torch.cuda.empty_cache()
            bs = max(1, bs // 2)
            print(f"  decode OOM -> batch {bs}")
            continue
        for i, txt in zip(ids, tok.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True)):
            preds[i] = txt.strip()
        s += len(ids)
        nb += 1
        if progress and nb % 20 == 0:
            print(f"  decoded {s}/{len(order)} ({time.time() - t0:.0f}s, batch {bs})")
    return preds  # type: ignore


# ---------------------------------------------------------------------------
# Hardware-aware settings (protocol unchanged: effective batch stays 32)
# ---------------------------------------------------------------------------
def auto_batch(model_key: str, gpu_mem_gib: float) -> Dict:
    """Per-device batch, gradient checkpointing and decode batch for the GPU at
    hand. The effective batch (per-device x accumulation) is always 32, so the
    optimisation is the same on every GPU; only speed changes. ``train_safely``
    falls back to smaller batches on out-of-memory."""
    reg = MODEL_REGISTRY[model_key]
    large = model_key in ("vit5-large", "mbart-large-50", "bartpho-syllable", "bartpho-word")
    if gpu_mem_gib >= 75:        # H100 80GB, RTX PRO 6000 96GB, H200, B200
        return dict(per_device_batch=16 if large else 32, grad_ckpt=False, decode_batch=96 if large else 160)
    if gpu_mem_gib >= 39:        # A100 40GB / L40S 48GB
        return dict(per_device_batch=reg["bsz"], grad_ckpt=reg["grad_ckpt"], decode_batch=48 if large else 96)
    return dict(per_device_batch=max(2, reg["bsz"] // 2), grad_ckpt=True, decode_batch=16 if large else 32)


def quiet_known_warnings() -> None:
    """Silence two harmless messages seen during training: (i) ``BufferError`` printed
    as 'Exception ignored' when accelerate calls gc.collect(); (ii) the
    'missing keys ... embed_tokens / lm_head' notice when the best checkpoint is
    reloaded (these weights are tied to the shared embedding and re-tied)."""
    import logging
    import sys

    prev = sys.unraisablehook

    def hook(u):
        if isinstance(u.exc_value, BufferError):
            return
        prev(u)

    sys.unraisablehook = hook

    class _TiedKeys(logging.Filter):
        def filter(self, rec):
            m = rec.getMessage()
            if "missing keys in the checkpoint model loaded" in m:
                keys = m[m.find("[") + 1 : m.rfind("]")].replace("'", "").split(",")
                return not all(k.strip().endswith(("embed_tokens.weight", "lm_head.weight", "shared.weight")) for k in keys if k.strip())
            return True

    for name in ("transformers.trainer", "transformers.modeling_utils"):
        logging.getLogger(name).addFilter(_TiedKeys())
