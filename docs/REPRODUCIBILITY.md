# Reproducing BN-VN3S-Sum

[← README](../README.md)

The matched-budget benchmark, the corpus statistics and the first audit round were produced with the three Colab notebooks in [notebooks/](../notebooks/). Each notebook is self-contained: its first cell writes the `bnsum` library to `/content/lib`, so the repository does not need to be cloned on Colab. The notebooks are generated from the code in [src/bnsum/](../src/bnsum/) with `python scripts/build_notebooks.py`. The notebook text is in Vietnamese.

**The repository does not distribute article text, sapos, built splits or model weights.**

## 1. Setup (once)

1. Create the Google Drive folder `MyDrive/BN-VN3S-Sum/`. All three notebooks read from and write to it.
2. In Colab, open *Secrets* (the key icon), add `HF_TOKEN` with a Hugging Face token that can read the BN-VN3S full-text repository, and enable *Notebook access*. The public metadata package is [BaoNhan/Vietnam_News_3_Sources](https://huggingface.co/datasets/BaoNhan/Vietnam_News_3_Sources); the full text is in the private repository `BaoNhan/Vietnam_News_3_Sources_Full`, for which access must be granted.
3. VietNews and XL-Sum (Vietnamese) are downloaded automatically from Hugging Face.

Drive layout after a run:

~~~
BN-VN3S-Sum/
  data/          cleaned data, splits, release metadata
  runs/matched/  one folder <model>__<corpus> per run: predictions, scores, logs, timings
  human_eval/E2/ annotation sheets of the two annotators (not distributed)
  paper_out/     numbers (numbers_*.tex), tables (tables/) and figures (figures/) for the paper
~~~

## 2. Notebook A: dataset construction and EDA (CPU)

- Runtime: **CPU, High-RAM**. Use *Run all*. If the session is interrupted, run it again; finished shards are skipped.
- Steps: download BN-VN3S (recording the repository revision) → NFC normalization, canonical tone-mark placement (oa/oe/uy), removal of outlet tags, photo credits, bylines and repeated sentences → eight ordered quality rules with reason codes → template sapos → exact and MinHash de-duplication (5-grams, 128 permutations, 16×8 bands, Jaccard ≥ 0.8) → story groups (3-grams of title + sapo, Jaccard ≥ 0.5) → story-grouped, outlet-stratified splits with an out-of-time test set from 2025-09-01.
- VietNews (exact duplicates removed within each split) and XL-Sum (vi) are converted to the same schema; the quality rules run in audit mode only.
- Statistics with identical definitions for the three corpora, train–test and cross-corpus overlap checks, tables and figures in `paper_out/`, and the sheets for the reference audit.

## 3. Notebook B: benchmark (GPU)

Open notebook B in one or more Colab GPU sessions. Configuration cell:

| Variable | Meaning |
| --- | --- |
| `PRESET` | `'matched'` (used in the paper: 32,107 pairs per corpus, 3 epochs), `'pilot'` (quick check), `'capped'` |
| `N_WORKERS` | number of GPU sessions running in parallel |
| `WORKER_ID` | index of this session, from 0 to `N_WORKERS-1` |
| `ROLE` | `'train'` (train its own share of runs, then score) or `'score'` (scoring only) |

- The 20 runs (18 main runs with seed 42 and two extra seeds for ViT5-base on BN-VN3S-Sum) are assigned to sessions by estimated cost, so sessions never compete for the same run. Lead and Oracle baselines run on session 0 only.
- The batch size follows GPU memory; on out-of-memory errors the notebook first enables gradient checkpointing and only then halves the batch. The effective batch size is always 32.
- ROUGE and the lexical proxies are scored on CPU in the background; BERTScore (XLM-RoBERTa-large) and NLI (mDeBERTa-v3 XNLI) run on GPU.
- Every step resumes: existing checkpoints, predictions and scores are skipped. Status and error logs are written to `runs/matched/_logs/`.

## 4. Notebook C: tables and analysis (CPU)

- Can be run at any time. §0 analyses the two annotators' sheets (Krippendorff's α, weighted κ, bootstrap CIs, Fisher, Mann–Whitney) and validates the faithfulness proxies on the audited references.
- §0e publishes the metadata package and the anonymized annotator labels to Hugging Face (`BaoNhan/BN-VN3S-Sum`), dropping every text column; it needs the `HF_TOKEN_WRITE` secret.
- The result sections are skipped until notebook B has finished scoring. Afterwards: in-domain table with 95% CIs, paired bootstrap tests with Holm correction, cross-dataset results, overlap-free test sets, results by outlet, year and length, and the compute table.

## 5. Local tests

~~~bash
python -m pip install -e ".[dev]"
pytest -q tests/test_pipeline.py      # unit tests
python tests/dryrun_nb01.py           # dry run of notebook A on synthetic data
~~~

## Notes

- ROUGE is computed on lower-cased syllables with punctuation removed and numbers kept. The default tokenizer of `rouge-score` deletes syllables with diacritics and must not be used for Vietnamese.
- Wall-clock times in the paper were measured on several GPU types (A100 40/80 GB, RTX PRO 6000) and are only indicative.
