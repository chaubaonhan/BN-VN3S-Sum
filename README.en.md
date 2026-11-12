<p align="center">
  <a href="https://www.sciencedirect.com/journal/natural-language-processing-journal"><img src="docs/images/nlp-journal-readme-banner.svg" alt="Natural Language Processing Journal (Elsevier) — target journal" width="900"></a>
</p>

<h1 align="center">BN-VN3S-Sum</h1>

<p align="center">
  <a href="README.md"><img src="docs/images/badges/language-vi.svg" alt="Tiếng Việt" height="36"></a>
  <a href="README.en.md"><img src="docs/images/badges/language-en-active.svg" alt="English" height="36"></a>
</p>

<p align="center"><strong>BN-VN3S-Sum: A Large-Scale Vietnamese News Summarization Dataset<br>and a Controlled Benchmark of Sequence-to-Sequence Models</strong></p>

<p align="center"><b>Bao Nhan Chau</b> · Anh Hoang</p>

<p align="center">
  <a href="https://huggingface.co/datasets/BaoNhan/Vietnam_News_3_Sources"><img src="docs/images/badges/dataset.svg" alt="Dataset — Hugging Face" height="36"></a>
  <a href="src/bnsum/"><img src="docs/images/badges/code.svg" alt="Source code" height="36"></a>
  <a href="#results-reported-in-the-paper"><img src="docs/images/badges/results-en.svg" alt="Results" height="36"></a>
  <a href="docs/REPRODUCIBILITY.en.md"><img src="docs/images/badges/guide-en.svg" alt="Guide" height="36"></a>
  <a href="#citation"><img src="docs/images/badges/cite-en.svg" alt="Cite" height="36"></a>
</p>

<p align="center">
  <a href="https://www.sciencedirect.com/journal/natural-language-processing-journal"><img src="docs/images/badges/status.svg" alt="NLP Journal (Elsevier) · Manuscript" height="36"></a>
</p>

Manuscript prepared for the *Natural Language Processing Journal* (Elsevier). **Status: manuscript, not yet peer-reviewed.**

## Overview

<p align="center">
  <img src="docs/images/graphical_abstract.png" alt="BN-VN3S-Sum: 3 outlets → clean & filter → BN-VN3S-Sum → 6 Seq2Seq models → benchmark" width="900">
</p>

BN-VN3S-Sum is a Vietnamese single-document summarization dataset built from the BN-VN3S news corpus, which covers three online newspapers (VnExpress, Dân Trí and VietNamNet) from 1 January 2019 to 25 February 2026. The bold lead paragraph of each article, the **sapo**, serves as the reference summary. From **1,013,203** raw records the pipeline keeps **939,699** article–sapo pairs after Unicode and tone-mark normalization, eight reason-coded quality rules, exact and MinHash near-duplicate removal, and story-grouped splits with an out-of-time test set (from 1 September 2025).

The paper compares BN-VN3S-Sum with VietNews and the Vietnamese part of XL-Sum under identical definitions (length, compression, extractiveness, lead bias). Two independent annotators audit the references. Lead baselines, an extractive oracle and six encoder–decoder models (ViT5-base/large, BARTpho-syllable/word, mT5-base, mBART-large-50) are then trained and decoded under **one protocol**, with bootstrap confidence intervals, paired tests, cross-dataset and temporal evaluation, and faithfulness proxies.

<p align="center"><img src="docs/images/fig_data_pipeline.png" alt="BN-VN3S-Sum data flow" width="900"></p>

| Split | BN-VN3S-Sum | VietNews | XL-Sum (vi) |
| --- | ---: | ---: | ---: |
| Train | 871,217 | 102,044 | 32,107 |
| Validation | 9,997 | 22,496 | 4,013 |
| Test | 9,999 | 22,498 | 4,013 |
| Out-of-time test | 10,000 | – | – |
| Median article / summary length (syllables) | 508 / 32 | 424 / 32 | 614 / 32 |

VietNews counts are after removing exact duplicates within each split of the public distribution.

## Results reported in the paper

The numbers below are copied from the tables of the paper. Every model is trained with the **same budget**: 32,107 pairs per corpus (the size of the XL-Sum training split), 3 epochs, effective batch size 32, seed 42. ROUGE is computed on syllables with Vietnamese diacritics preserved.

### In-domain ROUGE-2 F1

| System | BN-VN3S-Sum | VietNews | XL-Sum (vi) |
| --- | ---: | ---: | ---: |
| Lead-3 | 12.09 | 14.22 | 8.41 |
| Lead-k* | 12.55 | 15.01 | 8.70 |
| Oracle (extractive upper bound) | 28.97 | 31.95 | 18.17 |
| ViT5-base | 18.66 | 20.45 | 18.47 |
| ViT5-large | 19.52 | **21.66** | 19.28 |
| BARTpho-syllable | 18.94 | 20.57 | 19.49 |
| BARTpho-word | **19.65** | 20.89 | **19.64** |
| mT5-base | 15.82 | 17.31 | 15.36 |
| mBART-large-50 | 18.89 | 19.94 | 18.02 |

On BN-VN3S-Sum, BARTpho-word (19.65; 95% CI 19.37–19.96) and ViT5-large are not significantly different (paired bootstrap, Holm correction). The standard deviation of ViT5-base over three seeds is 0.15 points.

### Cross-dataset ROUGE-2 F1 of BARTpho-word

| Train \ Test | BN-VN3S-Sum | BN-VN3S-Sum (out-of-time) | VietNews | XL-Sum (vi) |
| --- | ---: | ---: | ---: | ---: |
| BN-VN3S-Sum | **19.65** | **19.92** | 20.71 | 14.60 |
| VietNews | 16.74 | 16.78 | **20.89** | 13.71 |
| XL-Sum (vi) | 16.74 | 17.20 | 19.98 | **19.64** |

Models trained on BN-VN3S-Sum lose at most 6.7% of ROUGE-2 on VietNews, while the reverse direction loses 9–17%. No model degrades on the out-of-time test set.

### Human audit of the references (286 items, two annotators)

| | BN-VN3S-Sum | VietNews | XL-Sum (vi) |
| --- | ---: | ---: | ---: |
| Accepted as a summary by both annotators | 63.4% | 58.0% | 54.0% |
| Content not stated in the article (≥1 annotator) | 31.2% | 18.0% | 46.0% |
| Omission of the main event (≥1 annotator) | 20.4% | 34.0% | 32.0% |

Per-tag rates and agreement (Krippendorff's α) are reported in the paper. The share of summaries with a number absent from the article correlates well with the human faithfulness ratings (Spearman ρ = −0.52).

<p align="center"><img src="docs/images/fig_rouge2_by_year.png" alt="ROUGE-2 by publication year" width="620"></p>

### Example outputs

<p align="center"><img src="docs/images/fig_examples.png" alt="Two test articles with the reference and the outputs of four models" width="900"></p>

## Reproducing the experiments

The whole pipeline runs on **Google Colab** through three self-contained notebooks (each embeds the `bnsum` library). See the [full guide](docs/REPRODUCIBILITY.en.md).

| Notebook | Hardware | What it does |
| --- | --- | --- |
| [A_build_dataset_EDA_CPU.ipynb](notebooks/A_build_dataset_EDA_CPU.ipynb) | CPU, High-RAM | Builds the data from BN-VN3S, VietNews and XL-Sum; statistics; overlap checks; data tables and figures |
| [B_benchmark_A100.ipynb](notebooks/B_benchmark_A100.ipynb) | GPU (A100/L4/RTX PRO 6000) | Baselines, fine-tuning, beam-4 decoding, ROUGE/BERTScore/proxy scoring; splits the jobs over parallel sessions |
| [C_analysis_human_eval_CPU.ipynb](notebooks/C_analysis_human_eval_CPU.ipynb) | CPU | Result tables, bootstrap CIs, paired tests, cross-dataset and robustness analyses, human audit |

| Setting | Value |
| --- | --- |
| Models | VietAI/vit5-base, VietAI/vit5-large, vinai/bartpho-syllable, vinai/bartpho-word, google/mt5-base, facebook/mbart-large-50 |
| Budget | 32,107 pairs per corpus, 3 epochs (3,012 steps), effective batch 32, bf16 |
| Learning rate | 1e-4 (T5 family), 3e-5 (BART family) |
| Max input / output | 1,024 / 128 subword tokens |
| Decoding | beam 4, length penalty 1.0, no repeated 3-grams |
| Seeds | 42 for every run; 43 and 44 additionally for ViT5-base on BN-VN3S-Sum |

Unit tests (no GPU needed):

~~~bash
python -m pip install -e . pytest
pytest -q tests/test_pipeline.py
~~~

> **ROUGE note:** the default tokenizer of `rouge-score` keeps only `[a-z0-9]` and therefore deletes every Vietnamese syllable that carries a diacritic. `bnsum.metrics` uses a syllable tokenizer.

## Data and copyright

**This repository contains no article or sapo text.** The texts belong to VnExpress, Dân Trí and VietNamNet. The BN-VN3S metadata package (identifiers, URLs, outlets, dates, topic labels) is available on [Hugging Face](https://huggingface.co/datasets/BaoNhan/Vietnam_News_3_Sources). Notebook A reads the full text from a private Hugging Face repository and needs a token with read access. VietNews and XL-Sum are downloaded from their original distributors. `data/`, `runs/` and all data and weight files are ignored by Git.

## Repository contents

~~~
src/bnsum/     library: normalization, quality rules, de-duplication, splits, statistics, Vietnamese ROUGE,
               bootstrap, faithfulness proxies, training/decoding, scoring, tables and figures
notebooks/     the three self-contained Colab notebooks A, B, C
scripts/       code that generates the notebooks from the library
tests/         unit tests and dry runs of the notebooks on synthetic data
docs/          reproduction guide and figures
~~~

## Citation

Status: **manuscript**. Publication details will be added.

```bibtex
@unpublished{chau2026bnvn3ssum,
  author = {Chau, Bao Nhan and Hoang, Anh},
  title  = {{BN-VN3S-Sum}: A Large-Scale {V}ietnamese News Summarization Dataset and a Controlled Benchmark of Sequence-to-Sequence Models},
  year   = {2026},
  note   = {Manuscript}
}
```

Source corpus BN-VN3S:

```bibtex
@article{chau2026bnvn3s,
  author  = {Chau, Bao Nhan and Duong, Dat and Tran, Phuoc},
  title   = {A Large-Scale {V}ietnamese News Dataset for Text Classification: Construction and Evaluation},
  journal = {IEEE Access},
  volume  = {14},
  pages   = {109797--109808},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3711994}
}
```

Code is released under the [MIT](LICENSE) licence. The citation is also in [CITATION.bib](CITATION.bib).
