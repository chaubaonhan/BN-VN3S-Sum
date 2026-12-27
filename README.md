<div align="center">

# BN-VN3S-Sum

### A Large-Scale Vietnamese News Summarization Dataset<br>and a Controlled Benchmark of Sequence-to-Sequence Models

**Bao Nhan Chau**<sup>1</sup> [![ORCID](https://img.shields.io/badge/ORCID-iD-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0009-5027-314X) &nbsp;·&nbsp; **Anh Hoang**<sup>2,✉</sup> [![ORCID](https://img.shields.io/badge/ORCID-iD-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0003-2754-3710)

<sup>1</sup> Faculty of Information Technology, Ton Duc Thang University, Vietnam<br>
<sup>2</sup> School of Business Information Technology, College of Technology and Design, University of Economics Ho Chi Minh City, Vietnam

[![NLP Journal](https://img.shields.io/badge/NLP_Journal_(Elsevier)-Under_review-E67E22?style=for-the-badge)](https://www.sciencedirect.com/journal/natural-language-processing-journal)
[![Cite](https://img.shields.io/badge/Cite-BibTeX-1F5FA8?style=for-the-badge)](#-citation)
[![License](https://img.shields.io/badge/License-MIT-lightgrey?style=for-the-badge)](LICENSE)

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Transformers](https://img.shields.io/badge/🤗_Transformers-4.46+-FFD21E)](https://huggingface.co/docs/transformers)
[![Dataset](https://img.shields.io/badge/🤗_Dataset-BN--VN3S--Sum-FFD21E)](https://huggingface.co/datasets/BaoNhan/BN-VN3S-Sum)

[Citation](#-citation) · [Introduction](#-introduction) · [Results](#-results) · [Examples](#-examples) · [Installation](#%EF%B8%8F-installation) · [Usage](#-usage) · [Data](#-data)

</div>

> [!IMPORTANT]
> 📝 **This paper is under review at the [Natural Language Processing Journal](https://www.sciencedirect.com/journal/natural-language-processing-journal) (Elsevier).** It has not been accepted yet, and the numbers below may change during review.

**Research areas:** Natural Language Processing · Text Summarization · Evaluation

**Keywords:** `abstractive summarization` `Vietnamese` `faithfulness` `data leakage` `cross-dataset generalization`

## 📌 Citation

> [!TIP]
> **If you use this code, the metadata or the audit labels, please cite our manuscript.** Copy the BibTeX below, or use GitHub's **“Cite this repository”** button in the sidebar.

```bibtex
@unpublished{chau2026bnvn3ssum,
  title  = {{BN-VN3S-Sum}: A Large-Scale {V}ietnamese News Summarization Dataset
            and a Controlled Benchmark of Sequence-to-Sequence Models},
  author = {Chau, Bao Nhan and Hoang, Anh},
  year   = {2026},
  note   = {Manuscript under review}
}
```

<details>
<summary><b>Source corpus BN-VN3S (IEEE Access, 2026)</b></summary>
<br>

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

</details>

## 📖 Introduction

Vietnamese news summarization corpora have rarely been audited. **BN-VN3S-Sum** pairs 939,699 articles from VnExpress, Dân Trí and VietNamNet (2019–2026) with their *sapo*, the bold lead paragraph that serves as the reference summary. It is built from 1,013,203 raw records with eight reason-coded quality rules, exact and MinHash near-duplicate removal, story-grouped splits and an out-of-time test set (from 1 September 2025).

<p align="center"><img src="docs/images/fig_data_pipeline.png" alt="Data flow of BN-VN3S-Sum: collection, processing, release" width="900"></p>

We compare it with VietNews and the Vietnamese part of XL-Sum under identical definitions, audit the references with human annotators, and train six encoder–decoder models under one protocol:

- **Two models tie at a matched budget.** BARTpho-word and ViT5-large reach ROUGE-2 19.36 and 19.49 over three seeds; mT5-base trails every other model.
- **More data raises ROUGE, but also unsupported numbers.** Training on all 871,217 pairs adds 2.3–3.6 ROUGE-2 points with the same optimizer, but more outputs contain a number that is absent from the article.
- **Transfer is asymmetric.** Models trained on BN-VN3S-Sum lose at most 6.7% of ROUGE-2 on VietNews; models trained on VietNews lose 9–17% on BN-VN3S-Sum.
- **The references are noisy.** About a third of the BN-VN3S-Sum references add a detail that the article does not state. Training on references that pass a simple support filter raised the human faithfulness ratings of BARTpho-word, at a cost of less than one ROUGE-2 point.

## 📊 Results

ROUGE is computed on syllables with Vietnamese diacritics kept. Best model in **bold**, second best <ins>underlined</ins>.

### 1. In-domain, matched budget

ROUGE-2 F1. Every model is trained on 32,107 pairs per corpus (the size of the XL-Sum training split) for 3 epochs, seed 42.

| System | BN-VN3S-Sum | VietNews | XL-Sum (vi) |
|:--|:-:|:-:|:-:|
| Lead-3 | 12.09 | 14.22 | 8.41 |
| Lead-*k*\* | 12.55 | 15.01 | 8.70 |
| *Oracle (extractive upper bound)* | *28.97* | *31.95* | *18.17* |
| ViT5-base | 18.66 | 20.45 | 18.47 |
| ViT5-large | <ins>19.52</ins> | **21.66** | 19.28 |
| BARTpho-syllable | 18.94 | 20.57 | <ins>19.49</ins> |
| BARTpho-word | **19.65** | <ins>20.89</ins> | **19.64** |
| mT5-base | 15.82 | 17.31 | 15.36 |
| mBART-large-50 | 18.89 | 19.94 | 18.02 |

<sub>Over three seeds on BN-VN3S-Sum: ViT5-large 19.49 ± 0.71, BARTpho-word 19.36 ± 0.45, ViT5-base 18.57 ± 0.15. The difference between the first two is not significant (*p* = 0.17).</sub>

### 2. Full training splits

ROUGE-2 F1 after one epoch on all 871,217 BN-VN3S-Sum pairs (BN) or all 102,044 VietNews pairs (VN), seed 42.

| Model | BN-VN3S-Sum<br>BN | Out-of-time<br>BN | VietNews<br>BN | VietNews<br>VN | XL-Sum<br>BN | XL-Sum<br>VN |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| ViT5-base | 21.45 | 21.76 | 21.13 | 20.91 | 14.60 | 12.24 |
| ViT5-large | **23.14** | **23.48** | **22.59** | **22.03** | **16.22** | **14.77** |
| BARTpho-syllable | 21.47 | 21.52 | 21.40 | 20.59 | 14.87 | 12.83 |
| BARTpho-word | <ins>22.02</ins> | <ins>22.11</ins> | <ins>21.52</ins> | <ins>21.41</ins> | <ins>15.25</ins> | <ins>14.05</ins> |
| mT5-base | 19.74 | 20.36 | 19.99 | 18.28 | 13.62 | 11.09 |
| mBART-large-50 | 21.21 | 21.27 | 20.75 | 18.21† | 14.79 | 11.98† |

<sub>Columns give the test set, then the training corpus. mT5-base uses Adafactor here and AdamW in table 1; its matched-budget score with Adafactor is 16.74. † Unstable training run, not interpreted.</sub>

### 3. Cross-dataset transfer

ROUGE-2 F1 of BARTpho-word at the matched budget; in-domain results in bold.

| Trained on | BN-VN3S-Sum | Out-of-time | VietNews | XL-Sum (vi) |
|:--|:-:|:-:|:-:|:-:|
| BN-VN3S-Sum | **19.65** | **19.92** | 20.71 | 14.60 |
| VietNews | 16.74 | 16.78 | **20.89** | 13.71 |
| XL-Sum (vi) | 16.74 | 17.20 | 19.98 | **19.64** |

<details>
<summary><b>4. Human audit of the references</b></summary>
<br>

First round: 286 references, two annotators.

| | BN-VN3S-Sum (186) | VietNews (50) | XL-Sum (vi) (50) |
|:--|:-:|:-:|:-:|
| Accepted by both annotators | 63.4% | 58.0% | 54.0% |
| Content not stated in the article (≥ 1 annotator) | 31.2% | 18.0% | 46.0% |
| Omission of the main event (≥ 1 annotator) | 20.4% | 34.0% | 32.0% |

Extended round: one annotator rated all 558 references (186 per corpus) under a stricter written rule and accepted 29.0% (BN-VN3S-Sum), 31.2% (VietNews) and 16.1% (XL-Sum). BN-VN3S-Sum and VietNews do not differ detectably (*p* = 0.735). Acceptance depends strongly on the annotator, so rates should not be compared across the two rounds.

</details>

<details>
<summary><b>5. Training on better-supported references</b></summary>
<br>

A pair passes the support filter if its sapo contains no number absent from the article and at least 80% of its syllables occur in the article (59.7% of the training pairs pass). All models are trained on 32,107 pairs.

| Model | Training pairs | ROUGE-2 | Outputs with a novel number (%) | Outputs with a novel name (%) |
|:--|:--|:-:|:-:|:-:|
| ViT5-base (3 seeds) | Original sample | 18.57 | 4.25 | 19.67 |
| | Density-matched control | 18.23 | 2.95 | 16.81 |
| | Filtered | 17.91 | 0.55 | 14.56 |
| BARTpho-word (seed 42) | Original sample | 19.65 | 5.12 | 21.99 |
| | Density-matched control | 19.18 | 4.04 | 21.74 |
| | Filtered | 18.78 | 1.02 | 18.62 |

In a paired human evaluation of 100 articles, faithfulness (1–5) rose from 3.46 to 3.84 for the filtered BARTpho-word (*p* = 0.016).

</details>

<details>
<summary><b>6. ROUGE-2 by publication year</b></summary>
<br>

<p align="center"><img src="docs/images/fig_rouge2_by_year.png" alt="ROUGE-2 by publication year for ViT5-large, BARTpho-syllable, BARTpho-word and Lead-3" width="620"></p>

Scores rise from 2019 to 2024 for the models and for Lead-3 alike, because the references became more extractive. The 2026 point rests on only 110 articles and should not be read as a trend.

</details>

## 🔍 Examples

Two test articles with the reference and the outputs of four models trained on BN-VN3S-Sum, with English translations in grey. R-2 is the ROUGE-2 F1 of each output.

<p align="center"><img src="docs/images/fig_examples.png" alt="Two test articles with the reference sapo and the outputs of ViT5-large, BARTpho-word, mBART-large-50 and mT5-base" width="860"></p>

- **Example 1:** BARTpho-word adds a sentence that contradicts its own first sentence, and mT5-base turns an injury at a tournament into a withdrawal from it.
- **Example 2:** three models copy the opening sentence and miss the point of the reference. mT5-base adds a claim that the article contradicts, yet its ROUGE-2 is only a few points lower.

<sub>Article excerpts and sapos © the respective publishers, quoted for research illustration only and not covered by the MIT License.</sub>

## 🛠️ Installation

```bash
git clone https://github.com/chaubaonhan/BN-VN3S-Sum.git
cd BN-VN3S-Sum

python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e .
```

Check the installation (no GPU, data or downloads needed):

```bash
pip install -e ".[dev]" && pytest -q tests/test_pipeline.py
```

The notebooks below do not need this step: each one embeds the `bnsum` library.

## 🚀 Usage

The pipeline runs on Google Colab in three self-contained notebooks. The [reproduction guide](docs/REPRODUCIBILITY.md) describes every step.

| Notebook | Hardware | What it does |
|:--|:--|:--|
| [`A_build_dataset_EDA_CPU`](notebooks/A_build_dataset_EDA_CPU.ipynb) | CPU, High-RAM | builds the pairs and splits; corpus statistics; overlap checks |
| [`B_benchmark_A100`](notebooks/B_benchmark_A100.ipynb) | GPU | baselines, fine-tuning, decoding, scoring; can be split over parallel sessions |
| [`C_analysis_human_eval_CPU`](notebooks/C_analysis_human_eval_CPU.ipynb) | CPU | result tables, bootstrap intervals, paired tests, first-round audit |

They cover the corpus statistics, the matched-budget benchmark (tables 1 and 3) and the first audit round. The code of the full-scale and filtered-training runs is not included yet.

**Score your own summaries** with the ROUGE of the paper:

```python
from bnsum.metrics import rouge_scores

print(rouge_scores("tóm tắt của mô hình", "tóm tắt tham chiếu"))
```

> [!NOTE]
> The default tokenizer of `rouge-score` keeps only `[a-z0-9]` and splits every accented Vietnamese syllable, which inflates the scores (BARTpho-word: 27.81 instead of 19.65). `bnsum.metrics` uses a syllable tokenizer.

<details>
<summary><b>Training and decoding settings (matched budget)</b></summary>
<br>

| Setting | Value |
|:--|:--|
| Models | `VietAI/vit5-base`, `VietAI/vit5-large`, `vinai/bartpho-syllable`, `vinai/bartpho-word`, `google/mt5-base`, `facebook/mbart-large-50` |
| Budget | 32,107 pairs per corpus, 3 epochs (3,012 steps), effective batch size 32, bf16 |
| Optimizer | AdamW, 5% warm-up, linear decay; learning rate 1e-4 (T5 family), 3e-5 (BART family) |
| Maximum length | 1,024 input and 128 output subword tokens |
| Decoding | beam 4, length penalty 1.0, no repeated 3-grams |

</details>

## 📂 Data

| Split | BN-VN3S-Sum | VietNews | XL-Sum (vi) |
|:--|--:|--:|--:|
| Train | 871,217 | 102,044 | 32,107 |
| Validation | 9,997 | 22,496 | 4,013 |
| Test | 9,999 | 22,498 | 4,013 |
| Out-of-time test | 10,000 | – | – |
| Median article / summary length (syllables) | 508 / 32 | 424 / 32 | 614 / 32 |

<sub>The BN-VN3S-Sum splits do not add up to 939,699 because articles after the cut-off date that were not sampled, or that share a story with the out-of-time test set, are left out. VietNews counts are after removing exact duplicates within each split.</sub>

The [metadata package on Hugging Face](https://huggingface.co/datasets/BaoNhan/BN-VN3S-Sum) (access on request) lists the id, URL, outlet, date, topic, split, story group, cleaning flags and content hashes of the articles, together with the anonymized labels of the first audit round.

The articles and sapos belong to VnExpress, Dân Trí and VietNamNet, so the full texts are **not** redistributed here or on Hugging Face. Notebook A reads them from a private repository and needs a token with read access. VietNews and XL-Sum are downloaded from their original distributors.

## 🗂️ Repository structure

```
BN-VN3S-Sum/
├── src/bnsum/           normalization, quality rules, de-duplication, splits, statistics,
│                        Vietnamese ROUGE, bootstrap, faithfulness proxies, training, tables, figures
├── notebooks/           the three self-contained Colab notebooks A, B and C
├── scripts/             code that generates the notebooks from the library
├── docs/                reproduction guide and figures
└── tests/               unit tests and dry runs of the notebooks on synthetic data
```

## 🙏 Acknowledgments

This research is funded by University of Economics Ho Chi Minh City, Vietnam (UEH).

## 📬 Contact

Bao Nhan Chau, 522h0093@student.tdtu.edu.vn · Anh Hoang (corresponding author), anhh@ueh.edu.vn

## 📄 License

The code is released under the [MIT License](LICENSE), the metadata and annotations on Hugging Face under CC BY 4.0. Neither covers the news articles and sapos, which remain the property of their publishers.
