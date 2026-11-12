<p align="center">
  <a href="https://www.sciencedirect.com/journal/natural-language-processing-journal"><img src="docs/images/nlp-journal-readme-banner.svg" alt="Natural Language Processing Journal (Elsevier) — tạp chí dự kiến nộp" width="900"></a>
</p>

<h1 align="center">BN-VN3S-Sum</h1>

<p align="center">
  <a href="README.md"><img src="docs/images/badges/language-vi-active.svg" alt="Tiếng Việt" height="36"></a>
  <a href="README.en.md"><img src="docs/images/badges/language-en.svg" alt="English" height="36"></a>
</p>

<p align="center"><strong>Bộ dữ liệu tóm tắt tin tức tiếng Việt quy mô lớn<br>và benchmark có kiểm soát cho các mô hình sequence-to-sequence</strong></p>

<p align="center"><em>BN-VN3S-Sum: A Large-Scale Vietnamese News Summarization Dataset and a Controlled Benchmark of Sequence-to-Sequence Models</em></p>

<p align="center"><b>Bao Nhan Chau</b> · Anh Hoang</p>

<p align="center">
  <a href="https://huggingface.co/datasets/BaoNhan/Vietnam_News_3_Sources"><img src="docs/images/badges/dataset.svg" alt="Dataset — Hugging Face" height="36"></a>
  <a href="src/bnsum/"><img src="docs/images/badges/code.svg" alt="Source code" height="36"></a>
  <a href="#kết-quả-trong-bài-báo"><img src="docs/images/badges/results-vi.svg" alt="Kết quả" height="36"></a>
  <a href="docs/REPRODUCIBILITY.md"><img src="docs/images/badges/guide-vi.svg" alt="Hướng dẫn" height="36"></a>
  <a href="#trích-dẫn"><img src="docs/images/badges/cite-vi.svg" alt="Trích dẫn" height="36"></a>
</p>

<p align="center">
  <a href="https://www.sciencedirect.com/journal/natural-language-processing-journal"><img src="docs/images/badges/status.svg" alt="NLP Journal (Elsevier) · Manuscript" height="36"></a>
</p>

Bản thảo chuẩn bị gửi tạp chí *Natural Language Processing Journal* (Elsevier). **Trạng thái: bản thảo, chưa qua bình duyệt.**

## Giới thiệu

<p align="center">
  <img src="docs/images/graphical_abstract.png" alt="BN-VN3S-Sum: 3 outlets → clean & filter → BN-VN3S-Sum → 6 Seq2Seq models → benchmark" width="900">
</p>

BN-VN3S-Sum là bộ dữ liệu tóm tắt đơn văn bản tiếng Việt được dựng từ kho tin BN-VN3S gồm ba báo điện tử VnExpress, Dân Trí và VietNamNet (01/01/2019 – 25/02/2026). Đoạn **sapo** in đậm ở đầu mỗi bài được dùng làm tóm tắt tham chiếu. Từ **1.013.203** bản ghi thô, pipeline giữ lại **939.699** cặp bài báo – sapo sau khi chuẩn hóa Unicode và dấu thanh, áp dụng tám luật chất lượng có mã lý do, loại trùng chính xác và gần trùng (MinHash), rồi chia tập theo nhóm tin cùng một tập kiểm tra ngoài thời gian (từ 01/09/2025).

Bài báo so sánh BN-VN3S-Sum với VietNews và phần tiếng Việt của XL-Sum bằng cùng một bộ định nghĩa (độ dài, tỉ lệ nén, mức trích xuất, lead bias). Hai người chấm độc lập kiểm tra chất lượng sapo. Sau đó các baseline Lead, oracle trích xuất và sáu mô hình encoder–decoder (ViT5-base/large, BARTpho-syllable/word, mT5-base, mBART-large-50) được huấn luyện và giải mã theo **cùng một giao thức**, có khoảng tin cậy bootstrap, kiểm định cặp, đánh giá chéo bộ dữ liệu, theo thời gian và các chỉ số proxy về tính trung thực.

<p align="center"><img src="docs/images/fig_data_pipeline.png" alt="Luồng dựng dữ liệu BN-VN3S-Sum" width="900"></p>

| Tập | BN-VN3S-Sum | VietNews | XL-Sum (vi) |
| --- | ---: | ---: | ---: |
| Train | 871.217 | 102.044 | 32.107 |
| Validation | 9.997 | 22.496 | 4.013 |
| Test | 9.999 | 22.498 | 4.013 |
| Test ngoài thời gian | 10.000 | – | – |
| Trung vị độ dài bài / tóm tắt (âm tiết) | 508 / 32 | 424 / 32 | 614 / 32 |

Số cặp VietNews là sau khi bỏ các bản trùng chính xác trong cùng một split của bản phân phối công khai.

## Kết quả trong bài báo

Các số dưới đây được chép từ các bảng trong bài báo. Mọi mô hình được huấn luyện với **cùng ngân sách**: 32.107 cặp mỗi bộ dữ liệu (bằng cỡ tập train XL-Sum), 3 epoch, batch hiệu dụng 32, seed 42. ROUGE tính trên âm tiết, giữ nguyên dấu tiếng Việt.

### Trong miền — ROUGE-2 F1

| Hệ thống | BN-VN3S-Sum | VietNews | XL-Sum (vi) |
| --- | ---: | ---: | ---: |
| Lead-3 | 12.09 | 14.22 | 8.41 |
| Lead-k* | 12.55 | 15.01 | 8.70 |
| Oracle (cận trên trích xuất) | 28.97 | 31.95 | 18.17 |
| ViT5-base | 18.66 | 20.45 | 18.47 |
| ViT5-large | 19.52 | **21.66** | 19.28 |
| BARTpho-syllable | 18.94 | 20.57 | 19.49 |
| BARTpho-word | **19.65** | 20.89 | **19.64** |
| mT5-base | 15.82 | 17.31 | 15.36 |
| mBART-large-50 | 18.89 | 19.94 | 18.02 |

Trên BN-VN3S-Sum, BARTpho-word (19.65; KTC 95% 19.37–19.96) và ViT5-large không khác biệt có ý nghĩa thống kê (bootstrap cặp, hiệu chỉnh Holm). Độ lệch chuẩn qua 3 seed của ViT5-base là 0.15 điểm.

### Chéo bộ dữ liệu — ROUGE-2 F1 của BARTpho-word

| Train \ Test | BN-VN3S-Sum | BN-VN3S-Sum (ngoài thời gian) | VietNews | XL-Sum (vi) |
| --- | ---: | ---: | ---: | ---: |
| BN-VN3S-Sum | **19.65** | **19.92** | 20.71 | 14.60 |
| VietNews | 16.74 | 16.78 | **20.89** | 13.71 |
| XL-Sum (vi) | 16.74 | 17.20 | 19.98 | **19.64** |

Mô hình train trên BN-VN3S-Sum mất tối đa 6,7% ROUGE-2 khi chuyển sang VietNews, còn chiều ngược lại mất 9–17%. Không mô hình nào giảm điểm trên tập ngoài thời gian.

### Kiểm tra chất lượng sapo bởi hai người chấm (286 mẫu)

| | BN-VN3S-Sum | VietNews | XL-Sum (vi) |
| --- | ---: | ---: | ---: |
| Cả hai người chấm chấp nhận làm tóm tắt | 63,4% | 58,0% | 54,0% |
| Có nội dung không có trong bài (≥1 người gắn nhãn) | 31,2% | 18,0% | 46,0% |
| Bỏ sót sự kiện chính (≥1 người gắn nhãn) | 20,4% | 34,0% | 32,0% |

Số cụ thể của từng nhãn lỗi và độ đồng thuận (Krippendorff α) có trong bài báo. Chỉ số “con số không có trong bài” tương quan tốt với điểm trung thực của người chấm (Spearman ρ = −0,52).

<p align="center"><img src="docs/images/fig_rouge2_by_year.png" alt="ROUGE-2 theo năm xuất bản" width="620"></p>

### Ví dụ đầu ra

<p align="center"><img src="docs/images/fig_examples.png" alt="Hai ví dụ trong tập test với tham chiếu và đầu ra của bốn mô hình" width="900"></p>

## Chạy lại thí nghiệm

Toàn bộ pipeline chạy trên **Google Colab** qua ba notebook độc lập (mỗi notebook nhúng sẵn thư viện `bnsum`, không cần cài thêm từ repo). Xem [hướng dẫn đầy đủ](docs/REPRODUCIBILITY.md).

| Notebook | Phần cứng | Việc làm |
| --- | --- | --- |
| [A_build_dataset_EDA_CPU.ipynb](notebooks/A_build_dataset_EDA_CPU.ipynb) | CPU High-RAM | Dựng dữ liệu từ BN-VN3S, VietNews, XL-Sum; thống kê; kiểm tra trùng lặp; hình và bảng dữ liệu |
| [B_benchmark_A100.ipynb](notebooks/B_benchmark_A100.ipynb) | GPU (A100/L4/RTX PRO 6000) | Baseline, fine-tune, giải mã beam-4, chấm ROUGE/BERTScore/proxy; chia việc cho nhiều phiên song song |
| [C_analysis_human_eval_CPU.ipynb](notebooks/C_analysis_human_eval_CPU.ipynb) | CPU | Bảng kết quả, KTC bootstrap, kiểm định cặp, chéo bộ, độ bền, phân tích người chấm |

| Thông số | Giá trị |
| --- | --- |
| Mô hình | VietAI/vit5-base, VietAI/vit5-large, vinai/bartpho-syllable, vinai/bartpho-word, google/mt5-base, facebook/mbart-large-50 |
| Ngân sách | 32.107 cặp/bộ, 3 epoch (3.012 bước), batch hiệu dụng 32, bf16 |
| Learning rate | 1e-4 (T5), 3e-5 (BART) |
| Input / output tối đa | 1.024 / 128 subword |
| Giải mã | beam 4, length penalty 1.0, không lặp 3-gram |
| Seed | 42 (mọi run); 43, 44 thêm cho ViT5-base trên BN-VN3S-Sum |

Kiểm thử đơn vị (không cần GPU):

~~~bash
python -m pip install -e . pytest
pytest -q tests/test_pipeline.py
~~~

> **Lưu ý về ROUGE:** tokenizer mặc định của `rouge-score` chỉ giữ ký tự `[a-z0-9]` nên xóa mọi âm tiết tiếng Việt có dấu. `bnsum.metrics` dùng tokenizer theo âm tiết.

## Dữ liệu và bản quyền

**Repository không chứa văn bản bài báo hay sapo.** Nội dung thuộc bản quyền của VnExpress, Dân Trí và VietNamNet. Gói metadata BN-VN3S (định danh, URL, báo, ngày, nhãn chủ đề) có trên [Hugging Face](https://huggingface.co/datasets/BaoNhan/Vietnam_News_3_Sources). Notebook A đọc toàn văn từ một kho Hugging Face riêng tư và cần token có quyền đọc. VietNews và XL-Sum được tải từ nhà phân phối gốc. `data/`, `runs/` và các tệp dữ liệu/trọng số đều bị Git bỏ qua.

## Nội dung repository

~~~
src/bnsum/     thư viện: chuẩn hóa, luật lọc, loại trùng, chia tập, thống kê, ROUGE tiếng Việt,
               bootstrap, proxy trung thực, huấn luyện/giải mã, chấm điểm, bảng và hình
notebooks/     ba notebook Colab A, B, C (tự chứa)
scripts/       mã sinh các notebook từ thư viện
tests/         kiểm thử đơn vị và chạy thử notebook trên dữ liệu giả
docs/          hướng dẫn chạy lại, hình minh họa
~~~

## Trích dẫn

Trạng thái: **bản thảo**. Thông tin xuất bản sẽ được cập nhật.

```bibtex
@unpublished{chau2026bnvn3ssum,
  author = {Chau, Bao Nhan and Hoang, Anh},
  title  = {{BN-VN3S-Sum}: A Large-Scale {V}ietnamese News Summarization Dataset and a Controlled Benchmark of Sequence-to-Sequence Models},
  year   = {2026},
  note   = {Manuscript}
}
```

Kho tin gốc BN-VN3S:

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

Mã nguồn theo giấy phép [MIT](LICENSE). Thông tin trích dẫn cũng có trong [CITATION.bib](CITATION.bib).
