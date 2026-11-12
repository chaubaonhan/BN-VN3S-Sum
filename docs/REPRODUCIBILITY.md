# Chạy lại BN-VN3S-Sum

**Tiếng Việt** | [English](REPRODUCIBILITY.en.md) · [README](../README.md)

Toàn bộ kết quả trong bài báo được tạo bằng ba notebook Colab trong thư mục [notebooks/](../notebooks/). Mỗi notebook tự chứa: ô đầu tiên ghi thư viện `bnsum` ra `/content/lib`, nên không cần clone repo trên Colab. Các notebook được sinh từ mã trong [src/bnsum/](../src/bnsum/) bằng `python scripts/build_notebooks.py`.

**Repository không phân phối văn bản bài báo, sapo, split đã dựng hay trọng số mô hình.**

## 1. Chuẩn bị (một lần)

1. Tạo thư mục Google Drive `MyDrive/BN-VN3S-Sum/`. Ba notebook đọc và ghi chung thư mục này.
2. Trong Colab, mở *Secrets* (biểu tượng chìa khóa), thêm `HF_TOKEN` là token Hugging Face có quyền đọc kho toàn văn BN-VN3S, rồi bật *Notebook access*. Gói metadata công khai có tại [BaoNhan/Vietnam_News_3_Sources](https://huggingface.co/datasets/BaoNhan/Vietnam_News_3_Sources); toàn văn nằm trong kho riêng tư `BaoNhan/Vietnam_News_3_Sources_Full` và cần được cấp quyền.
3. VietNews và XL-Sum (tiếng Việt) được tải tự động từ Hugging Face.

Cấu trúc trên Drive sau khi chạy:

~~~
BN-VN3S-Sum/
  data/          dữ liệu đã làm sạch, split, metadata phát hành
  runs/matched/  mỗi run một thư mục <model>__<corpus>: dự đoán, điểm, log, thời gian
  human_eval/E2/ phiếu chấm của hai người chấm (không phân phối)
  paper_out/     số liệu (numbers_*.tex), bảng (tables/) và hình (figures/) cho bài báo
~~~

## 2. Notebook A — dựng dữ liệu và EDA (CPU)

- Runtime: **CPU, High-RAM**. Chạy *Run all*. Bị ngắt thì chạy lại; các shard đã xử lý được bỏ qua.
- Các bước: tải BN-VN3S (ghi lại revision của kho) → chuẩn hóa NFC, chuẩn hóa vị trí dấu thanh (oa/oe/uy), bỏ nhãn báo, chú thích ảnh, byline, câu lặp → 8 luật lọc theo thứ tự, ghi mã lý do → sapo khuôn mẫu → loại trùng chính xác và MinHash (5-gram, 128 hoán vị, 16×8, Jaccard ≥ 0,8) → nhóm tin (3-gram tiêu đề + sapo, Jaccard ≥ 0,5) → split theo nhóm tin, phân tầng theo báo, tập test ngoài thời gian từ 2025-09-01.
- Dựng VietNews (bỏ bản trùng chính xác trong cùng split) và XL-Sum (vi) theo cùng lược đồ; luật lọc chỉ chạy ở chế độ thống kê.
- Thống kê cùng định nghĩa cho ba bộ, kiểm tra trùng giữa train–test và giữa các bộ, xuất bảng/hình vào `paper_out/`, tạo phiếu chấm cho kiểm tra sapo.

## 3. Notebook B — benchmark (GPU)

Mở notebook B ở một hoặc nhiều phiên Colab GPU. Ô cấu hình:

| Biến | Ý nghĩa |
| --- | --- |
| `PRESET` | `'matched'` (dùng trong bài: 32.107 cặp/bộ, 3 epoch), `'pilot'` (thử nhanh), `'capped'` |
| `N_WORKERS` | số phiên GPU chạy song song |
| `WORKER_ID` | số thứ tự của phiên này, từ 0 đến `N_WORKERS-1` |
| `ROLE` | `'train'` (huấn luyện phần việc của mình rồi chấm) hoặc `'score'` (chỉ chấm điểm) |

- 20 run (18 run chính seed 42 và 2 seed thêm cho ViT5-base trên BN-VN3S-Sum) được chia cố định cho các phiên theo chi phí ước tính, nên các phiên không tranh việc nhau. Baseline Lead và Oracle chỉ chạy ở phiên 0.
- Batch theo bộ nhớ GPU; nếu thiếu bộ nhớ, notebook bật gradient checkpointing trước rồi mới giảm batch. Batch hiệu dụng luôn là 32.
- Chấm ROUGE và proxy trên CPU chạy nền; BERTScore (XLM-RoBERTa-large) và NLI (mDeBERTa-v3 XNLI) chạy trên GPU.
- Mọi bước resume được: checkpoint, dự đoán và điểm đã có đều được bỏ qua. Trạng thái và lỗi ghi ở `runs/matched/_logs/`.

## 4. Notebook C — bảng và phân tích (CPU)

- Chạy được bất cứ lúc nào. §0 phân tích phiếu chấm của hai người chấm (Krippendorff α, κ có trọng số, KTC bootstrap, Fisher, Mann–Whitney) và kiểm chứng các proxy trung thực trên các sapo đã chấm.
- §0e công bố gói metadata và nhãn ẩn danh của người chấm lên Hugging Face (`BaoNhan/BN-VN3S-Sum`), tự loại mọi cột văn bản; cần secret `HF_TOKEN_WRITE`.
- Các mục kết quả tự bỏ qua cho đến khi notebook B chấm xong. Khi B xong: bảng trong miền với KTC 95%, kiểm định bootstrap cặp có hiệu chỉnh Holm, chéo bộ dữ liệu, test không trùng lặp, theo báo/năm/độ dài, bảng compute.

## 5. Kiểm thử cục bộ

~~~bash
python -m pip install -e . pytest
pytest -q tests/test_pipeline.py      # kiểm thử đơn vị
python tests/dryrun_nb01.py           # chạy thử notebook A trên dữ liệu giả
~~~

## Ghi chú

- ROUGE tính trên âm tiết viết thường, bỏ dấu câu, giữ số. Tokenizer mặc định của `rouge-score` xóa âm tiết có dấu, nên không dùng cho tiếng Việt.
- Thời gian chạy trong bài được đo trên nhiều loại GPU khác nhau (A100 40/80 GB, RTX PRO 6000) và chỉ mang tính tham khảo.
