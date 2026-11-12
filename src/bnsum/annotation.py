"""Human evaluation: stratified sampling, blinded sheets, agreement.

Two studies share this module:

E2  Reference-quality audit -- is the sapo/summary a good summary of the
    article? Items: (article, reference). Sampled from BN-VN3S-Sum (strata:
    source x year x length tercile) and from the two comparison corpora.
E5  System-output error analysis -- items: (article, reference, system
    output); outputs are blinded and shuffled across systems.

Rubric (1-5 Likert unless stated):
  informativeness  -- covers the article's main event/claim
  faithfulness     -- every statement supported by the article (1 = major error)
  coherence        -- reads as a well-formed, self-contained summary
  suitable         -- binary: usable as a reference summary (E2 only)
  error_tags       -- multi-select: entity, number, time, omission,
                      hallucination, clickbait_teaser, missing_subject,
                      mismatch_with_body, other
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .metrics import cohen_kappa, krippendorff_alpha

ERROR_TAGS = [
    "entity", "number", "time", "omission", "hallucination",
    "clickbait_teaser", "missing_subject", "mismatch_with_body", "other",
]
LIKERT = ["informativeness", "faithfulness", "coherence"]


def stratified_sample(
    df: pd.DataFrame, strata: Sequence[str], n: int, seed: int = 7, min_per_stratum: int = 1
) -> pd.DataFrame:
    """Proportional allocation with a floor; deterministic given seed."""
    g = df.groupby(list(strata), dropna=False)
    sizes = g.size()
    alloc = np.maximum(min_per_stratum, np.floor(n * sizes / sizes.sum()).astype(int))
    # trim/pad to exactly n (largest strata adjusted first)
    diff = n - alloc.sum()
    order = sizes.sort_values(ascending=False).index
    i = 0
    while diff != 0 and len(order):
        k = order[i % len(order)]
        if diff > 0 and alloc[k] < sizes[k]:
            alloc[k] += 1
            diff -= 1
        elif diff < 0 and alloc[k] > min_per_stratum:
            alloc[k] -= 1
            diff += 1
        i += 1
        if i > 10 * len(order) * max(1, abs(diff)) + 1000:
            break
    parts = []
    for k, grp in g:
        if isinstance(k, tuple) and len(strata) == 1:
            k = k[0]
        m = int(min(alloc.get(k, 0), len(grp)))
        if m:
            parts.append(grp.sample(n=m, random_state=seed))
    return pd.concat(parts)


def make_sheet(items: pd.DataFrame, annotator_ids: Sequence[str], with_output: bool, seed: int = 11) -> Dict[str, pd.DataFrame]:
    """One shuffled, blinded sheet per annotator + a private key file."""
    base = items.reset_index(drop=True).copy()
    base["item_id"] = [f"it{i:05d}" for i in range(len(base))]
    cols = ["item_id", "article", "reference"] + (["output"] if with_output else [])
    rating_cols = LIKERT + ([] if with_output else ["suitable"]) + ERROR_TAGS + ["comment"]
    sheets = {}
    for a_i, a in enumerate(annotator_ids):
        s = base[cols].sample(frac=1.0, random_state=seed + a_i).copy()
        for c in rating_cols:
            s[c] = ""
        sheets[a] = s
    key_cols = [c for c in base.columns if c not in ("article", "reference", "output")]
    sheets["_key"] = base[key_cols]
    return sheets


def agreement(sheets: Dict[str, pd.DataFrame], ordinal_cols: Sequence[str] = LIKERT,
              binary_cols: Sequence[str] = ("suitable",) + tuple(ERROR_TAGS)) -> pd.DataFrame:
    """Krippendorff alpha (ordinal) for Likert items, alpha (nominal) and
    Cohen kappa (first two annotators) for binary items."""
    ann = [k for k in sheets if not k.startswith("_")]
    aligned = [sheets[a].set_index("item_id").sort_index() for a in ann]
    rows = []

    def to_num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    for c in list(ordinal_cols) + list(binary_cols):
        if not all(c in s.columns for s in aligned):
            continue
        data = [[to_num(v) for v in s[c].tolist()] for s in aligned]
        if all(v is None for row in data for v in row):
            continue
        lvl = "ordinal" if c in ordinal_cols else "nominal"
        r = {"item": c, "level": lvl, "alpha": krippendorff_alpha(data, lvl)}
        if lvl == "nominal" and len(aligned) >= 2:
            pairs = [(x, y) for x, y in zip(data[0], data[1]) if x is not None and y is not None]
            if pairs:
                r["cohen_kappa_12"] = cohen_kappa([p[0] for p in pairs], [p[1] for p in pairs])
        r["n_items"] = sum(1 for col in zip(*data) if sum(v is not None for v in col) >= 2)
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Vietnamese Excel sheets for annotators (guideline tab + drop-down cells)
# ---------------------------------------------------------------------------
VI_COLS = {
    "item_id": "Mã mẫu",
    "article": "Bài báo",
    "reference": "Tóm tắt (sapo)",
    "output": "Tóm tắt cần chấm",
    "informativeness": "Đủ ý chính (1-5)",
    "faithfulness": "Trung thực (1-5)",
    "coherence": "Mạch lạc (1-5)",
    "suitable": "Dùng làm tóm tắt được? (1=có, 0=không)",
    "entity": "Sai tên riêng (0/1)",
    "number": "Sai số liệu (0/1)",
    "time": "Sai thời gian (0/1)",
    "omission": "Bỏ sót ý chính (0/1)",
    "hallucination": "Có ý không có trong bài (0/1)",
    "clickbait_teaser": "Giật tít / chỉ là câu dẫn (0/1)",
    "missing_subject": "Thiếu chủ thể (0/1)",
    "mismatch_with_body": "Lệch nội dung bài (0/1)",
    "other": "Lỗi khác (0/1)",
    "comment": "Ghi chú",
}
VI_COLS_E5 = dict(VI_COLS, reference="Tóm tắt tham chiếu (chỉ để đối chiếu)")
_BACK = {v: k for d in (VI_COLS, VI_COLS_E5) for k, v in d.items()}

GUIDE_COMMON = [
    ("Mục đích", "Bạn đánh giá chất lượng các bản tóm tắt tin tức tiếng Việt. Không có đáp án đúng tuyệt đối; hãy chấm theo hướng dẫn và theo đánh giá độc lập của bạn. KHÔNG trao đổi với người chấm khác trong lúc chấm."),
    ("Cách làm", "Mỗi dòng ở tab 'Cham_diem' là một mẫu. Đọc Bài báo trước, sau đó đọc bản tóm tắt cần chấm, rồi điền các cột màu vàng bằng danh sách chọn (bấm vào ô để chọn). Không sửa các cột chữ và không đổi thứ tự dòng."),
    ("Đủ ý chính (1-5)", "Bản tóm tắt có nêu được sự kiện / thông tin quan trọng nhất của bài không? 1 = không nêu được gì quan trọng; 3 = nêu được một phần; 5 = nêu đủ ý chính."),
    ("Trung thực (1-5)", "Mọi thông tin trong bản tóm tắt có được bài báo hỗ trợ không? 1 = có thông tin sai hoặc mâu thuẫn nghiêm trọng với bài; 3 = có chi tiết nhỏ không có trong bài; 5 = mọi thông tin đều đúng với bài."),
    ("Mạch lạc (1-5)", "Bản tóm tắt có đọc trôi chảy, tự đứng được (không cần đọc bài mới hiểu) không? 1 = khó hiểu; 3 = hiểu được nhưng vụng; 5 = trôi chảy, rõ ràng."),
    ("Các cột lỗi (0/1)", "Điền 1 nếu lỗi có xuất hiện, 0 nếu không. Có thể chọn nhiều lỗi. Sai tên riêng: tên người/tổ chức/địa danh sai so với bài. Sai số liệu: con số sai. Sai thời gian: ngày/tháng/thời điểm sai. Bỏ sót ý chính: thiếu sự kiện chính. Có ý không có trong bài: thông tin bịa hoặc không kiểm chứng được từ bài. Giật tít / chỉ là câu dẫn: chỉ gợi tò mò, không cho biết sự việc. Thiếu chủ thể: không rõ ai/cái gì. Lệch nội dung bài: nói về chuyện khác với bài."),
    ("Ghi chú", "Ghi ngắn gọn nếu bạn phân vân hoặc chọn 'Lỗi khác'."),
    ("Thời gian", "Trung bình 2-4 phút mỗi mẫu. Nên chấm thành nhiều buổi, mỗi buổi tối đa khoảng 1 giờ để giữ tập trung."),
]
GUIDE_E2 = GUIDE_COMMON + [
    ("Riêng phiếu này (E2)", "Bản tóm tắt là đoạn sapo (đoạn in đậm đầu bài) do tòa soạn viết, hoặc tóm tắt có sẵn của bộ dữ liệu khác. Thêm cột 'Dùng làm tóm tắt được?': chọn 1 nếu đoạn này có thể dùng làm bản tóm tắt chuẩn của bài, 0 nếu nó chỉ là câu dẫn, giật tít, hoặc không phản ánh nội dung chính."),
]
GUIDE_E5 = GUIDE_COMMON + [
    ("Riêng phiếu này (E5)", "Bản tóm tắt cần chấm do máy sinh ra; bạn không biết máy nào. Cột 'Tóm tắt tham chiếu' chỉ để đối chiếu: hãy chấm theo BÀI BÁO, không theo bản tham chiếu (bản tham chiếu cũng có thể sai)."),
]


import re as _re
_ILLEGAL = _re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def write_sheet_xlsx(df: pd.DataFrame, path: str, study: str = "E2", max_chars: int = 32000) -> None:
    """Annotator workbook: tab 'Huong_dan' (guidelines) + tab 'Cham_diem'
    (items, Vietnamese headers, drop-down validation on rating cells)."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    cols = VI_COLS_E5 if study == "E5" else VI_COLS
    wb = Workbook()
    g = wb.active
    g.title = "Huong_dan"
    g.append(["Mục", "Hướng dẫn"])
    for r in (GUIDE_E5 if study == "E5" else GUIDE_E2):
        g.append(list(r))
    g.column_dimensions["A"].width = 26
    g.column_dimensions["B"].width = 120
    for row in g.iter_rows():
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    for c in g[1]:
        c.font = Font(bold=True)

    ws = wb.create_sheet("Cham_diem")
    keys = list(df.columns)
    ws.append([cols.get(k, k) for k in keys])
    for _, r in df.iterrows():
        vals = []
        for k in keys:
            v = r[k]
            if isinstance(v, str):
                v = _ILLEGAL.sub("", v)          # control characters scraped from HTML break .xlsx
            if isinstance(v, str) and len(v) > max_chars:
                v = v[:max_chars] + " [...]"
            vals.append(None if (isinstance(v, float) and np.isnan(v)) or v == "" else v)
        ws.append(vals)
    n = len(df) + 1
    likert = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True)
    binary = DataValidation(type="list", formula1='"0,1"', allow_blank=True)
    ws.add_data_validation(likert)
    ws.add_data_validation(binary)
    yellow = PatternFill("solid", fgColor="FFF4C2")
    for j, k in enumerate(keys, start=1):
        L = get_column_letter(j)
        rng = f"{L}2:{L}{n}"
        if k in LIKERT:
            likert.add(rng)
        elif k in ERROR_TAGS or k == "suitable":
            binary.add(rng)
        width = {"article": 90, "reference": 45, "output": 45, "comment": 30}.get(k, 14)
        ws.column_dimensions[L].width = width
        if k in LIKERT or k in ERROR_TAGS or k in ("suitable", "comment"):
            for i in range(2, n + 1):
                ws[f"{L}{i}"].fill = yellow
    for row in ws.iter_rows(min_row=1, max_row=n):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    for c in ws[1]:
        c.font = Font(bold=True)
    ws.freeze_panes = "B2"
    wb.save(path)


def read_sheet_xlsx(path: str) -> pd.DataFrame:
    """Read a filled workbook back with the machine column names."""
    df = pd.read_excel(path, sheet_name="Cham_diem")
    return df.rename(columns={c: _BACK.get(c, c) for c in df.columns})
