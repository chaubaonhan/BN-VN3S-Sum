"""Offline tests; fixtures are short excerpts of real BN-VN3S rows inspected
through the Hugging Face dataset viewer (rows 0, 500000, 900000)."""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from bnsum import text as T  # noqa: E402
from bnsum.clean import FilterConfig, clean_record, parse_date  # noqa: E402
from bnsum.corpus import clean_shard, deduplicate, event_groups, funnel, mark_boilerplate  # noqa: E402
from bnsum.dedup import MinHasher, near_dup_clusters  # noqa: E402
from bnsum.metrics import (cohen_kappa, faithfulness_proxies, holm_bonferroni, krippendorff_alpha,  # noqa: E402
                           nli_support, paired_bootstrap, rouge_l, rouge_n, rouge_scores)
from bnsum.split import make_splits  # noqa: E402
from bnsum.stats import coverage_density, fragments, greedy_oracle, lead_k, novel_ngram_pct, pair_stats  # noqa: E402
from bnsum.annotation import agreement, make_sheet, stratified_sample  # noqa: E402

DANTRI = {
    "date": "Thứ ba, 06/02/2024 - 05:30",
    "title": 'Nam sinh lớp 11 "trường làng" đạt 9.0 IELTS',
    "description": "(Dân trí) - Nguyễn Hàn Bách - học sinh lớp 11I2 Trường THPT Tây Hồ - làm dậy sóng mạng xã hội khi đạt 9.0 IELTS.",
    "text": ("Ông Nguyễn Anh Tuấn - Hiệu trưởng Trường THPT Tây Hồ (quận Tây Hồ, Hà Nội) - xác nhận với phóng viênDân trívề "
             "việc học sinh của trường đạt 9.0 IELTS. Nam sinh là Nguyễn Hàn Bách, sinh năm 2007, đang học lớp 11I2 - lớp định "
             "hướng IELTS của trường. Bách đạt điểm tuyệt đối ở 3 kỹ năng nghe - đọc - nói và đạt 8.5 điểm ở kỹ năng viết. "
             "Kết quả xuất sắc này Bách nhận được vào ngày 4/2 vừa qua. Bảng điểm 4 kỹ năng IELTS của Nguyễn Hàn Bách (Ảnh: THPT Tây Hồ). "
             "Đây là lần đầu tiên Hà Nội có một học sinh đạt 9.0 IELTS không học trường chuyên, hệ chuyên. Trước đó, phần lớn "
             "học sinh có chứng chỉ IELTS 9.0 là học sinh của Trường THPT Chuyên Hà Nội - Amsterdam."),
    "author": "Sự kiện",
    "url": "https://dantri.com.vn/giao-duc/nam-sinh-lop-11-truong-lang-dat-90-ielts-20240205212051494.htm",
    "label": 1, "source": "DanTri", "__index_level_0__": 521388,
}
VNE = {
    "date": "Thứ hai, 16/6/2025, 06:15 (GMT+7)",
    "title": "Ngôi nhà hoa hồng của vợ chồng Việt ở Đức",
    "description": "Giữa một khu dân cư ở ngoại ô Berlin, vườn hồng bao quanh ngôi nhà của vợ chồng anh Thắng, chị Quỳnh đang độ khoe sắc và tỏa hương, thu hút mọi ánh nhìn.",
    "text": ("Năm 2020, vợ chồng chị Phương Quỳnh mua một mảnh đất 400 m2 và bắt đầu hành trình biến thành ngôi nhà mơ ước. "
             "Ngay từ bản vẽ đầu tiên, chị Quỳnh đã phác họa khu vườn, chi tiết từng vị trí sẽ trồng loài gì. "
             "Năm 2020, vợ chồng chị Phương Quỳnh mua một mảnh đất 400 m2 và bắt đầu hành trình biến thành ngôi nhà mơ ước. "
             "Ngay từ bản vẽ đầu tiên, chị Quỳnh đã phác họa khu vườn, chi tiết từng vị trí sẽ trồng loài gì. "
             "Hơn 70 gốc hồng, chủ yếu là hồng rễ trần, tuy mất công chăm hơn nhưng tiết kiệm chi phí, đã lấp đầy khu vườn bao quanh ngôi nhà ở ngoại ô Berlin. "
             "Vào mùa hồng nở, cả ngôi nhà như được xức nước hoa. Phan DươngẢnh:Nhân vật cung cấp"),
    "author": "Phan DươngẢnh:Nhân vật cung cấp",
    "url": "https://vnexpress.net/ngoi-nha-hoa-hong-cua-vo-chong-viet-o-duc-4897900.html",
    "label": 10, "source": "VNExpress", "__index_level_0__": 1,
}


def test_dates():
    assert parse_date(DANTRI["date"]).isoformat() == "2024-02-06"
    assert parse_date(VNE["date"]).isoformat() == "2025-06-16"
    assert parse_date("Thứ Ba, 15/04/2025 - 15:08").isoformat() == "2025-04-15"
    assert parse_date("31/02/2024") is None and parse_date(None) is None


def test_tone_canonical():
    assert T.canonical_tone("hoà thuỷ khoẻ Hoà") == "hòa thủy khỏe Hòa"
    assert T.canonical_tone("quý hoàng Huỳnh quỳnh thuở") == "quý hoàng Huỳnh quỳnh thuở"
    assert T.count_tone_variants("hoà bình và thuỷ lợi") == 2


def test_desegment_and_tokens():
    s = 'Theo lời khai của Huy tại phiên_toà , Huy " nổ " là sĩ_quan ( SN 1994 ) .'
    d = T.desegment(s)
    assert "_" not in d and "phiên toà," in d and '"nổ"' in d and "(SN 1994)." in d
    assert T.syllables("Tổng số tiền 3,2 tỷ đồng, ngày 4/2.") == ["tổng", "số", "tiền", "3,2", "tỷ", "đồng", "ngày", "4/2"]


def test_sentence_split_abbrev():
    s = "Ông H. đã gửi đơn tới TP. Đà Nẵng. Vợ chồng ông Th. đưa 1 tỷ đồng! Sau đó Huy bỏ trốn."
    out = T.split_sentences(s)
    assert out == ["Ông H. đã gửi đơn tới TP. Đà Nẵng.", "Vợ chồng ông Th. đưa 1 tỷ đồng!", "Sau đó Huy bỏ trốn."]


def test_clean_dantri():
    r = clean_record(DANTRI, FilterConfig())
    assert r["had_source_prefix"] and not r["summary"].startswith("(Dân")
    assert r["n_captions_removed"] == 1 and "(Ảnh:" not in r["article"]
    assert r["glued_caps_per_1k"] > 0
    assert r["date"] == "2024-02-06" and r["year"] == 2024
    assert r["drop_reason"] is None, r["drop_reason"]


def test_clean_vne_repeats_and_author():
    r = clean_record(VNE, FilterConfig(min_article_syllables=40))
    assert r["n_dup_sentences_removed"] == 2
    assert r["had_author_tail"] and "Nhân vật cung cấp" not in r["article"]
    assert r["drop_reason"] is None


def test_filters():
    cfg = FilterConfig()
    long_title = "Nam sinh lớp 11 trường làng ở Hà Nội đạt điểm tuyệt đối 9.0 IELTS"
    bad = dict(DANTRI, title=long_title, description=long_title)
    assert clean_record(bad, cfg)["drop_reason"] == "summary_equals_title"
    short = dict(DANTRI, text="Quá ngắn.")
    assert clean_record(short, cfg)["drop_reason"] == "short_article"
    eng = dict(DANTRI, text="This is an English article about nothing in particular. " * 30)
    assert clean_record(eng, cfg)["drop_reason"] == "non_vietnamese"
    off = dict(DANTRI, description="Giá vàng thế giới tăng mạnh phiên cuối tuần do đồng USD suy yếu trên thị trường.")
    assert clean_record(off, cfg)["drop_reason"] == "low_support"


def test_leading_sapo_removed():
    rec = dict(VNE, text=VNE["description"] + " " + VNE["text"])
    r = clean_record(rec, FilterConfig(min_article_syllables=40))
    assert r["had_leading_sapo"] and not r["sapo_in_body"]


def test_rouge_basic():
    h, r = "a b c d".split(), "a b c e".split()
    assert abs(rouge_n(h, r, 1)[2] - 0.75) < 1e-9
    assert abs(rouge_n(h, r, 2)[2] - 2 / 3) < 1e-9
    assert abs(rouge_l(h, r)[2] - 0.75) < 1e-9
    s = rouge_scores("Hòa bình. Thủy lợi.", "hòa bình thủy lợi")
    assert s["rouge1"] == 100.0
    # diacritics must matter (rouge_score default tokeniser would erase them)
    assert rouge_scores("bán", "bàn")["rouge1"] == 0.0


def test_rouge_against_reference_impl_if_available():
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        return

    class Tok:
        def tokenize(self, s):
            return T.syllables(s)

    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL", "rougeLsum"], tokenizer=Tok())
    h = "Nam sinh Hà Nội đạt 9.0 IELTS.\nEm học trường làng."
    r = "Nguyễn Hàn Bách, học sinh trường làng ở Hà Nội, đạt 9.0 IELTS.\nKết quả gây sốt."
    ours = rouge_scores(h.replace("\n", " "), r.replace("\n", " "))
    ref = sc.score(r, h)
    for k in ("rouge1", "rouge2", "rougeL"):
        assert abs(ours[k] - 100 * ref[k].fmeasure) < 1e-6


def test_fragments_and_novel():
    a = "the cat sat on the mat today".split()
    s = "the cat sat on a mat".split()
    assert fragments(s, a) == [4, 1]
    cd = coverage_density(s, a)
    assert abs(cd["coverage"] - 5 / 6) < 1e-9 and abs(cd["density"] - 17 / 6) < 1e-9
    assert abs(novel_ngram_pct(s, a, 1) - 100 / 6) < 1e-9


def test_lead_oracle_and_pair_stats():
    art = "Câu một nói về an ninh. Câu hai nói về bóng đá. Câu ba nói về chứng khoán."
    assert lead_k(art, 2) == "Câu một nói về an ninh. Câu hai nói về bóng đá."
    o = greedy_oracle(art, "Câu hai nói về bóng đá.")
    assert o["positions"] == [1]
    ps = pair_stats(art, "Câu hai nói về bóng đá.", "bóng đá")
    assert ps["compression"] == 18 / 6 and ps["novel_1gram"] == 0.0


def test_faithfulness_proxies():
    src = "Ông Nguyễn Anh Tuấn cho biết trường có 35-40 học sinh, học phí 2,2 triệu đồng."
    ok = faithfulness_proxies("Ông Nguyễn Anh Tuấn nói học phí 2,2 triệu đồng.", src)
    bad = faithfulness_proxies("Ông Trần Văn Nam nói học phí 3,5 triệu đồng.", src)
    assert ok["has_novel_number"] == 0 and ok["has_novel_entity"] == 0
    assert bad["has_novel_number"] == 1 and bad["has_novel_entity"] == 1

    def fake_nli(prem, hyp):
        return np.array([[0.9, 0.05, 0.05] if "B" in p else [0.1, 0.1, 0.8] for p in prem])

    assert abs(nli_support("Có B.", "Câu A. Câu B.", fake_nli) - 0.85) < 1e-9


def test_krippendorff_reference_values():
    # Krippendorff (2011) worked example: 4 coders x 12 units
    N = None
    data = [
        [1, 2, 3, 3, 2, 1, 4, 1, 2, N, N, N],
        [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, N, 3],
        [N, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, N],
        [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, N],
    ]
    assert abs(krippendorff_alpha(data, "nominal") - 0.743) < 1e-3
    assert abs(krippendorff_alpha(data, "ordinal") - 0.815) < 1e-3
    assert abs(krippendorff_alpha(data, "interval") - 0.849) < 1e-3
    assert abs(krippendorff_alpha(data, "ratio") - 0.797) < 1e-3
    assert abs(cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) - 1.0) < 1e-9


def test_bootstrap_and_holm():
    rng = np.random.RandomState(0)
    a = rng.normal(1.0, 1, 500)
    b = a - 0.5 + rng.normal(0, 0.1, 500)
    r = paired_bootstrap(a, b)
    assert r["p_value"] < 0.01 and r["ci_low"] > 0
    from bnsum.metrics import numbers
    assert numbers("4.500 tệ, 2,2 triệu, 9.0 IELTS, ngày 06") == {"4500", "2.2", "9.0", "6"}
    assert holm_bonferroni([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def _synthetic_corpus(n=300, seed=0):
    rng = np.random.RandomState(seed)
    vocab = ["hòa", "bình", "kinh", "tế", "học", "sinh", "trường", "giá", "vàng", "tăng", "giảm", "Hà", "Nội",
             "người", "dân", "chính", "phủ", "thể", "thao", "bóng", "đá", "điểm", "thi", "năm", "mới", "đường", "phố"]
    rows = []
    for i in range(n):
        sents = [" ".join(rng.choice(vocab, 12)).capitalize() + "." for _ in range(12)]
        art = " ".join(sents)
        rows.append({"date": f"Thứ hai, {1 + i % 28}/{1 + (i // 28) % 12}/{2019 + i % 7}, 08:00 (GMT+7)",
                     "title": " ".join(rng.choice(vocab, 8)), "description": sents[0] + " " + sents[3],
                     "text": art, "author": "", "url": f"u{i}", "label": i % 10,
                     "source": ["VNExpress", "DanTri", "VietNamNet"][i % 3], "__index_level_0__": i})
    df = pd.DataFrame(rows)
    # inject 5 exact duplicates and 5 near duplicates
    dup = df.iloc[:5].copy()
    dup["__index_level_0__"] += 10000
    near = df.iloc[5:10].copy()
    near["text"] = near["text"].str.replace(r"\.$", " thêm một câu.", regex=True)
    near["__index_level_0__"] += 20000
    return pd.concat([df, dup, near], ignore_index=True)


def test_corpus_pipeline_end_to_end():
    raw = _synthetic_corpus()
    cfg = FilterConfig(min_article_syllables=50)
    df = clean_shard(raw, cfg, n_jobs=1)
    assert df["drop_reason"].isna().all()
    bp = mark_boilerplate(df, min_count=5)
    assert not bp.any()
    d = deduplicate(df, n_jobs=1)
    assert d["n_exact"] == 5 and d["n_near"] == 5
    df.loc[d["reason"].notna(), "drop_reason"] = d["reason"][d["reason"].notna()]
    kept = df[df["drop_reason"].isna()].copy()
    kept["event_group"] = event_groups(kept)
    sp = make_splits(kept, val_size=30, test_size=30, temporal_test_size=10, cutoff="auto")
    s = sp["split"]
    assert set(s.unique()) <= {"train", "validation", "test", "test_temporal", "temporal_unused", "excluded_leak"}
    assert (s == "test_temporal").sum() == 10
    tr_groups = set(kept.loc[s == "train", "event_group"])
    te_groups = set(kept.loc[s.isin(["test", "validation", "test_temporal"]), "event_group"])
    assert not (tr_groups & te_groups)
    f = funnel(df, n_raw=len(raw))
    assert f.iloc[-1]["remaining"] == len(kept)


def test_minhash_threshold():
    mh = MinHasher(num_perm=128)
    a = " ".join(f"tu{i}" for i in range(300))
    b = a + " khac biet"
    c = " ".join(f"zz{i}" for i in range(300))
    sig = mh.signatures([a, b, c])
    cl = near_dup_clusters(sig, threshold=0.8)
    assert cl[0] == cl[1] != cl[2]


def test_annotation_tools():
    df = pd.DataFrame({"source": ["A"] * 60 + ["B"] * 30 + ["C"] * 10, "x": range(100),
                       "article": "a", "reference": "r"})
    s = stratified_sample(df, ["source"], 20)
    assert len(s) == 20 and set(s["source"]) == {"A", "B", "C"}
    sheets = make_sheet(s, ["ann1", "ann2"], with_output=False)
    for a in ("ann1", "ann2"):
        sheets[a]["faithfulness"] = 5
        sheets[a]["suitable"] = 1
    sheets["ann2"].loc[sheets["ann2"].index[:2], "suitable"] = 0
    ag = agreement(sheets)
    assert set(ag["item"]) >= {"faithfulness", "suitable"}


def test_eda_plots_report(tmp_path):
    from bnsum import eda, plots, report
    raw = _synthetic_corpus(120)
    df = clean_shard(raw, FilterConfig(min_article_syllables=50))
    df["split"] = "train"
    st = eda.per_pair_stats(df)
    lo = eda.lead_oracle_sample(df, 30)
    summ = eda.summarize_corpus(df, st, lo)
    assert summ["n_pairs"] == len(df) and "coverage" in summ
    frames = {"BN-VN3S-Sum": st, "VietNews": st.sample(frac=0.5, random_state=1), "XL-Sum-vi": st.sample(frac=0.3, random_state=2)}
    plots.length_distributions(frames, str(tmp_path / "len.pdf"))
    plots.coverage_density_grid(frames, str(tmp_path / "cd.pdf"))
    plots.year_source_bars(df, str(tmp_path / "ys.pdf"))
    plots.oracle_positions({"BN": lo}, str(tmp_path / "op.pdf"))
    plots.novel_ngrams({k: {f"novel_{n}gram": float(v[f"novel_{n}gram"].mean()) for n in (1, 2, 3, 4)} for k, v in frames.items()}, str(tmp_path / "nn.pdf"))
    plots.funnel_chart(funnel(df, n_raw=len(df) + 7).assign(removed=lambda d: d["removed"] + 1), str(tmp_path / "f.pdf"))
    names = report.write_macros({"bn": {"n_raw": 1013203, "cov": 0.8123}}, str(tmp_path / "n.tex"))
    assert names == ["BnCov", "BnNRaw"]
    txt = (tmp_path / "n.tex").read_text()
    assert "1{,}013{,}203" in txt and "0.81" in txt
    report.latex_table(eda.by_group(df, st, "source"), str(tmp_path / "t.tex"))
    assert (tmp_path / "len.pdf").exists()


def test_results_and_overlap(tmp_path):
    from bnsum import results
    from bnsum.corpus import overlap_flags
    rng = np.random.RandomState(0)
    for sysname, shift in (("vit5-base", 2.0), ("mt5-base", 0.0)):
        for tr in ("bn", "vietnews"):
            for te in ("bn", "vietnews"):
                d = tmp_path / f"{sysname}__{tr}"
                d.mkdir(exist_ok=True)
                base = 20 + shift + (5 if tr == te else 0)
                pd.DataFrame({"id": [f"d{i}" for i in range(200)], "rouge1": rng.normal(base + 20, 5, 200),
                              "rouge2": rng.normal(base, 5, 200), "rougeL": rng.normal(base + 10, 5, 200),
                              "bertscore_f1": rng.uniform(.7, .8, 200), "has_novel_number": rng.binomial(1, .1, 200),
                              "source": rng.choice(["A", "B"], 200)}).to_csv(d / f"scores_{te}.csv", index=False)
    sc = results.load_scores(str(tmp_path))
    assert len(sc) == 1600
    tab = results.summary_table(sc, n_boot=200)
    m = results.cross_matrix(tab, "vit5-base", order=["bn", "vietnews"])
    assert m.loc["bn", "bn"] > m.loc["vietnews", "bn"]
    assert (results.relative_drop(m).loc["vietnews", "bn"]) > 0
    sig = results.significance_vs_best(sc, "bn", "bn", n_boot=200)
    assert sig.iloc[0]["best"] == "vit5-base" and sig.iloc[0]["p_holm"] < 0.05
    mh = MinHasher()
    a = [" ".join(f"w{i}x{j}" for i in range(200)) for j in range(5)]
    q = [a[0] + " them", " ".join(f"z{i}" for i in range(200))]
    fl = overlap_flags(mh.signatures(a), mh.signatures(q))
    assert fl.tolist() == [True, False]


def test_unicode_case_handling():
    assert T.split_sentences("Giá tăng. đây là chữ thường. Ổn định.") == ["Giá tăng. đây là chữ thường.", "Ổn định."]
    assert T.glued_capital_rate("phóng viênDân trívề") > 0
    assert T.glued_capital_rate("Hà Nội Ạ ạ ổn định") == 0


def test_xlsx_roundtrip(tmp_path):
    from bnsum.annotation import make_sheet, read_sheet_xlsx, write_sheet_xlsx
    items = pd.DataFrame({"id": ["a", "b", "c"], "article": ["Bài dài " * 50] * 3, "reference": ["Sapo."] * 3})
    sh = make_sheet(items, ["annotator_1", "annotator_2"], with_output=False)
    for k in ("annotator_1", "annotator_2"):
        sh[k]["faithfulness"] = 4
        sh[k]["suitable"] = 1
        write_sheet_xlsx(sh[k], str(tmp_path / f"{k}.xlsx"), "E2")
    back = {k: read_sheet_xlsx(str(tmp_path / f"{k}.xlsx")) for k in ("annotator_1", "annotator_2")}
    back["_key"] = sh["_key"]
    assert {"item_id", "faithfulness", "suitable"} <= set(back["annotator_1"].columns)
    ag = agreement(back)
    assert "faithfulness" in set(ag["item"])


def test_prepare_externals_dedups_within_split(tmp_path, monkeypatch):
    import types, json as _j
    import bnsum.loaders as L
    rows = []
    for split in ("train", "validation", "test"):
        for i in range(4):
            art = f"Bài số {i} của tập {split}. " * 30
            rows += [dict(id=f"{split}-{i}-{r}", dataset="VietNews", split=split, title=f"Tiêu đề {i}", article=art,
                          summary=f"Tóm tắt bài số {i} của tập {split}.", source="VietNews") for r in range(3)]   # each article x3
    fake = pd.DataFrame(rows)
    monkeypatch.setattr(L, "load_vietnews", lambda *a, **k: fake.copy())
    monkeypatch.setattr(L, "load_xlsum_vi", lambda *a, **k: fake.iloc[:12].assign(dataset="XL-Sum-vi").copy())
    sys.modules["huggingface_hub"] = types.SimpleNamespace(hf_hub_download=lambda *a, **k: "x")
    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda self, p, index=True, **k: self.to_pickle(p))
    monkeypatch.setattr(pd, "read_parquet", lambda p, **k: pd.read_pickle(p))
    out = L.prepare_externals(str(tmp_path), FilterConfig(min_article_syllables=10))
    assert len(out["vietnews"]) == 12                       # 36 rows -> 12 unique (4 per split)
    mk = _j.load(open(tmp_path / "vietnews" / "_DONE.json"))
    assert sum(mk["n_before_dedup"].values()) == 36 and sum(mk["n_after_dedup"].values()) == 12
    again = L.prepare_externals(str(tmp_path), FilterConfig(min_article_syllables=10))   # reuse, no rebuild
    assert len(again["vietnews"]) == 12


def test_weighted_kappa_matches_reference():
    import numpy as np
    from bnsum.human_eval import weighted_kappa
    a = [1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 3, 3]
    b = [1, 2, 3, 5, 5, 4, 4, 2, 2, 1, 3, 4]
    assert abs(weighted_kappa(a, b) - weighted_kappa(b, a)) < 1e-12
    assert weighted_kappa(a, a) == 1.0
    try:
        from sklearn.metrics import cohen_kappa_score
        assert abs(weighted_kappa(a, b) - cohen_kappa_score(a, b, weights="quadratic")) < 1e-9
    except ImportError:
        pass


def test_quiet_filter_keeps_real_missing_keys():
    import logging
    from bnsum.train import quiet_known_warnings
    quiet_known_warnings()
    lg = logging.getLogger("transformers.trainer")
    f = lg.filters[-1]
    mk = lambda m: logging.LogRecord("x", logging.WARNING, "", 0, m, None, None)
    assert not f.filter(mk("There were missing keys in the checkpoint model loaded: ['lm_head.weight', 'model.encoder.embed_tokens.weight']."))
    assert f.filter(mk("There were missing keys in the checkpoint model loaded: ['model.encoder.layers.0.fc1.weight']."))
