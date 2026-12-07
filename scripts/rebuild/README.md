# Rebuilding BN-VN3S-Sum pairs from the released metadata

The public release contains no publisher text. These scripts rebuild the article–sapo pairs from the source URLs,
verify them against the released content hashes, and compute the reference-support filter of the paper.

```bash
pip install -e .                      # the bnsum package (cleaning code of the paper)
pip install requests beautifulsoup4 lxml pyarrow huggingface_hub   # trafilatura is an optional fallback extractor

# 1. rebuild (here: 300 test pairs per outlet) and verify against summary_md5 / article_md5
python scripts/rebuild/rebuild_pairs.py --split test --per-outlet 300 --out rebuilt_test.parquet

# 2. reference-support filter (f_both: no novel number and >= 80% of sapo syllables in the article)
python scripts/rebuild/support_filter.py rebuilt_test.parquet filter_flags.csv
```

`rebuild_pairs.py` downloads `metadata.parquet` from the Hugging Face Hub unless `--metadata` is given. It respects
`robots.txt`, sends at most one request per second per site (three seconds for dantri.com.vn) and honours
HTTP 428/429/503 with `Retry-After` or exponential back-off; please keep these limits.

**Comparability.** Post-publication edits change some pages. Report results on the pairs whose `summary_hash_ok` and
`article_hash_ok` are both true, and give their number. In our rebuild of 2,000 test URLs (December 2026), rescoring
fixed system outputs against the rebuilt instead of the released sapos changed ROUGE-2 by −0.10 to +0.09 points.

**Pages that cannot be fetched.** Some servers refuse requests from cloud machines or rate-limit them (the Dân Trí
server answered 17 of 667 requests from a Google Colab machine). Use archived copies, for example from the Wayback
Machine, rather than trying to get around a site's restrictions.

**Copyright.** The rebuilt articles and sapos belong to VnExpress, Dân Trí and VietNamNet and remain subject to their
terms of use. Keep them for your own research and do not redistribute them.

Tests (offline, synthetic page): `PYTHONPATH=src pytest tests/test_rebuild.py`.
