# [Feature Request] Add MonkeyOCRv2 as a document parsing backend

> 以下内容为提交到 https://github.com/infiniflow/ragflow/issues 的 Feature Request 草稿（英文）。
> 代码链接已按 `feat/ragflow-adapter` 分支预填；push 分支后若链接可访问即可直接提交。

---

## Summary

RAGFlow already supports pluggable document parsing backends such as **MinerU** and
**Docling** via `deepdoc/parser/mineru_parser.py` / `docling_parser.py`. We would like to
propose **[MonkeyOCRv2](https://github.com/Yuliang-Liu/MonkeyOCRv2)** as an additional
parsing backend, and we have prepared a **working, drop-in adapter** that speaks the exact
MinerU HTTP API (`POST /file_parse` → `application/zip` with
`*_content_list.json` / `*.md` / `*_middle.json` / `images/`), so RAGFlow can consume
MonkeyOCRv2 results **today with zero code changes** by pointing `MINERU_APISERVER` at the
adapter.

## Why MonkeyOCRv2

* **Strong accuracy at tiny cost**: MonkeyOCRv2-B-Parsing (0.7B) ranks #1 among open-source
  models on the official [MDPBench leaderboard](https://huggingface.co/spaces/Delores-Lin/MDPBench-leaderboard)
  (83.3 overall across 17 languages, digital-born + photographed documents).
  The 0.6B S variant reaches 82.5 — competitive with much larger VLMs.
* **Multilingual**: 17 languages including ZH/ZH-T/EN/JA/KO/AR/RU/TH/VI — a good fit for
  RAGFlow's multilingual user base.
* **Lightweight & fast**: 0.6–0.7B params; serves with vLLM (DFlash speculative decoding
  available for 2× speedup); runs on a single consumer GPU.
* **Structured output**: layout detection + reading order + block-level recognition;
  tables as HTML, formulas as LaTeX, figures as cropped images — everything needed for
  high-quality RAG chunking.

## What we built (Demo)

Adapter repo/branch: **`https://github.com/ShuoZhang2003/MonkeyOCRv2/tree/feat/ragflow-adapter/ragflow_adapter`** (`ragflow_adapter/` directory)

Architecture:

```
RAGFlow ──MINERU_APISERVER──> ragflow_adapter/server.py ──> MonkeyOCRv2-Parsing
        POST /file_parse            (FastAPI, MinerU-API-compatible)
        ◂── application/zip ─────── md + content_list.json + middle.json + images/
```

* `server.py` implements `POST /file_parse` with the same multipart contract MinerU's
  API server exposes (verified field-by-field against `mineru_parser.py` on `main`),
  plus `/openapi.json` for `check_installation()`.
* The official MonkeyOCRv2 streaming parsing pipeline is reused as a library; a
  HuggingFace `transformers` backend is included so the adapter runs **without vLLM**
  for demos, while production deployments can proxy to the official vLLM server
  (`--server-url`) for high throughput.
* Output is converted to the MinerU `vlm` bundle format: `bbox` normalized to 0-1000,
  0-based `page_idx`, block types `text/table/image/equation/header/footer`, tables as
  HTML in `table_body`, formulas as `$$LaTeX$$`, figures exported to `images/` and
  referenced via `img_path`.

### Reproduce

```bash
pip install -r ragflow_adapter/requirements.txt
python ragflow_adapter/server.py -m zenosai/MonkeyOCRv2-S-Parsing -p 9000
# RAGFlow docker/.env:
#   MINERU_APISERVER=http://<host>:9000
# then select "MinerU" as the PDF parser in the knowledge base configuration
```

### Demo results (single NVIDIA L20, HF transformers backend, MonkeyOCRv2-S-Parsing)

| Test PDF | Characteristics | Pages | Time | Blocks | Validation |
|---|---|---|---|---|---|
| Chinese scanned book pages | tables, formulas, figures | 4 | 85s | 32 | PASS |
| Attention Is All You Need (p3-5) | formulas (incl. the attention equation), architecture figure | 3 | 61s | 43 | PASS |
| BERT (p1-3) | two-column layout, title/abstract/figures | 3 | 75s | 43 | PASS |

**Verified with RAGFlow's real consumption code**: we ran the actual
`deepdoc/parser/mineru_parser.py` from `infiniflow/ragflow@main` against the
adapter (stubbing only RAGFlow-internal modules unrelated to the contract,
see `tests/integration_real_ragflow_parser.py`):

```
check_installation: ok=True                     (HEAD /openapi.json)
[MinerU] invoke api: http://127.0.0.1:9000/file_parse
[MinerU] Found ... demo_attention_p3-5_content_list.json
[MinerU] Parsed 43 blocks from PDF.
sections: 37 (non-empty text: 37)   tables/images: 3
PASS: real RAGFlow mineru_parser.py consumed the adapter output
```

The exporter also ships offline unit tests
(`python -m pytest tests/test_ragflow_exporter.py`, 7 passed) covering the
label mapping, 0-1000 bbox normalization, and zip bundle layout.

Sample output (Chinese scanned page):

```html
<table><tr><td>指标</td><td>最大值</td><td>最小值</td><td>平均值</td></tr>
<tr><td>点度中心性</td><td>17</td><td>1</td><td>1.18</td></tr>...</table>
```

```latex
$$\sigma ^ { 2 } = \int _ { - \infty } ^ { \infty } \frac { N _ { 0 } } { 2 } | H ( f ) | ^ { 2 } \, \mathrm { d } f$$
```

## Proposal

1. **Short term (zero RAGFlow changes)**: ship the adapter as a reference integration;
   document `MINERU_APISERVER=<adapter>` usage. (This request includes the working code.)
2. **Mid term**: add a native `MonkeyOCRv2Parser` in `deepdoc/parser/` reusing the
   `MinerUParser` consumption path but with proper naming/config keys
   (e.g. `MONKEYOCR_APISERVER`), so users can pick "MonkeyOCRv2" in the PDF-parser
   dropdown alongside MinerU/Docling.
3. **Optional**: support the adapter's page-range filtering and image-block VLM caption
   enrichment (`vlm_description`) already supported by `MinerUParser`.

We are happy to open a PR for option 2 if the maintainers agree with the direction.

## References

* MonkeyOCRv2: https://github.com/Yuliang-Liu/MonkeyOCRv2 (Apache-2.0)
* Models: https://huggingface.co/collections/zenosai/monkeyocrv2
* MDPBench leaderboard: https://huggingface.co/spaces/Delores-Lin/MDPBench-leaderboard
* Adapter code + demo outputs: `https://github.com/ShuoZhang2003/MonkeyOCRv2/tree/feat/ragflow-adapter/ragflow_adapter`
