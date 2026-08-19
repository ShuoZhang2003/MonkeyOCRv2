# MonkeyOCRv2 × RAGFlow Adapter

[中文版 README](README_zh.md)

Turns **MonkeyOCRv2-Parsing** into a pluggable document-parsing backend for
**RAGFlow** — no RAGFlow code changes required. The service implements the
external-parser HTTP contract consumed by RAGFlow
(`deepdoc/parser/mineru_parser.py`, the channel through which RAGFlow has
integrated MinerU since v0.21.1 and Docling since v0.22.0).

```
RAGFlow ──MINERU_APISERVER──> ragflow_adapter/server.py ──> MonkeyOCRv2-Parsing
        POST /file_parse              │  (FastAPI)
        ◂── application/zip ──────────┘  md + content_list.json + middle.json + images/
```

> Note: `MINERU_APISERVER` is RAGFlow's own env key for external parser
> services; `*_content_list.json` / `*_middle.json` / `/file_parse` are
> RAGFlow's lookup contract. They are part of the interface and cannot be
> renamed. All adapter-owned files and variables use MonkeyOCRv2 naming.

## Verified against the real RAGFlow code

Beyond a contract validator, the adapter was tested with RAGFlow's **actual**
`mineru_parser.py` (downloaded from `infiniflow/ragflow@main`), driving the
real `MinerUParser.parse_pdf()` end-to-end (`tests/integration_real_ragflow_parser.py`):

```
check_installation: ok=True                     (HEAD /openapi.json)
[MinerU] invoke api: http://127.0.0.1:9000/file_parse
[MinerU] Found ... demo_attention_p3-5_content_list.json
[MinerU] Parsed 43 blocks from PDF.
sections: 37 (non-empty text: 37)   tables/images: 3
PASS: real RAGFlow mineru_parser.py consumed the adapter output
```

## Repository layout

| File | Description |
|---|---|
| `monkeyocr_backend.py` | Inference backends: local HF transformers backend (no vLLM needed) + official vLLM-server proxy. Reuses the official `core_runner` two-stage pipeline (layout detection → per-block recognition) as a library |
| `ragflow_exporter.py` | Converts MonkeyOCRv2 pipeline output into the RAGFlow-compatible bundle (label/type mapping, bbox 0-1000 normalization, markdown/image rewriting) |
| `parse.py` | CLI: PDF/images → RAGFlow-compatible bundle directory |
| `server.py` | FastAPI service: `POST /file_parse` + `GET /openapi.json` health check |
| `validate_bundle.py` | Validates a bundle against RAGFlow's consumption contract |
| `tests/` | Offline unit tests (`test_ragflow_exporter.py`) + real-RAGFlow integration check (`integration_real_ragflow_parser.py`) |
| `test_pdfs/` | 3 complex test PDFs (formulas / two-column tables / Chinese scans) |
| `output/demo/` | Parse result bundles for the 3 PDFs (demo evidence) |

## Installation

```bash
pip install -r requirements.txt
# Requires the official MonkeyOCRv2 `parsing/` directory (default lookup:
# ../parsing; override via MONKEYOCR_PARSING_DIR)
```

## Usage

### 1. CLI (offline)

```bash
python parse.py -i test_pdfs/demo_set -o output/demo \
    -m /path/to/MonkeyOCRv2-S-Parsing
```

### 2. Start the service

```bash
# Option A: local HF transformers backend (demo / small scale, single GPU, no vLLM)
python server.py -m /path/to/MonkeyOCRv2-S-Parsing -p 9000

# Option B: proxy the official vLLM server (production throughput, recommended)
python ../parsing/serve.py -m /path/to/MonkeyOCRv2-S-Parsing -p 8888
python server.py -s http://127.0.0.1:8888 -p 9000
```

### 3. Connect RAGFlow

In RAGFlow's `docker/.env` (or environment):

```bash
MINERU_APISERVER=http://<adapter_host>:9000
```

Then select the external parser (MinerU) in the knowledge base
**Configuration → PDF parser**. RAGFlow-side call chain:
`check_installation()` (HEAD `/openapi.json`) → `POST /file_parse`
(multipart PDF) → unzip → read `*_content_list.json` → sections with
position tags + table/image chunks.

### 4. Tests

```bash
python -m pytest tests/test_ragflow_exporter.py -q          # offline, no GPU
python validate_bundle.py output/demo/zh_complex_scan       # contract check on a bundle

# real-RAGFlow integration (needs the service running + pdfplumber)
python tests/integration_real_ragflow_parser.py \
    --pdf test_pdfs/demo_set/demo_attention_p3-5.pdf --api http://127.0.0.1:9000
```

## Output format

```
<stem>/
  <stem>.md                   # Markdown; image refs -> images/<stem>_subN.jpg; tables as HTML; formulas as $$LaTeX$$
  <stem>_content_list.json    # block list: type/bbox/page_idx (+text/table_body/img_path/...)
  <stem>_middle.json          # minimal middle json (page sizes for cross-page table enrichment)
  images/<stem>_subN.jpg      # cropped Picture blocks
```

`content_list` block conventions (cross-checked field-by-field against
RAGFlow's consumption code):

* `bbox`: normalized to **0-1000** `[x0, y0, x1, y1]` (RAGFlow divides by 1000 and scales to rendered page pixels)
* `page_idx`: **0-based**
* `type` ∈ `text / table / image / equation / header / footer` (RAGFlow drops header/footer)
* Field mapping:

| MonkeyOCRv2 label | RAGFlow block type | Key fields |
|---|---|---|
| Title | text | `text`, `text_level=1` |
| Section-header | text | `text`, `text_level=2` |
| Text / List-item / Caption / Footnote | text | `text` |
| Table | table | `table_body` (HTML), `table_caption=[]`, `table_footnote=[]` |
| Formula | equation | `text` (`$$...$$`), `text_format="latex"` |
| Picture | image | `img_path`, `image_caption=[]`, `image_footnote=[]` |
| Page-header / Page-footer | header / footer | `text` (dropped by RAGFlow) |

## Inference paradigm

The adapter does **not** re-implement inference. It reuses the official
`MonkeyOCRv2/parsing/core_runner.py` two-stage pipeline:

1. **Layout detection** — whole page + `LAYOUT` prompt → reading-ordered
   `[{bbox, label}]` (`get_layout()`, core_runner.py L648)
2. **Per-block recognition** — crop by bbox, label-specific prompts
   (`_recognize_one_block()`, L1017; Text/Formula/Table/Caption/...)
3. Optional `--end2end` single-stage whole-page mode (L1532)

`monkeyocr_backend.py` only provides an HF transformers implementation of the
official backend interface (`batch_inference()`), strictly following the
`parsing/` paradigm: task prompts come from `core_runner.ALL_PROMPT` (L49-62),
the prompt envelope is built by `core_runner.build_vllm_prompt()` (L87, the
single constructor shared by CLI/FastAPI/Gradio/vLLM backends; byte-identical
to the model's bundled `chat_template.jinja` rendering), and image resizing
reuses `core_runner.load_image()`. Sampling parameters (temperature=0,
layout 4096 / recognition 5000 max tokens) match the official pipeline.

## Demo results (NVIDIA L20, MonkeyOCRv2-S-Parsing, HF backend)

| Test PDF | Characteristics | Pages | Time | Blocks | Validation |
|---|---|---|---|---|---|
| `zh_complex_scan.pdf` | Chinese scans: tables/formulas/figures | 4 | 85s | 32 | PASS |
| `demo_attention_p3-5.pdf` | paper: attention equation, architecture figure | 3 | 61s | 43 | PASS |
| `demo_bert_p1-3.pdf` | two-column paper: title/body/figures | 3 | 75s | 43 | PASS |

API end-to-end (incl. inference): `POST /file_parse` on a 3-page PDF ≈ 58s,
returns `application/zip`. The real `MinerUParser.parse_pdf()` consumed the
attention-paper bundle into 37 sections + 3 table/image chunks (see above).
For production, switch to the vLLM server backend (Option B) for an
order-of-magnitude throughput gain.

## Notes

* Form fields `backend` / `parse_method` / `lang_list` are accepted but
  ignored — MonkeyOCRv2 is a single VLM pipeline; formulas and tables are
  always recognized, and 17 languages are supported out of the box.
* `start_page_id` / `end_page_id` filter at export time (the pipeline still
  parses the whole document).
* The HF backend targets demo-scale usage; for concurrency use the vLLM
  backend (`--server-url`).

## License

Apache-2.0, same as MonkeyOCRv2.
