"""RAGFlow-compatible parsing API service backed by MonkeyOCRv2.

Implements the pluggable-parser HTTP contract that RAGFlow consumes
(``deepdoc/parser/mineru_parser.py``):

* ``GET/HEAD /openapi.json``  -- health check (provided by FastAPI)
* ``POST /file_parse``        -- multipart PDF upload -> ``application/zip``
  containing ``<stem>.md`` / ``<stem>_content_list.json`` /
  ``<stem>_middle.json`` / ``images/...``

Point RAGFlow at this service via ``MINERU_APISERVER=http://<host>:<port>``
(RAGFlow's env key for external parser services) and select the external
parser option in the knowledge base configuration.

Usage:
    # local HF transformers backend (demo / small scale)
    python server.py -m /path/to/MonkeyOCRv2-S-Parsing -p 9000

    # proxy to the official vLLM server (production)
    python ../parsing/serve.py -m /path/to/MonkeyOCRv2-S-Parsing -p 8888
    python server.py -s http://127.0.0.1:8888 -p 9000
"""

from __future__ import annotations

import argparse
import asyncio
import os
import tempfile
import time
import traceback
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

from monkeyocr_backend import AdapterBackendManager, load_core_runner
from ragflow_exporter import build_zip, convert_pipeline_output, sanitize_stem

DEFAULT_MODEL_PATH = "/mnt/shangcephfs/mm-base-vision-ascend/szshuozhang/model/MonkeyOCRv2/MonkeyOCRv2-S-Parsing"

app = FastAPI(
    title="MonkeyOCRv2 RAGFlow-compatible API",
    version="0.1.0",
    description="Drop-in `/file_parse` parsing service for RAGFlow, "
    "powered by MonkeyOCRv2-Parsing.",
)

_STATE: dict = {
    "manager": None,
    "core_runner": None,
    "backend_config": None,
    "keep_header_footer": False,
    "lock": asyncio.Lock(),
}


def _parse_document(pdf_bytes: bytes, filename: str, start_page_id: int, end_page_id: int) -> bytes:
    """Blocking: run the MonkeyOCRv2 pipeline and build the response zip."""
    core_runner = _STATE["core_runner"]
    stem = sanitize_stem(Path(filename).stem)

    page_filter = None
    if end_page_id is not None and end_page_id < 99999:
        page_filter = set(range(max(0, start_page_id), end_page_id + 1))

    with tempfile.TemporaryDirectory(prefix="mocr2_ragflow_") as tmp:
        tmp = Path(tmp)
        pdf_path = tmp / f"{stem}.pdf"
        pdf_path.write_bytes(pdf_bytes)

        result = core_runner.run_pipeline(
            core_runner.PipelineConfig(
                input_path=str(pdf_path),
                output_path=str(tmp / "pipeline"),
                backend=_STATE["backend_config"],
                keep_header_footer=True,
                verbose=False,
            ),
            backend_manager=_STATE["manager"],
        )

        bundle_root = tmp / "bundle"
        bundles = convert_pipeline_output(
            result["out_dir"],
            bundle_root,
            page_filter=page_filter,
            keep_header_footer=_STATE["keep_header_footer"],
        )
        if not bundles:
            raise RuntimeError("no parse result produced")
        return build_zip(bundles[0]["out_dir"], root_name=stem)


@app.post("/file_parse")
async def file_parse(
    files: list[UploadFile] = File(...),
    output_dir: str = Form("./output"),
    lang_list: Optional[str] = Form(None),
    backend: str = Form("vlm-transformers"),
    parse_method: str = Form("auto"),
    formula_enable: bool = Form(True),
    table_enable: bool = Form(True),
    server_url: Optional[str] = Form(None),
    return_md: bool = Form(True),
    return_middle_json: bool = Form(True),
    return_model_output: bool = Form(False),
    return_content_list: bool = Form(True),
    return_images: bool = Form(True),
    response_format_zip: bool = Form(True),
    start_page_id: int = Form(0),
    end_page_id: int = Form(99999),
):
    """RAGFlow pluggable-parser ``/file_parse`` endpoint (subset honored).

    MonkeyOCRv2 is a single VLM pipeline, so ``backend``/``parse_method``/
    ``lang_list`` are accepted for compatibility and ignored; formulas and
    tables are always recognized.
    """
    if not files:
        raise HTTPException(status_code=400, detail="no file uploaded")
    upload = files[0]
    pdf_bytes = await upload.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="empty file")

    started = time.time()
    loop = asyncio.get_running_loop()
    async with _STATE["lock"]:  # serialize GPU work across requests
        try:
            zip_bytes = await loop.run_in_executor(
                None, _parse_document, pdf_bytes, upload.filename or "document.pdf",
                start_page_id, end_page_id,
            )
        except Exception as exc:
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"parse failed: {exc}") from exc

    elapsed = time.time() - started
    print(f"[adapter] parsed {upload.filename} in {elapsed:.1f}s")
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{sanitize_stem(Path(upload.filename or "document").stem)}.zip"',
            "X-Parse-Seconds": f"{elapsed:.2f}",
        },
    )


@app.get("/health")
def health():
    return {"status": "ok", "backend_ready": _STATE["manager"] is not None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", "-m",
                        default=os.environ.get("MONKEYOCR_MODEL_PATH", DEFAULT_MODEL_PATH))
    parser.add_argument("--server-url", "-s",
                        default=os.environ.get("MONKEYOCR_SERVER_URL", ""),
                        help="Official vLLM server URL; empty = local HF backend")
    parser.add_argument("--served-model-name", default="MonkeyOCRv2")
    parser.add_argument("--parsing-dir", default=os.environ.get("MONKEYOCR_PARSING_DIR"))
    parser.add_argument("--max-pixels", type=int, default=1003520)
    parser.add_argument("--skip-preprocess", action="store_true",
                        default=os.environ.get("MONKEYOCR_SKIP_PREPROCESS", "") == "1")
    parser.add_argument("--keep-header-footer", action="store_true")
    parser.add_argument("--port", "-p", type=int, default=9000)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()

    core_runner = load_core_runner(args.parsing_dir)
    _STATE["core_runner"] = core_runner
    _STATE["backend_config"] = core_runner.BackendConfig(
        model_path=args.model_path,
        server_url=args.server_url,
        served_model_name=args.served_model_name,
        max_pixels=args.max_pixels,
        skip_preprocess=args.skip_preprocess,
    )
    _STATE["keep_header_footer"] = args.keep_header_footer
    _STATE["manager"] = AdapterBackendManager(args.parsing_dir)

    # Warm up the backend so the first request is not blocked by model loading.
    print("[adapter] warming up backend ...")
    _STATE["manager"].get(_STATE["backend_config"])
    print("[adapter] backend ready")

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
