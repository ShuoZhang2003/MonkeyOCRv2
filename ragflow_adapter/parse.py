"""CLI: parse PDFs/images with MonkeyOCRv2 and emit RAGFlow-compatible bundles.

Examples:
    # Local HF transformers backend (no vLLM needed)
    python parse.py -i ./pdfs -o ./output \
        -m /path/to/MonkeyOCRv2-S-Parsing

    # Against the official vLLM server (production throughput)
    python ../parsing/serve.py -m /path/to/MonkeyOCRv2-S-Parsing -p 8888
    python parse.py -i ./pdfs -o ./output -s http://127.0.0.1:8888
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from monkeyocr_backend import AdapterBackendManager, load_core_runner
from ragflow_exporter import convert_pipeline_output, sanitize_stem

DEFAULT_MODEL_PATH = "/mnt/shangcephfs/mm-base-vision-ascend/szshuozhang/model/MonkeyOCRv2/MonkeyOCRv2-S-Parsing"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Parse documents with MonkeyOCRv2 and export RAGFlow-compatible "
        "Markdown/JSON bundles."
    )
    parser.add_argument("--input-path", "-i", required=True,
                        help="Input PDF/image file or directory")
    parser.add_argument("--output-path", "-o", default="./output/bundles",
                        help="Directory for RAGFlow-compatible bundles")
    parser.add_argument("--model-path", "-m",
                        default=DEFAULT_MODEL_PATH,
                        help="MonkeyOCRv2-Parsing model path")
    parser.add_argument("--server-url", "-s", default="",
                        help="Official vLLM server URL (e.g. http://127.0.0.1:8888). "
                             "Empty = local HuggingFace transformers backend.")
    parser.add_argument("--served-model-name", default="MonkeyOCRv2")
    parser.add_argument("--parsing-dir", default=None,
                        help="Path to the MonkeyOCRv2 parsing/ directory "
                             "(default: ../parsing or MONKEYOCR_PARSING_DIR)")
    parser.add_argument("--max-pixels", type=int, default=1003520)
    parser.add_argument("--skip-preprocess", action="store_true",
                        help="Skip geometry preprocessing (faster, slightly worse)")
    parser.add_argument("--end2end", action="store_true",
                        help="End-to-end whole-page parsing instead of layout+recognition")
    parser.add_argument("--keep-header-footer", action="store_true",
                        help="Keep page headers/footers in markdown output")
    parser.add_argument("--start-page", type=int, default=0,
                        help="First page to export (0-based, inclusive)")
    parser.add_argument("--end-page", type=int, default=None,
                        help="Last page to export (0-based, inclusive); default = all")
    parser.add_argument("--draw-layout", action="store_true",
                        help="Also save layout visualization PDFs under <output>/_pipeline/layouts")
    parser.add_argument("--keep-pipeline-output", action="store_true",
                        help="Keep the raw MonkeyOCRv2 pipeline output under <output>/_pipeline")
    return parser.parse_args()


def main():
    args = parse_args()

    core_runner = load_core_runner(args.parsing_dir)

    input_path = Path(args.input_path).expanduser().resolve()
    if not input_path.exists():
        sys.exit(f"Input not found: {input_path}")
    output_path = Path(args.output_path).expanduser().resolve()
    pipeline_out = output_path / "_pipeline"

    page_filter = None
    if args.end_page is not None:
        page_filter = set(range(args.start_page, args.end_page + 1))

    backend_config = core_runner.BackendConfig(
        model_path=args.model_path,
        server_url=args.server_url,
        served_model_name=args.served_model_name,
        max_pixels=args.max_pixels,
        skip_preprocess=args.skip_preprocess,
    )
    manager = AdapterBackendManager(args.parsing_dir)

    started = time.time()
    try:
        result = core_runner.run_pipeline(
            core_runner.PipelineConfig(
                input_path=str(input_path),
                output_path=str(pipeline_out),
                backend=backend_config,
                draw_layout=args.draw_layout,
                end2end=args.end2end,
                keep_header_footer=True,  # JSON always keeps them; md rebuilt by converter
                show_progress_bar=True,
            ),
            backend_manager=manager,
        )
    finally:
        manager.close()

    bundles = convert_pipeline_output(
        result["out_dir"],
        output_path,
        page_filter=page_filter,
        keep_header_footer=args.keep_header_footer,
    )

    if not args.keep_pipeline_output:
        import shutil

        shutil.rmtree(result["out_dir"], ignore_errors=True)

    elapsed = time.time() - started
    print(f"\nDone in {elapsed:.1f}s. {len(bundles)} RAGFlow-compatible bundle(s):")
    for bundle in bundles:
        n_blocks = len(bundle["content_list"])
        print(f"  {bundle['out_dir']}  ({n_blocks} blocks)")
        print(f"    - {bundle['md_path'].name}")
        print(f"    - {bundle['content_list_path'].name}")
        print(f"    - {bundle['middle_path'].name}")


if __name__ == "__main__":
    main()
