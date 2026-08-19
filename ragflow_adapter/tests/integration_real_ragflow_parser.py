"""Integration check: run RAGFlow's *real* ``mineru_parser.py`` against this
adapter's HTTP service -- the exact consumption code RAGFlow ships.

It downloads (or loads) the upstream ``deepdoc/parser/mineru_parser.py``,
stubs only RAGFlow-internal modules that are irrelevant to the contract
(``deepdoc.parser.pdf_parser``, ``deepdoc.parser.utils``,
``common.constants``), then drives the real ``MinerUParser.parse_pdf()``
end-to-end: ``check_installation`` -> ``POST /file_parse`` -> zip extraction
-> ``_read_output`` -> ``_transfer_to_sections`` / ``_transfer_to_tables``.

Prerequisites:
    pip install pdfplumber
    python server.py -m <MonkeyOCRv2-S-Parsing> -p 9000   # running

Usage:
    python tests/integration_real_ragflow_parser.py \
        --pdf test_pdfs/demo_set/demo_attention_p3-5.pdf --api http://127.0.0.1:9000
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
import tempfile
import types
from pathlib import Path

UPSTREAM_URL = (
    "https://raw.githubusercontent.com/infiniflow/ragflow/main/deepdoc/parser/mineru_parser.py"
)

logging.basicConfig(level=logging.INFO, format="%(name)s %(levelname)s %(message)s")


def ensure_mineru_parser_source(path: str | None) -> Path:
    if path:
        return Path(path).expanduser().resolve()
    cache = Path(tempfile.gettempdir()) / "ragflow_mineru_parser.py"
    if not cache.is_file():
        import urllib.request

        print(f"downloading upstream parser: {UPSTREAM_URL}")
        urllib.request.urlretrieve(UPSTREAM_URL, cache)
    return cache


def install_ragflow_stubs() -> None:
    """Stub RAGFlow-internal modules the real parser imports.

    Only members irrelevant to the HTTP/output contract are stubbed:
    * ``RAGFlowPdfParser`` -- base class (its heavy deps: torch/cv2/xgboost)
    * ``extract_pdf_outlines`` -- PDF outline extraction (cosmetic)
    * ``MAXIMUM_PAGE_NUMBER`` -- a plain constant
    """
    common = types.ModuleType("common")
    constants = types.ModuleType("common.constants")
    constants.MAXIMUM_PAGE_NUMBER = 10**9
    common.constants = constants
    sys.modules.setdefault("common", common)
    sys.modules.setdefault("common.constants", constants)

    deepdoc = types.ModuleType("deepdoc")
    parser_pkg = types.ModuleType("deepdoc.parser")
    pdf_parser = types.ModuleType("deepdoc.parser.pdf_parser")

    class RAGFlowPdfParser:  # minimal stand-in for the real base class
        pass

    pdf_parser.RAGFlowPdfParser = RAGFlowPdfParser

    utils = types.ModuleType("deepdoc.parser.utils")
    utils.extract_pdf_outlines = lambda *_a, **_k: []

    parser_pkg.pdf_parser = pdf_parser
    parser_pkg.utils = utils
    deepdoc.parser = parser_pkg
    sys.modules.setdefault("deepdoc", deepdoc)
    sys.modules.setdefault("deepdoc.parser", parser_pkg)
    sys.modules.setdefault("deepdoc.parser.pdf_parser", pdf_parser)
    sys.modules.setdefault("deepdoc.parser.utils", utils)


def load_real_mineru_parser(source: Path):
    install_ragflow_stubs()
    spec = importlib.util.spec_from_file_location("real_mineru_parser", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--api", default="http://127.0.0.1:9000")
    ap.add_argument("--mineru-parser", default=None,
                    help="local path of upstream mineru_parser.py "
                         "(default: download from infiniflow/ragflow main)")
    args = ap.parse_args()

    source = ensure_mineru_parser_source(args.mineru_parser)
    mod = load_real_mineru_parser(source)
    print(f"loaded real parser: {source}")

    parser = mod.MinerUParser(mineru_api=args.api)

    ok, reason = parser.check_installation()
    print(f"check_installation: ok={ok} reason={reason!r}")
    if not ok:
        return 1

    pdf_path = Path(args.pdf).expanduser().resolve()
    binary = pdf_path.read_bytes()

    progress = []

    def callback(pct, msg=""):
        progress.append((pct, msg))

    sections, tables = parser.parse_pdf(
        filepath=str(pdf_path),
        binary=binary,
        callback=callback,
        backend="vlm-transformers",
        parse_method="naive",  # exercise the tables/images channel as well
        delete_output=False,
        output_dir=str(pdf_path.parent / f"_ragflow_real_{pdf_path.stem}"),
        parser_config={"mineru_lang": "ch", "mineru_parse_method": "auto"},
    )

    n_section_ok = sum(1 for s in sections if isinstance(s, (list, tuple)) and len(s) == 2 and s[0])
    print(f"\n=== real RAGFlow consumption result ===")
    print(f"sections: {len(sections)} (non-empty text: {n_section_ok})")
    print(f"tables/images: {len(tables)}")
    if sections:
        first = sections[0][0].replace("\n", " ")[:120]
        print(f"first section: {first}")
    for pct, msg in progress[:3]:
        print(f"  progress {pct}: {msg[:100]}")

    if not sections or n_section_ok == 0:
        print("FAIL: no usable sections produced")
        return 1
    print("PASS: real RAGFlow mineru_parser.py consumed the adapter output")
    return 0


if __name__ == "__main__":
    sys.exit(main())
