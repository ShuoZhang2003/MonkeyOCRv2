"""Validate that a generated bundle satisfies RAGFlow's parser contract.

Replicates (in simplified form) the consumption logic of RAGFlow's
pluggable parser interface (``deepdoc/parser/mineru_parser.py`` on main):

* content_list lookup order of ``_read_output``
* per-type field reads of ``_transfer_to_sections`` / ``_transfer_to_tables``
* bbox convention (0-1000 normalized, 0-based ``page_idx``)

Usage:
    python validate_bundle.py <bundle_dir_or_zip>
"""

from __future__ import annotations

import json
import sys
import tempfile
import zipfile
from pathlib import Path

KNOWN_TYPES = {
    "text", "table", "image", "equation", "code",
    "list", "header", "footer", "page_number", "discarded",
}
DROPPED_TYPES = {"header", "footer", "page_number", "discarded"}


def find_content_list(output_dir: Path, stem: str) -> Path | None:
    candidates = [
        output_dir / f"{stem}_content_list.json",
        output_dir / stem / f"{stem}_content_list.json",
        output_dir / "vlm" / f"{stem}_content_list.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    for pattern in ("**/content_list.json", "**/*_content_list.json"):
        for path in sorted(output_dir.glob(pattern)):
            return path
    return None


def validate(bundle: Path) -> int:
    errors: list[str] = []
    warnings: list[str] = []

    if bundle.suffix == ".zip":
        tmp = tempfile.mkdtemp(prefix="mocr2_validate_")
        with zipfile.ZipFile(bundle) as zf:
            zf.extractall(tmp)
        # strip single root dir like RAGFlow's _extract_zip_no_root
        root = Path(tmp)
        entries = [p for p in root.iterdir()]
        if len(entries) == 1 and entries[0].is_dir():
            root = entries[0]
        bundle = root

    stem = bundle.name if bundle.is_dir() else bundle.stem
    json_path = find_content_list(bundle if bundle.is_dir() else bundle.parent, stem)
    if json_path is None:
        print(f"FAIL: no *_content_list.json found under {bundle}")
        return 1
    print(f"content_list: {json_path}")

    data = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        print("FAIL: content_list is not a list")
        return 1

    sections = []  # (text, position_tag)
    tables = []    # (has_image, text)
    for i, block in enumerate(data):
        btype = block.get("type")
        if btype not in KNOWN_TYPES:
            errors.append(f"block[{i}]: unknown type {btype!r}")
            continue
        bbox = block.get("bbox")
        if not (isinstance(bbox, list) and len(bbox) == 4):
            errors.append(f"block[{i}] ({btype}): missing/invalid bbox")
        elif not all(0 <= float(v) <= 1000 for v in bbox):
            errors.append(f"block[{i}] ({btype}): bbox {bbox} not in 0-1000 range")
        if not isinstance(block.get("page_idx"), int):
            errors.append(f"block[{i}] ({btype}): missing/invalid page_idx")

        tag = f"@@{block.get('page_idx', 0) + 1}\t{bbox[0]}\t{bbox[2]}\t{bbox[1]}\t{bbox[3]}##" if bbox else ""
        if btype in DROPPED_TYPES:
            continue
        if btype == "text":
            text = block.get("text", "")
            if not text.strip():
                warnings.append(f"block[{i}]: empty text")
            sections.append((text, tag))
        elif btype == "equation":
            sections.append((block.get("text", ""), tag))
        elif btype == "table":
            text = block.get("table_body", "") + "".join(block.get("table_caption", []))
            if not text.strip():
                errors.append(f"block[{i}]: empty table_body")
            tables.append((False, text))
        elif btype == "image":
            img_path = block.get("img_path", "")
            resolved = (json_path.parent / img_path).resolve() if img_path else None
            if not img_path:
                errors.append(f"block[{i}]: image block without img_path")
            elif not resolved.is_file():
                errors.append(f"block[{i}]: img_path {img_path} not found")
            texts = [*block.get("image_caption", []), *block.get("image_footnote", [])]
            tables.append((True, texts or [""]))

    md_candidates = list(bundle.glob("*.md")) if bundle.is_dir() else []
    if not md_candidates:
        warnings.append("no .md file found (RAGFlow does not require it, but it is recommended for parity)")

    n_pages = len({b.get("page_idx") for b in data})
    print(f"blocks: {len(data)}  pages: {n_pages}")
    print(f"RAGFlow sections: {len(sections)}  tables/images: {len(tables)}")
    for w in warnings:
        print(f"  WARN: {w}")
    for e in errors:
        print(f"  ERROR: {e}")
    if sections:
        preview = sections[0][0].replace("\n", " ")[:120]
        print(f"first section preview: {preview}")
    print("PASS" if not errors else "FAIL")
    return 0 if not errors else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(validate(Path(sys.argv[1]).expanduser().resolve()))
