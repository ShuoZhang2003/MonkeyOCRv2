"""Export MonkeyOCRv2 parsing results as a RAGFlow-compatible parse bundle.

The bundle follows the output contract consumed by RAGFlow's pluggable
parser interface (``deepdoc/parser/mineru_parser.py``), so RAGFlow can
ingest MonkeyOCRv2 results without any code change. File names inside the
bundle (``*_content_list.json`` / ``*_middle.json``) are part of that
contract and must not be changed.

Bundle layout::

    <stem>/
        <stem>.md                  # markdown, image refs -> images/<name>.jpg
        <stem>_content_list.json   # block list, bbox normalized to 0-1000
        <stem>_middle.json         # minimal middle json (page sizes only)
        images/                    # cropped picture blocks
            <stem>_sub0.jpg
            ...

Verified against RAGFlow main-branch consumption rules:

* ``bbox`` values are normalized to 0-1000 (``_content_bbox_to_page_space``
  divides by 1000 and scales to the rendered page size).
* ``page_idx`` is 0-based.
* Block ``type`` must be one of: text / table / image / equation / code /
  list / header / footer / page_number / discarded.
* Table blocks carry ``table_body`` (HTML); image blocks carry a readable
  ``img_path`` relative to the bundle root.
"""

from __future__ import annotations

import io
import json
import re
import shutil
import zipfile
from pathlib import Path

# MonkeyOCRv2 layout label -> (RAGFlow block type, extra fields)
LABEL_TO_BLOCK_TYPE = {
    "Title": ("text", {"text_level": 1}),
    "Section-header": ("text", {"text_level": 2}),
    "Text": ("text", {}),
    "List-item": ("text", {}),
    "Caption": ("text", {}),
    "Footnote": ("text", {}),
    "Table": ("table", {}),
    "Formula": ("equation", {}),
    "Picture": ("image", {}),
    "Page-header": ("header", {}),
    "Page-footer": ("footer", {}),
}

_IMAGE_REF_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
_HEADING_MARK_RE = re.compile(r"^#+\s*")


def sanitize_stem(name: str) -> str:
    """Filesystem/RAGFlow-safe document stem (spaces break output lookups)."""
    stem = Path(str(name)).stem
    stem = re.sub(r"\s+", "", stem)
    stem = re.sub(r"[\\/:*?\"<>|]", "_", stem)
    return stem or "document"


def _strip_heading_marks(text: str) -> str:
    return "\n".join(
        _HEADING_MARK_RE.sub("", line) for line in text.splitlines()
    ).strip()


def _bbox_to_1000(bbox, width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    if width <= 0 or height <= 0:
        return [0, 0, 1000, 1000]
    vals = [
        x1 / width * 1000.0,
        y1 / height * 1000.0,
        x2 / width * 1000.0,
        y2 / height * 1000.0,
    ]
    return [max(0, min(1000, int(round(v)))) for v in vals]


def _page_sizes(record: dict) -> list[list[int]]:
    image_size = record.get("image_size") or []
    if image_size and isinstance(image_size[0], (int, float)):
        return [image_size]
    return [list(size) for size in image_size]


def convert_record(
    record: dict,
    pipeline_image_dir: str | Path | None,
    out_dir: str | Path,
    stem: str | None = None,
    page_filter: set[int] | None = None,
    keep_header_footer: bool = False,
) -> dict:
    """Convert one MonkeyOCRv2 result record into a RAGFlow-compatible bundle.

    Args:
        record: parsed content of ``jsons/<name>.json`` produced by the
            MonkeyOCRv2 pipeline.
        pipeline_image_dir: the pipeline ``images/`` dir holding cropped
            picture blocks (``<name>_subN.jpg``).
        out_dir: bundle output directory (created).
        stem: bundle stem; defaults to sanitized ``record['image_name']``.
        page_filter: optional set of 0-based page indices to keep.
        keep_header_footer: keep header/footer blocks in the markdown
            (content_list always keeps them, matching RAGFlow's contract).

    Returns:
        dict with bundle paths and the content list.
    """
    out_dir = Path(out_dir)
    images_out = out_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = stem or sanitize_stem(record.get("image_name") or "document")
    sizes = _page_sizes(record)
    pipeline_image_dir = Path(pipeline_image_dir) if pipeline_image_dir else None

    content_list: list[dict] = []
    md_lines: list[str] = []

    for block in record.get("layouts", []):
        label = block.get("label", "Text")
        page_idx = int(block.get("page_num", 1)) - 1
        if page_filter is not None and page_idx not in page_filter:
            continue
        if page_idx < len(sizes):
            width, height = int(sizes[page_idx][0]), int(sizes[page_idx][1])
        elif sizes:
            width, height = int(sizes[0][0]), int(sizes[0][1])
        else:
            width = height = 0
        bbox = _bbox_to_1000(block.get("bbox", [0, 0, 0, 0]), width, height)
        content = (block.get("content") or "").strip()

        block_type, extra = LABEL_TO_BLOCK_TYPE.get(label, ("text", {}))
        entry: dict = {"type": block_type, "bbox": bbox, "page_idx": page_idx}
        entry.update(extra)

        if block_type == "text":
            entry["text"] = _strip_heading_marks(content)
        elif block_type in {"header", "footer"}:
            entry["text"] = content
        elif block_type == "equation":
            # content is already wrapped in $$ ... $$ by the pipeline
            entry["text"] = content
            entry["text_format"] = "latex"
        elif block_type == "table":
            entry["table_body"] = content  # HTML produced by otsl_to_html
            entry["table_caption"] = []
            entry["table_footnote"] = []
        elif block_type == "image":
            match = _IMAGE_REF_RE.search(content)
            img_rel = ""
            if match:
                src_name = Path(match.group(1)).name  # strip ../images/ prefix
                if pipeline_image_dir is not None:
                    src = pipeline_image_dir / src_name
                    if src.is_file():
                        images_out.mkdir(parents=True, exist_ok=True)
                        dst = images_out / src_name
                        if not dst.exists():
                            shutil.copyfile(src, dst)
                        img_rel = f"images/{src_name}"
            entry["img_path"] = img_rel
            entry["image_caption"] = []
            entry["image_footnote"] = []

        content_list.append(entry)

        # Rebuild markdown from kept blocks (same semantics as result2md).
        if not keep_header_footer and label in {"Page-header", "Page-footer"}:
            continue
        if content:
            md_lines.append(_IMAGE_REF_RE.sub(
                lambda m: f"![image](images/{Path(m.group(1)).name})", content
            ))

    md = "\n\n".join(md_lines).strip() + ("\n" if md_lines else "")
    md = md.replace("�", "")
    (out_dir / f"{stem}.md").write_text(md, encoding="utf-8")

    content_list_path = out_dir / f"{stem}_content_list.json"
    content_list_path.write_text(
        json.dumps(content_list, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    kept_pages = sorted(
        page_filter if page_filter is not None else range(max(len(sizes), 1))
    )
    middle = {
        "_parse_type": "vlm",
        "_version_name": "monkeyocrv2-ragflow-adapter",
        "pdf_info": [
            {
                "page_idx": page_idx,
                "page_size": sizes[page_idx] if page_idx < len(sizes) else (sizes[0] if sizes else [0, 0]),
                "para_blocks": [],
                "preproc_blocks": [],
            }
            for page_idx in kept_pages
        ],
    }
    middle_path = out_dir / f"{stem}_middle.json"
    middle_path.write_text(
        json.dumps(middle, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    return {
        "stem": stem,
        "out_dir": out_dir,
        "md_path": out_dir / f"{stem}.md",
        "content_list_path": content_list_path,
        "middle_path": middle_path,
        "content_list": content_list,
    }


def build_zip(bundle_dir: str | Path, root_name: str | None = None) -> bytes:
    """Zip a bundle directory with a single root folder (RAGFlow strips it)."""
    bundle_dir = Path(bundle_dir)
    root_name = root_name or bundle_dir.name
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(bundle_dir.rglob("*")):
            if path.is_file():
                zf.write(path, f"{root_name}/{path.relative_to(bundle_dir)}")
    return buffer.getvalue()


def convert_pipeline_output(
    pipeline_out_dir: str | Path,
    bundle_root: str | Path,
    page_filter: set[int] | None = None,
    keep_header_footer: bool = False,
) -> list[dict]:
    """Convert every document record in a MonkeyOCRv2 pipeline output dir."""
    pipeline_out_dir = Path(pipeline_out_dir)
    json_dir = pipeline_out_dir / "jsons"
    image_dir = pipeline_out_dir / "images"
    bundle_root = Path(bundle_root)
    bundle_root.mkdir(parents=True, exist_ok=True)

    results = []
    for json_path in sorted(json_dir.glob("*.json")):
        record = json.loads(json_path.read_text(encoding="utf-8"))
        stem = sanitize_stem(record.get("image_name") or json_path.stem)
        results.append(
            convert_record(
                record,
                image_dir if image_dir.is_dir() else None,
                bundle_root / stem,
                stem=stem,
                page_filter=page_filter,
                keep_header_footer=keep_header_footer,
            )
        )
    return results
