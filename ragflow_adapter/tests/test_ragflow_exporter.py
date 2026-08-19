"""Offline unit tests for ragflow_exporter (no GPU / model required).

Run:  python -m pytest tests/test_ragflow_exporter.py -q
"""

import json
import sys
import zipfile
from io import BytesIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragflow_exporter import (  # noqa: E402
    LABEL_TO_BLOCK_TYPE,
    _bbox_to_1000,
    _strip_heading_marks,
    build_zip,
    convert_pipeline_output,
    convert_record,
    sanitize_stem,
)


def _fake_record():
    return {
        "image_name": "my doc",
        "image_path": "/tmp/my_doc.pdf",
        "image_size": [1000, 2000],
        "layouts": [
            {"bbox": [0, 0, 500, 100], "label": "Title", "content": "# 标题", "page_num": 1},
            {"bbox": [0, 100, 1000, 300], "label": "Text", "content": "正文段落。", "page_num": 1},
            {"bbox": [0, 300, 800, 600], "label": "Table", "content": "<table><tr><td>a</td></tr></table>", "page_num": 1},
            {"bbox": [0, 600, 600, 700], "label": "Formula", "content": "$$\nE=mc^2\n$$\n", "page_num": 1},
            {"bbox": [0, 700, 400, 1000], "label": "Picture", "content": "![image](../images/my_doc_sub0.jpg)", "page_num": 1},
            {"bbox": [0, 0, 1000, 40], "label": "Page-header", "content": "页眉", "page_num": 1},
            {"bbox": [100, 100, 200, 200], "label": "Section-header", "content": "## 小节", "page_num": 2},
        ],
    }


def _fake_images_dir(tmp_path: Path) -> Path:
    images_dir = tmp_path / "pipeline_images"
    images_dir.mkdir()
    (images_dir / "my_doc_sub0.jpg").write_bytes(b"\xff\xd8\xff\xd9")  # minimal jpeg
    return images_dir


def test_sanitize_stem():
    assert sanitize_stem("my doc.pdf") == "mydoc"
    assert sanitize_stem("b\\c:d.pdf") == "b_c_d"
    assert sanitize_stem("   ") == "document"


def test_bbox_to_1000():
    assert _bbox_to_1000([0, 0, 500, 1000], 1000, 2000) == [0, 0, 500, 500]
    assert _bbox_to_1000([-10, -10, 2000, 3000], 1000, 2000) == [0, 0, 1000, 1000]
    assert _bbox_to_1000([500, 300, 100, 100], 1000, 1000) == [100, 100, 500, 300]
    assert all(0 <= v <= 1000 for v in _bbox_to_1000([1, 2, 3, 4], 0, 0))


def test_strip_heading_marks():
    assert _strip_heading_marks("# Title") == "Title"
    assert _strip_heading_marks("## Sub\n正文") == "Sub\n正文"


def test_label_map_covers_ragflow_types():
    known = {"text", "table", "image", "equation", "header", "footer"}
    assert {v[0] for v in LABEL_TO_BLOCK_TYPE.values()} <= known


def test_convert_record_full(tmp_path):
    images_dir = _fake_images_dir(tmp_path)
    out_dir = tmp_path / "bundle"
    result = convert_record(_fake_record(), images_dir, out_dir)

    stem = result["stem"]
    assert stem == "mydoc"  # spaces removed
    data = result["content_list"]
    by_type = {}
    for entry in data:
        by_type.setdefault(entry["type"], []).append(entry)

    # types + page_idx (0-based)
    assert by_type["text"][0]["text"] == "标题"
    assert by_type["text"][0]["text_level"] == 1
    assert by_type["text"][2]["text"] == "小节"
    assert by_type["text"][2]["text_level"] == 2
    assert by_type["table"][0]["table_body"].startswith("<table>")
    assert by_type["equation"][0]["text"].startswith("$$")
    assert by_type["equation"][0]["text_format"] == "latex"
    assert by_type["header"][0]["text"] == "页眉"
    assert all(isinstance(e["page_idx"], int) and e["page_idx"] >= 0 for e in data)
    assert all(0 <= v <= 1000 for e in data for v in e["bbox"])

    # image block: file copied, path relative to bundle root
    img = by_type["image"][0]
    assert img["img_path"] == "images/my_doc_sub0.jpg"
    assert (out_dir / "images" / "my_doc_sub0.jpg").is_file()

    # markdown: header/footer excluded by default, image ref rewritten
    md = (out_dir / f"{stem}.md").read_text(encoding="utf-8")
    assert "# 标题" in md and "页眉" not in md
    assert "![image](images/my_doc_sub0.jpg)" in md
    assert "../images" not in md

    # middle json is valid and carries page sizes
    middle = json.loads((out_dir / f"{stem}_middle.json").read_text(encoding="utf-8"))
    assert middle["pdf_info"][0]["page_size"] == [1000, 2000]
    assert middle["pdf_info"][0]["page_idx"] == 0


def test_convert_record_page_filter(tmp_path):
    images_dir = _fake_images_dir(tmp_path)
    result = convert_record(_fake_record(), images_dir, tmp_path / "b", page_filter={1})
    assert {e["page_idx"] for e in result["content_list"]} == {1}


def test_convert_pipeline_output_and_zip(tmp_path):
    pipe = tmp_path / "pipe"
    (pipe / "jsons").mkdir(parents=True)
    (pipe / "jsons" / "my_doc.json").write_text(
        json.dumps(_fake_record(), ensure_ascii=False), encoding="utf-8"
    )
    (pipe / "images").mkdir()
    (pipe / "images" / "my_doc_sub0.jpg").write_bytes(b"\xff\xd8\xff\xd9")

    bundles = convert_pipeline_output(pipe, tmp_path / "out")
    assert len(bundles) == 1

    zip_bytes = build_zip(bundles[0]["out_dir"], root_name="mydoc")
    names = zipfile.ZipFile(BytesIO(zip_bytes)).namelist()
    assert "mydoc/mydoc.md" in names
    assert "mydoc/mydoc_content_list.json" in names
    assert "mydoc/mydoc_middle.json" in names
    assert "mydoc/images/my_doc_sub0.jpg" in names
