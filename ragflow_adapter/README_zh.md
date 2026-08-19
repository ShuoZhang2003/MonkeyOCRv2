# MonkeyOCRv2 × RAGFlow Adapter

把 **MonkeyOCRv2-Parsing** 包装成 RAGFlow 可插拔解析后端的 HTTP 服务，
使 RAGFlow 无需修改任何代码即可把 MonkeyOCRv2 作为文档解析后端。
服务实现了 RAGFlow 外部解析器契约（`deepdoc/parser/mineru_parser.py` 消费的
`/file_parse` 接口，RAGFlow 自 v0.21.1 起通过该通道接入 MinerU、v0.22.0 起接入 Docling）。

```
RAGFlow ──MINERU_APISERVER──> ragflow_adapter/server.py ──> MonkeyOCRv2-Parsing
        POST /file_parse              │  (FastAPI)
        ◂── application/zip ──────────┘  md + content_list.json + middle.json + images/
```

> 注：`MINERU_APISERVER` 是 RAGFlow 侧配置外部解析服务的环境变量名；
> `*_content_list.json` / `*_middle.json` / `/file_parse` 是 RAGFlow 的查找契约，
> 属于接口的一部分，不可更改。适配器自身的文件与变量均以 MonkeyOCRv2 命名。

## 目录结构

| 文件 | 说明 |
|---|---|
| `monkeyocr_backend.py` | 推理后端：HF transformers 本地后端（免 vLLM）+ vLLM server 代理；复用官方 `core_runner` 两阶段流水线（layout 检测 → 逐块识别） |
| `ragflow_exporter.py` | MonkeyOCRv2 输出 → RAGFlow 兼容 bundle 导出器（label/type 映射、bbox 归一化、md/图片改写） |
| `parse.py` | CLI：PDF/图片 → RAGFlow 兼容 bundle 目录 |
| `server.py` | FastAPI 服务：`POST /file_parse` + `GET /openapi.json` 健康检查 |
| `validate_bundle.py` | 校验 bundle 是否满足 RAGFlow 的消费契约 |
| `test_pdfs/` | 3 份复杂测试 PDF（公式/双栏表格/中文扫描件） |
| `output/demo/` | 3 份 PDF 的解析结果 bundle（Demo） |

## 安装

```bash
pip install -r requirements.txt
# 需要官方 MonkeyOCRv2 仓库的 parsing/ 目录（默认查找 ../parsing，
# 可用环境变量 MONKEYOCR_PARSING_DIR 覆盖）
```

## 用法

### 1. CLI 离线解析

```bash
python parse.py -i test_pdfs/demo_set -o output/demo \
    -m /path/to/MonkeyOCRv2-S-Parsing
```

### 2. 启动服务

```bash
# 方式 A：本地 HF transformers 后端（演示/小规模，单卡即可，无需 vLLM）
python server.py -m /path/to/MonkeyOCRv2-S-Parsing -p 9000

# 方式 B：代理官方 vLLM 服务（生产吞吐，推荐）
python ../parsing/serve.py -m /path/to/MonkeyOCRv2-S-Parsing -p 8888
python server.py -s http://127.0.0.1:8888 -p 9000
```

### 3. 接入 RAGFlow

在 RAGFlow 的 `docker/.env`（或环境变量）中设置：

```bash
MINERU_APISERVER=http://<adapter_host>:9000
```

然后在知识库的 **Configuration → PDF parser** 中选择外部解析器（MinerU）即可。
RAGFlow 侧调用链：`check_installation()`（HEAD `/openapi.json`）
→ `POST /file_parse`（multipart PDF）→ 解压 zip → 读取 `*_content_list.json`
→ 生成带位置标签的 sections 与表格/图片块。

### 4. 校验输出契约

```bash
python validate_bundle.py output/demo/zh_complex_scan     # 目录
python validate_bundle.py output/test_api.zip             # 或 API 返回的 zip
```

## 输出格式

```
<stem>/
  <stem>.md                   # Markdown；图片引用 images/<stem>_subN.jpg；表格为 HTML；公式为 $$LaTeX$$
  <stem>_content_list.json    # 块列表：type/bbox/page_idx(+text/table_body/img_path/...)
  <stem>_middle.json          # 最小 middle json（pdf_info 页尺寸，供跨页表格增强逻辑使用）
  images/<stem>_subN.jpg      # Picture 块裁剪图
```

`content_list` 块约定（与 RAGFlow 消费代码逐一核对）：

* `bbox`: **0-1000 归一化**坐标 `[x0, y0, x1, y1]`（RAGFlow 会除以 1000 再乘页面像素尺寸）
* `page_idx`: **0 起始**
* `type` ∈ `text / table / image / equation / header / footer`（RAGFlow 丢弃 header/footer）
* 字段映射：

| MonkeyOCRv2 label | RAGFlow block type | 关键字段 |
|---|---|---|
| Title | text | `text`, `text_level=1` |
| Section-header | text | `text`, `text_level=2` |
| Text / List-item / Caption / Footnote | text | `text` |
| Table | table | `table_body`(HTML), `table_caption=[]`, `table_footnote=[]` |
| Formula | equation | `text`(`$$...$$`), `text_format="latex"` |
| Picture | image | `img_path`, `image_caption=[]`, `image_footnote=[]` |
| Page-header / Page-footer | header / footer | `text`（RAGFlow 侧丢弃） |

## 推理范式

适配器不重写推理逻辑，完整复用官方 `MonkeyOCRv2/parsing/core_runner.py` 的两阶段流水线：

1. **Layout 检测**：整页输入，`LAYOUT` prompt 输出阅读序的 `[{bbox, label}]`
   （`get_layout()`，core_runner.py L648）
2. **逐块识别**：按 bbox 裁剪，按 label 选择专用 prompt 逐块识别
   （`_recognize_one_block()`，L1017；Text/Formula/Table/Caption 等）
3. 可选 `--end2end` 单阶段整页端到端模式（L1532）

`monkeyocr_backend.py` 仅提供与官方 vLLM 后端同接口的 HF transformers 实现
（`batch_inference()`）。prompt 构造严格遵循 `parsing/` 范式：任务 prompt
直接取自 `core_runner.ALL_PROMPT`（L49-62），prompt 封套统一调用
`core_runner.build_vllm_prompt()`（L87，与 CLI/FastAPI/demo/vLLM 后端共用的
唯一构造器，且与模型自带 `chat_template.jinja` 渲染结果逐字节一致）；
图像缩放复用 `core_runner.load_image()`（`MOCR2_MAX_PIXELS`）。
采样参数（temperature=0、layout 4096 / recognition 5000 max tokens）与官方一致。

## Demo 结果（NVIDIA L20，MonkeyOCRv2-S-Parsing，HF 后端）

| 测试 PDF | 特点 | 页数 | 耗时 | 块数 | 校验 |
|---|---|---|---|---|---|
| `zh_complex_scan.pdf` | 中文扫描件：表格/公式/插图 | 4 | 85s | 32 | PASS |
| `demo_attention_p3-5.pdf` | 英文论文：Attention 公式、架构图 | 3 | 61s | 43 | PASS |
| `demo_bert_p1-3.pdf` | 英文双栏论文：标题/正文/图 | 3 | 75s | 43 | PASS |

API 端到端（含模型推理）：`POST /file_parse` 3 页 PDF ≈ 58s，返回 `application/zip`。
生产环境换用 vLLM server 后端（方式 B）可获得数量级吞吐提升。

## 备注

* `backend` / `parse_method` / `lang_list` 等表单参数被接受但忽略——
  MonkeyOCRv2 是单一 VLM 流水线，公式/表格始终识别，支持 17 种语言。
* `start_page_id` / `end_page_id` 在导出阶段过滤（流水线仍解析整本）。
* HF 后端为演示级性能；高并发请使用 vLLM 后端（`--server-url`）。
