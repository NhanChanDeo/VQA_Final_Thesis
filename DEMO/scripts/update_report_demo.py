"""
Updates 20261206 - CrossVQAReport.docx with the implemented Phase 1+2 DEMO details,
FastAPI REST specifications, and the 5 live screenshots from DEMO/assets/screenshots/.

Generates a non-destructive timestamped copy following `YYYYMMDD - HHMM - CrossVQAReport.docx`.

Usage:
    python DEMO/scripts/update_report_demo.py
    python DEMO/scripts/update_report_demo.py --input "20261206 - CrossVQAReport.docx"
"""

from __future__ import annotations

import argparse
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple
import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt
from docx.table import Table
from docx.text.paragraph import Paragraph

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parents[2]


def _set_run_font(run, name: str = "Times New Roman", size_pt: Optional[float] = None, bold: Optional[bool] = None, italic: Optional[bool] = None) -> None:
    run.font.name = name
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), name)
    rFonts.set(qn("w:hAnsi"), name)
    rFonts.set(qn("w:cs"), name)


def _replace_paragraph_runs(
    p: Paragraph,
    segments: List[Tuple[str, bool, bool]],
    size_pt: float = 13.0,
    align: Optional[int] = None,
    space_before_pt: Optional[float] = None,
    space_after_pt: Optional[float] = None,
) -> None:
    for r in list(p.runs):
        r._element.getparent().remove(r._element)
    for text, is_bold, is_italic in segments:
        run = p.add_run(text)
        _set_run_font(run, size_pt=size_pt, bold=is_bold, italic=is_italic)
    if align is not None:
        p.alignment = align
    if space_before_pt is not None:
        p.paragraph_format.space_before = Pt(space_before_pt)
    if space_after_pt is not None:
        p.paragraph_format.space_after = Pt(space_after_pt)


def _insert_paragraph_after(
    anchor_p: Paragraph,
    segments: List[Tuple[str, bool, bool]],
    style: Optional[str] = "Normal",
    size_pt: float = 13.0,
    align: Optional[int] = None,
    space_before_pt: Optional[float] = None,
    space_after_pt: Optional[float] = None,
) -> Paragraph:
    new_p_el = OxmlElement("w:p")
    anchor_p._p.addnext(new_p_el)
    new_p = Paragraph(new_p_el, anchor_p._parent)
    if style:
        try:
            new_p.style = style
        except KeyError:
            pass
    _replace_paragraph_runs(
        new_p,
        segments=segments,
        size_pt=size_pt,
        align=align,
        space_before_pt=space_before_pt,
        space_after_pt=space_after_pt,
    )
    return new_p


def _clear_cell_shading(cell) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for shd in list(tcPr.findall(qn("w:shd"))):
        tcPr.remove(shd)


def _set_cell_text(cell, text: str, bold: bool = False, size_pt: float = 12.0, align: int = WD_ALIGN_PARAGRAPH.LEFT) -> None:
    _clear_cell_shading(cell)
    p = cell.paragraphs[0]
    for r in list(p.runs):
        r._element.getparent().remove(r._element)
    p.alignment = align
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(text)
    _set_run_font(run, size_pt=size_pt, bold=bold, italic=False)


def _populate_table(
    table: Table,
    headers: List[str],
    rows: List[List[str]],
    col_widths_inches: Optional[List[float]] = None,
) -> None:
    # Resize rows/cols cleanly
    while len(table.rows) > 0:
        table._tbl.remove(table.rows[-1]._tr)

    total_cols = len(headers)
    for r_idx, row_vals in enumerate([headers, *rows]):
        row = table.add_row()
        is_hdr = r_idx == 0
        for c_idx in range(total_cols):
            cell = row.cells[c_idx]
            if col_widths_inches and c_idx < len(col_widths_inches):
                cell.width = Inches(col_widths_inches[c_idx])
            _set_cell_text(cell, row_vals[c_idx], bold=is_hdr, size_pt=12.0)

    if col_widths_inches:
        for col_idx, w_in in enumerate(col_widths_inches):
            if col_idx < len(table.columns):
                table.columns[col_idx].width = Inches(w_in)


def _insert_table_after(
    doc: docx.document.Document,
    anchor_p: Paragraph,
    headers: List[str],
    rows: List[List[str]],
    col_widths_inches: List[float],
) -> Table:
    tbl = doc.add_table(rows=1, cols=len(headers))
    try:
        tbl.style = "Table Grid"
    except KeyError:
        pass
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _populate_table(tbl, headers=headers, rows=rows, col_widths_inches=col_widths_inches)
    # Move newly created table immediately after anchor_p
    tbl._tbl.getparent().remove(tbl._tbl)
    anchor_p._p.addnext(tbl._tbl)
    return tbl


def _find_paragraph_by_prefix(doc: docx.document.Document, prefix: str, start_idx: int = 0) -> Paragraph:
    for p in doc.paragraphs[start_idx:]:
        if p.text.strip().startswith(prefix):
            return p
    raise ValueError(f"Could not find paragraph starting with: {prefix!r}")


def _remove_table(table: Table) -> None:
    parent = table._tbl.getparent()
    if parent is not None:
        parent.remove(table._tbl)


def _insert_image_and_caption(
    anchor_p: Paragraph,
    image_path: Path,
    caption_label: str,
    caption_body: str,
    width_inches: float = 6.1,
) -> Paragraph:
    if not image_path.is_file():
        raise FileNotFoundError(f"Missing screenshot file: {image_path}")

    img_p_el = OxmlElement("w:p")
    anchor_p._p.addnext(img_p_el)
    img_p = Paragraph(img_p_el, anchor_p._parent)
    img_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    img_p.paragraph_format.space_before = Pt(6)
    img_p.paragraph_format.space_after = Pt(3)
    img_run = img_p.add_run()
    img_run.add_picture(str(image_path), width=Inches(width_inches))

    cap_p = _insert_paragraph_after(
        img_p,
        segments=[(caption_label, True, True), (f" {caption_body}", False, True)],
        style="Normal",
        size_pt=12.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_before_pt=2,
        space_after_pt=8,
    )
    return cap_p


def update_report(input_path: Path, output_path: Path, screenshots_dir: Path) -> Path:
    doc = docx.Document(str(input_path))

    # 1. Update DANH MỤC BẢNG BIỂU (Table 4.1 + new Table 4.2)
    p_toc_tbl_41 = _find_paragraph_by_prefix(doc, "Bảng 4.1:")
    _replace_paragraph_runs(
        p_toc_tbl_41,
        [
            ("Bảng 4.1:", True, False),
            (" Đặc tả các tầng kiến trúc và thành phần triển khai thực tế của CrossVQA Demo (Phase 1 & Phase 2)", False, False),
        ],
        size_pt=13.0,
        space_after_pt=2,
    )
    _insert_paragraph_after(
        p_toc_tbl_41,
        [
            ("Bảng 4.2:", True, False),
            (" Đặc tả hợp đồng giao diện lập trình ứng dụng REST (FastAPI — DEMO/api/)", False, False),
        ],
        style="Normal",
        size_pt=13.0,
        space_after_pt=2,
    )

    # 2. Update DANH MỤC HÌNH VẼ (Replace [Chờ ảnh chụp màn hình] & add 4.3..4.5)
    p_toc_fig_41 = _find_paragraph_by_prefix(doc, "Hình 4.1:")
    p_toc_fig_42 = _find_paragraph_by_prefix(doc, "Hình 4.2:")
    _replace_paragraph_runs(
        p_toc_fig_41,
        [
            ("Hình 4.1:", True, False),
            (" Giao diện suy luận đơn mô hình (Tab 1 — Interactive VQA), kiểm tra trạng thái Hugging Face Hub và danh sách 5 ảnh truy cập gần nhất.", False, False),
        ],
        size_pt=13.0,
        space_after_pt=2,
    )
    _replace_paragraph_runs(
        p_toc_fig_42,
        [
            ("Hình 4.2:", True, False),
            (" Giao diện so sánh đối chứng song song (Tab 2 — Cross-Domain Arena) giữa Z0, B1, B2, B4 và B3 trên mẫu textvqa_680.", False, False),
        ],
        size_pt=13.0,
        space_after_pt=2,
    )
    p_toc_fig_43 = _insert_paragraph_after(
        p_toc_fig_42,
        [
            ("Hình 4.3:", True, False),
            (" Giao diện khảo sát học ít mẫu (Tab 3 — Few-Shot Scaling) đối chiếu B1 và B4 ở các mức dữ liệu 1%–100%.", False, False),
        ],
        style="Normal",
        size_pt=13.0,
        space_after_pt=2,
    )
    p_toc_fig_44 = _insert_paragraph_after(
        p_toc_fig_43,
        [
            ("Hình 4.4:", True, False),
            (" Bảng điều khiển tổng hợp kết quả kiểm thử độc lập NEW_test và thư viện biểu đồ (Tab 4 — Thesis Benchmark Dashboard).", False, False),
        ],
        style="Normal",
        size_pt=13.0,
        space_after_pt=2,
    )
    _insert_paragraph_after(
        p_toc_fig_44,
        [
            ("Hình 4.5:", True, False),
            (" Tài liệu tương tác OpenAPI 3.1 / Swagger UI (/docs) của dịch vụ FastAPI REST API.", False, False),
        ],
        style="Normal",
        size_pt=13.0,
        space_after_pt=2,
    )

    # 3. Update Chapter IV Section 4.1
    p_sec41 = _find_paragraph_by_prefix(doc, "4.1. Kiến trúc hệ thống minh họa", start_idx=150)
    p_41_intro = _find_paragraph_by_prefix(doc, "Nhằm trực quan hóa năng lực", start_idx=150)
    _replace_paragraph_runs(
        p_41_intro,
        [
            (
                "Nhằm trực quan hóa năng lực đọc hiểu văn bản liên miền và minh họa trực tiếp hiện tượng chuyển giao – quên tri thức giữa các cấu hình thực nghiệm đã đánh giá ở Chương 3, hệ thống ứng dụng CrossVQA Demo (thư mục DEMO/) đã được xây dựng hoàn chỉnh theo hai pha: Pha 1 (Ứng dụng web tương tác Gradio 6 trên nền lõi suy luận dùng chung DEMO/core/) và Pha 2 (Dịch vụ REST API chuẩn OpenAPI 3.1 bằng FastAPI trong DEMO/api/, đóng gói Docker và xuất bản Hugging Face Spaces). Hệ thống vận hành độc lập hoàn toàn với thư mục huấn luyện TRAIN/, hỗ trợ 14 cấu hình đã hoàn tất trên xương sống HuggingFaceTB/SmolVLM-500M-Base (Z0, B1–B5 và 8 điểm học ít mẫu B1/B4 tại 1%, 5%, 10%, 25% từ kho gamusa/crossvqa-checkpoints, nhánh ebs64_v2), đồng thời loại bỏ hoàn toàn nhóm mở rộng M1–M3 khỏi phạm vi triển khai đồ án hiện tại. Bảng 4.1 tóm tắt năm tầng kiến trúc đã hiện thực hóa.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_cap_41 = _find_paragraph_by_prefix(doc, "Bảng 4.1:", start_idx=150)
    _replace_paragraph_runs(
        p_cap_41,
        [
            ("Bảng 4.1:", True, False),
            (" Đặc tả các tầng kiến trúc và thành phần triển khai thực tế của CrossVQA Demo (Phase 1 & Phase 2)", False, False),
        ],
        size_pt=12.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after_pt=4,
    )

    # Update Table 44 (Bảng 4.1) strictly per generate-doc-file.md (12pt, bold headers, no shading)
    t41 = doc.tables[44]
    _populate_table(
        t41,
        headers=["Tầng kiến trúc", "Thành phần kỹ thuật (DEMO/)", "Chức năng & Thông số vận hành thực tế"],
        rows=[
            [
                "1. Tầng giao diện người dùng (Gradio UI)",
                "Gradio 6.33 Web App (DEMO/app.py, DEMO/ui/)",
                "Gồm 4 tab chuyên biệt (Interactive VQA, Cross-Domain Arena, Few-Shot Scaling, Thesis Benchmark Dashboard), đồng bộ ảnh xuyên suốt giữa các tab qua gr.State và lưu lịch sử 5 ảnh truy cập gần nhất (MRU deduplication).",
            ],
            [
                "2. Tầng dịch vụ lập trình REST (FastAPI)",
                "FastAPI + Uvicorn (DEMO/serve_api.py, DEMO/api/)",
                "Cung cấp 7 endpoint chuẩn OpenAPI 3.1 với Pydantic v2, xử lý bất đồng bộ qua threadpool, hỗ trợ CORS và tùy chọn --mount-gradio để phục vụ đồng thời cả UI (/) lẫn API (/v1/*, /docs) trên một tiến trình.",
            ],
            [
                "3. Tầng lõi suy luận dùng chung",
                "CrossVQAEngine & Preprocessor (DEMO/core/engine.py, preprocessor.py)",
                "Nạp duy nhất một mô hình SmolVLM-500M-Base (~1.0 GB ở bfloat16/float16), chuyển đổi nóng 13 LoRA adapter (~36.58 MB/adapter) bằng PeftModel.set_adapter() và disable_adapter() cho Z0, bảo vệ đồng thời bằng threading.Lock().",
            ],
            [
                "4. Tầng quản lý kho & bảo mật Hub",
                "CheckpointRegistry & Hub Status Checker (DEMO/core/registry.py, configs/models_registry.yaml)",
                "Kiểm tra trạng thái public/private và quyền đọc HF_TOKEN theo thời gian thực (OK / WARNING / ERROR 'Unable to fetch file. Reason:\"...\"'), tải lười và lưu đệm cục bộ tại DEMO/.cache/checkpoints/.",
            ],
            [
                "5. Tầng đóng gói, môi trường & kiểm thử",
                "Conda (DEMO/environment.yml), Docker, export_hf_space.py & pytest (DEMO/tests/)",
                "Cô lập môi trường Conda crossvqa-demo (Python 3.12, PYTHONNOUSERSITE=1, torch+cu126), đóng gói Dockerfile / docker-compose.yml / Hugging Face Spaces bundle và kiểm thử tự động 16/16 test nội bộ + kiểm thử đối khớp collator.",
            ],
        ],
        col_widths_inches=[1.55, 1.85, 3.0],
    )

    p_41_res = _find_paragraph_by_prefix(doc, "Về hiệu quả tài nguyên vận hành", start_idx=150)
    _replace_paragraph_runs(
        p_41_res,
        [
            (
                "Về hiệu quả tài nguyên và trải nghiệm triển khai, ứng dụng tự động tách biệt thời gian tải mô hình/adapter lần đầu (load_ms) khỏi độ trễ suy luận thuần túy (latency_ms), hiển thị thanh tiến trình tải trực tiếp qua gr.Progress(track_tqdm=True) cùng nút nạp trước Preload Backbone + Default (B4). Kiểm chứng thực tế trên GPU phổ thông NVIDIA GeForce RTX 3050 Ti Laptop (4 GB VRAM, độ chính xác bfloat16, longest_edge = 1 536 px) cho thấy toàn bộ 13/13 adapter được nạp và chuyển đổi nóng ổn định với độ trễ ~0.63–3.15 giây/lượt tùy số token sinh ra. Bên cạnh giao diện Gradio, dịch vụ FastAPI trong DEMO/api/ chuẩn hóa đầy đủ 7 điểm cuối REST phục vụ tích hợp hệ thống ngoài (Bảng 4.2).",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_before_pt=6,
        space_after_pt=6,
    )

    p_cap_42 = _insert_paragraph_after(
        p_41_res,
        [
            ("Bảng 4.2:", True, False),
            (" Đặc tả hợp đồng giao diện lập trình ứng dụng REST (FastAPI — DEMO/api/)", False, False),
        ],
        style="Normal",
        size_pt=12.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_before_pt=4,
        space_after_pt=4,
    )
    _insert_table_after(
        doc,
        p_cap_42,
        headers=["Phương thức & Đường dẫn", "Đầu vào", "Phản hồi & Cơ chế xử lý"],
        rows=[
            ["GET /health", "Tùy chọn ?refresh_hub=true", "Trả về HealthResponse: thiết bị (cuda/cpu), dtype, trạng thái bộ nhớ backbone, danh sách adapter đã cache/nạp và trạng thái Hub."],
            ["GET /v1/hub-status", "Tùy chọn ?refresh=true", "Kiểm tra trực tiếp quyền truy cập và tính công khai/riêng tư của kho gamusa/crossvqa-checkpoints (ẩn hoàn toàn HF_TOKEN)."],
            ["GET /v1/models", "Tùy chọn ?group=main|few_shot", "Liệt kê 14 cấu hình từ models_registry.yaml kèm điểm chuẩn NEW_test và cờ is_cached."],
            ["POST /v1/preload", "JSON {\"model_keys\": [\"B4\"]}", "Nạp sẵn SmolVLM-500M-Base và danh sách LoRA adapter vào VRAM/RAM; trả về HTTP 503 nếu Hub bị chặn truy cập."],
            ["POST /v1/predict", "Multipart (image, question, model_key, max_new_tokens, ground_truths)", "Chạy suy luận đơn mô hình qua run_in_threadpool; trả về PredictResponse gồm đáp án, latency_ms, load_ms và ANLS/VQA-Acc (nếu có nhãn)."],
            ["POST /v1/compare", "Multipart (image, question, model_keys, ...)", "Chạy tuần tự nhiều cấu hình trên cùng backbone dùng chung (mặc định Z0,B1,B2,B4,B3) và cô lập lỗi từng mô hình."],
            ["GET /v1/benchmark", "Không có", "Phục vụ dữ liệu định lượng đã kiểm chứng từ CROSSVQA_RESULTS_TO_DATE.json (Phase A8/A9 Domain Gap, Main Matrix và Few-Shot)."],
        ],
        col_widths_inches=[1.7, 1.8, 2.9],
    )

    # 4. Update Chapter IV Section 4.2 and replace placeholder tables with 5 real screenshots
    p_42_intro = _find_paragraph_by_prefix(doc, "Giao diện tương tác của ứng dụng được thiết kế", start_idx=150)
    _replace_paragraph_runs(
        p_42_intro,
        [
            (
                "Ứng dụng minh họa được triển khai thống nhất trên máy chủ DEMO/serve_api.py --mount-gradio tại cổng cục bộ (http://127.0.0.1:8000/) với 4 tab chức năng trên Gradio và tài liệu API tương tác Swagger UI tại /docs. Các kịch bản thử nghiệm trực tiếp được minh họa bằng dữ liệu kiểm thử độc lập NEW_test (mẫu cảnh tự nhiên textvqa_680 và mẫu tài liệu docvqa_740):",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_flow1 = _find_paragraph_by_prefix(doc, "Luồng 1 — Truy vấn đơn mô hình", start_idx=150)
    p_flow2 = _find_paragraph_by_prefix(doc, "Luồng 2 — So sánh đối chứng song song", start_idx=150)

    _replace_paragraph_runs(
        p_flow1,
        [
            ("Tab 1 (Interactive VQA) & Lưu giữ ảnh xuyên tab: ", True, False),
            (
                "Người dùng tải lên ảnh tài liệu hoặc ảnh cảnh, nhập câu hỏi tự nhiên và chọn bất kỳ cấu hình nào trong 14 checkpoint. Hệ thống tự động giữ nguyên ảnh đang xét khi chuyển giữa các tab (1–3) và lưu danh sách 5 ảnh truy cập gần nhất (Recently Accessed Images) để chọn lại tức thời. Khi truyền kèm đáp án tham chiếu chuẩn (ví dụ schenker | schenker | schenker), giao diện tính trực tiếp ANLS và VQA-Accuracy theo công thức đồng thuận 10 người gán nhãn (lưu ý: nếu chỉ nhập 1 chuỗi đáp án đơn lẻ khớp tuyệt đối, VQA-Accuracy đạt tối đa 1/3 = 33.3% trong khi ANLS đạt 100.0%). Trên mẫu textvqa_680 (Hình 4.1), cấu hình B4 dự đoán chính xác 'schenker' (ANLS 100.00%, VQA-Acc 100.00%).",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    _replace_paragraph_runs(
        p_flow2,
        [
            ("Tab 2 (Cross-Domain Arena) & Tab 3 (Few-Shot Scaling): ", True, False),
            (
                "Trên cùng ảnh textvqa_680 (Hình 4.2), Tab 2 chạy song song 5 cấu hình Z0, B1, B2, B4 và B3 trong ~0.63–1.66 giây/mô hình thông qua cơ chế hoán đổi adapter nóng: Z0 không đọc được nhãn hàng (rỗng), B1 bị nhiễu bởi chữ 'cargolux' cỡ lớn trên đuôi máy bay, B2 đọc nhầm số hiệu thân máy bay 'LXSCV', B3 dự đoán 'jetpack', trong khi B4 nhận diện chính xác 'schenker' trên kiện hàng bọc lưới — minh họa trực quan hiệu ứng chuyển giao tri thức tích cực (H2/H3). Trên Tab 3 (Hình 4.3), đối chứng học ít mẫu giữa B1 và B4 (1%–100%) cho thấy cả hai mô hình còn dao động giữa 'cargolux' và 'lx-scv' ở vùng 1%–25% trước khi B4 bứt phá đạt 'schenker' (100.0/100.0) tại mức 100%, nhất quán với kết quả thống kê Bảng 3.6.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    p_flow3 = _insert_paragraph_after(
        p_flow2,
        [
            ("Tab 4 (Thesis Benchmark Dashboard) & FastAPI Swagger UI (/docs): ", True, False),
            (
                "Tab 4 (Hình 4.4) đọc trực tiếp kho kết quả đã kiểm chứng CROSSVQA_RESULTS_TO_DATE.json và 7 biểu đồ chuẩn công bố để trình bày tức thời mà không cần GPU. Đồng thời, trang /docs (Hình 4.5) cung cấp giao diện OpenAPI 3.1 cho phép thử nghiệm trực tiếp mọi endpoint REST từ trình duyệt hoặc tích hợp vào quy trình phần mềm bên ngoài.",
                False,
                False,
            ),
        ],
        style="List Bullet",
        size_pt=13.0,
        space_after_pt=6,
    )

    # Remove old placeholder tables (45 and 46 before removal -> remove by text match so order-safe)
    for tbl in list(doc.tables):
        first_txt = tbl.rows[0].cells[0].text.strip() if tbl.rows else ""
        if "KHUNG CHỜ ẢNH CHỤP MÀN HÌNH" in first_txt:
            _remove_table(tbl)

    # Remove old Hình 4.1 / Hình 4.2 captions in Chapter IV and re-insert all 5 screenshots cleanly after p_flow3
    p_ch4_fig41 = _find_paragraph_by_prefix(doc, "Hình 4.1:", start_idx=150)
    p_ch4_fig42 = _find_paragraph_by_prefix(doc, "Hình 4.2:", start_idx=150)
    p_ch4_fig41._p.getparent().remove(p_ch4_fig41._p)
    p_ch4_fig42._p.getparent().remove(p_ch4_fig42._p)

    c1 = _insert_image_and_caption(
        p_flow3,
        screenshots_dir / "tab1_single_vqa.png",
        "Hình 4.1:",
        "Giao diện suy luận đơn mô hình (Tab 1 — Interactive VQA), trạng thái kho Hugging Face Hub và danh sách 5 ảnh truy cập gần nhất trên CrossVQA Demo.",
    )
    c2 = _insert_image_and_caption(
        c1,
        screenshots_dir / "tab2_arena.png",
        "Hình 4.2:",
        "Giao diện so sánh đối chứng song song (Tab 2 — Cross-Domain Arena) giữa Z0, B1, B2, B4 và B3 trên mẫu textvqa_680.",
    )
    c3 = _insert_image_and_caption(
        c2,
        screenshots_dir / "tab3_few_shot.png",
        "Hình 4.3:",
        "Giao diện khảo sát học ít mẫu (Tab 3 — Few-Shot Scaling) đối chiếu B1 và B4 ở các mức dữ liệu 1%–100%.",
    )
    c4 = _insert_image_and_caption(
        c3,
        screenshots_dir / "tab4_benchmarks.png",
        "Hình 4.4:",
        "Bảng điều khiển tổng hợp kết quả định lượng NEW_test và thư viện biểu đồ công bố (Tab 4 — Thesis Benchmark Dashboard).",
    )
    _insert_image_and_caption(
        c4,
        screenshots_dir / "fastapi_swagger_docs.png",
        "Hình 4.5:",
        "Giao diện tài liệu tương tác OpenAPI 3.1 / Swagger UI (/docs) của dịch vụ FastAPI REST API.",
    )

    # 5. Update Section 4.3 Summary
    p_43_body = _find_paragraph_by_prefix(doc, "Chương 4 đã xác lập đặc tả kiến trúc", start_idx=150)
    _replace_paragraph_runs(
        p_43_body,
        [
            (
                "Chương 4 đã hoàn tất thiết kế, cài đặt và kiểm chứng thực tế ứng dụng minh họa CrossVQA Demo trong thư mục DEMO/, kết hợp giao diện Web tương tác Gradio 6 (4 tab chức năng, giữ ảnh xuyên tab, tiến trình tải trực tiếp và kiểm tra quyền riêng tư Hugging Face Hub theo thời gian thực) cùng dịch vụ FastAPI REST API chuẩn OpenAPI 3.1 và bộ đóng gói Docker / Hugging Face Spaces. Quá trình chạy thử nghiệm trực tiếp trên NVIDIA GeForce RTX 3050 Ti (bfloat16) và bộ kiểm thử tự động pytest DEMO/tests đã khẳng định tính đúng đắn, ổn định và sẵn sàng trình diễn hội đồng của hệ thống.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    # 6. Update KẾT QUẢ ĐẠT ĐƯỢC (Result #4, Limitations, Future Work #4)
    p_res4 = _find_paragraph_by_prefix(doc, "4. Thư viện mô-đun hóa", start_idx=150)
    _replace_paragraph_runs(
        p_res4,
        [
            ("4. Thư viện mô-đun hóa, nguyên mẫu M1–M3 & ứng dụng Demo hoàn chỉnh: ", True, False),
            (
                "Xây dựng hoàn chỉnh bộ mã nguồn tái lập (TRAIN/src/, EVALUATION/ALT_THREE_SPLITS/) và ứng dụng minh họa độc lập DEMO/ gồm giao diện Gradio 4 tab, dịch vụ FastAPI 7 endpoint (/docs), môi trường Conda cô lập crossvqa-demo, kịch bản Docker / Hugging Face Spaces, 16 kiểm thử đơn vị/API tự động và ảnh chụp kiểm thử thực tế trên GPU ở Chương 4; đồng thời thiết kế sẵn 3 tầng kiến trúc đề xuất M1–M3, hoàn tất phân tích phân nhóm Slice Diagnostics và trích mẫu phân loại lỗi sơ bộ 200 mẫu B4.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    p_lim = _find_paragraph_by_prefix(doc, "Thứ nhất, do giới hạn ngân sách GPU", start_idx=150)
    _replace_paragraph_runs(
        p_lim,
        [
            (
                "Thứ nhất, do giới hạn ngân sách GPU (~10.5–21.9 giờ mỗi cấu hình đầy đủ), toàn bộ thực nghiệm chỉ chạy trên một seed cố định (seed = 42), nên 95% Bootstrap CI phản ánh độ bất định lấy mẫu trên tập kiểm thử chứ chưa đo phương sai đa seed. Thứ hai, các kiến trúc mở rộng M1–M3 và nghiên cứu loại trừ (Given-OCR, InfoNCE) mới dừng ở mức mã nguồn nguyên mẫu, chưa thể huấn luyện hoàn chỉnh trên GPU ở giai đoạn hiện tại. Thứ ba, 144/200 mẫu lỗi của B4 (100 DocVQA, 44 TextVQA) mới dừng ở bước trích mẫu chờ gán nhãn trực quan E1–E3.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_fut4 = _find_paragraph_by_prefix(doc, "4. Hoàn tất gán nhãn trực quan E1–E7", start_idx=150)
    _replace_paragraph_runs(
        p_fut4,
        [
            ("4. Hoàn tất gán nhãn trực quan E1–E7 và mở rộng triển khai đám mây: ", True, False),
            (
                "Hoàn thiện gán nhãn trực quan cho toàn bộ 200/200 mẫu lỗi trong Notebook 01_Error_Taxonomy_Inspector.ipynb, chuẩn hóa hậu xử lý giải quyết nhóm lỗi định dạng E4 (chiếm 40% lỗi TextVQA), đồng thời mở rộng ứng dụng DEMO/ lên hạ tầng đám mây đa người dùng (Hugging Face Spaces GPU / container hóa với hàng đợi gộp lô động).",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    return output_path


def validate_output_docx(orig_path: Path, new_path: Path, expected_new_images: int = 5) -> None:
    with zipfile.ZipFile(orig_path) as z_old, zipfile.ZipFile(new_path) as z_new:
        old_xml = z_old.read("word/document.xml")
        new_xml = z_new.read("word/document.xml")
        old_media = [n for n in z_old.namelist() if n.startswith("word/media/")]
        new_media = [n for n in z_new.namelist() if n.startswith("word/media/")]

    assert new_xml.count(b"<m:oMath") == old_xml.count(b"<m:oMath"), "oMath count mismatch!"
    assert new_xml.count(b"<m:oMathPara") == old_xml.count(b"<m:oMathPara"), "oMathPara count mismatch!"
    assert len(new_media) == len(old_media) + expected_new_images, (
        f"Expected {len(old_media) + expected_new_images} media files, found {len(new_media)}"
    )

    new_doc = docx.Document(str(new_path))
    full_text = "\n".join(p.text for p in new_doc.paragraphs)
    for stale in ("KHUNG CHỜ", "Chờ ảnh chụp màn hình", "mới hoàn thành phần đặc tả kiến trúc"):
        assert stale not in full_text, f"Stale placeholder still found: {stale}"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Update CrossVQAReport.docx with live DEMO screenshots and specs.")
    parser.add_argument("--input", default="20261206 - CrossVQAReport.docx", help="Source report path relative to repo root.")
    parser.add_argument("--output", default=None, help="Output report path (default: 'YYYYMMDD - HHMM - CrossVQAReport.docx').")
    parser.add_argument("--screenshots-dir", default="DEMO/assets/screenshots", help="Screenshots directory relative to repo root.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    in_path = _PROJECT_ROOT / args.input
    out_name = args.output or datetime.now().strftime("%Y%m%d - %H%M - CrossVQAReport.docx")
    out_path = Path(out_name) if Path(out_name).is_absolute() else (_PROJECT_ROOT / out_name)
    ss_dir = _PROJECT_ROOT / args.screenshots_dir

    written = update_report(in_path, out_path, ss_dir)
    validate_output_docx(in_path, written, expected_new_images=5)
    print(f"Updated and validated report: {written.relative_to(_PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
