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
            (" Giao diện suy luận đơn mô hình (Tab 1 — Interactive VQA), trạng thái kho Hugging Face Hub và danh sách 5 ảnh truy cập gần nhất trên CrossVQA Demo.", False, False),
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
            (" Bảng điều khiển tổng hợp kết quả định lượng NEW_test và thư viện biểu đồ công bố (Tab 4 — Thesis Benchmark Dashboard).", False, False),
        ],
        style="Normal",
        size_pt=13.0,
        space_after_pt=2,
    )
    _insert_paragraph_after(
        p_toc_fig_44,
        [
            ("Hình 4.5:", True, False),
            (" Giao diện tài liệu tương tác OpenAPI 3.1 / Swagger UI (/docs) của dịch vụ FastAPI REST API.", False, False),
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


def _find_table_by_text(doc: docx.document.Document, needle: str) -> Table:
    """Locate the first table in document order containing `needle` anywhere in its cells or nested XML."""
    NS_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    for tbl in doc.tables:
        flat = "".join(t.text or "" for t in tbl._tbl.iter(f"{NS_W}t"))
        if needle in flat:
            return tbl
    raise ValueError(f"Could not find table containing: {needle!r}")


def _inline_omath(inner_xml: str):
    return parse_xml(f'<m:oMath {_OMML_NS}>{inner_xml}</m:oMath>')


def _replace_paragraph_rich(
    p: Paragraph,
    items: list,
    size_pt: Optional[float] = 13.0,
    align: Optional[int] = None,
    space_before_pt: Optional[float] = None,
    space_after_pt: Optional[float] = None,
) -> None:
    """
    Replace paragraph runs/equations while keeping w:pPr and bookmarks intact, supporting:
      - (text, bold, italic): standard Times New Roman w:r
      - ("OMML", inner_omml_xml): native Cambria Math inline <m:oMath>
      - ("HL", "[27]"): preserves an existing clickable <w:hyperlink> element by visible label
    """
    import copy

    NS_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    NS_M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
    saved_hls = {}
    for hl in p._p.findall(f"./{NS_W}hyperlink"):
        lbl = "".join(t.text or "" for t in hl.iter(f"{NS_W}t")).strip()
        if lbl and lbl not in saved_hls:
            saved_hls[lbl] = copy.deepcopy(hl)

    for child in list(p._p):
        if child.tag in (f"{NS_W}r", f"{NS_M}oMath", f"{NS_M}oMathPara", f"{NS_W}hyperlink"):
            p._p.remove(child)

    for item in items:
        if len(item) == 2 and item[0] == "OMML":
            p._p.append(_inline_omath(item[1]))
        elif len(item) == 2 and item[0] == "HL":
            lbl = item[1]
            if lbl in saved_hls:
                p._p.append(saved_hls[lbl])
            else:
                run = p.add_run(lbl)
                _set_run_font(run, size_pt=size_pt, bold=False, italic=False)
        else:
            text, is_bold, is_italic = item
            run = p.add_run(text)
            _set_run_font(run, size_pt=size_pt, bold=is_bold, italic=is_italic)

    if align is not None:
        p.alignment = align
    if space_before_pt is not None:
        p.paragraph_format.space_before = Pt(space_before_pt)
    if space_after_pt is not None:
        p.paragraph_format.space_after = Pt(space_after_pt)


def _replace_paragraph_preserve_bookmarks(
    p: Paragraph,
    segments: List[Tuple[str, bool, bool]],
    size_pt: Optional[float] = 13.0,
    align: Optional[int] = None,
    space_before_pt: Optional[float] = None,
    space_after_pt: Optional[float] = None,
) -> None:
    """Replace runs & inline OMML children while keeping w:pPr and Word TOC bookmarks intact."""
    _replace_paragraph_rich(
        p,
        segments,
        size_pt=size_pt,
        align=align,
        space_before_pt=space_before_pt,
        space_after_pt=space_after_pt,
    )


def _insert_heading_after(
    anchor_p: Paragraph,
    text: str,
    level: int = 1,
    space_before_pt: float = 12.0,
    space_after_pt: float = 6.0,
) -> Paragraph:
    """Insert a styled Word Heading strictly complying with generate-doc-file.md typography rules."""
    style_map = {1: "Heading 1", 2: "Heading 2", 3: "Heading 3", 4: "Heading 4"}
    if level == 1:
        size_pt, bold, italic, underline = 18.0, True, False, False
        display_text = text.upper()
    elif level == 2:
        size_pt, bold, italic, underline = 16.0, True, False, False
        display_text = text
    elif level == 3:
        size_pt, bold, italic, underline = 14.0, False, True, False
        display_text = text
    else:
        size_pt, bold, italic, underline = 13.0, False, False, True
        display_text = text

    p = _insert_paragraph_after(
        anchor_p,
        segments=[(display_text, bold, italic)],
        style=style_map.get(level, "Heading 1"),
        size_pt=size_pt,
        space_before_pt=space_before_pt,
        space_after_pt=space_after_pt,
    )
    for r in p.runs:
        r.underline = underline
    return p


def _update_toc_entry_title(p: Paragraph, new_title: str) -> None:
    """Update visible title inside a Word TOC paragraph without breaking its w:hyperlink / PAGEREF."""
    NS_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    hl = p._p.find(f"{NS_W}hyperlink")
    if hl is not None:
        first_run = hl.find(f"{NS_W}r")
        if first_run is not None:
            t_els = first_run.findall(f"{NS_W}t")
            if t_els:
                t_els[0].text = new_title
                for extra in t_els[1:]:
                    extra.text = ""
                return
    _replace_paragraph_runs(p, [(new_title, False, False)], size_pt=12.0)


def _insert_static_toc_entry_after(anchor_p: Paragraph, title: str, page_placeholder: str = "2") -> Paragraph:
    """Insert a TOC1 paragraph visually consistent with Word's static TOC entries."""
    new_p_el = OxmlElement("w:p")
    anchor_p._p.addnext(new_p_el)
    p = Paragraph(new_p_el, anchor_p._parent)
    try:
        p.style = "toc 1"
    except KeyError:
        pass
    r1 = p.add_run(title)
    _set_run_font(r1, size_pt=12.0, bold=False, italic=False)
    r_tab = p.add_run("\t")
    _set_run_font(r_tab, size_pt=12.0, bold=False, italic=False)
    r2 = p.add_run(page_placeholder)
    _set_run_font(r2, size_pt=12.0, bold=False, italic=False)
    return p


# ---------------------------------------------------------------------------
# Cambria Math OMML Equation Builders
# ---------------------------------------------------------------------------
_OMML_NS = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
_CAMBRIA_RPR = '<w:rPr><w:rFonts w:ascii="Cambria Math" w:eastAsia="Cambria Math" w:hAnsi="Cambria Math" w:cs="Cambria Math"/></w:rPr>'
_CTRL_PR = f"<m:ctrlPr>{_CAMBRIA_RPR}</m:ctrlPr>"


def _m_r(txt: str, plain: bool = False) -> str:
    esc = txt.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    mrpr = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ""
    return f'<m:r>{mrpr}{_CAMBRIA_RPR}<m:t xml:space="preserve">{esc}</m:t></m:r>'


def _m_ds(txt: str) -> str:
    esc = txt.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f'<m:r><m:rPr><m:scr m:val="double-struck"/><m:sty m:val="p"/></m:rPr>{_CAMBRIA_RPR}<m:t>{esc}</m:t></m:r>'


def _m_sub(base: str, sub: str) -> str:
    return f"<m:sSub><m:sSubPr>{_CTRL_PR}</m:sSubPr><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>"


def _m_sup(base: str, sup: str) -> str:
    return f"<m:sSup><m:sSupPr>{_CTRL_PR}</m:sSupPr><m:e>{base}</m:e><m:sup>{sup}</m:sup></m:sSup>"


def _m_subsup(base: str, sub: str, sup: str) -> str:
    return f"<m:sSubSup><m:sSubSupPr>{_CTRL_PR}</m:sSubSupPr><m:e>{base}</m:e><m:sub>{sub}</m:sub><m:sup>{sup}</m:sup></m:sSubSup>"


def _m_frac(num: str, den: str) -> str:
    return f"<m:f><m:fPr>{_CTRL_PR}</m:fPr><m:num>{num}</m:num><m:den>{den}</m:den></m:f>"


def _m_delim(inner: str, beg: str = "(", end: str = ")") -> str:
    return f'<m:d><m:dPr><m:begChr m:val="{beg}"/><m:endChr m:val="{end}"/>{_CTRL_PR}</m:dPr><m:e>{inner}</m:e></m:d>'


def _m_nary(op: str, sub: str, sup: str, body: str) -> str:
    sub_xml = f"<m:sub>{sub}</m:sub>" if sub else "<m:sub/>"
    sup_xml = f"<m:sup>{sup}</m:sup>" if sup else "<m:sup/>"
    hide_sup = "<m:supHide m:val=\"1\"/>" if not sup else ""
    return f'<m:nary><m:naryPr><m:chr m:val="{op}"/><m:limLoc m:val="undOvr"/>{hide_sup}{_CTRL_PR}</m:naryPr>{sub_xml}{sup_xml}<m:e>{body}</m:e></m:nary>'


def _m_acc(base: str, acc_char: str = "\u0302") -> str:
    return f'<m:acc><m:accPr><m:chr m:val="{acc_char}"/>{_CTRL_PR}</m:accPr><m:e>{base}</m:e></m:acc>'


def _m_bar(base: str) -> str:
    return f'<m:bar><m:barPr><m:pos m:val="top"/>{_CTRL_PR}</m:barPr><m:e>{base}</m:e></m:bar>'


def _build_omath_para(inner_xml: str):
    return parse_xml(
        f'<m:oMathPara {_OMML_NS}><m:oMathParaPr><m:jc m:val="center"/></m:oMathParaPr>'
        f'<m:oMath>{inner_xml}</m:oMath></m:oMathPara>'
    )


def _replace_equation_table_cell(tbl: Table, row_idx: int, inner_omml_xml: str, eq_label: Optional[str] = None) -> None:
    row = tbl.rows[row_idx]
    p0 = row.cells[0].paragraphs[0]
    for child in list(p0._p):
        if not child.tag.endswith("pPr"):
            p0._p.remove(child)
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0._p.append(_build_omath_para(inner_omml_xml))
    if eq_label is not None and len(row.cells) > 1:
        _set_cell_text(row.cells[1], eq_label, bold=False, size_pt=12.0, align=WD_ALIGN_PARAGRAPH.RIGHT)


def _insert_equation_table_after(
    doc: docx.document.Document,
    anchor_p: Paragraph,
    inner_omml_xml: str,
    eq_label: str,
) -> Table:
    """Create a borderless 2-column centered equation table matching existing report equations."""
    tbl_xml = parse_xml(
        f'<w:tbl {nsdecls("w")}>'
        '  <w:tblPr>'
        '    <w:tblW w:w="0" w:type="auto"/>'
        '    <w:jc w:val="center"/>'
        '    <w:tblLayout w:type="fixed"/>'
        '  </w:tblPr>'
        '  <w:tblGrid><w:gridCol w:w="7767"/><w:gridCol w:w="1020"/></w:tblGrid>'
        '  <w:tr>'
        '    <w:trPr><w:cantSplit/><w:jc w:val="center"/></w:trPr>'
        '    <w:tc><w:tcPr><w:tcW w:w="7767" w:type="dxa"/>'
        '      <w:tcMar><w:top w:w="25" w:type="dxa"/><w:left w:w="20" w:type="dxa"/><w:bottom w:w="25" w:type="dxa"/><w:right w:w="20" w:type="dxa"/></w:tcMar>'
        '      <w:vAlign w:val="center"/></w:tcPr>'
        '      <w:p><w:pPr><w:spacing w:before="40" w:after="80"/><w:jc w:val="center"/></w:pPr></w:p>'
        '    </w:tc>'
        '    <w:tc><w:tcPr><w:tcW w:w="1020" w:type="dxa"/>'
        '      <w:tcMar><w:top w:w="25" w:type="dxa"/><w:left w:w="10" w:type="dxa"/><w:bottom w:w="25" w:type="dxa"/><w:right w:w="0" w:type="dxa"/></w:tcMar>'
        '      <w:vAlign w:val="center"/></w:tcPr>'
        '      <w:p><w:pPr><w:spacing w:before="40" w:after="80"/><w:jc w:val="right"/></w:pPr></w:p>'
        '    </w:tc>'
        '  </w:tr>'
        '</w:tbl>'
    )
    anchor_p._p.addnext(tbl_xml)
    tbl = Table(tbl_xml, anchor_p._parent)
    _replace_equation_table_cell(tbl, 0, inner_omml_xml, eq_label)
    return tbl


def _postprocess_docx_zip(
    docx_path: Path,
    media_replacements: dict,
    remove_wip_header: bool = False,
) -> None:
    """Update PNG media bytes + exact aspect ratios, enable Word updateFields, and optionally strip WIP header."""
    import io
    from lxml import etree as ET
    from PIL import Image

    tmp_path = docx_path.with_suffix(".tmp.docx")
    NS_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    NS_WP = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
    NS_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
    NS_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

    with zipfile.ZipFile(docx_path, "r") as zin:
        # Resolve rIds whose Target matches any replaced media filename
        rels_root = ET.fromstring(zin.read("word/_rels/document.xml.rels"))
        rid_dims = {}
        new_media_bytes = {}
        for media_rel, src_file in media_replacements.items():
            raw = src_file.read_bytes()
            new_media_bytes[f"word/{media_rel}"] = raw
            with Image.open(io.BytesIO(raw)) as im:
                w_px, h_px = im.size
            for el in rels_root:
                if el.attrib.get("Target") == media_rel:
                    rid_dims[el.attrib["Id"]] = (w_px, h_px)

        doc_bytes = zin.read("word/document.xml")
        doc_root = ET.fromstring(doc_bytes)
        if rid_dims:
            for inline in doc_root.iter(f"{{{NS_WP}}}inline"):
                blip = inline.find(f".//{{{NS_A}}}blip")
                if blip is None:
                    continue
                rid = blip.attrib.get(f"{{{NS_R}}}embed")
                if rid not in rid_dims:
                    continue
                w_px, h_px = rid_dims[rid]
                ext = inline.find(f"{{{NS_WP}}}extent")
                if ext is not None and w_px > 0:
                    cx = int(ext.attrib["cx"])
                    cy = int(round(cx * (h_px / w_px)))
                    ext.attrib["cy"] = str(cy)
                    a_ext = inline.find(f".//{{{NS_A}}}ext")
                    if a_ext is not None:
                        a_ext.attrib["cx"] = str(cx)
                        a_ext.attrib["cy"] = str(cy)
        new_doc_bytes = ET.tostring(doc_root, encoding="utf-8", xml_declaration=True, standalone=True)

        # Ensure <w:updateFields w:val="true"/> in word/settings.xml
        settings_bytes = zin.read("word/settings.xml")
        settings_root = ET.fromstring(settings_bytes)
        if settings_root.find(f"{{{NS_W}}}updateFields") is None:
            uf = ET.Element(f"{{{NS_W}}}updateFields")
            uf.attrib[f"{{{NS_W}}}val"] = "true"
            settings_root.insert(0, uf)
        new_settings_bytes = ET.tostring(settings_root, encoding="utf-8", xml_declaration=True, standalone=True)

        with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                if item.filename in new_media_bytes:
                    zout.writestr(item.filename, new_media_bytes[item.filename])
                elif item.filename == "word/document.xml":
                    zout.writestr(item.filename, new_doc_bytes)
                elif item.filename == "word/settings.xml":
                    zout.writestr(item.filename, new_settings_bytes)
                elif remove_wip_header and item.filename.startswith("word/header") and item.filename.endswith(".xml"):
                    h_root = ET.fromstring(zin.read(item.filename))
                    full_hdr = "".join(t.text or "" for t in h_root.iter(f"{{{NS_W}}}t"))
                    if "WIP" in full_hdr or "NOT FINAL" in full_hdr:
                        for p_el in list(h_root.findall(f"{{{NS_W}}}p")):
                            for r_el in list(p_el.findall(f"{{{NS_W}}}r")):
                                p_el.remove(r_el)
                        zout.writestr(item.filename, ET.tostring(h_root, encoding="utf-8", xml_declaration=True, standalone=True))
                    else:
                        zout.writestr(item.filename, zin.read(item.filename))
                else:
                    zout.writestr(item.filename, zin.read(item.filename))

    tmp_path.replace(docx_path)


def build_final_thesis_report(
    input_path: Path,
    output_path: Path,
    remove_wip_header: bool = False,
) -> Path:
    """
    Build the updated graduation thesis DOCX from `20261208 - 0221 - CrossVQAReport.docx`,
    applying all 9 instructor review fixes, synced EvalAI+LOO & Cluster-Level stats,
    200/200 visual error taxonomy + Partner Check Protocol, B6/M1 scoping, and formatting rules.
    """
    doc = docx.Document(str(input_path))
    NS_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

    # ------------------------------------------------------------------
    # 1. Cover Page TABLE 01 (Point #9): Degree level & Execution period
    # ------------------------------------------------------------------
    t_cover2 = _find_table_by_text(doc, "LUẬN ÁN TỐT NGHIỆP")
    for p_el in t_cover2._tbl.findall(f".//{NS_W}p"):
        txt = "".join(t.text or "" for t in p_el.findall(f".//{NS_W}t")).strip()
        if txt == "LUẬN ÁN TỐT NGHIỆP":
            t_nodes = p_el.findall(f".//{NS_W}t")
            t_nodes[0].text = "ĐỒ ÁN TỐT NGHIỆP ĐẠI HỌC"
            for extra in t_nodes[1:]:
                extra.text = ""
    # Fill the empty right-hand cell adjacent to "Thời gian thực hiện đề tài"
    for tr_el in t_cover2._tbl.findall(f".//{NS_W}tr"):
        cells = tr_el.findall(f"./{NS_W}tc")
        if len(cells) == 2:
            left_txt = "".join(t.text or "" for t in cells[0].findall(f".//{NS_W}t")).strip()
            if "Thời gian thực hiện" in left_txt:
                p_right = Paragraph(cells[1].findall(f"./{NS_W}p")[0], t_cover2)
                _replace_paragraph_runs(
                    p_right,
                    [("08/2026 – 12/2026", True, False)],
                    size_pt=12.0,
                    align=WD_ALIGN_PARAGRAPH.LEFT,
                )
    # Apply Times New Roman explicitly across TABLE 01 runs
    for r_el in t_cover2._tbl.findall(f".//{NS_W}r"):
        rPr = r_el.find(f"{NS_W}rPr")
        if rPr is None:
            rPr = OxmlElement("w:rPr")
            r_el.insert(0, rPr)
        rFonts = rPr.find(f"{NS_W}rFonts")
        if rFonts is None:
            rFonts = OxmlElement("w:rFonts")
            rPr.insert(0, rFonts)
        for attr in ("w:ascii", "w:hAnsi", "w:cs"):
            rFonts.set(qn(attr), "Times New Roman")

    # ------------------------------------------------------------------
    # 2. Harmonize "Tôi" -> Group Voice & Insert Work Allocation + Abstracts (Point #9)
    # ------------------------------------------------------------------
    p_camdoan_1 = _find_paragraph_by_prefix(doc, "Tôi xin cam đoan")
    _replace_paragraph_runs(
        p_camdoan_1,
        [
            (
                "Nhóm thực hiện (Trần Duy Tùng – B22DCKH117 và Hoàng Đức Tài – B22DCKH105) xin cam đoan rằng toàn bộ nội dung, số liệu kiểm tra dữ liệu, mã nguồn xử lý, kiến trúc mô hình và các kết quả thực nghiệm được trình bày trong Đồ án tốt nghiệp đại học này là kết quả nghiên cứu và thực hiện trung thực của nhóm dưới sự hướng dẫn khoa học của TS. Đào Thị Thúy Quỳnh. Mọi tài liệu tham khảo, bộ dữ liệu chuẩn nguồn mở (DocVQA, TextVQA), mô hình nền tảng nguồn mở (SmolVLM-500M-Base, Qwen2-VL-2B) và các công trình khoa học kế thừa đều được trích dẫn đầy đủ, trung thực và rõ ràng trong Danh mục tài liệu tham khảo.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )
    p_camdoan_2 = _find_paragraph_by_prefix(doc, "Tôi xin hoàn toàn chịu trách nhiệm")
    _replace_paragraph_runs(
        p_camdoan_2,
        [
            (
                "Chúng em xin hoàn toàn chịu trách nhiệm trước Hội đồng đánh giá Đồ án tốt nghiệp và Học viện Công nghệ Bưu chính Viễn thông về tính trung thực của các kết quả được công bố trong báo cáo này.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )
    p_thanks_1 = _find_paragraph_by_prefix(doc, "Trong suốt quá trình học tập")
    _replace_paragraph_runs(
        p_thanks_1,
        [
            (
                "Trong suốt quá trình học tập tại Học viện Công nghệ Bưu chính Viễn thông (PTIT) và thực hiện đề tài Đồ án tốt nghiệp theo định hướng nghiên cứu, chúng em đã nhận được sự chỉ bảo tận tình, sự hỗ trợ quý báu về chuyên môn cũng như tinh thần từ thầy cô, gia đình và bạn bè.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )
    p_thanks_2 = _find_paragraph_by_prefix(doc, "Trước hết, tôi xin bày tỏ")
    _replace_paragraph_runs(
        p_thanks_2,
        [
            (
                "Trước hết, nhóm thực hiện xin bày tỏ lòng biết ơn sâu sắc tới TS. Đào Thị Thúy Quỳnh đã định hướng đề tài, phản biện nghiêm túc về mặt phương pháp luận khoa học và tạo mọi điều kiện thuận lợi để nhóm hoàn thiện hệ thống chuẩn hóa dữ liệu chống rò rỉ cũng như khung thực nghiệm chuyển giao tri thức liên miền CrossVQA. Chúng em cũng xin chân thành cảm ơn các thầy cô giáo trong Khoa Công nghệ Thông tin, Học viện Công nghệ Bưu chính Viễn thông đã truyền đạt nền tảng kiến thức vững chắc trong suốt những năm đại học.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )
    p_thanks_3 = _find_paragraph_by_prefix(doc, "Cuối cùng, tôi xin gửi lời cảm ơn")
    _replace_paragraph_runs(
        p_thanks_3,
        [
            (
                "Cuối cùng, chúng em xin gửi lời cảm ơn tới gia đình và bạn bè đã luôn động viên, chia sẻ và đồng hành trong suốt quá trình thực hiện đồ án.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    # Insert TÓM TẮT / ABSTRACT & BẢNG PHÂN CHIA CÔNG VIỆC after LỜI CẢM ƠN (right before MỤC LỤC)
    p_h_tomtat = _insert_heading_after(p_thanks_3, "TÓM TẮT ĐỒ ÁN", level=1)
    p_tomtat_vi = _insert_paragraph_after(
        p_h_tomtat,
        [
            (
                "Đồ án nghiên cứu bài toán chuyển giao tri thức liên miền cho mô hình Thị giác – Ngôn ngữ (VLM) từ ảnh tài liệu quét 2D (DocVQA) sang ảnh cảnh tự nhiên 3D (TextVQA) trên nền tảng gọn nhẹ HuggingFaceTB/SmolVLM-500M-Base (thuần 16-bit, không lượng tử hóa 4-bit). Nhóm chuẩn hóa 84 414 mẫu dữ liệu vào lược đồ 15 cột và thiết lập giao thức ALT_THREE_SPLITS triệt tiêu 0% rò rỉ trong phạm vi khóa tài liệu cha (ucsf_document_id — xử lý 523 bridge documents), khóa ảnh (image_id) và tương đồng thị giác pHash + DSU (d_H <= 3). Đánh giá hoàn chỉnh 11 cấu hình trên tập kiểm thử độc lập NEW_test (3 671 DocVQA, 3 980 TextVQA) theo thước đo chuẩn EvalAIAnswerProcessor + 10-way Leave-One-Out và kiểm định hoán vị phân cụm (ucsf_document_id G = 602; image_id G = 2 537) khẳng định sáu kết quả chính: (i) tách biệt miền tiềm ẩn rất mạnh (RKHS MMD = 0.9168, Proxy A-distance = 1.9824, 99.56% độ chính xác tuyến tính — H1); (ii) chuyển giao OOD dương từ B2 (39.77% vs Z0 24.08% TextVQA, p = 0.0002 — H2); (iii) tinh chỉnh tuần tự B4 đạt đỉnh 58.96% TextVQA (+4.28% TG, p = 0.0002) nhưng gây quên miền nguồn FR = +11.65% và bất đối xứng ngược chiều ở B5 (71.36% DocVQA — H3); (iv) bác bỏ Giả thuyết H4 về ưu thế đơn miền trong chế độ ít mẫu 1%–25% (-0.43% đến -2.30%, p = 0.0006 tại 25%), dù B4 giữ Harmonic Mean cao nhờ điểm tựa B2; (v) kiểm toán ngân sách huấn luyện gộp cho thấy B3 (1 epoch, 1 105 bước = 0.5x tiếp xúc/miền) đạt 57.58% HM (-1.84% TextVQA, p = 0.0030), nhưng khi cân bằng đủ 2 epoch (B3_2ep, 2 212 bước = 1.0x tiếp xúc/miền), huấn luyện gộp vươn lên làm cận trên toàn dữ liệu với 64.85% HM (71.73% DocVQA ANLS, 59.18% TextVQA Acc — H5); và (vi) trong nhóm mô hình tuần tự/mô-đun tái sử dụng trọng số B2 đóng băng mà không huấn luyện lại toàn bộ từ đầu, kiến trúc đề xuất M1 (Dual-LoRA + Soft Router với 1:4 Document Anchor replay) đạt Harmonic Mean cao nhất 61.05% (bảo toàn 66.50% DocVQA với FR = +1.19% p = 0.0634 không khác biệt B2, đồng thời đạt 56.43% TextVQA với +1.75% TG p = 0.0096), vượt trội cả B6 Hard Router (57.74% HM, p = 0.0002) lẫn biến thể cắt bỏ M1_hard (59.67% HM, p = 0.0002 trên DocVQA). Nhóm đồng thời hoàn thành gán nhãn trực quan toàn bộ 200/200 mẫu lỗi B4 kèm bộ kiểm tra mù đôi, tích hợp trực tiếp toàn bộ 19 mô hình (kèm B6/M1 Dual-LoRA) vào ứng dụng Gradio/FastAPI DEMO/ và cô lập rõ nguyên mẫu M2/M3/Given-OCR thuộc hướng phát triển tương lai.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=8,
    )
    p_abs_lbl = _insert_paragraph_after(
        p_tomtat_vi,
        [("ABSTRACT", True, False)],
        size_pt=14.0,
        space_before_pt=8,
        space_after_pt=4,
    )
    p_tomtat_en = _insert_paragraph_after(
        p_abs_lbl,
        [
            (
                "This thesis investigates cross-domain knowledge transfer for Vision-Language Models (VLMs) from 2D scanned documents (DocVQA) to 3D natural scene text (TextVQA) on compact pure 16-bit HuggingFaceTB/SmolVLM-500M-Base. We unify 84,414 labeled queries into a 15-column schema and establish ALT_THREE_SPLITS, achieving zero leakage within checked operational bounds across ucsf_document_id (resolving 523 bridge documents), image_id, and 64-bit pHash + DSU visual deduplication (d_H <= 3). Standardized held-out NEW_test evaluation across 11 configurations (3,671 DocVQA; 3,980 TextVQA) using official EvalAIAnswerProcessor + 10-way Leave-One-Out VQA-Accuracy, cluster block-bootstrap 95% CIs, and cluster paired permutation tests (G = 602 documents; G = 2,537 images) yields six findings: (1) strong latent separation (MMD = 0.9168, Proxy A-distance = 1.9824, 99.56% linear probe — H1); (2) partial OOD transfer in B2 (39.77% vs. Z0 24.08% TextVQA, p = 0.0002 — H2); (3) sequential B4 achieves peak continual 58.96% TextVQA (+4.28% TG, p = 0.0002) with FR = +11.65% and strong directional asymmetry against B5 (71.36% DocVQA — H3); (4) refutation of Hypothesis H4 on 1%–25% few-shot TextVQA accuracy (-0.43% to -2.30%, p = 0.0006 at 25%), with Harmonic Mean gains driven solely by B2 retention; (5) resolving the joint training budget confound shows 1-epoch B3 (1,105 steps, 0.5x per-domain exposure) reaches 57.58% HM (-1.84% TextVQA, p = 0.0030), whereas exposure-matched 2-epoch B3_2ep (2,212 steps) establishes the full-data joint upper bound at 64.85% HM (71.73% DocVQA ANLS, 59.18% TextVQA Acc — H5); and (6) among modular continual methods reusing frozen B2 without source-domain replay from scratch, our prioritized M1 (Anchor-Stabilized Dual-LoRA + Soft Router) achieves the highest Harmonic Mean of 61.05% (66.50% DocVQA ANLS, non-significant FR = +1.19% p = 0.0634 vs. B2; 56.43% TextVQA Acc, +1.75% TG p = 0.0096 vs. B1), significantly outperforming Independent Dual-LoRA Hard Router B6 (57.74% HM, p = 0.0002 on both domains) and hard-gated M1_hard (59.67% HM, -3.04% DocVQA p = 0.0002). We also complete 200/200 visual error taxonomy with a double-blind partner review kit, deploy all 19 models (including live Dual-LoRA routing) in DEMO/, and scope M2/M3 and Given-OCR as Future Work prototypes.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=8,
    )

    p_h_work = _insert_heading_after(p_tomtat_en, "BẢNG PHÂN CHIA CÔNG VIỆC", level=1)
    p_work_intro = _insert_paragraph_after(
        p_h_work,
        [
            (
                "Đề tài được thực hiện bởi Nhóm thực hành 10 gồm hai thành viên dưới sự hướng dẫn trực tiếp của TS. Đào Thị Thúy Quỳnh. Phân công nhiệm vụ và tỷ trọng đóng góp thực tế được tổng hợp minh bạch tại Bảng 0.0:",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )
    p_cap_work = _insert_paragraph_after(
        p_work_intro,
        [("Bảng 0.0:", True, False), (" Phân chia công việc và đóng góp của các thành viên (Nhóm 10)", False, False)],
        size_pt=12.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_before_pt=4,
        space_after_pt=4,
    )
    _insert_table_after(
        doc,
        p_cap_work,
        headers=["Thành viên (MSSV)", "Phụ trách kỹ thuật & Thực nghiệm", "Nội dung báo cáo & Sản phẩm", "Đóng góp"],
        rows=[
            [
                "Trần Duy Tùng\n(B22DCKH117)",
                "Thiết kế lược đồ 15 cột & chuẩn hóa Parquet trên HF Hub; phân tích EDA khoảng cách miền 84 414 mẫu; thuật toán chống rò rỉ ALT_THREE_SPLITS & pHash + DSU; thiết kế kiến trúc TRAIN/src (Dual-LoRA, B6 Hard Router, M1 Soft Router + Anchor replay, nguyên mẫu M2/M3) và thực nghiệm GPU Z0, B1–B6 & M1 trên Colab.",
                "Mở đầu, Chương 1, Chương 2, Mục 3.1 & 3.2, Kết luận; quản lý kho mã nguồn GitHub & cấu hình huấn luyện (TRAIN/, DATA_PIPELINE/).",
                "50%",
            ],
            [
                "Hoàng Đức Tài\n(B22DCKH105)",
                "Chuẩn hóa thước đo EvalAI + 10-way LOO & bộ kiểm định thống kê phân cụm (Block Bootstrap & Cluster Permutation); trực quan hóa biểu đồ công bố; hoàn thiện phân tích lỗi 200 mẫu (E1–E7) & quy trình kiểm tra mù đôi; phát triển ứng dụng DEMO/ (Gradio 4 tab, FastAPI 7 endpoint, Docker/pytest).",
                "Tóm tắt (VI/EN), Bảng phân chia công việc, Mục 3.3 Phân tích lỗi, Toàn bộ Chương 4 (DEMO) & chuẩn hóa định dạng, OMML, danh mục báo cáo.",
                "50%",
            ],
        ],
        col_widths_inches=[1.45, 2.35, 1.95, 0.75],
    )

    # ------------------------------------------------------------------
    # 3. TOC, Heading Dots, Terminologies, Lists of Tables/Figures (Point #9)
    # ------------------------------------------------------------------
    # Fix Heading 2 trailing dots across Chapters 3 & 4 (keep bookmark elements inside headings!)
    h2_dot_fixes = [
        ("3.2. Kịch bản thực nghiệm", "3.2 Kịch bản thực nghiệm và kết quả đánh giá định lượng"),
        ("3.3.  Phân tích định tính", "3.3 Phân tích định tính và phân loại lỗi"),
        ("3.4. Tiểu kết chương 3", "3.4 Tiểu kết chương 3"),
        ("4.1. Kiến trúc hệ thống minh họa", "4.1 Kiến trúc hệ thống minh họa hỏi đáp trực quan liên miền"),
        ("4.2. Giao diện tương tác", "4.2 Giao diện tương tác và minh họa kết quả thử nghiệm"),
        ("4.3. Tiểu kết chương 4", "4.3 Tiểu kết chương 4"),
    ]
    for old_pref, new_txt in h2_dot_fixes:
        p_h2 = _find_paragraph_by_prefix(doc, old_pref, start_idx=150)
        _replace_paragraph_preserve_bookmarks(p_h2, [(new_txt, True, False)], size_pt=16.0)

    # Update Heading 3 titles (2.3.1, 3.2.1, 3.2.3.1) removing purity/contamination wording
    p_h_231 = _find_paragraph_by_prefix(doc, "2.3.1 Lựa chọn mô hình nền tảng", start_idx=150)
    _replace_paragraph_preserve_bookmarks(
        p_h_231,
        [("2.3.1 Lựa chọn mô hình nền tảng SmolVLM-500M-Base và đánh giá mức neo Zero-Shot (Z0)", False, True)],
        size_pt=14.0,
    )
    p_h_321 = _find_paragraph_by_prefix(doc, "3.2.1 Kiểm chứng điểm neo Zero-Shot", start_idx=150)
    _replace_paragraph_preserve_bookmarks(
        p_h_321,
        [("3.2.1 Kiểm chứng điểm neo Zero-Shot (Z0) và phân tích tách biệt miền tiềm ẩn", False, True)],
        size_pt=14.0,
    )
    p_h_3231 = _find_paragraph_by_prefix(doc, "3.2.3.1 Tổng hợp kiểm định thống kê", start_idx=150)
    _replace_paragraph_preserve_bookmarks(
        p_h_3231,
        [("3.2.3.1 Kiểm định hoán vị phân cụm, đối chứng B6/M1 và phạm vi nguyên mẫu M2–M3", False, False)],
        size_pt=13.0,
    )
    for r in p_h_3231.runs:
        r.underline = True

    p_h_331 = _find_paragraph_by_prefix(doc, "3.3.1 Phân tích các trường hợp lỗi điển hình", start_idx=150)
    _replace_paragraph_preserve_bookmarks(
        p_h_331,
        [("3.3.1 Phân tích trực quan 200 mẫu lỗi theo khung phân loại 7 lớp (E1–E7)", False, True)],
        size_pt=14.0,
    )

    # Fix static TOC entries & add front-matter entries after LỜI CẢM ƠN (skip Heading 1 at P0004)
    p_toc_thanks = _find_paragraph_by_prefix(doc, "LỜI CẢM ƠN", start_idx=12)
    if p_toc_thanks.style and p_toc_thanks.style.name.startswith("toc"):
        p_toc_tt = _insert_static_toc_entry_after(p_toc_thanks, "TÓM TẮT ĐỒ ÁN / ABSTRACT", "4")
        _insert_static_toc_entry_after(p_toc_tt, "BẢNG PHÂN CHIA CÔNG VIỆC", "5")
    for toc_old, toc_new in [
        ("DANH MỤC THUẬT NGỮ VÀ CHỮ VIẾT TẮT", "DANH MỤC THUẬT NGỮ VÀ KHÁI NIỆM"),
        ("2.3.1 Lựa chọn mô hình nền tảng", "2.3.1 Lựa chọn mô hình nền tảng SmolVLM-500M-Base và đánh giá mức neo Zero-Shot (Z0)"),
        ("2.3.2.1 Cấu trúc Adapter tách biệt", "2.3.2.1 Cấu trúc Dual-LoRA (A_doc, A_scene), Baseline Hard Router B6 và Soft Router M1"),
        ("2.3.2.2 Hàm mục tiêu kết hợp", "2.3.2.2 Hàm mục tiêu định tuyến mềm M1 và hướng phát triển căn chỉnh liên miền (M2 — Future Work)"),
        ("2.3.2.3 Cầu nối miền giả lập", "2.3.2.3 Hướng phát triển cầu nối miền giả lập theo giáo trình (M3 — Future Work)"),
        ("3.2.1 Kiểm chứng điểm neo Zero-Shot", "3.2.1 Kiểm chứng điểm neo Zero-Shot (Z0) và phân tích tách biệt miền tiềm ẩn"),
        ("3.2.3.1 Tổng hợp kiểm định thống kê", "3.2.3.1 Kiểm định hoán vị phân cụm, đối chứng B6/M1 và phạm vi nguyên mẫu M2–M3"),
        ("3.3.1 Phân tích các trường hợp lỗi điển hình", "3.3.1 Phân tích trực quan 200 mẫu lỗi theo khung phân loại 7 lớp (E1–E7)"),
    ]:
        for p in doc.paragraphs[:120]:
            if p.text.strip().startswith(toc_old) and (p.style and p.style.name.startswith("toc")):
                _update_toc_entry_title(p, toc_new)

    # Update TABLE 02 (Bảng 0.1 Terminologies) to add B6, Cluster Permutation, LOO & scope M2/M3
    t_terms = _find_table_by_text(doc, "Dynamic Pointer Network")
    # Update M2/M3 descriptions inside TABLE 02 and append new key rows
    for row in t_terms.rows:
        key_txt = row.cells[0].text.strip()
        if key_txt.startswith("M1 "):
            _set_cell_text(
                row.cells[1],
                "Cấu hình đề xuất ưu tiên: tách hai nhánh LoRA (A_doc kế thừa B2 và đóng băng ở Pha 2; A_scene khởi tạo ấm từ A_doc) kết hợp VisualSoftDomainRouter và 1:4 Document Anchor replay (lambda_gate = 0.05, label smoothing 0.08).",
                bold=False,
                size_pt=12.0,
            )
        elif key_txt.startswith("M2 "):
            _set_cell_text(
                row.cells[1],
                "[Nguyên mẫu mã nguồn đã cài đặt — chưa chạy GPU] Mở rộng M1 bằng ProjectorAlignmentAdapter (rank = 64) và hàm mất mát căn chỉnh liên miền MK-MMD / InfoNCE.",
                bold=False,
                size_pt=12.0,
            )
        elif key_txt.startswith("M3 "):
            _set_cell_text(
                row.cells[1],
                "[Nguyên mẫu mã nguồn đã cài đặt — chưa chạy GPU] Bổ sung pha huấn luyện trung gian CurriculumPseudoDomainTransform giả lập phối cảnh 3D.",
                bold=False,
                size_pt=12.0,
            )
        elif key_txt.startswith("Z0 "):
            _set_cell_text(
                row.cells[1],
                "Mốc đối chứng đánh giá trực tiếp mô hình nền tảng đóng băng chưa qua tinh chỉnh nhằm định lượng dư địa cải thiện thực nghiệm và phân tích domain gap Phase A8/A9.",
                bold=False,
                size_pt=12.0,
            )
    extra_terms = [
        (
            "B6 (Independent Dual-LoRA + Hard Router)",
            "Cấu hình đối chứng định tuyến cứng: kết hợp hai LoRA độc lập B2 (DocVQA) và B1 (TextVQA) qua bộ phân loại ngưỡng 0/1 (router_only, 200 bước) để cô lập giá trị riêng của Soft Router trong M1.",
        ),
        (
            "Cluster Permutation / Block Bootstrap",
            "Kiểm định hoán vị đảo dấu ghép cặp theo cụm và tái lấy mẫu Bootstrap theo khối tài liệu cha (ucsf_document_id, G = 602) hoặc ảnh (image_id, G = 2 537) nhằm kiểm soát tương quan nội cụm.",
        ),
        (
            "LOO (Leave-One-Out VQA Accuracy)",
            "Công thức VQA Accuracy chuẩn EvalAI [1] trên 10 đáp án gán nhãn: chuẩn hóa chuỗi EvalAIAnswerProcessor và lấy trung bình min(c_{-i} / 3, 1) qua cả 10 lượt loại bỏ từng người gán nhãn.",
        ),
    ]
    for term_k, term_v in extra_terms:
        r_new = t_terms.add_row()
        _set_cell_text(r_new.cells[0], term_k, bold=True, size_pt=12.0)
        _set_cell_text(r_new.cells[1], term_v, bold=False, size_pt=12.0)

    # Update DANH MỤC BẢNG BIỂU (List of Tables) cleanly (skip MỤC LỤC entry)
    p_lst_hdr = _find_paragraph_by_prefix(doc, "DANH MỤC BẢNG BIỂU", start_idx=70)
    lst_start = next(i for i, p in enumerate(doc.paragraphs) if p._p is p_lst_hdr._p)
    p_lst_b01 = _find_paragraph_by_prefix(doc, "Bảng 0.1:", start_idx=lst_start)
    p_lst_b01._p.getparent().remove(p_lst_b01._p)
    p_b26_toc = _find_paragraph_by_prefix(doc, "Bảng 2.6:", start_idx=lst_start)
    _replace_paragraph_runs(
        p_b26_toc,
        [("Bảng 2.6:", True, False), (" Đánh giá điểm neo Zero-Shot (Z0) trên NEW_validation và cơ sở lựa chọn SmolVLM-500M-Base", False, False)],
        size_pt=13.0,
        space_after_pt=2,
    )
    p_b31_toc = _find_paragraph_by_prefix(doc, "Bảng 3.1:", start_idx=lst_start)
    _replace_paragraph_runs(
        p_b31_toc,
        [("Bảng 3.1:", True, False), (" Bảng siêu tham số và hồ sơ phần cứng thực thi cho SmolVLM-500M-Base (nhánh three-splits)", False, False)],
        size_pt=13.0,
        space_after_pt=2,
    )
    p_b32_toc = _find_paragraph_by_prefix(doc, "Bảng 3.2:", start_idx=lst_start)
    _replace_paragraph_runs(
        p_b32_toc,
        [("Bảng 3.2:", True, False), (" Đối chiếu công bằng ngân sách huấn luyện và số lượt tiếp xúc dữ liệu giữa các cấu hình (ebs64_v2)", False, False)],
        size_pt=13.0,
        space_after_pt=2,
    )
    p_b33_toc = _find_paragraph_by_prefix(doc, "Bảng 3.3:", start_idx=lst_start)
    _replace_paragraph_runs(
        p_b33_toc,
        [("Bảng 3.3:", True, False), (" Tổng hợp kết quả định lượng Z0, B1–B6, B3_2ep và M1 trên tập phát triển NEW_validation (EvalAI + LOO, Cluster 95% CI, seed = 42)", False, False)],
        size_pt=13.0,
        space_after_pt=2,
    )
    p_b34_toc = _find_paragraph_by_prefix(doc, "Bảng 3.4:", start_idx=lst_start)
    _replace_paragraph_runs(
        p_b34_toc,
        [("Bảng 3.4:", True, False), (" Tổng hợp kết quả đánh giá chính thức trên tập kiểm thử độc lập NEW_test (EvalAI + LOO, Cluster 95% CI, %) — Ghi chú: đơn vị %", False, False)],
        size_pt=13.0,
        space_after_pt=2,
    )
    p_b35_toc = _find_paragraph_by_prefix(doc, "Bảng 3.5:", start_idx=lst_start)
    _replace_paragraph_runs(
        p_b35_toc,
        [("Bảng 3.5:", True, False), (" Thống kê phần cứng, hội tụ loss và chi phí thời gian thực thi của các cấu hình (B1–B6, B3_2ep, M1)", False, False)],
        size_pt=13.0,
        space_after_pt=2,
    )
    p_b36_toc = _find_paragraph_by_prefix(doc, "Bảng 3.6:", start_idx=lst_start)
    _replace_paragraph_runs(
        p_b36_toc,
        [("Bảng 3.6:", True, False), (" Kết quả kiểm định hoán vị ghép cặp theo cụm hai phía (5 000 hoán vị) và thống kê Thắng/Hòa/Thua trên NEW_test", False, False)],
        size_pt=13.0,
        space_after_pt=2,
    )
    p_b37_toc = _find_paragraph_by_prefix(doc, "Bảng 3.7:", start_idx=lst_start)
    _replace_paragraph_runs(
        p_b37_toc,
        [("Bảng 3.7:", True, False), (" Ma trận trạng thái hoàn thiện: Kết quả thực nghiệm hoàn tất (Z0, B1–B6, B3_2ep, M1) và Nguyên mẫu Future Work", False, False)],
        size_pt=13.0,
        space_after_pt=2,
    )
    p_b38_toc = _find_paragraph_by_prefix(doc, "Bảng 3.8:", start_idx=lst_start)
    _replace_paragraph_runs(
        p_b38_toc,
        [("Bảng 3.8:", True, False), (" Ma trận đánh giá hiệu quả học ít mẫu (Few-Shot Learning Curve 1%–100% TextVQA) trên tập NEW_test (EvalAI + LOO, Cluster p)", False, False)],
        size_pt=13.0,
        space_after_pt=2,
    )
    p_b39_toc = _insert_paragraph_after(
        p_b38_toc,
        [("Bảng 3.9:", True, False), (" Phân tích hiệu năng chi tiết theo phân nhóm dữ liệu (Slice Diagnostics) trên tập NEW_test (EvalAI + LOO)", False, False)],
        size_pt=13.0,
        space_after_pt=2,
    )
    _insert_paragraph_after(
        p_b39_toc,
        [("Bảng 3.10:", True, False), (" Phân bố hoàn chỉnh 200/200 mẫu lỗi phân tầng của mô hình B4 theo khung 7 lớp (E1–E7) trên NEW_test (0 mẫu chưa gán)", False, False)],
        size_pt=13.0,
        space_after_pt=2,
    )
    # Restore Bảng 0.0 neatly right under DANH MỤC BẢNG BIỂU (no orphaned Bảng 0.1)
    _insert_paragraph_after(
        p_lst_hdr,
        [("Bảng 0.0:", True, False), (" Phân chia công việc và đóng góp của các thành viên (Nhóm 10)", False, False)],
        size_pt=13.0,
        space_after_pt=2,
    )

    # Sync Hình 3.1, 3.2, 3.5, 3.8, 3.9 in DANH MỤC HÌNH VẼ & body
    p_f31_toc = _find_paragraph_by_prefix(doc, "Hình 3.1:")
    _replace_paragraph_runs(
        p_f31_toc,
        [("Hình 3.1:", True, False), (" Trực quan hóa UMAP 2D biểu diễn đặc trưng thị giác của SmolVLM-500M-Base đóng băng (Z0) trên 1 588 ảnh duy nhất (794 DocVQA vs 794 TextVQA), RKHS MMD = 0.9168, Proxy A-distance = 1.9824.", False, False)],
        size_pt=13.0,
        space_after_pt=2,
    )
    p_f32_toc = _find_paragraph_by_prefix(doc, "Hình 3.2:")
    _replace_paragraph_runs(
        p_f32_toc,
        [("Hình 3.2:", True, False), (" Biểu đồ so sánh hiệu năng DocVQA ANLS, TextVQA VQA-Acc và Harmonic Mean của Z0, B1–B6, B3_2ep và M1 trên tập NEW_test.", False, False)],
        size_pt=13.0,
        space_after_pt=2,
    )
    p_f35_toc = _find_paragraph_by_prefix(doc, "Hình 3.5:")
    _replace_paragraph_runs(
        p_f35_toc,
        [("Hình 3.5:", True, False), (" Động học hội tụ hàm mất mát huấn luyện (training loss) của các cấu hình B1–B6, B3_2ep và M1 trên SmolVLM-500M-Base.", False, False)],
        size_pt=13.0,
        space_after_pt=2,
    )

    p_f38_toc = _find_paragraph_by_prefix(doc, "Hình 3.8:")
    _replace_paragraph_runs(
        p_f38_toc,
        [("Hình 3.8:", True, False), (" Phân bố hoàn chỉnh khung phân loại lỗi 7 lớp (E1–E7) cho 200/200 mẫu lỗi phân tầng của mô hình B4 trên NEW_test.", False, False)],
        size_pt=13.0,
        space_after_pt=2,
    )
    _insert_paragraph_after(
        p_f38_toc,
        [("Hình 3.9:", True, False), (" Minh họa trực quan các trường hợp lỗi điển hình trên tập kiểm thử độc lập NEW_test đại diện cho đầy đủ 7 nhóm nguyên nhân E1–E7 của mô hình B4.", False, False)],
        size_pt=13.0,
        space_after_pt=2,
    )
    p_f41_toc = _find_paragraph_by_prefix(doc, "Hình 4.1:")
    _replace_paragraph_runs(
        p_f41_toc,
        [("Hình 4.1:", True, False), (" Giao diện suy luận đơn mô hình (Tab 1 — Interactive VQA), trạng thái kho Hugging Face Hub và danh sách 5 ảnh truy cập gần nhất trên CrossVQA Demo.", False, False)],
        size_pt=13.0,
        space_after_pt=2,
    )
    p_f42_toc = _find_paragraph_by_prefix(doc, "Hình 4.2:")
    _replace_paragraph_runs(
        p_f42_toc,
        [("Hình 4.2:", True, False), (" Giao diện so sánh đối chứng song song (Tab 2 — Cross-Domain Arena) giữa Z0, B1, B2, B4, B6 và M1 kèm trọng số định tuyến [w_doc/w_scene] trên mẫu textvqa_680.", False, False)],
        size_pt=13.0,
        space_after_pt=2,
    )
    p_f44_toc = _find_paragraph_by_prefix(doc, "Hình 4.4:")
    _replace_paragraph_runs(
        p_f44_toc,
        [("Hình 4.4:", True, False), (" Bảng điều khiển tổng hợp kết quả định lượng NEW_test và thư viện biểu đồ công bố (Tab 4 — Thesis Benchmark Dashboard).", False, False)],
        size_pt=13.0,
        space_after_pt=2,
    )
    p_f45_toc = _find_paragraph_by_prefix(doc, "Hình 4.5:")
    _replace_paragraph_runs(
        p_f45_toc,
        [("Hình 4.5:", True, False), (" Giao diện tài liệu tương tác OpenAPI 3.1 / Swagger UI (/docs) của dịch vụ FastAPI REST API.", False, False)],
        size_pt=13.0,
        space_after_pt=2,
    )

    # ------------------------------------------------------------------
    # 4. MỞ ĐẦU & Chương I (Points #1, #2, #5, #6, #8)
    # ------------------------------------------------------------------
    p_md_3 = _find_paragraph_by_prefix(doc, "Xuất phát từ nhu cầu khoa học")
    _replace_paragraph_runs(
        p_md_3,
        [
            (
                'Xuất phát từ nhu cầu khoa học và thực tiễn đó, đề tài "CrossVQA: Nghiên cứu chuyển giao tri thức liên miền từ ảnh tài liệu sang ảnh cảnh tự nhiên cho mô hình Thị giác – Ngôn ngữ" được lựa chọn nhằm giải quyết có hệ thống ba bài toán liên hoàn: (i) định lượng khoảng cách miền đa chiều giữa DocVQA và TextVQA trên cả tầng dữ liệu và không gian tiềm ẩn, (ii) chuẩn hóa hợp đồng dữ liệu và triệt tiêu rò rỉ dữ liệu liên tập trong phạm vi các khóa định danh và tương đồng thị giác, và (iii) thiết kế khung chuyển giao tri thức hiệu quả tham số (PEFT) trên mô hình nền tảng gọn nhẹ SmolVLM-500M-Base, ưu tiên cơ chế Dual-LoRA + Soft Router (M1) đối chứng cùng Independent Dual-LoRA + Hard Router (B6) trên hạ tầng GPU học thuật phổ thông.',
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_md_ov = _find_paragraph_by_prefix(doc, "Bên cạnh thách thức mô hình hóa")
    _replace_paragraph_rich(
        p_md_ov,
        [
            ("Bên cạnh thách thức mô hình hóa, các nghiên cứu về khủng hoảng tái lập khoa học ", False, False),
            ("HL", "[25]"),
            (", rủi ro rò rỉ tiền huấn luyện đa phương thức ", False, False),
            ("HL", "[27]"),
            (" và thiên lệch phân tách VQA ", False, False),
            ("HL", "[24]"),
            (" cảnh báo hai lỗ hổng phương pháp luận nghiêm trọng. Thứ nhất, chia tập ngẫu nhiên cấp dòng hay kế thừa ranh giới phân tách cũ dễ gây rò rỉ tài liệu đa trang — thực tế kiểm tra dữ liệu trên DocVQA gốc trong đồ án đã phát hiện 523 bridge documents (13 798 câu hỏi, 9.20% tổng số tài liệu) vắt ngang giữa train và validation chính thức, cùng 85 cặp nhóm ảnh gần trùng lặp thị giác (ngưỡng ", False, False),
            ("OMML", _m_sub(_m_r("d"), _m_r("H", plain=True)) + _m_r("≤3", plain=True)),
            ("). Thứ hai, khi đánh giá Zero-Shot (Z0) định hướng ban đầu, Qwen2-VL-2B đã đạt ngay 0.9458 DocVQA ANLS và 0.8153 TextVQA VQA-Acc — phản ánh hiện tượng bão hòa biên độ trần benchmark (benchmark ceiling saturation) làm thu hẹp dư địa đo lường cải thiện từ fine-tuning, chứ không dùng điểm Z0 để khẳng định tuyệt đối việc có hay không dữ liệu trong kho tiền huấn luyện ẩn. Do đó, nhóm xây dựng phân tách 3 tập độc lập chống rò rỉ (ALT_THREE_SPLITS) kết hợp chọn mô hình gọn nhẹ có dư địa thực nghiệm Zero-Shot lớn là SmolVLM-500M-Base làm nền tảng đánh giá chuyển giao trung thực.", False, False),
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_h5_intro = _find_paragraph_by_prefix(doc, "Giả thuyết H5 —")
    _replace_paragraph_rich(
        p_h5_intro,
        [
            ("Giả thuyết H5 — Giảm thiểu quên tri thức tuần tự và đánh đổi chuyển giao âm ở huấn luyện gộp (Mitigating Sequential Forgetting via Joint Interleaved LoRA and Negative-Transfer Trade-off, ánh xạ RQ3): ", False, False),
            ("Huấn luyện gộp xen kẽ đa miền bằng một LoRA chung (B3) giúp giảm tốc độ quên miền nguồn so với tinh chỉnh tuần tự (FR của B3 nhỏ hơn FR của B4), nhưng làm bộc lộ sự đánh đổi chuyển giao âm (negative transfer) khiến cả hai miền đều thấp hơn mô hình chuyên biệt đơn miền (B1 và B2), qua đó tạo động lực đối chứng baseline B6 (Hard Router) và kiến trúc ưu tiên M1 (Soft Router). Tiêu chí bác bỏ: FR của B3 ", False, False),
            ("OMML", _m_r("≥", plain=True)),
            (" FR của B4, hoặc B3 vượt đồng thời cả B1 và B2 mà không xuất hiện suy giảm do xung đột miền.", False, False),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    p_rq3 = _find_paragraph_by_prefix(doc, "RQ3 (Cơ chế chuyển giao tri thức")
    _replace_paragraph_runs(
        p_rq3,
        [
            (
                "RQ3 (Cơ chế chuyển giao tri thức và chống quên tri thức): Trên mô hình nền tảng gọn nhẹ SmolVLM-500M-Base có dư địa cải thiện Zero-Shot rộng, các chiến lược tinh chỉnh cơ sở (B1–B5) thể hiện Transfer Gain, negative transfer, tốc độ quên (Forgetting Rate) và bất đối xứng chiều chuyển giao ra sao, và kiến trúc Dual-LoRA kết hợp Soft Router (M1) so với Hard Router độc lập (B6) khắc phục sự đánh đổi này như thế nào?",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    p_scope_3 = _find_paragraph_by_prefix(doc, "Phạm vi mô hình và hạ tầng:")
    _replace_paragraph_runs(
        p_scope_3,
        [
            (
                "Phạm vi mô hình và hạ tầng: Tập trung huấn luyện và đánh giá độc quyền trên mô hình nền tảng gọn nhẹ HuggingFaceTB/SmolVLM-500M-Base (~500M tham số, thuần 16-bit bf16/fp16, không lượng tử hóa 4-bit), có đối chứng điểm neo Zero-Shot (Z0) với Qwen/Qwen2-VL-2B trên NEW_validation nhằm lựa chọn mô hình có dư địa thực nghiệm chưa bão hòa (không suy luận độ sạch kho tiền huấn luyện từ điểm Z0). Nhóm hoàn tất thực nghiệm cho toàn bộ 11 cấu hình (Z0, B1–B5, B3_2ep, B6/B6_soft, M1/M1_hard) và chuỗi ít mẫu B1/B4 (1%–25%) trên hạ tầng GPU Google Colab (T4 16 GB, L4 24 GB; effective_batch_size = 64); trong khi M2, M3 và Given-OCR giữ vai trò nguyên mẫu mã nguồn Future Work đã kiểm thử đơn vị (chưa mở rộng chạy GPU đồng thời).",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    p_method_2 = _find_paragraph_by_prefix(doc, "Phân tích khám phá dữ liệu (EDA)")
    _replace_paragraph_rich(
        p_method_2,
        [
            ("Phân tích khám phá dữ liệu (EDA) và kiểm định thống kê: Sử dụng Polars, PyArrow, phân kỳ Jensen–Shannon, biên độ sai số MoE 95%, khoảng tin cậy Bootstrap phân cụm theo tài liệu/ảnh (", False, False),
            ("OMML", _m_r("B=2 000", plain=True)),
            (" khối cụm) và kiểm định hoán vị đảo dấu ghép cặp theo cụm (", False, False),
            ("OMML", _m_r("P=5 000", plain=True)),
            (" lần hoán vị) trong EVALUATION/ALT_THREE_SPLITS/.", False, False),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    p_method_3 = _find_paragraph_by_prefix(doc, "Kỹ thuật dữ liệu và thiết kế thực nghiệm")
    _replace_paragraph_runs(
        p_method_3,
        [
            (
                "Kỹ thuật dữ liệu và thiết kế thực nghiệm đối chứng: Chuẩn hóa dữ liệu thành lược đồ 15 cột với lưu trữ không tổn hao trên Hugging Face Hub; triển khai bộ lọc tương đồng thị giác pHash 64-bit + DSU; xây dựng thư viện TRAIN/src/ và phân tách minh bạch hai nhóm: (i) Nhóm đã hoàn tất đánh giá định lượng trên GPU và tích hợp vào DEMO/ (Z0, B1–B5, B3_2ep 2 epoch, chuỗi học ít mẫu B1/B4 1%–25%, baseline định tuyến cứng B6/B6_soft, kiến trúc đề xuất M1/M1_hard, và phân tích lỗi 200/200 mẫu), và (ii) Nhóm nguyên mẫu mã nguồn Future Work đã cài đặt & kiểm thử đơn vị trên CPU gồm M2 (+ Projector Alignment MK-MMD), M3 (+ Curriculum Pseudo-Domain Bridge) và Given-OCR / InfoNCE.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    p_ch2_sum = _find_paragraph_by_prefix(doc, "Chương 2 — Chuẩn hóa dữ liệu")
    _replace_paragraph_runs(
        p_ch2_sum,
        [
            (
                "Chương 2 — Chuẩn hóa dữ liệu chống rò rỉ và thiết kế kiến trúc CrossVQA: Quy trình thu thập, hợp nhất lược đồ 15 cột, chuẩn hóa OCR bounding box [0, 1 000], sharding Parquet bảo toàn chất lượng ảnh; kiểm tra tính bội quan hệ, cơ sở toán học phân tách 3 tập chống rò rỉ và xử lý 523 bridge documents; phương pháp pHash + DSU nhận diện nhanh ảnh tương tự; lựa chọn SmolVLM-500M-Base qua phân tích dư địa Z0; thiết kế Dual-LoRA + Soft Router (M1), baseline B6 (Hard Router) và phạm vi nguyên mẫu M2–M3 trong TRAIN/src.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=4,
    )
    p_ch3_sum = _find_paragraph_by_prefix(doc, "Chương 3 — Thực nghiệm và đánh giá")
    _replace_paragraph_runs(
        p_ch3_sum,
        [
            (
                "Chương 3 — Thực nghiệm và đánh giá kết quả: Thiết lập môi trường GPU, kiểm toán công bằng ngân sách huấn luyện (đối chiếu cả B3 1 epoch lẫn B3_2ep 2 epoch với B4/B5), đánh giá Z0 trên SmolVLM-500M-Base, toàn bộ 11 cấu hình thực nghiệm (Z0, B1–B6, B3_2ep, B6_soft, M1, M1_hard) trên NEW_validation và NEW_test theo chuẩn EvalAI + 10-way LOO kèm Bootstrap & kiểm định hoán vị theo cụm (ucsf_document_id, image_id), bác bỏ Giả thuyết H4 trên ít mẫu TextVQA (1%–25%), hoàn tất gán nhãn trực quan 200/200 mẫu lỗi (E1–E7) kèm bộ kiểm tra mù đôi cho thành viên, và tách bạch phạm vi nguyên mẫu Future Work M2–M3.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    # Chapter I: Official VQA Accuracy EvalAI + 10-way LOO Eq. (1.1) (Point #6)
    p_vqa_desc = _find_paragraph_by_prefix(doc, "Với mỗi câu hỏi có 10 câu trả lời tham chiếu")
    _replace_paragraph_rich(
        p_vqa_desc,
        [
            ("Với mỗi câu hỏi TextVQA có đủ 10 câu trả lời tham chiếu từ 10 người gán nhãn độc lập ", False, False),
            ("OMML", _m_r("Y={") + _m_sub(_m_r("y"), _m_r("1", plain=True)) + _m_r(",…,", plain=True) + _m_sub(_m_r("y"), _m_r("10", plain=True)) + _m_r("}")),
            (", thước đo chính thức áp dụng bộ chuẩn hóa EvalAIAnswerProcessor ", False, False),
            ("HL", "[1]"),
            (" cài đặt tại hàm normalize_vqa_answer trong TRAIN/src/metrics.py (chuyển chữ thường, bỏ dấu câu trừ dấu phẩy phân tách hàng nghìn, bỏ dấu chấm cuối từ giữ nguyên số thập phân, ánh xạ từ số zero–ten sang 0–10, chuẩn hóa rút gọn tiếng Anh và lược bỏ mạo từ a/an/the) kết hợp công thức đồng thuận 10-way Leave-One-Out (LOO) cho dự đoán ", False, False),
            ("OMML", _m_acc(_m_r("y"))),
            (":", False, False),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )
    t_eq11 = _find_table_by_text(doc, "(1.1)")
    # Build OMML for VQA_Acc_LOO(\hat{y}, Y) = 1/10 * sum_{i=1}^{10} min(1/3 * sum_{j != i} I[norm(\hat{y}) = norm(y_j)], 1)
    eq11_omml = (
        _m_sub(_m_r("VQA_Acc", plain=True), _m_r("LOO", plain=True))
        + _m_r("(", plain=True)
        + _m_acc(_m_r("y"))
        + _m_r(",", plain=True)
        + _m_r("Y")
        + _m_r(")=", plain=True)
        + _m_frac(_m_r("1", plain=True), _m_r("10", plain=True))
        + _m_nary(
            "\u2211",
            _m_r("i") + _m_r("=1", plain=True),
            _m_r("10", plain=True),
            _m_r("min", plain=True)
            + _m_delim(
                _m_frac(_m_r("1", plain=True), _m_r("3", plain=True))
                + _m_nary(
                    "\u2211",
                    _m_r("j") + _m_r("≠", plain=True) + _m_r("i"),
                    "",
                    _m_ds("I")
                    + _m_delim(
                        _m_r("norm", plain=True)
                        + _m_delim(_m_acc(_m_r("y")))
                        + _m_r("=", plain=True)
                        + _m_r("norm", plain=True)
                        + _m_delim(_m_sub(_m_r("y"), _m_r("j"))),
                        "[",
                        "]",
                    ),
                )
                + _m_r(",1", plain=True)
            ),
        )
    )
    _replace_equation_table_cell(t_eq11, 0, eq11_omml, "(1.1)")

    p_vqa_note = _find_paragraph_by_prefix(doc, "Dự đoán đạt điểm tuyệt đối 1.0")
    _replace_paragraph_runs(
        p_vqa_note,
        [
            (
                "Nhờ phép tính trung bình Leave-One-Out qua cả 10 tập con 9 người gán nhãn, một dự đoán chỉ đạt điểm tối đa 1.0 khi khớp với ít nhất 4/10 người gán nhãn (để khi loại 1 người vẫn còn >= 3/9); khớp 3/10 đạt 0.90; khớp 2/10 đạt 0.60 và khớp 1/10 đạt 0.30. Trong trường hợp chỉ có 1–3 nhãn tham chiếu (ví dụ giao diện DEMO tương tác), hàm compute_vqa_accuracy tự động chuyển về min(count / 3, 1.0).",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_qwen_123 = _find_paragraph_by_prefix(doc, "Đối chiếu với kiến trúc phân giải động Qwen2-VL")
    _replace_paragraph_rich(
        p_qwen_123,
        [
            ("Đối chiếu với kiến trúc phân giải động Qwen2-VL (Qwen/Qwen2-VL-2B) ", False, False),
            ("HL", "[20]"),
            (": Kế thừa NaViT ", False, False),
            ("HL", "[17]"),
            (", Qwen2-VL-2B dùng cơ chế Naive Dynamic Resolution (patch_size = 14, gộp ", False, False),
            ("OMML", _m_r("2×2", plain=True)),
            (" cho stride = 28 px) và mã hóa vị trí M-RoPE kết hợp LLM Qwen2 28 lớp (hidden = 1 536). Tuy có năng lực rất mạnh, khảo sát Zero-Shot (Z0) sơ bộ ở Chương 2 cho thấy Qwen2-VL-2B đã đạt sẵn 0.9458 DocVQA ANLS và 0.8153 TextVQA VQA-Acc — rơi vào trạng thái bão hòa biên độ trần benchmark (ceiling saturation) nên còn quá ít dư địa để tách bạch hiệu quả cải thiện của các chiến lược tinh chỉnh. Do đó, đồ án chọn độc quyền SmolVLM-500M-Base làm mô hình thí nghiệm trung tâm.", False, False),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    t_b11 = _find_table_by_text(doc, "Compact Tiling VLM")
    _set_cell_text(
        t_b11.rows[3].cells[4],
        "Lựa chọn chính: Điểm khởi đầu Z0 chưa bão hòa dư địa lớn (0.68% Doc / 23.70% Text trên NEW_val), thuần 16-bit không cần 4-bit, chi phí GPU tối ưu.",
        bold=False,
        size_pt=12.0,
    )
    _set_cell_text(
        t_b11.rows[4].cells[4],
        "Loại khỏi huấn luyện chính: Đã chạm trần hiệu năng sẵn ở Z0 (0.9458 DocVQA ANLS trên NEW_val), hạn chế khả năng phân giải độ lợi chuyển giao (không dùng Z0 để suy diễn dữ liệu tiền huấn luyện).",
        bold=False,
        size_pt=12.0,
    )

    # ------------------------------------------------------------------
    # 5. Chương II (Points #1, #2, #5, #8)
    # ------------------------------------------------------------------
    p_231_1 = _find_paragraph_by_prefix(doc, "Một nguyên tắc phương pháp luận")
    _replace_paragraph_rich(
        p_231_1,
        [
            ("Một điều kiện phương pháp luận quan trọng trong nghiên cứu thích nghi miền là mô hình nền tảng đóng băng cần còn dư địa cải thiện thực nghiệm đủ rộng để phân biệt rạch ròi tác động của các chiến lược huấn luyện (B1–B5, B6, M1) mà không bị hiệu ứng trần (ceiling effect). Theo lưu ý về đánh giá dữ liệu đa phương thức của Song et al. ", False, False),
            ("HL", "[27]"),
            (" và Zhang et al. [26], đồ án tiến hành đo đạc điểm neo Zero-Shot (Z0) của HuggingFaceTB/SmolVLM-500M-Base và đối chiếu với Qwen/Qwen2-VL-2B trên phân vùng phát triển NEW_validation của nhánh three-splits (Bảng 2.6). Lưu ý rằng điểm số Z0 phản ánh năng lực khởi đầu và mức độ thích nghi định dạng câu trả lời ngắn của mô hình tiền huấn luyện trên benchmark, hoàn toàn không dùng để kết luận mức độ sạch hay rò rỉ dữ liệu tiền huấn luyện ẩn.", False, False),
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_b26_cap = _find_paragraph_by_prefix(doc, "Bảng 2.6:", start_idx=150)
    _replace_paragraph_runs(
        p_b26_cap,
        [("Bảng 2.6:", True, False), (" Đánh giá điểm neo Zero-Shot (Z0) trên NEW_validation và cơ sở lựa chọn SmolVLM-500M-Base", False, False)],
        size_pt=12.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after_pt=4,
    )
    t_b26 = _find_table_by_text(doc, "Qwen/Qwen2-VL-2B")
    _populate_table(
        t_b26,
        headers=["Mô hình (Zero-Shot Z0, NEW_val)", "Doc ANLS", "Text Acc", "HM", "RKHS MMD", "Proxy A-dist", "Kết luận lựa chọn thí nghiệm"],
        rows=[
            [
                "Qwen/Qwen2-VL-2B\n(tham chiếu ban đầu)",
                "0.9458",
                "0.8153*",
                "0.8757",
                "0.8099",
                "2.0000",
                "Không chọn cho huấn luyện chính: Hiệu năng Z0 đã tiệm cận trần benchmark (0.9458), thu hẹp mạnh dư địa so sánh các phương pháp chuyển giao.",
            ],
            [
                "HuggingFaceTB/SmolVLM-500M-Base\n(EvalAI + 10-way LOO)",
                "0.0068",
                "0.2370",
                "0.0132",
                "0.9168",
                "1.9824",
                "Chọn làm xương sống chính thức: Dư địa cải thiện Z0 rộng mở, tách biệt miền 99.56% rõ nét, vận hành thuần 16-bit ổn định trên T4/L4.",
            ],
        ],
        col_widths_inches=[1.5, 0.72, 0.72, 0.65, 0.78, 0.80, 1.33],
    )

    p_231_2 = _find_paragraph_by_prefix(doc, "Như trình bày ở Bảng 2.6")
    _replace_paragraph_runs(
        p_231_2,
        [
            (
                "Như trình bày ở Bảng 2.6, Qwen/Qwen2-VL-2B đã đạt sẵn 0.9458 DocVQA ANLS ngay ở trạng thái Zero-Shot (sử dụng hàm tính VQA ban đầu), để lại biên độ cải thiện quá hẹp cho phân tích chuyển giao. Ngược lại, HuggingFaceTB/SmolVLM-500M-Base (SigLIP ViT 12 lớp 768-d + Pixel Shuffle connector + Llama/SmolLM2 32 lớp 960-d GQA) khởi đầu tại 0.0068 DocVQA ANLS và 0.2370 TextVQA Official Acc (EvalAI + 10-way LOO trên NEW_validation), mở ra không gian thực nghiệm rộng để quan sát cả chuyển giao dương, quên tri thức và tác động của kiến trúc Dual-LoRA, đồng thời gọn nhẹ (~1.0 GB ở BF16/FP16) giúp loại trừ hoàn toàn nhiễu lượng tử hóa 4-bit. Quy trình chạy chuẩn hóa mới nhất của Phase Z0 (TRAIN/ALT_THREE_SPLITS/notebooks/00_Z0_ZeroShot_and_DomainGap.ipynb) được khóa chặt chỉ đánh giá duy nhất mô hình SmolVLM-500M-Base trên đúng tập NEW_validation (*mốc Qwen2-VL-2B ghi nhận theo chuẩn metric cũ tại pha sàng lọc sơ bộ trước chuẩn hóa LOO).",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_232_intro = _find_paragraph_by_prefix(doc, "Nhằm giải quyết đồng thời hai thách thức phát sinh")
    _replace_paragraph_runs(
        p_232_intro,
        [
            (
                "Nhằm giải quyết trực tiếp bài toán đánh đổi giữa Transfer Gain và Catastrophic Forgetting đã quan sát ở nhóm B1–B5, trọng tâm cải tiến kiến trúc trong báo cáo được tập trung vào mô hình ưu tiên M1 (Dual-LoRA + Soft Router) đối chứng chặt chẽ với baseline mới bổ sung B6 (Independent Dual-LoRA + Hard Router). Hai cơ chế mở rộng bậc cao M2 (Projector Alignment) và M3 (Curriculum Pseudo-Domain) đã được hoàn thiện mã nguồn và kiểm thử đơn vị trong TRAIN/src/ nhưng tạm dừng mở rộng đồng thời trên GPU để dồn ngân sách kiểm chứng dứt điểm giả thuyết định tuyến mềm trên M1 vs. B6.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_2321_h = _find_paragraph_by_prefix(doc, "2.3.2.1 Cấu trúc Adapter tách biệt", start_idx=150)
    _replace_paragraph_preserve_bookmarks(
        p_2321_h,
        [("2.3.2.1 Cấu trúc Dual-LoRA (A_doc, A_scene), Baseline Hard Router B6 và Soft Router M1", False, False)],
        size_pt=13.0,
    )
    for r in p_2321_h.runs:
        r.underline = True

    p_2321_body2 = _find_paragraph_by_prefix(doc, "Để sinh cặp trọng số điều hướng theo từng mẫu")
    _replace_paragraph_rich(
        p_2321_body2,
        [
            ("Để điều phối hai nhánh LoRA theo từng mẫu đầu vào ", False, False),
            ("OMML", _m_delim(_m_sub(_m_r("w"), _m_r("doc", plain=True)) + _m_r(",", plain=True) + _m_sub(_m_r("w"), _m_r("scene", plain=True)), "[", "]")),
            (" mà không chạm vào đồ thị trọng số gốc, một forward hook được gắn tại đầu ra model.connector kèm hàm _extract_idefics3_tile_counts trích xuất vector đặc trưng thị giác trung bình ", False, False),
            ("OMML", _m_sub(_m_r("h"), _m_r("vis", plain=True)) + _m_r("∈", plain=True) + _m_sup(_m_ds("R"), _m_r("960", plain=True))),
            (" đi qua VisualSoftDomainRouter (LayerNorm(960) -> Linear(960, 256) -> GELU -> Dropout(0.1) -> Linear(256, 2)) chuẩn hóa bằng ", False, False),
            ("OMML", _m_r("Softmax", plain=True) + _m_delim(_m_r("z/") + _m_r("τ")) + _m_r(" (") + _m_r("τ=1.0", plain=True) + _m_r(")")),
            (" cho logits miền ", False, False),
            ("OMML", _m_r("z=[") + _m_sub(_m_r("z"), _m_r("doc", plain=True)) + _m_r(",", plain=True) + _m_sub(_m_r("z"), _m_r("scene", plain=True)) + _m_r("]")),
            (". Từ đây hình thành hai cơ chế đối chứng trực tiếp:", False, False),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )
    # Insert Hard Router B6 equation Eq (2.18) and Soft Router M1 stabilization details right after p_2321_body2
    eq218_b6_omml = (
        _m_sub(_m_r("h"), _m_r("B6", plain=True))
        + _m_delim(_m_r("x"))
        + _m_r("=", plain=True)
        + _m_sub(_m_r("W"), _m_r("0", plain=True))
        + _m_r("x+", plain=True)
        + _m_sub(_m_r("g"), _m_r("hard", plain=True))
        + _m_delim(_m_r("x"))
        + _m_r("Δ", plain=True)
        + _m_subsup(_m_r("W"), _m_r("doc", plain=True), _m_r("B2", plain=True))
        + _m_delim(_m_r("x"))
        + _m_r("+", plain=True)
        + _m_delim(_m_r("1-", plain=True) + _m_sub(_m_r("g"), _m_r("hard", plain=True)) + _m_delim(_m_r("x")))
        + _m_r("Δ", plain=True)
        + _m_subsup(_m_r("W"), _m_r("scene", plain=True), _m_r("B1", plain=True))
        + _m_delim(_m_r("x"))
        + _m_r(",   ", plain=True)
        + _m_sub(_m_r("g"), _m_r("hard", plain=True))
        + _m_delim(_m_r("x"))
        + _m_r("=", plain=True)
        + _m_ds("I")
        + _m_delim(_m_sub(_m_r("z"), _m_r("doc", plain=True)) + _m_r("≥", plain=True) + _m_sub(_m_r("z"), _m_r("scene", plain=True)), "[", "]")
    )
    t_eq218_b6 = _insert_equation_table_after(doc, p_2321_body2, eq218_b6_omml, "(2.18)")
    p_b6_m1_after = _insert_paragraph_after(
        Paragraph(t_eq218_b6._tbl, p_2321_body2._parent),  # temporary fallback below using body XML
        [],
    )
    # Wait: Table._tbl has .addnext cleanly; let's remove dummy p_b6_m1_after and insert cleanly via XML addnext!
    p_b6_m1_after._p.getparent().remove(p_b6_m1_after._p)
    p_b6_txt_el = OxmlElement("w:p")
    t_eq218_b6._tbl.addnext(p_b6_txt_el)
    p_b6_txt = Paragraph(p_b6_txt_el, p_2321_body2._parent)
    _replace_paragraph_runs(
        p_b6_txt,
        [
            ("Baseline B6 (Independent Dual-LoRA + Hard Router): ", True, False),
            (
                "Nạp trực tiếp hai nhánh LoRA đơn miền đã tối ưu độc lập là B2 (từ gamusa/crossvqa-checkpoints) vào A_doc và B1 vào A_scene qua hàm load_peft_into_branch, khóa cứng cả hai nhánh LoRA và chỉ huấn luyện đầu định tuyến (train_router_only = true, max_steps = 200) bằng chế độ routing_mode = 'hard' (công thức 2.18). Thiết kế B6 giúp cô lập câu hỏi cốt lõi: liệu ghép cứng hai adapter chuyên biệt có đủ giải quyết bài toán liên miền hay sẽ tự đánh mất khoản +4.28% Transfer Gain từ DocVQA sang TextVQA?",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_before_pt=4,
        space_after_pt=4,
    )
    p_m1_txt = _insert_paragraph_after(
        p_b6_txt,
        [
            ("Kiến trúc ưu tiên M1 (Anchor-Stabilized Dual-LoRA + Soft Router): ", True, False),
            (
                "Khắc phục hai bẫy kỹ thuật lớn trước khi đưa lên GPU Colab: (i) Thay vì huấn luyện lại A_doc thiếu ngân sách (1 epoch), M1 kế thừa trực tiếp trọng số tốt nhất B2_source_only/best (2 epoch DocVQA) vào A_doc rồi đóng băng hoàn toàn ở Pha 2, đồng thời khởi tạo ấm A_scene từ A_doc (warm_start_scene_from_doc = true) để truyền thừa tri thức đọc hiểu văn bản; và (ii) Trên thực tế hai miền có độ tách biệt tuyến tính lên tới 99.56% trong không gian đặc trưng đóng băng, nếu dùng Cross-Entropy không làm mịn ở tỷ trọng cao (lambda_gate = 0.1), bộ định tuyến sẽ bão hòa tức thì về [1, 0] / [0, 1] và đẩy M1 suy biến thành Hard Router giống B6. Do đó M1 sử dụng AnchorInterleavedDomainDataset pha trộn 1:4 Doc-Anchor replay (doc_anchor_ratio = 0.25, chỉ cập nhật khi có mẫu scene), kết hợp hệ số phạt nhỏ lambda_gate = 0.05, label smoothing epsilon = 0.08 và trọng số lớp [2.0, 0.5] nhằm duy trì phối trộn mềm có kiểm soát trong suốt Pha 2.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    # Update Eq (2.18) -> (2.19) for M1 Soft Router Loss & scope M2/M3 as prototypes
    p_2322_h = _find_paragraph_by_prefix(doc, "2.3.2.2 Hàm mục tiêu kết hợp", start_idx=150)
    _replace_paragraph_preserve_bookmarks(
        p_2322_h,
        [("2.3.2.2 Hàm mục tiêu định tuyến mềm M1 và hướng phát triển căn chỉnh liên miền (M2 — Future Work)", False, False)],
        size_pt=13.0,
    )
    for r in p_2322_h.runs:
        r.underline = True

    p_2322_1 = _find_paragraph_by_prefix(doc, "Trong cấu hình M2, một thách thức tinh tế")
    _replace_paragraph_rich(
        p_2322_1,
        [
            ("Hàm mục tiêu huấn luyện Pha 2 của cấu hình trọng tâm M1 kết hợp mất mát sinh tự hồi quy ", False, False),
            ("OMML", _m_sub(_m_r("L"), _m_r("gen", plain=True))),
            (" trên chuỗi đáp án và mất mát định tuyến làm mịn nhãn ", False, False),
            ("OMML", _m_subsup(_m_r("L"), _m_r("CE", plain=True), _m_r("(ε)", plain=True))),
            (" (với ", False, False),
            ("OMML", _m_r("ε=0.08", plain=True)),
            (", ", False, False),
            ("OMML", _m_sub(_m_r("λ"), _m_r("gate", plain=True)) + _m_r("=0.05", plain=True)),
            (", không kích hoạt thành phần căn chỉnh ở M1):", False, False),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )
    t_eq219 = _find_table_by_text(doc, "(2.18)")
    eq219_omml = (
        _m_sub(_m_r("L"), _m_r("M1", plain=True))
        + _m_r("=", plain=True)
        + _m_sub(_m_r("L"), _m_r("gen", plain=True))
        + _m_r("+", plain=True)
        + _m_sub(_m_r("λ"), _m_r("gate", plain=True))
        + _m_subsup(_m_r("L"), _m_r("CE", plain=True), _m_r("(ε)", plain=True))
        + _m_delim(_m_sub(_m_r("w"), _m_r("doc", plain=True)) + _m_r(",", plain=True) + _m_sub(_m_r("w"), _m_r("scene", plain=True)) + _m_r(";", plain=True) + _m_r("d"))
    )
    _replace_equation_table_cell(t_eq219, 0, eq219_omml, "(2.19)")

    p_2322_2 = _find_paragraph_by_prefix(doc, "Trong đó Lgen") if False else _find_paragraph_by_prefix(doc, "Trong đó ")
    # Locate exact paragraph starting with "Trong đó" right after TABLE 34 (check content "hàm mất mát căn chỉnh"):
    p_2322_2 = None
    for p in doc.paragraphs:
        if p.text.strip().startswith("Trong đó") and "FeatureQueue" in p.text:
            p_2322_2 = p
            break
    if p_2322_2 is not None:
        _replace_paragraph_runs(
            p_2322_2,
            [
                (
                    "Đối với nguyên mẫu mở rộng M2 (đã cài đặt trong TRAIN/src/losses.py và adapters.py nhưng chưa đưa vào chạy GPU đồng thời), hàm mục tiêu (2.19) được bổ sung thêm thành phần + lambda_align * L_align thông qua ProjectorAlignmentAdapter (residual bottleneck rank = 64) và MultiKernelRBFMMDLoss / CrossDomainInfoNCELoss kết hợp hàng đợi FIFO FeatureQueue (max_size = 256).",
                    False,
                    False,
                )
            ],
            size_pt=13.0,
            space_after_pt=4,
        )

    p_2323_h = _find_paragraph_by_prefix(doc, "2.3.2.3 Cầu nối miền giả lập", start_idx=150)
    _replace_paragraph_preserve_bookmarks(
        p_2323_h,
        [("2.3.2.3 Hướng phát triển cầu nối miền giả lập theo giáo trình (M3 — Future Work)", False, False)],
        size_pt=13.0,
    )
    for r in p_2323_h.runs:
        r.underline = True

    p_2323_b = _find_paragraph_by_prefix(doc, "Mặc dù MK-MMD giúp kéo gần")
    _replace_paragraph_rich(
        p_2323_b,
        [
            ("[Nguyên mẫu mã nguồn — Không nằm trong hàng đợi thực nghiệm GPU] Lớp CurriculumPseudoDomainTransform (TRAIN/src/augmentations.py) đã được cài đặt và kiểm thử đơn vị để biến đổi ảnh tài liệu phẳng sang điều kiện giả lập 3D (homography warp độ lệch góc tới ", False, False),
            ("OMML", _m_r("12%⋅s", plain=True)),
            (", bóng đổ định hướng ", False, False),
            ("OMML", _m_r("±30%⋅s", plain=True)),
            (", mờ Gaussian radius ", False, False),
            ("OMML", _m_r("∈[0.2,0.2+1.0s]", plain=True)),
            (" và nhiễu JPEG). Theo phản hồi phương pháp luận nhằm tập trung dứt điểm kiểm chứng M1 vs B6, việc đánh giá định lượng M2 và M3 trên GPU được giữ lại cho hướng nghiên cứu mở rộng sau đồ án.", False, False),
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_track_a = _find_paragraph_by_prefix(doc, "Track A — Không OCR")
    _replace_paragraph_runs(
        p_track_a,
        [
            ("Track A — Không OCR (OCR-Free, mặc định xuyên suốt Z0, B1–B5, B6, M1): ", True, False),
            (
                "Chỉ truyền chuỗi <image>\\nQuestion: {question}\\nAnswer:. Nhờ loại bỏ hoàn toàn văn bản OCR gợi ý, mọi sự cải thiện trên TextVQA phản ánh trung thực tri thức đọc hiểu thị giác chuyển giao từ DocVQA.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    p_track_b = _find_paragraph_by_prefix(doc, "Track B — Có hỗ trợ OCR")
    _replace_paragraph_runs(
        p_track_b,
        [
            ("Track B — Có hỗ trợ OCR không gian (Given-OCR, --include_ocr — Nguyên mẫu mã nguồn): ", True, False),
            (
                "Hỗ trợ chèn tối đa max_ocr_tokens = 50 token OCR kèm tọa độ [ymin, xmin, ymax, xmax] trong [0, 1 000] vào phần mở đầu Detected Text Context: (đã kiểm thử đơn vị trong collator.py; chưa chạy thực nghiệm GPU).",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    t_b27 = _find_table_by_text(doc, "TRAIN/src/dataset.py")
    _set_cell_text(
        t_b27.rows[1].cells[2],
        "Đọc Parquet từ /content/data/ (fallback streaming); InterleavedCrossVQADataset (B3), AnchorInterleavedDomainDataset (1:4 Doc Anchor cho M1) & PairedDomainDataset (nguyên mẫu M2–M3); hỗ trợ bucket_by_resolution.",
        bold=False,
        size_pt=12.0,
    )
    _set_cell_text(
        t_b27.rows[4].cells[2],
        "DualLoRALinear hỗ trợ routing_mode (soft/hard/uniform), B6 router_only (load_peft_into_branch B2+B1), _extract_idefics3_tile_counts, VisualSoftDomainRouter; ProjectorAlignmentAdapter (nguyên mẫu M2).",
        bold=False,
        size_pt=12.0,
    )
    _set_cell_text(
        t_b27.rows[8].cells[2],
        "Tính ANLS, EvalAI + 10-way LOO VQA_Acc, HM, TG, FR; xuất run_card.yaml, preds_*.jsonl; đồng bộ kết quả qua compile_results.py.",
        bold=False,
        size_pt=12.0,
    )
    _set_cell_text(
        t_b27.rows[9].cells[2],
        "evaluate_statistical_suite.py (Cluster Block Bootstrap 95% CI B = 2 000 & Cluster Paired Sign-Flip Permutation P = 5 000 theo ucsf_document_id/image_id); sample_error_taxonomy.py & Partner Review Kit (200/200 E1–E7).",
        bold=False,
        size_pt=12.0,
    )

    p_ch2_end = _find_paragraph_by_prefix(doc, "Chương 2 đã hoàn thiện cả hai trụ cột")
    _replace_paragraph_rich(
        p_ch2_end,
        [
            ("Chương 2 đã hoàn thiện cả hai trụ cột kỹ thuật cốt lõi của đồ án. Ở trụ cột dữ liệu, 11 bất đồng cấu trúc giữa DocVQA và TextVQA được thống nhất qua lược đồ 15 cột (bounding box ", False, False),
            ("OMML", _m_r("[0,1 000]", plain=True)),
            (", Lossless PNG / Native JPEG + EXIF transpose) trên Hugging Face Hub; đồng thời giao thức ALT_THREE_SPLITS kết hợp cơ sở toán học (MoE 95%, ", False, False),
            ("OMML", _m_sub(_m_r("N"), _m_r("eff", plain=True))),
            (", ", False, False),
            ("OMML", _m_r("+3.0σ", plain=True)),
            (") và bộ lọc tương đồng thị giác pHash 64-bit + DSU xử lý 523 bridge documents và 85 cặp gần trùng lặp, đạt 0 rò rỉ trong phạm vi các khóa đã kiểm tra (ucsf_document_id, image_id, ", False, False),
            ("OMML", _m_sub(_m_r("d"), _m_r("H", plain=True)) + _m_r("≤3", plain=True)),
            ("). Ở trụ cột mô hình, kết quả điểm neo Z0 cho thấy SmolVLM-500M-Base sở hữu dư địa cải thiện lớn nhất cho thực nghiệm (trái với trần bão hòa ở Qwen2-VL-2B), làm nền tảng triển khai thư viện TRAIN/src phục vụ nhóm thực nghiệm cơ sở B1–B5, kiến trúc ưu tiên M1 + B6 và các nguyên mẫu mã nguồn M2–M3.", False, False),
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    # ------------------------------------------------------------------
    # 6. Chương III — Budget Fairness, Verified EvalAI+LOO Stats, H4 REFUTED, 200/200 Visual Errors
    # ------------------------------------------------------------------
    # Resolve all existing Ch.3 table caption paragraphs upfront before inserting new Bảng 3.2 & Bảng 3.7
    p_cap_old32 = _find_paragraph_by_prefix(doc, "Bảng 3.2: Tổng hợp kết quả định lượng", start_idx=200)
    p_cap_old33 = _find_paragraph_by_prefix(doc, "Bảng 3.3: Tổng hợp kết quả đánh giá", start_idx=200)
    p_cap_old34 = _find_paragraph_by_prefix(doc, "Bảng 3.4: Thống kê phần cứng", start_idx=200)
    p_cap_old35 = _find_paragraph_by_prefix(doc, "Bảng 3.5: Kết quả kiểm định", start_idx=200)
    p_cap_old36 = _find_paragraph_by_prefix(doc, "Bảng 3.6: Ma trận đánh giá", start_idx=200)
    p_cap_old37 = _find_paragraph_by_prefix(doc, "Bảng 3.7: Phân tích hiệu năng", start_idx=200)
    p_cap_old38 = _find_paragraph_by_prefix(doc, "Bảng 3.8: Phân bố sơ bộ", start_idx=200)

    t_b31 = _find_table_by_text(doc, "smolvlm_longest_edge / Bucketing")
    _set_cell_text(
        t_b31.rows[6].cells[2],
        "4.0e-4 / 0.05 / 0.01",
        bold=False,
        size_pt=12.0,
    )
    _set_cell_text(
        t_b31.rows[6].cells[3],
        "Cosine decay, max_grad_norm = 1.0; B1/B2/B4/B5 và B3_2ep (ebs64_v2_b3_2ep) chạy 2 epoch; B3 (ebs64_v2) chạy 1 epoch (chi tiết tại Bảng 3.2).",
        bold=False,
        size_pt=12.0,
    )
    _set_cell_text(t_b31.rows[7].cells[0], "CrossVQA B6 & M1 (ưu tiên)", bold=True, size_pt=12.0)
    _set_cell_text(
        t_b31.rows[7].cells[1],
        "routing_mode / tau / lambda_gate / anchor",
        bold=False,
        size_pt=12.0,
    )
    _set_cell_text(
        t_b31.rows[7].cells[2],
        "B6: hard (B2+B1, 200 steps) | M1: soft, eps=0.08, lambda=0.05, 1:4 anchor",
        bold=False,
        size_pt=12.0,
    )
    _set_cell_text(
        t_b31.rows[7].cells[3],
        "Đã chuẩn hóa crossvqa_M1_M3.yaml, vượt qua kiểm thử đơn vị và thực thi hoàn tất trên Colab L4 (Notebook 04_M1_M3_CrossVQA_Proposed.ipynb); M2/M3 & Given-OCR giữ ở mức nguyên mẫu mã nguồn.",
        bold=False,
        size_pt=12.0,
    )
    _set_cell_text(
        t_b31.rows[8].cells[3],
        "Lưu checkpoint mỗi 64 step (ebs64_v2). Cố định seed = 42 do chi phí ~10.5–21.9 giờ/mô hình, bù đắp bằng Bootstrap & Hoán vị phân cụm theo ucsf_document_id (G = 602) và image_id (G = 2 537).",
        bold=False,
        size_pt=12.0,
    )

    p_31_repro = _find_paragraph_by_prefix(doc, "Lưu ý về giao thức tái lập và hiệu năng suy luận")
    _replace_paragraph_runs(
        p_31_repro,
        [
            ("Lưu ý về giao thức tái lập, thống kê phân cụm và công bằng ngân sách huấn luyện: ", True, False),
            (
                "Toàn bộ quá trình huấn luyện được cố định tại một hạt giống tất định (seed = 42) do thời lượng chạy lớn trên GPU (~10.5–21.9 giờ mỗi cấu hình đầy đủ), nên các khoảng tin cậy phản ánh bất định lấy mẫu trên tập kiểm thử thay vì phương sai đa seed. Do nhiều câu hỏi cùng tham chiếu một tài liệu cha (trung bình 6.10 câu/tài liệu trên DocVQA NEW_test) hoặc cùng một ảnh cảnh (1.57 câu/ảnh trên TextVQA NEW_test), mọi ước lượng trong Bảng 3.3–3.8 áp dụng Bootstrap theo khối cụm (B = 2 000 lần tái lấy mẫu theo ucsf_document_id với G = 602 trên DocVQA test và theo image_id với G = 2 537 trên TextVQA test) kết hợp kiểm định hoán vị đảo dấu ghép cặp theo cụm (P = 5 000 hoán vị). Ngoài ra, nhằm trả lời đánh giá phản biện về tính công bằng ngân sách huấn luyện giữa B1–B5 (đặc biệt B3 Joint Training chỉ chạy 1 epoch), Bảng 3.2 trình bày kiểm toán tường minh số bước tối ưu (optimizer steps) và tổng lượt tiếp xúc dữ liệu từng miền.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    # INSERT Bảng 3.2: Training Budget & Exposure Fairness Table right after p_31_repro (Point #3)
    p_cap_budget = _insert_paragraph_after(
        p_31_repro,
        [("Bảng 3.2:", True, False), (" Đối chiếu công bằng ngân sách huấn luyện và số lượt tiếp xúc dữ liệu giữa các cấu hình (ebs64_v2)", False, False)],
        size_pt=12.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_before_pt=4,
        space_after_pt=4,
    )
    t_budget = _insert_table_after(
        doc,
        p_cap_budget,
        headers=["Cấu hình", "Số Epoch / Miền", "Bước cập nhật ghi log", "Tổng bước tích lũy (EBS=64)", "Hệ số tiếp xúc/miền", "Nhận xét công bằng ngân sách"],
        rows=[
            ["B1 (Target-Only)", "2 ep TextVQA", "1 024", "1 024", "1.0x Text", "Chuẩn tối ưu đơn miền đích (TextVQA 32 762 câu x 2)."],
            ["B2 (Source-Only)", "2 ep DocVQA", "1 186", "1 186", "1.0x Doc", "Chuẩn tối ưu đơn miền nguồn (DocVQA 38 000 câu x 2)."],
            ["B3 (Joint — 1 ep)", "1 ep Doc + 1 ep Text", "1 105", "1 105", "0.5x Doc / 0.5x Text", "Bằng B1/B2 về tổng số bước (~1 105), nhưng chỉ bằng 50% số lượt tiếp xúc mỗi miền của B4/B5 -> nhiễu lẫn budget với negative transfer."],
            ["B3_2ep (Joint — 2 ep)", "2 ep Doc + 2 ep Text", "2 212", "2 212", "1.0x Doc + 1.0x Text", "Đã hoàn tất trên L4 (ebs64_v2_b3_2ep); cân bằng đúng 1.0x lượt tiếp xúc mỗi miền như B4/B5, thiết lập cận trên toàn dữ liệu."],
            ["B4 (Seq Doc -> Text)", "2 ep Doc (B2) + 2 ep Text", "1 186 + 1 024", "2 210", "1.0x Doc + 1.0x Text", "Ngân sách hai chặng đầy đủ (2.0x bước tích lũy so với B3 1 ep)."],
            ["B5 (Rev Text -> Doc)", "2 ep Text (B1) + 2 ep Doc", "1 024 + 1 186", "2 210", "1.0x Text + 1.0x Doc", "Tương đương ngân sách tích lũy với B4 (đối xứng tổng 2 210 bước)."],
            ["B6 (Ind. Dual-LoRA + Hard Router)", "B2 + B1 (khóa) + Router 200 mb", "50 opt (200 mb)", "50 (+2 210 kế thừa)", "Router-only", "Đã hoàn tất trên L4 (0.60 h); cô lập đóng góp thực tế của ghép cứng B2+B1."],
            ["M1 (Soft Router + Anchor 1:4)", "2 ep Doc (B2) + 2 ep Text (1:4)", "1 280 (+B2)", "2 466", "1.0x Text + 0.25x Doc Anchor", "Đã hoàn tất trên L4 (9.87 h); kế thừa B2 + 1:4 Doc-Anchor chống quên Pha 2."],
        ],
        col_widths_inches=[1.15, 1.05, 0.90, 0.90, 0.95, 1.45],
    )
    p_budget_note = OxmlElement("w:p")
    t_budget._tbl.addnext(p_budget_note)
    _replace_paragraph_runs(
        Paragraph(p_budget_note, p_31_repro._parent),
        [
            (
                "Phân tích Bảng 3.2 giải quyết triệt để vấn đề công bằng ngân sách khi luận giải Giả thuyết H5: ở cấu hình 1 epoch (B3), mô hình tiêu tốn 1 105 bước tối ưu — ngang bằng tổng bước của B1 (1 024) và B2 (1 186) nhưng chỉ tiếp xúc mỗi miền bằng 50% so với quy trình hai chặng của B4/B5 (2 210 bước), khiến độ suy giảm -1.84% TextVQA bị nhiễu bởi thiếu ngân sách. Khi nhóm bổ sung hoàn chỉnh B3_2ep (2 epoch = 2 212 bước tối ưu trên L4), huấn luyện gộp vượt lên 64.85% HM — đóng vai trò cận trên khi được phép huấn luyện đồng thời lại toàn bộ 100% dữ liệu hai miền từ đầu, tách biệt rõ với bài toán thích nghi mô-đun bảo toàn B2 của B6 và M1.",
                False,
                True,
            )
        ],
        size_pt=12.5,
        space_before_pt=4,
        space_after_pt=6,
    )

    # 3.2.1 Z0 heading & prose (Point #5)
    p_321_2 = _find_paragraph_by_prefix(doc, "Kết quả cho thấy SmolVLM-500M-Base")
    _replace_paragraph_runs(
        p_321_2,
        [
            (
                "Kết quả chuẩn hóa theo thước đo EvalAI + LOO và CI phân cụm cho thấy SmolVLM-500M-Base ở trạng thái đóng băng đạt 0.68% [0.40%, 0.99%] (cl. ±0.30%) DocVQA ANLS và 23.70% [22.18%, 25.31%] (cl. ±1.56%) TextVQA Official Acc (HM = 1.32%) trên tập NEW_validation (lần chạy khóa chặt SmolVLM-500M-Base trên NEW_validation). Trên tập kiểm thử độc lập NEW_test, điểm neo Z0 đạt 0.84% [0.55%, 1.18%] (cl. ±0.32%) DocVQA ANLS, 24.08% [22.65%, 25.40%] (cl. ±1.37%) TextVQA Official Acc và Harmonic Mean = 1.62%. Theo nguyên tắc phương pháp luận nghiêm ngặt, mức điểm khởi đầu thấp này không dùng để kết luận SmolVLM-500M-Base hoàn toàn không chứa dữ liệu VQA trong kho tiền huấn luyện, mà chứng minh mô hình đóng băng chưa được căn chỉnh định dạng trả lời ngắn cho tác vụ tài liệu và còn dư địa cải thiện rất rộng (~66–71% ANLS) để đo lường trung thực hiệu quả tinh chỉnh liên miền.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )
    p_321_mmd = _find_paragraph_by_prefix(doc, "Khoảng cách phân phối RKHS MK-MMD")
    _replace_paragraph_runs(
        p_321_mmd,
        [("Khoảng cách phân phối RKHS MK-MMD: 0.9168 (giá trị rất lớn trên đặc trưng đã chuẩn hóa L2).", False, False)],
        size_pt=13.0,
        space_after_pt=4,
    )
    p_321_acc = _find_paragraph_by_prefix(doc, "Độ chính xác bộ phân loại miền tuyến tính")
    _replace_paragraph_rich(
        p_321_acc,
        [
            ("Độ chính xác bộ phân loại miền tuyến tính (5-fold CV): 99.56% (tỷ lệ lỗi ", False, False),
            ("OMML", _m_r("ϵ=0.0044", plain=True)),
            ("), cho khoảng cách Proxy A-distance ", False, False),
            ("OMML", _m_sub(_m_r("d"), _m_r("A")) + _m_r("=1.9824", plain=True)),
            (" — tiệm cận cực đại lý thuyết 2.0!", False, False),
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    # 3.2.2 Cluster statistics explanation + OMML Equations (3.1), (3.2) + NEW_val / NEW_test tables (Point #6)
    p_322_intro = _find_paragraph_by_prefix(doc, "Nhằm thiết lập hệ quy chiếu đầy đủ cho cả hai hướng chuyển giao")
    _replace_paragraph_runs(
        p_322_intro,
        [
            (
                "Nhằm thiết lập hệ quy chiếu đầy đủ cho cả hai hướng chuyển giao cũng như đánh giá trực tiếp đối chứng định tuyến cứng vs. mềm và công bằng ngân sách 2 epoch, toàn bộ 11 cấu hình trên SmolVLM-500M-Base (Z0, B1–B5, B3_2ep, B6, B6_soft, M1, M1_hard; seed = 42, chế độ OCR-Free) đã được huấn luyện và chấm điểm đồng bộ theo bộ chuẩn hóa chính thức EvalAIAnswerProcessor + 10-way Leave-One-Out (LOO) trên cả NEW_validation (3 141 DocVQA thuộc G = 421 cụm ucsf_document_id; 2 860 TextVQA thuộc G = 1 775 cụm image_id — Bảng 3.3) và tập kiểm thử độc lập giữ kín NEW_test (3 671 DocVQA thuộc G = 602 cụm ucsf_document_id; 3 980 TextVQA thuộc G = 2 537 cụm image_id — Bảng 3.4). Khoảng tin cậy Bootstrap 95% (B = 2 000) và kiểm định hoán vị ghép cặp hai phía (P = 5 000) đều thực thi ở cấp độ cụm (ucsf_document_id cho DocVQA; image_id cho TextVQA) theo công thức (3.1)–(3.2) nhằm loại bỏ thiên lệch giả định độc lập từng câu hỏi:",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=4,
    )
    eq31_omml = (
        _m_sub(_m_bar(_m_r("Δ", plain=True)), _m_r("g"))
        + _m_r("=", plain=True)
        + _m_frac(_m_r("1", plain=True), _m_delim(_m_sub(_m_r("C"), _m_r("g")), "|", "|"))
        + _m_nary(
            "\u2211",
            _m_r("k") + _m_r("∈", plain=True) + _m_sub(_m_r("C"), _m_r("g")),
            "",
            _m_delim(_m_sub(_m_r("s"), _m_r("B,k")) + _m_r("-", plain=True) + _m_sub(_m_r("s"), _m_r("A,k"))),
        )
        + _m_r(",    ", plain=True)
        + _m_sup(_m_r("T"), _m_r("(b)", plain=True))
        + _m_r("=", plain=True)
        + _m_frac(
            _m_nary(
                "\u2211",
                _m_r("g") + _m_r("=1", plain=True),
                _m_r("G"),
                _m_subsup(_m_r("ξ"), _m_r("g"), _m_r("(b)", plain=True))
                + _m_delim(_m_sub(_m_r("C"), _m_r("g")), "|", "|")
                + _m_sub(_m_bar(_m_r("Δ", plain=True)), _m_r("g")),
            ),
            _m_nary(
                "\u2211",
                _m_r("g") + _m_r("=1", plain=True),
                _m_r("G"),
                _m_delim(_m_sub(_m_r("C"), _m_r("g")), "|", "|"),
            ),
        )
    )
    t_eq31 = _insert_equation_table_after(doc, p_322_intro, eq31_omml, "(3.1)")
    eq32_omml = (
        _m_sub(_m_r("p"), _m_r("cluster", plain=True))
        + _m_r("=", plain=True)
        + _m_frac(
            _m_r("1+", plain=True)
            + _m_nary(
                "\u2211",
                _m_r("b") + _m_r("=1", plain=True),
                _m_r("P"),
                _m_ds("I")
                + _m_delim(
                    _m_delim(_m_sup(_m_r("T"), _m_r("(b)", plain=True)), "|", "|")
                    + _m_r("≥", plain=True)
                    + _m_delim(_m_sub(_m_r("T"), _m_r("obs", plain=True)), "|", "|")
                ),
            ),
            _m_r("P+1", plain=True),
        )
        + _m_r(",   ξ", plain=True)
        + _m_r("∈{-1,+1},  P=5 000", plain=True)
    )
    p_eq31_anchor = OxmlElement("w:p")
    t_eq31._tbl.addnext(p_eq31_anchor)
    p_eq31_dummy = Paragraph(p_eq31_anchor, p_322_intro._parent)
    t_eq32 = _insert_equation_table_after(doc, p_eq31_dummy, eq32_omml, "(3.2)")
    p_eq31_dummy._p.getparent().remove(p_eq31_dummy._p)
    # Remove any extra blank space, caption Bảng 3.2 -> Bảng 3.3 directly follows t_eq32!

    # Rename old captions Bảng 3.2 -> Bảng 3.3, 3.3 -> 3.4, 3.4 -> 3.5, 3.5 -> 3.6, 3.6 -> 3.8, 3.7 -> 3.9, 3.8 -> 3.10
    _replace_paragraph_runs(
        p_cap_old32,
        [("Bảng 3.3:", True, False), (" Tổng hợp kết quả định lượng Z0, B1–B6, B3_2ep và M1 trên tập phát triển NEW_validation (EvalAI + LOO, Cluster 95% CI, seed = 42)", False, False)],
        size_pt=12.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after_pt=4,
    )
    t_val = _find_table_by_text(doc, "0.4419")
    _populate_table(
        t_val,
        headers=["Exp", "Miền huấn luyện", "DocVQA ANLS (95% Cluster CI)", "Doc Acc", "Text ANLS", "TextVQA Official Acc (95% Cluster CI)", "HM", "TG vs B1 (cl. p)", "FR vs B2 (cl. p)"],
        rows=[
            ["Z0", "Zero-Shot đóng băng", "0.68 [0.40, 0.99] (±0.30)", "0.16", "30.55", "23.70 [22.18, 25.31] (±1.56)", "1.32", "-30.14 (p=0.0002)", "+65.17 (p=0.0002)"],
            ["B1", "Target-Only (TextVQA)", "44.19 [41.72, 46.43] (±2.36)", "13.31", "70.24", "53.84 [51.92, 55.73] (±1.90)", "48.54", "0.00", "+21.66 (p=0.0002)"],
            ["B2", "Source-Only (DocVQA)", "65.85 [63.15, 68.53] (±2.69)", "22.63", "54.59", "38.44 [36.75, 40.17] (±1.71)", "48.54", "-15.40 (p=0.0002)", "0.00"],
            ["B3", "Joint (Doc+Text, 1 ep)", "61.87 [59.09, 64.60] (±2.76)", "20.60", "68.94", "53.09 [51.21, 54.98] (±1.89)", "57.15", "-0.75 (p=0.2689)", "+3.98 (p=0.0002)"],
            ["B3_2ep", "Joint (Doc+Text, 2 ep)", "71.34 [68.70, 73.84] (±2.57)", "25.78", "73.85", "58.08 [56.18, 59.84] (±1.83)", "64.03", "+4.23 (p=0.0002)", "-5.49 (p=0.0002)"],
            ["B4", "Seq. (Doc -> Text)", "57.26 [54.70, 59.90] (±2.60)", "18.69", "73.87", "58.54 [56.74, 60.31] (±1.79)", "57.89", "+4.70 (p=0.0002)", "+8.59 (p=0.0002)"],
            ["B5", "Rev. Seq. (Text -> Doc)", "71.10 [68.32, 73.68] (±2.68)", "25.39", "64.65", "47.86 [45.93, 49.67] (±1.87)", "57.21", "-5.98 (p=0.0002)", "-5.25 (p=0.0002)"],
            ["B6", "Ind. Dual + Hard Router", "64.00 [61.23, 66.78] (±2.78)", "21.95", "68.38", "52.56 [50.64, 54.35] (±1.85)", "57.72", "-1.28 (p=0.0948)", "+1.85 (p=0.0100)"],
            ["B6_soft", "Ind. Dual + Soft (ablat.)", "64.33 [61.56, 67.01] (±2.72)", "22.06", "68.32", "52.79 [50.91, 54.55] (±1.82)", "57.99", "-1.06 (p=0.1686)", "+1.52 (p=0.0330)"],
            ["M1", "Dual + Soft + 1:4 Anchor", "66.43 [63.83, 69.08] (±2.62)", "23.40", "71.35", "55.50 [53.58, 57.35] (±1.88)", "60.48", "+1.66 (p=0.0280)", "-0.59 (p=0.4133)"],
            ["M1_hard", "M1 suy luận Hard (ablat.)", "64.18 [61.40, 66.92] (±2.76)", "22.04", "71.54", "55.79 [53.93, 57.63] (±1.85)", "59.70", "+1.95 (p=0.0100)", "+1.66 (p=0.0226)"],
        ],
        col_widths_inches=[0.50, 1.02, 1.02, 0.48, 0.48, 1.02, 0.45, 0.72, 0.72],
    )

    _replace_paragraph_runs(
        p_cap_old33,
        [("Bảng 3.4:", True, False), (" Tổng hợp kết quả đánh giá chính thức trên tập kiểm thử độc lập NEW_test (EvalAI + LOO, Cluster 95% CI, %) — Ghi chú: đơn vị %", False, False)],
        size_pt=12.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after_pt=4,
    )
    t_test = _find_table_by_text(doc, "0.5604")
    _populate_table(
        t_test,
        headers=["Exp", "Miền huấn luyện", "DocVQA ANLS (95% Cluster CI)", "Doc Acc", "Text ANLS", "TextVQA Official Acc (95% Cluster CI)", "HM", "TG vs B1 (cl. p)", "FR vs B2 (cl. p)"],
        rows=[
            ["Z0", "Zero-Shot đóng băng", "0.84 [0.55, 1.18] (±0.32)", "0.13", "30.77", "24.08 [22.65, 25.40] (±1.37)", "1.62", "-30.60 (p=0.0002)", "+66.85 (p=0.0002)"],
            ["B1", "Target-Only (TextVQA)", "43.09 [41.05, 45.23] (±2.09)", "13.54", "70.56", "54.68 [53.17, 56.22] (±1.52)", "48.20", "0.00", "+24.60 (p=0.0002)"],
            ["B2", "Source-Only (DocVQA)", "67.69 [65.63, 69.84] (±2.11)", "23.65", "55.62", "39.77 [38.23, 41.23] (±1.50)", "50.10", "-14.91 (p=0.0002)", "0.00"],
            ["B3", "Joint (Doc+Text, 1 ep)", "63.25 [61.25, 65.32] (±2.04)", "21.76", "68.69", "52.84 [51.36, 54.35] (±1.49)", "57.58", "-1.84 (p=0.0030)", "+4.44 (p=0.0002)"],
            ["B3_2ep", "Joint (Doc+Text, 2 ep)", "71.73 [69.82, 73.78] (±1.98)", "26.43", "74.32", "59.18 [57.68, 60.63] (±1.48)", "64.85", "+4.50 (p=0.0002)", "-4.04 (p=0.0002)"],
            ["B4", "Seq. (Doc -> Text)", "56.04 [54.07, 57.99] (±1.96)", "18.87", "74.17", "58.96 [57.51, 60.45] (±1.47)", "57.46", "+4.28 (p=0.0002)", "+11.65 (p=0.0002)"],
            ["B5", "Rev. Seq. (Text -> Doc)", "71.36 [69.27, 73.48] (±2.11)", "25.78", "64.33", "48.14 [46.54, 49.69] (±1.57)", "57.49", "-6.55 (p=0.0002)", "-3.67 (p=0.0002)"],
            ["B6", "Ind. Dual + Hard Router", "63.55 [61.41, 65.70] (±2.14)", "21.64", "68.31", "52.90 [51.33, 54.38] (±1.52)", "57.74", "-1.78 (p=0.0070)", "+4.14 (p=0.0002)"],
            ["B6_soft", "Ind. Dual + Soft (ablat.)", "63.69 [61.60, 65.85] (±2.12)", "21.67", "68.37", "52.86 [51.33, 54.37] (±1.52)", "57.77", "-1.82 (p=0.0048)", "+4.00 (p=0.0002)"],
            ["M1", "Dual + Soft + 1:4 Anchor", "66.50 [64.45, 68.48] (±2.02)", "23.71", "72.12", "56.43 [54.90, 57.94] (±1.52)", "61.05", "+1.75 (p=0.0096)", "+1.19 (p=0.0634)"],
            ["M1_hard", "M1 suy luận Hard (ablat.)", "63.47 [61.30, 65.64] (±2.17)", "21.61", "71.84", "56.30 [54.78, 57.81] (±1.51)", "59.67", "+1.62 (p=0.0146)", "+4.22 (p=0.0002)"],
        ],
        col_widths_inches=[0.50, 1.02, 1.02, 0.48, 0.48, 1.02, 0.45, 0.72, 0.72],
    )

    _replace_paragraph_runs(
        p_cap_old34,
        [("Bảng 3.5:", True, False), (" Thống kê phần cứng, hội tụ loss và chi phí thời gian thực thi của các cấu hình (B1–B6, B3_2ep, M1)", False, False)],
        size_pt=12.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after_pt=4,
    )
    t_hw = _find_table_by_text(doc, "Đỉnh VRAM (GB)")
    _populate_table(
        t_hw,
        headers=["Thí nghiệm", "GPU Profile", "Epochs / Steps ghi log", "Loss cuối / Cực tiểu", "Đỉnh VRAM (GB)", "Thời lượng (giờ)"],
        rows=[
            ["B1 (TextVQA)", "t4_16gb", "2 / 1 024 opt steps", "0.4851 / 0.3656", "7.078", "18.39"],
            ["B2 (DocVQA)", "t4_16gb", "2 / 1 186 opt steps", "0.5802 / 0.3175", "7.081", "4.08 (chặng nối tiếp)"],
            ["B3 (Joint 1 ep)", "t4_16gb", "1 / 1 105 opt steps", "0.6897 / 0.4444", "7.131", "21.85"],
            ["B3_2ep (Joint 2 ep)", "l4_24gb", "2 / 2 212 opt steps", "0.4949 / 0.2737", "13.498", "Resumed (0.79 h phiên cuối)"],
            ["B4 (Doc -> Text)", "l4_24gb", "2 / 1 024 opt steps", "0.4855 / 0.3134", "13.230", "10.54"],
            ["B5 (Text -> Doc)", "l4_24gb", "2 / 1 186 opt steps", "0.3261 / 0.2517", "13.264", "13.42"],
            ["B6 (Hard Router B2+B1)", "l4_24gb", "1 (router) / 50 opt (200 mb)", "0.0463 / 0.0008", "15.639", "0.60"],
            ["M1 (Soft Router + Anchor)", "l4_24gb", "2 / 1 280 opt (5 120 mb)", "0.5698 / 0.3830", "13.404", "9.87"],
        ],
        col_widths_inches=[1.30, 0.85, 1.35, 1.15, 0.90, 0.95],
    )

    p_322_sync = _find_paragraph_by_prefix(doc, "Đối chiếu đồng thời hai bảng kết quả")
    _replace_paragraph_runs(
        p_322_sync,
        [
            (
                "Đối chiếu đồng thời hai bảng kết quả trên NEW_validation (Bảng 3.3) và tập kiểm thử độc lập NEW_test (Bảng 3.4, Hình 3.2 và Hình 3.3) cho thấy mọi xu hướng và xếp hạng đều tái lập nhất quán trên toàn bộ 11 cấu hình, qua đó xác nhận 6 phát hiện thực nghiệm chính thức trên NEW_test:",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )
    p_h2_b2 = _find_paragraph_by_prefix(doc, "1. Kiểm chứng Giả thuyết H2")
    _replace_paragraph_runs(
        p_h2_b2,
        [
            ("1. Kiểm chứng Giả thuyết H2 trên NEW_test (Chuyển giao OOD từ tài liệu sang ảnh cảnh, B2 vs Z0): ", True, False),
            (
                "Dù mô hình B2 chỉ được huấn luyện độc quyền trên ảnh tài liệu DocVQA, hiệu năng TextVQA Official Acc tăng mạnh từ 24.08% (Z0) lên 39.77% (+15.69 điểm %, cluster p = 0.0002; 1 000 Thắng / 2 667 Hòa / 313 Thua) và TextVQA ANLS tăng từ 30.77% lên 55.62% (+24.85 điểm %), nhưng vẫn thấp hơn đáng kể so với mô hình chuyên biệt miền đích B1 (54.68%, Delta = -14.91%, p = 0.0002). Kết quả này xác nhận vững chắc Giả thuyết H2.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )
    p_h5_b3 = _find_paragraph_by_prefix(doc, "2. Kiểm chứng Giả thuyết H5")
    _replace_paragraph_runs(
        p_h5_b3,
        [
            ("2. Kiểm chứng Giả thuyết H5 trên NEW_test (Ngân sách B3 1 ep vs. B3_2ep 2 ep Full-Data Joint Upper Bound): ", True, False),
            (
                "Ở ngân sách 1 epoch (B3, 1 105 bước = 0.5x lượt tiếp xúc/miền), huấn luyện gộp cắt giảm quên xuống FR = +4.44% nhưng chịu suy giảm có ý nghĩa trên cả hai miền (-1.84% TextVQA p = 0.0030; -4.44% DocVQA p = 0.0002). Tuy nhiên, khi chạy bổ sung B3_2ep đủ 2 epoch (2 212 bước = 1.0x tiếp xúc/miền, đồng ngân sách với B4/B5), hiệu năng nhảy vọt +8.48% DocVQA (lên 71.73%, p = 0.0002) và +6.34% TextVQA (lên 59.18%, p = 0.0002), đạt Harmonic Mean = 64.85% (FR = -4.04%, TG = +4.50%) — thiết lập cận trên khi được phép huấn luyện đồng thời lại toàn bộ dữ liệu hai miền từ đầu, đồng thời xác nhận hiện tượng âm ở B3 1 epoch chủ yếu đến từ thiếu hụt số lượt tiếp xúc trên mỗi miền.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )
    p_h3_b4 = _find_paragraph_by_prefix(doc, "3. Kiểm chứng Giả thuyết H3")
    _replace_paragraph_runs(
        p_h3_b4,
        [
            ("3. Kiểm chứng Giả thuyết H3 trên NEW_test (Đánh đổi Transfer Gain – Forgetting trong B4): ", True, False),
            (
                "Khởi tạo từ B2 rồi tinh chỉnh tiếp sang TextVQA (B4) đưa TextVQA Official Acc lên đỉnh 58.96% [57.51%, 60.45%] (CI phân cụm ±1.47%; TextVQA ANLS = 74.17%), vượt B1 (54.68%) tới TG = +4.28 điểm % (cluster p = 0.0002; 496 Thắng / 3 184 Hòa / 300 Thua). Đổi lại, B4 chịu hiện tượng quên tri thức rõ rệt trên miền nguồn với FR = +11.65% (DocVQA ANLS giảm từ 67.69% xuống 56.04%, cluster p = 0.0002; 419 Thắng / 2 249 Hòa / 1 003 Thua), xác nhận hoàn toàn Giả thuyết H3.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )
    p_asym_b5 = _find_paragraph_by_prefix(doc, "4. Xác nhận tính bất đối xứng")
    _replace_paragraph_runs(
        p_asym_b5,
        [
            ("4. Xác nhận tính bất đối xứng hai chiều mạnh mẽ trên NEW_test (B5 vs B4): ", True, False),
            (
                "Đảo chiều thứ tự huấn luyện sang B5 (TextVQA -> DocVQA) tạo chuyển giao ngược tích cực mạnh lên DocVQA với tốc độ quên âm FR = -3.67% (DocVQA ANLS đạt 71.36% [69.27%, 73.48%], vượt B2 = 67.69% tới +3.67%, cluster p = 0.0002), nhưng đánh đổi sụt giảm TextVQA Official Acc xuống 48.14% (TG = -6.55% so với B1 và -10.83% so với B4, cluster p = 0.0002).",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )
    p_b6_res = _insert_paragraph_after(
        p_asym_b5,
        [
            ("5. Kết quả đối chứng Independent Dual-LoRA + Hard Router (B6 & B6_soft): ", True, False),
            (
                "Ghép trực tiếp hai LoRA độc lập B2 + B1 với đầu định tuyến ngưỡng cứng 200 micro-batches (B6) đạt 63.55% DocVQA ANLS (FR = +4.14%, p = 0.0002), 52.90% TextVQA Official Acc (TG = -1.78%, p = 0.0070) và Harmonic Mean = 57.74%; bỏ ngưỡng cứng sang phối trộn mềm trên cặp B2+B1 (B6_soft) cho kết quả gần tương đương (57.77% HM, p = 0.43–0.77). Điều này chứng minh chỉ dùng bộ định tuyến trên hai LoRA rời rạc không thể khôi phục chuyển giao dương (+4.28%) và chịu sai số phân tuyến ~3–4% so với chuyên gia đơn miền.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )
    _insert_paragraph_after(
        p_b6_res,
        [
            ("6. Kiến trúc ưu tiên M1 (Dual-LoRA + Soft Router + 1:4 Anchor) dẫn đầu nhóm thích nghi mô-đun bảo toàn B2: ", True, False),
            (
                "Trong chế độ học nối tiếp kế thừa trọng số B2 đóng băng mà không cần truy cập lại toàn bộ 38 000 mẫu nguồn để huấn luyện từ đầu như B3_2ep, M1 đạt Harmonic Mean cao nhất 61.05% (lặp lại 60.48% trên NEW_validation): DocVQA ANLS đạt 66.50% [64.45%, 68.48%] với tỷ lệ quên FR chỉ +1.19% (cluster p = 0.0634 — không khác biệt có ý nghĩa thống kê so với chuyên gia B2, đồng thời phục hồi +10.46% so với B4, p = 0.0002); song song, TextVQA Official Acc đạt 56.43% [54.90%, 57.94%] với độ lợi chuyển giao dương TG = +1.75% so với B1 (p = 0.0096) và +3.53% so với B6 (p = 0.0002). Khi ép M1 chuyển sang định tuyến cứng tại bước suy luận (M1_hard), DocVQA sụt mạnh -3.04% xuống 63.47% (p = 0.0002) còn HM giảm còn 59.67%, khẳng định vai trò thiết yếu của định tuyến mềm liên tục.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    # 3.2.3.1 Pairwise Table (now Bảng 3.6) + 3-Tier Status Matrix (NEW Bảng 3.7) (Points #1, #2, #6, #8)
    p_3231_1 = _find_paragraph_by_prefix(doc, "Bảng 3.5 tổng hợp chi tiết kết quả kiểm định")
    _replace_paragraph_runs(
        p_3231_1,
        [
            (
                "Bảng 3.6 tổng hợp chi tiết kết quả kiểm định hoán vị ghép cặp hai phía ở cấp độ cụm (P = 5 000 hoán vị theo ucsf_document_id G = 602 cho DocVQA và image_id G = 2 537 cho TextVQA, alpha = 0.05) trên toàn bộ tập kiểm thử độc lập NEW_test cho các cặp cơ sở B1–B5, đối chứng ngân sách B3_2ep và cặp Dual-LoRA B6/M1.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=4,
    )
    _replace_paragraph_runs(
        p_cap_old35,
        [("Bảng 3.6:", True, False), (" Kết quả kiểm định hoán vị ghép cặp theo cụm hai phía (5 000 hoán vị) và thống kê Thắng/Hòa/Thua trên NEW_test", False, False)],
        size_pt=12.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after_pt=4,
    )
    t_pw = _find_table_by_text(doc, "Đánh giá H2 (OOD Transfer)")
    _populate_table(
        t_pw,
        headers=["Cặp so sánh (a -> b)", "Mục tiêu kiểm định", "DocVQA Delta (cluster p)", "DocVQA W/T/L", "TextVQA Delta (cluster p)", "TextVQA W/T/L"],
        rows=[
            ["Z0 -> B2", "H2 (OOD Transfer)", "+66.85% (p=0.0002)", "2 627 / 1 035 / 9", "+15.69% (p=0.0002)", "1 000 / 2 667 / 313"],
            ["B1 -> B4", "H3 (Transfer Gain)", "+12.95% (p=0.0002)", "986 / 2 322 / 363", "+4.28% (p=0.0002)", "496 / 3 184 / 300"],
            ["B3 -> B4", "Sequential vs. Joint", "-7.21% (p=0.0002)", "503 / 2 294 / 874", "+6.13% (p=0.0002)", "556 / 3 136 / 288"],
            ["B1 -> B3", "H5 (Joint 1 ep vs B1)", "+20.16% (p=0.0002)", "1 286 / 2 072 / 313", "-1.84% (p=0.0016)", "314 / 3 270 / 396"],
            ["B3 -> B3_2ep", "Công bằng ngân sách 2 ep", "+8.48% (p=0.0002)", "793 / 2 556 / 322", "+6.34% (p=0.0002)", "544 / 3 158 / 278"],
            ["B4 -> B3_2ep", "Joint Upper Bound vs B4", "+15.70% (p=0.0002)", "1 126 / 2 246 / 299", "+0.21% (p=0.6673 n.s.)", "275 / 3 420 / 285"],
            ["B2 -> B5", "H3 (Reverse Transfer)", "+3.67% (p=0.0002)", "653 / 2 613 / 405", "+8.37% (p=0.0002)", "715 / 2 905 / 360"],
            ["B4 -> B5", "Bất đối xứng 2 chiều", "+15.32% (p=0.0002)", "1 139 / 2 214 / 318", "-10.83% (p=0.0002)", "316 / 2 831 / 833"],
            ["B2 -> M1", "Chống quên DocVQA (M1)", "-1.19% (p=0.0682 n.s.)", "505 / 2 637 / 529", "+16.66% (p=0.0002)", "1 011 / 2 708 / 261"],
            ["B1 -> M1", "Transfer Gain TextVQA (M1)", "+23.41% (p=0.0002)", "1 394 / 2 017 / 260", "+1.75% (p=0.0086)", "485 / 3 091 / 404"],
            ["B6 -> M1", "M1 Soft vs. B6 Hard Ind.", "+2.95% (p=0.0002)", "459 / 2 961 / 251", "+3.53% (p=0.0002)", "425 / 3 281 / 274"],
            ["M1_hard -> M1", "Ablation Soft vs. Hard (M1)", "+3.04% (p=0.0002)", "463 / 2 956 / 252", "+0.13% (p=0.5271 n.s.)", "36 / 3 901 / 43"],
            ["M1 -> B3_2ep", "Full-Data Upper Bound vs M1", "+5.23% (p=0.0002)", "634 / 2 680 / 357", "+2.75% (p=0.0002)", "398 / 3 298 / 284"],
        ],
        col_widths_inches=[0.95, 1.25, 1.15, 0.90, 1.20, 0.90],
    )

    p_scope_m13 = _find_paragraph_by_prefix(doc, "Phạm vi triển khai của nhóm kiến trúc đề xuất M1–M3")
    _replace_paragraph_runs(
        p_scope_m13,
        [
            ("Phân tách rạch ròi kết quả thực nghiệm hoàn tất (gồm B6, M1 & B3_2ep) và nguyên mẫu Future Work: ", True, False),
            (
                "Nhằm minh bạch tuyệt đối phạm vi đóng góp theo góp ý phản biện (tránh dàn trải M2/M3 chưa kiểm chứng GPU), Bảng 3.7 tổng hợp rạch ròi trạng thái cuối cùng của toàn bộ các thành phần trong đồ án: (i) Nhóm Thực nghiệm Hoàn tất gồm toàn bộ 11 cấu hình chính (Z0, B1–B5, B3_2ep 2 epoch, Few-Shot 1%–25%, cặp đối chứng B6/B6_soft & kiến trúc đề xuất M1/M1_hard), phân tích lỗi 200/200 và ứng dụng DEMO/ với 19 mô hình chạy trực tiếp; và (ii) Nhóm Future Work giữ rạch ròi các nhánh M2, M3, Given-OCR và InfoNCE ở mức nguyên mẫu mã nguồn đã kiểm thử đơn vị (unverified on full GPU).",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=6,
    )
    p_cap_37_new = _insert_paragraph_after(
        p_scope_m13,
        [("Bảng 3.7:", True, False), (" Ma trận trạng thái hoàn thiện: Kết quả thực nghiệm hoàn tất (Z0, B1–B6, B3_2ep, M1) và Nguyên mẫu Future Work", False, False)],
        size_pt=12.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_before_pt=4,
        space_after_pt=4,
    )
    _insert_table_after(
        doc,
        p_cap_37_new,
        headers=["Tầng trạng thái", "Thành phần / Cấu hình", "Trạng thái thực nghiệm & Kiểm chứng", "Đóng góp trong báo cáo"],
        rows=[
            [
                "Tầng 1: Thực nghiệm hoàn tất (Đã đánh giá NEW_test & tích hợp DEMO/)",
                "Z0 (SmolVLM), B1–B5, B3_2ep (2 ep), B6, B6_soft, M1, M1_hard, Few-Shot B1/B4 (1%–25%), Phân tích lỗi 200/200 B4, DEMO/ (19 mô hình)",
                "Đã huấn luyện & đánh giá đầy đủ trên Colab (L4/T4) + HF Hub (172 files, 1 868.01 MB); kiểm thử thống kê phân cụm (G=602 / G=2 537); rà soát trực quan 200/200 mẫu.",
                "Kết quả định lượng & định tính chính thức (B3_2ep 64.85% HM cận trên đồng thời; M1 61.05% HM dẫn đầu mô-đun vs B6 57.74%, Bảng 3.3–3.10, Hình 3.1–3.9, Chương 4).",
            ],
            [
                "Tầng 2: Hướng phát triển tương lai (Future Work — Nguyên mẫu mã nguồn)",
                "M2 (MK-MMD / InfoNCE + Alignment Rank 64), M3 (Curriculum 3D), Given-OCR (--include_ocr)",
                "Đã cài đặt trong TRAIN/src/ & pass kiểm thử đơn vị CPU; dừng mở rộng đồng thời trên GPU để ưu tiên kiểm chứng dứt điểm B6, M1 và B3_2ep.",
                "Đóng góp kỹ thuật ở mức nguyên mẫu tái lập cho hướng nghiên cứu tương lai; không khẳng định kết quả GPU cho M2/M3.",
            ],
        ],
        col_widths_inches=[1.40, 1.50, 2.00, 1.50],
    )

    # 3.2.3.2 Few-Shot H4 REFUTED (Point #4 & #6)
    _replace_paragraph_runs(
        p_cap_old36,
        [("Bảng 3.8:", True, False), (" Ma trận đánh giá hiệu quả học ít mẫu (Few-Shot Learning Curve 1%–100% TextVQA) trên tập NEW_test (EvalAI + LOO, Cluster p)", False, False)],
        size_pt=12.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after_pt=4,
    )
    t_fs = _find_table_by_text(doc, "1% (328 / 208)")
    _populate_table(
        t_fs,
        headers=["Tỷ lệ TextVQA (Q / Ảnh)", "B1 Doc ANLS", "B1 Text Acc", "B1 HM", "B4 Doc ANLS", "B4 Text Acc", "B4 HM", "Delta Text (B4-B1, cl. p)", "Delta HM"],
        rows=[
            ["1% (328 / 208)", "1.42%", "44.59%", "2.76%", "58.30%", "43.97%", "50.13%", "-0.63% (p=0.3583)", "+47.37%"],
            ["5% (1 637 / 1 040)", "13.70%", "48.36%", "21.35%", "57.18%", "47.82%", "52.08%", "-0.54% (p=0.4001)", "+30.73%"],
            ["10% (3 277 / 2 081)", "26.78%", "50.08%", "34.90%", "58.91%", "49.65%", "53.89%", "-0.43% (p=0.5017)", "+18.99%"],
            ["25% (8 191 / 5 202)", "41.61%", "52.83%", "46.55%", "53.77%", "50.54%", "52.10%", "-2.30% (p=0.0006)", "+5.55%"],
            ["100% (32 762 / 20 807)", "43.09%", "54.68%", "48.20%", "56.04%", "58.96%", "57.46%", "+4.28% (p=0.0002)", "+9.26%"],
        ],
        col_widths_inches=[1.15, 0.60, 0.62, 0.55, 0.62, 0.62, 0.55, 1.15, 0.60],
    )

    p_fs_1 = _find_paragraph_by_prefix(doc, "1. Áp đảo toàn diện về hiệu năng cân bằng đa miền")
    _replace_paragraph_runs(
        p_fs_1,
        [
            ("1. Lợi thế cân bằng đa miền (Harmonic Mean) xuất phát từ bảo toàn miền nguồn: ", True, False),
            (
                "Ở mọi ngưỡng từ 1% đến 100%, B4 vượt trội B1 về Harmonic Mean (+47.37% ở 1% với 50.13% > 100% B1 là 48.20%; +30.73% ở 5%; +18.99% ở 10%; +5.55% ở 25%; +9.26% ở 100%). Tuy nhiên, ưu thế này bắt nguồn trực tiếp từ việc B4 duy trì sẵn 53.77%–58.91% DocVQA ANLS kế thừa từ B2, trong khi B1 ở mức 1% gần như không đọc được tài liệu (1.42%).",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )
    p_fs_2 = _find_paragraph_by_prefix(doc, "2. Ba chế độ động học trên thước đo đơn miền TextVQA")
    _replace_paragraph_runs(
        p_fs_2,
        [
            ("2. Đường cong đơn miền TextVQA Official Accuracy across 1%–100%: ", True, False),
            (
                "Trên thước đo TextVQA Official Acc, B4 không tạo được lợi thế chuyển giao dương trong toàn bộ vùng ít mẫu 1%–25%: (i) Vùng 1%–10% đi ngang không khác biệt thống kê (-0.63% p=0.3583; -0.54% p=0.4001; -0.43% p=0.5017); (ii) Mốc 25% (256 bước) rơi xuống điểm trũng giao thoa âm có ý nghĩa thống kê (-2.30%, 50.54% vs 52.83%, cluster p=0.0006) trùng lúc DocVQA của B4 hạ thấp nhất (53.77%); và (iii) Chuyển giao dương (+4.28%, 58.96% vs 54.68%, p=0.0002) chỉ xuất hiện khi đạt đủ toàn bộ ngân sách 100% (1 024 bước).",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )
    p_fs_3 = _find_paragraph_by_prefix(doc, "3. Tái lập chặt chẽ giữa NEW_validation và NEW_test")
    _replace_paragraph_runs(
        p_fs_3,
        [
            ("3. Kết luận BÁC BỎ Giả thuyết H4 trên chế độ ít mẫu TextVQA: ", True, False),
            (
                "Đối chiếu đúng với tiêu chí bác bỏ đã đăng ký trước ở Phần Mở đầu (đường cong Transfer Gain TG trên {1%, 5%, 10%, 25%} phẳng hoặc âm), kết quả trên cả NEW_test lẫn NEW_validation (-1.79% ở 25%) bắt buộc đi đến kết luận BÁC BỎ Giả thuyết H4 trên độ đo hiệu năng miền đích TextVQA trong điều kiện ít mẫu. Tinh chỉnh tuần tự thuần túy (B4) không đẩy nhanh khả năng học TextVQA khi thiếu nhãn; ưu thế Harmonic Mean là hệ quả bảo toàn tri thức nguồn B2, đồng thời điểm trũng âm -2.30% tại 25% củng cố thêm động lực thiết kế bộ định tuyến M1 và thí nghiệm B6.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_3233_pareto = _find_paragraph_by_prefix(doc, "Phân tích biên Pareto hai miền:")
    # Sync body captions for Hình 3.1, Hình 3.2, Hình 3.5 & prose reference
    p_f31_body = _find_paragraph_by_prefix(doc, "Hình 3.1:", start_idx=250)
    _replace_paragraph_runs(
        p_f31_body,
        [("Hình 3.1:", True, False), (" Trực quan hóa UMAP 2D biểu diễn đặc trưng thị giác của SmolVLM-500M-Base đóng băng (Z0) trên 1 588 ảnh duy nhất (794 DocVQA vs 794 TextVQA), RKHS MMD = 0.9168, Proxy A-distance = 1.9824.", False, True)],
        size_pt=12.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after_pt=6,
    )
    p_f32_body = _find_paragraph_by_prefix(doc, "Hình 3.2:", start_idx=250)
    _replace_paragraph_runs(
        p_f32_body,
        [("Hình 3.2:", True, False), (" Biểu đồ so sánh hiệu năng DocVQA ANLS, TextVQA VQA-Acc và Harmonic Mean của Z0, B1–B6, B3_2ep và M1 trên tập NEW_test.", False, True)],
        size_pt=12.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after_pt=6,
    )
    p_f35_prose = _find_paragraph_by_prefix(doc, "Hình 3.5 trực quan hóa đường cong", start_idx=250)
    _replace_paragraph_runs(
        p_f35_prose,
        [("Hình 3.5 trực quan hóa đường cong suy giảm hàm mất mát huấn luyện (training loss) của B1–B6, B3_2ep và M1, trong khi Hình 3.6 định vị các mô hình trên mặt phẳng đánh đổi hai miền DocVQA ANLS vs. TextVQA Official Accuracy trên NEW_test.", False, False)],
        size_pt=13.0,
        space_after_pt=6,
    )
    p_f35_body = _find_paragraph_by_prefix(doc, "Hình 3.5:", start_idx=250)
    _replace_paragraph_runs(
        p_f35_body,
        [("Hình 3.5:", True, False), (" Động học hội tụ hàm mất mát huấn luyện (training loss) của các cấu hình B1–B6, B3_2ep và M1 trên SmolVLM-500M-Base.", False, True)],
        size_pt=12.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after_pt=6,
    )
    _replace_paragraph_runs(
        p_3233_pareto,
        [
            ("Phân tích biên Pareto hai miền: ", True, False),
            (
                "Trên mặt phẳng (DocVQA ANLS, TextVQA Official Acc), nhóm baseline đơn LoRA đa miền 1–2 bước gồm B3 (63.25% / 52.84%, HM = 57.58%), B5 (71.36% / 48.14%, HM = 57.49%) và B4 (56.04% / 58.96%, HM = 57.46%) hội tụ quanh ngưỡng Harmonic Mean ~57.5%, còn bộ ghép cứng độc lập B6 cũng chỉ đạt 57.74% HM (63.55% / 52.90%). Khi cho phép huấn luyện đồng thời cả hai miền đủ 2 epoch từ đầu, B3_2ep đẩy cận trên toàn dữ liệu lên 64.85% HM (71.73% / 59.18%), còn ở kịch bản thích nghi mô-đun bảo toàn trọng số B2 mà không huấn luyện lại toàn bộ dữ liệu nguồn, M1 (66.50% / 56.43%, HM = 61.05%) phá vỡ hoàn toàn giới hạn đánh đổi của B3–B6 (+3.31% đến +3.59% HM).",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    # 3.3.1 Slice Diagnostics (Bảng 3.9) & 200/200 Error Taxonomy (Bảng 3.10 + Hình 3.8 + Hình 3.9) (Point #7)
    p_331_intro = _find_paragraph_by_prefix(doc, "Nhằm giải mã cơ chế đằng sau các con số tổng hợp ở Bảng 3.3")
    _replace_paragraph_runs(
        p_331_intro,
        [
            (
                "Nhằm giải mã cơ chế đằng sau các con số tổng hợp ở Bảng 3.4, đồ án tiến hành hai bước chẩn đoán hoàn chỉnh trên tập kiểm thử độc lập NEW_test: (1) phân rã hiệu năng theo phân nhóm dữ liệu (slice_error_analysis.py — Bảng 3.9 và Hình 3.7) và (2) lấy mẫu phân tầng 200 trường hợp dự đoán sai của mô hình B4 (100 DocVQA + 100 TextVQA) theo chuẩn EvalAI + LOO để kiểm tra trực quan ảnh gốc 100% (200/200 mẫu, 0 mẫu chưa gán nhãn) theo khung phân loại 7 lớp E1–E7, kèm bộ kiểm tra chéo mù đôi (Partner Blind Check Kit — Bảng 3.10, Hình 3.8 và Hình 3.9).",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )
    _replace_paragraph_runs(
        p_cap_old37,
        [("Bảng 3.9:", True, False), (" Phân tích hiệu năng chi tiết theo phân nhóm dữ liệu (Slice Diagnostics) trên tập NEW_test (EvalAI + LOO)", False, False)],
        size_pt=12.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after_pt=4,
    )
    t_slice = _find_table_by_text(doc, "sparse_1_15")
    t_slice._tbl.getparent().remove(t_slice._tbl)
    _insert_table_after(
        doc,
        p_cap_old37,
        headers=["Tập / Nhóm", "Slice", "N", "B1", "B2", "B3", "B3_2ep", "B4", "B5", "B6", "M1"],
        rows=[
            ["DocVQA — Mật độ", "sparse_1_15", "27", "62.79", "64.72", "60.32", "77.78", "65.52", "67.43", "65.80", "74.07"],
            ["DocVQA — Mật độ", "medium_16_100", "1 087", "48.15", "71.98", "67.36", "75.99", "60.64", "77.08", "70.71", "72.30"],
            ["DocVQA — Mật độ", "dense_gt100", "2 557", "40.73", "65.89", "61.53", "69.86", "53.98", "68.97", "60.48", "63.96"],
            ["DocVQA — Đáp án", "numeric", "870", "39.97", "64.43", "59.96", "68.22", "54.37", "67.90", "60.23", "64.46"],
            ["DocVQA — Đáp án", "long_3plus_words", "1 348", "44.28", "69.90", "65.72", "72.88", "57.30", "73.45", "64.58", "67.21"],
            ["TextVQA — Mật độ", "sparse_1_15", "2 814", "56.04", "39.58", "54.07", "59.79", "59.72", "48.63", "53.62", "57.15"],
            ["TextVQA — Mật độ", "medium_16_100", "1 088", "51.42", "40.52", "50.11", "57.98", "57.40", "46.96", "51.82", "55.52"],
            ["TextVQA — Câu hỏi", "where", "67", "44.78", "31.49", "43.28", "53.43", "54.33", "40.45", "48.81", "51.49"],
            ["TextVQA — Câu hỏi", "how_many_much", "118", "51.10", "27.80", "43.98", "62.20", "58.90", "41.36", "47.03", "51.02"],
            ["TextVQA — Đáp án", "numeric", "609", "63.51", "49.54", "62.23", "69.36", "67.93", "58.74", "56.62", "62.23"],
            ["TextVQA — Đồng thuận", "high_8_10", "2 208", "63.97", "48.08", "61.87", "69.22", "68.79", "57.22", "62.14", "65.41"],
            ["TextVQA — Đồng thuận", "low_le_4", "573", "32.57", "22.58", "30.86", "34.62", "35.27", "26.75", "31.75", "35.24"],
        ],
        col_widths_inches=[1.05, 0.90, 0.42, 0.51, 0.51, 0.51, 0.52, 0.51, 0.51, 0.50, 0.51],
    )

    p_slice_note = _find_paragraph_by_prefix(doc, "Phát hiện chính từ Slice Diagnostics")
    _replace_paragraph_runs(
        p_slice_note,
        [
            ("Phát hiện chính từ Slice Diagnostics (Bảng 3.9): ", True, False),
            (
                "Trên TextVQA (theo thước đo EvalAI + LOO), lợi thế chuyển giao của B4 so với B1 tập trung mạnh ở nhóm ảnh cảnh mật độ chữ trung bình medium_16_100 (+5.98%), where (+9.55%), how_many_much (+7.80%) và numeric (+4.42%), nhưng đánh đổi quên nặng tại dense_gt100 DocVQA (-11.91%). Trong khi đó, M1 Soft Router khắc phục trực tiếp nút thắt ở vùng giao thoa: đạt 74.07% tại sparse_1_15 DocVQA (vượt xa M1_hard 65.80%, +8.27%), đạt 72.30% tại medium_16_100 DocVQA (nhỉnh hơn cả B2 71.98%), giữ 63.96% tại dense_gt100, đồng thời tăng +4.10% trên cảnh nhiều chữ medium_16_100 TextVQA (55.52% vs B1 51.42%).",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    _replace_paragraph_runs(
        p_cap_old38,
        [("Bảng 3.10:", True, False), (" Phân bố hoàn chỉnh 200/200 mẫu lỗi phân tầng của mô hình B4 theo khung 7 lớp (E1–E7) trên NEW_test (0 mẫu chưa gán)", False, False)],
        size_pt=12.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after_pt=4,
    )
    t_err = _find_table_by_text(doc, "Nhiễu quang học / mờ chữ")
    _populate_table(
        t_err,
        headers=["Lớp lỗi", "Mô tả nhóm nguyên nhân (Đã kiểm tra trực quan 200/200 ảnh)", "DocVQA (N=100)", "TextVQA (N=100)", "Tổng cộng (N=200)"],
        rows=[
            ["E1", "Nhiễu quang học / mờ chữ / biến dạng góc chụp (Optical / blurring artifacts)", "11 (11.0%)", "38 (38.0%)", "49 (24.5%)"],
            ["E2", "Nhầm lẫn ngữ cảnh vật thể – chữ / sai chọn thực thể (Scene-object reasoning)", "7 (7.0%)", "28 (28.0%)", "35 (17.5%)"],
            ["E3", "Sai duyệt bố cục 2D / bảng biểu / cặp khóa-giá trị (Spatial grid traversal)", "65 (65.0%)", "2 (2.0%)", "67 (33.5%)"],
            ["E4", "Sai lệch định dạng / số ít-nhiều / cắt ghép cụm từ (Formatting mismatch)", "12 (12.0%)", "13 (13.0%)", "25 (12.5%)"],
            ["E5", "Giới hạn trần của bộ OCR / chữ quá nhỏ mất khả năng nhận diện ngoài ảnh", "0 (0.0%)", "4 (4.0%)", "4 (2.0%)"],
            ["E6", "Mơ hồ đáp án chuẩn / mâu thuẫn giữa các người gán nhãn tham chiếu", "0 (0.0%)", "11 (11.0%)", "11 (5.5%)"],
            ["E7", "Cắt cụt chuỗi sinh token (max_new_tokens=32) / suy giảm khi nén độ phân giải", "5 (5.0%)", "4 (4.0%)", "9 (4.5%)"],
            ["Tổng", "Đã kiểm tra trực quan & xác nhận đầy đủ (Chưa gán: 0 / 200)", "100 (100.0%)", "100 (100.0%)", "200 (100.0%)"],
        ],
        col_widths_inches=[0.60, 2.75, 1.00, 1.00, 1.05],
    )

    p_fig38_cap = _find_paragraph_by_prefix(doc, "Hình 3.8:", start_idx=250)
    _replace_paragraph_runs(
        p_fig38_cap,
        [("Hình 3.8:", True, False), (" Phân bố hoàn chỉnh khung phân loại lỗi 7 lớp (E1–E7) cho 200/200 mẫu lỗi phân tầng của mô hình B4 trên NEW_test.", False, True)],
        size_pt=12.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after_pt=6,
    )

    p_err_note = _find_paragraph_by_prefix(doc, "Nhận định sơ bộ từ phân loại lỗi tự động")
    _replace_paragraph_runs(
        p_err_note,
        [
            ("Kết quả rà soát trực quan 200/200 mẫu lỗi và Thiết kế kiểm tra chéo mù đôi (Bảng 3.10, Hình 3.8 & Hình 3.9): ", True, False),
            (
                "Sau khi loại bỏ sai số giả tạo của hàm chấm điểm cũ, số lỗi định dạng bề mặt E4 trên TextVQA đã giảm mạnh từ 40 mẫu xuống còn 13 mẫu (13.0%), bộc lộ đúng nguyên nhân gốc sau khi kiểm tra trực quan toàn bộ 200/200 ảnh gốc từ three-splits (0 mẫu chưa gán): (i) Trên DocVQA, 65.0% lỗi tập trung ở lớp E3 (sai duyệt cấu trúc bảng biểu hai chiều, lệch dòng/cột trên hóa đơn và biểu mẫu dày đặc), phản ánh trực tiếp hệ quả quên cấu trúc không gian 2D sau khi chuyển giao sang TextVQA; (ii) Trên TextVQA, hai nút thắt chi phối là E1 (38.0% — chữ cong, mờ quang học, chữ nhỏ trên biển báo) và E2 (28.0% — chọn nhầm thực thể chữ cạnh tranh trong cảnh phức tạp), bên cạnh 11.0% (E6) do bất đồng thuận nhãn gốc. Ngoài bản tổng hợp hoàn chỉnh (error_taxonomy_200_B4.csv), nhóm thiết kế riêng bộ công cụ rà soát ngoại tuyến không phụ thuộc máy chủ (EVALUATION/ALT_THREE_SPLITS/results/test/error_review_kit/) gồm 200 ảnh gốc, 13 bảng tổng hợp ảnh và 2 giao diện trình duyệt tách biệt cho từng thành viên (partner_1_tung_110.html và partner_2_tai_110.html, giao thoa 20 mẫu ngẫu nhiên để tính hệ số đồng thuận liên quan sát viên Cohen's kappa via summarize_error_taxonomy.py --merge_partner_csvs).",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    # Embed Hình 3.9 qualitative E1-E7 collage right after p_err_note!
    collage_path = _PROJECT_ROOT / "EVALUATION/ALT_THREE_SPLITS/results/test/error_review_kit/qualitative_examples_E1_to_E7.png"
    _insert_image_and_caption(
        p_err_note,
        collage_path,
        "Hình 3.9:",
        "Minh họa trực quan các trường hợp lỗi điển hình trên tập kiểm thử độc lập NEW_test đại diện cho đầy đủ 7 nhóm nguyên nhân E1–E7 của mô hình B4.",
        width_inches=6.0,
    )

    # 3.4 Tiểu kết chương 3 (Points #4, #5, #6, #7, #8)
    p_34_intro = _find_paragraph_by_prefix(doc, "Chương 3 đã hoàn tất đánh giá thực nghiệm")
    _replace_paragraph_runs(
        p_34_intro,
        [
            (
                "Chương 3 đã hoàn tất đánh giá thực nghiệm trên mô hình nền tảng gọn nhẹ SmolVLM-500M-Base (thuần 16-bit, seed = 42) trên cả NEW_validation lẫn tập kiểm thử độc lập NEW_test (3 671 DocVQA và 3 980 TextVQA) theo thước đo chuẩn hóa EvalAI + LOO và kiểm định phân cụm:",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=4,
    )
    p_34_h1 = _find_paragraph_by_prefix(doc, "H1 (Phân tách miền tiềm ẩn):")
    _replace_paragraph_runs(
        p_34_h1,
        [("H1 (Phân tách miền tiềm ẩn): ", True, False), ("Xác nhận hoàn toàn (RKHS MMD = 0.9168, Proxy A-distance = 1.9824, 99.56%) cùng mức neo Z0 trên NEW_test là 0.84% DocVQA ANLS và 24.08% TextVQA Official Acc (dư địa lớn để đo chuyển giao, không suy diễn độ sạch tiền huấn luyện từ Z0).", False, False)],
        size_pt=13.0,
        space_after_pt=4,
    )
    p_34_h2 = _find_paragraph_by_prefix(doc, "H2 (Chuyển giao OOD từ tài liệu")
    _replace_paragraph_runs(
        p_34_h2,
        [("H2 (Chuyển giao OOD từ tài liệu sang cảnh tự nhiên): ", True, False), ("Xác nhận hoàn toàn (B2 đạt 39.77% TextVQA Official Acc, +15.69% so với Z0, cluster p = 0.0002, nhưng dưới B1 = 54.68%).", False, False)],
        size_pt=13.0,
        space_after_pt=4,
    )
    p_34_h3 = _find_paragraph_by_prefix(doc, "H3 (Đánh đổi Transfer Gain")
    _replace_paragraph_runs(
        p_34_h3,
        [("H3 (Đánh đổi Transfer Gain – Forgetting & Bất đối xứng): ", True, False), ("Xác nhận hoàn toàn (B4 đạt TG = +4.28% lên 58.96% với p = 0.0002 nhưng chịu FR = +11.65%; đảo chiều B5 tạo chuyển giao ngược FR = -3.67% lên 71.36% DocVQA ANLS nhưng giảm -6.55% TextVQA).", False, False)],
        size_pt=13.0,
        space_after_pt=4,
    )
    p_34_h4 = _find_paragraph_by_prefix(doc, "H4 (Hiệu quả học ít mẫu")
    _replace_paragraph_runs(
        p_34_h4,
        [("H4 (Ưu thế chuyển giao ít mẫu trên TextVQA 1%–25%): ", True, False), ("BỊ BÁC BỎ theo tiêu chí đăng ký trước — hiệu năng TextVQA đơn miền của B4 không cải thiện tại 1%–10% (-0.63% đến -0.43%, p = 0.358–0.502) và giảm có ý nghĩa tại 25% (-2.30%, p = 0.0006), chỉ dương ở 100% (+4.28%, p = 0.0002); ưu thế Harmonic Mean bắt nguồn từ bảo toàn điểm nguồn B2.", False, False)],
        size_pt=13.0,
        space_after_pt=4,
    )
    p_34_h5 = _find_paragraph_by_prefix(doc, "H5 (Huấn luyện gộp B3")
    _replace_paragraph_runs(
        p_34_h5,
        [("H5 (Huấn luyện gộp B3 / B3_2ep & Kiến trúc Dual-LoRA Soft Router M1): ", True, False), ("B3 (1 epoch) giảm quên xuống FR = +4.44% nhưng chịu -1.84% TextVQA (p = 0.0030) do tiếp xúc 0.5x/miền; khi nâng lên 2 epoch đồng ngân sách (B3_2ep), huấn luyện gộp đạt 64.85% HM (71.73% DocVQA / 59.18% TextVQA, p = 0.0002). Ở chế độ mô-đun bảo toàn B2 không huấn luyện lại dữ liệu nguồn, M1 (Soft Router + 1:4 Anchor) đạt đỉnh 61.05% HM (66.50% DocVQA với FR = +1.19% p = 0.0634 không khác biệt B2; 56.43% TextVQA với TG = +1.75% p = 0.0096), vượt trội B6 Hard Router (57.74% HM, p = 0.0002) và M1_hard (59.67% HM).", False, False)],
        size_pt=13.0,
        space_after_pt=6,
    )

    # ------------------------------------------------------------------
    # 7. Chương IV (19 models, Dual-LoRA live, fresh screenshots) & KẾT LUẬN
    # ------------------------------------------------------------------
    p_41_intro = _find_paragraph_by_prefix(doc, "Nhằm trực quan hóa năng lực")
    _replace_paragraph_runs(
        p_41_intro,
        [
            (
                "Nhằm trực quan hóa năng lực đọc hiểu văn bản liên miền và minh họa trực tiếp hiện tượng chuyển giao – quên tri thức giữa toàn bộ 11 cấu hình chính đã hoàn tất ở Chương 3, hệ thống ứng dụng CrossVQA Demo (thư mục DEMO/) đã được xây dựng hoàn chỉnh theo hai pha: Pha 1 (Gradio 6 trên lõi dùng chung DEMO/core/) và Pha 2 (FastAPI OpenAPI 3.1 tại DEMO/api/). Bộ máy suy luận DEMO/core/engine.py hỗ trợ đầy đủ 19 cấu hình (Z0, B1–B5, B3_2ep, B6, B6_soft, M1, M1_hard và 8 điểm ít mẫu B1/B4 1%–25%) từ kho gamusa/crossvqa-checkpoints (hai nhánh ebs64_v2 và ebs64_v2_b3_2ep), kết hợp cơ chế nạp nóng PEFT LoRA đơn và mô-đun CrossVQADualAdapterModel cô lập cho B6/M1 kèm trọng số định tuyến thời gian thực [w_doc, w_scene]; các nhánh Future Work (M2, M3, Given-OCR) tiếp tục được tách biệt khỏi triển khai demo. Bảng 4.1 tóm tắt năm tầng kiến trúc.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    t41_final = _find_table_by_text(doc, "CrossVQAEngine & Preprocessor")
    _populate_table(
        t41_final,
        headers=["Tầng kiến trúc", "Thành phần kỹ thuật (DEMO/)", "Chức năng & Thông số vận hành thực tế"],
        rows=[
            [
                "1. Tầng giao diện người dùng (Gradio UI)",
                "Gradio 6.33 Web App (DEMO/app.py, DEMO/ui/)",
                "Gồm 4 tab chuyên biệt (Interactive VQA, Cross-Domain Arena với 4 preset B6/M1/B3_2ep, Few-Shot Scaling, Thesis Benchmark Dashboard 11 cấu hình), đồng bộ ảnh xuyên suốt qua gr.State và lưu 5 ảnh truy cập gần nhất.",
            ],
            [
                "2. Tầng dịch vụ lập trình REST (FastAPI)",
                "FastAPI + Uvicorn (DEMO/serve_api.py, DEMO/api/)",
                "Cung cấp 7 endpoint chuẩn OpenAPI 3.1 với Pydantic v2, xử lý bất đồng bộ qua threadpool, hỗ trợ CORS, trả về router_weights cho Dual-LoRA và tùy chọn --mount-gradio.",
            ],
            [
                "3. Tầng lõi suy luận dùng chung",
                "CrossVQAEngine & Preprocessor (DEMO/core/engine.py, preprocessor.py)",
                "Chuyển đổi nóng 14 LoRA chuẩn (~36.58 MB) + Z0 (disable_adapter) trên một backbone chung và chạy trực tiếp Dual-LoRA CrossVQADualAdapterModel (B6/B6_soft, M1/M1_hard, ~33.72 MB) trên backbone cô lập, bảo vệ đồng thời bằng threading.Lock().",
            ],
            [
                "4. Tầng quản lý kho & bảo mật Hub",
                "CheckpointRegistry & Hub Status Checker (DEMO/core/registry.py, configs/models_registry.yaml)",
                "Kiểm tra trạng thái public/private và quyền đọc HF_TOKEN theo thời gian thực (OK / WARNING / ERROR), tải lười theo khóa dùng chung (B6/M1) và lưu đệm cục bộ tại DEMO/.cache/checkpoints/.",
            ],
            [
                "5. Tầng đóng gói, môi trường & kiểm thử",
                "Conda (DEMO/environment.yml), Docker, export_hf_space.py & pytest (DEMO/tests/)",
                "Cô lập môi trường Conda crossvqa-demo (Python 3.12, PYTHONNOUSERSITE=1, torch+cu126), đóng gói Dockerfile / docker-compose.yml / Hugging Face Spaces bundle (kèm TRAIN/src/adapters.py) và bộ kiểm thử tự động DEMO/tests.",
            ],
        ],
        col_widths_inches=[1.55, 1.85, 3.0],
    )

    p_41_res_final = _find_paragraph_by_prefix(doc, "Về hiệu quả tài nguyên và trải nghiệm triển khai", start_idx=150)
    _replace_paragraph_runs(
        p_41_res_final,
        [
            (
                "Về hiệu quả tài nguyên và trải nghiệm triển khai, ứng dụng tự động tách biệt thời gian tải mô hình/adapter lần đầu (load_ms) khỏi độ trễ suy luận thuần túy (latency_ms), hiển thị thanh tiến trình qua gr.Progress(track_tqdm=True) cùng nút nạp trước Preload Backbone + Default (B4). Kiểm chứng thực tế trên GPU NVIDIA GeForce RTX 3050 Ti Laptop (4 GB VRAM, độ chính xác bfloat16, longest_edge = 1 536 px) cho thấy cả các adapter PEFT đơn lẫn Dual-LoRA (B6, M1) đều vận hành ổn định với độ trễ ~0.76–3.22 giây/lượt. Dịch vụ FastAPI chuẩn hóa đầy đủ 7 endpoint REST (Bảng 4.2).",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    t42_final = _find_table_by_text(doc, "GET /v1/models")
    _populate_table(
        t42_final,
        headers=["Phương thức & Đường dẫn", "Đầu vào", "Phản hồi & Cơ chế xử lý"],
        rows=[
            ["GET /health", "Tùy chọn ?refresh_hub=true", "Trả về HealthResponse: thiết bị (cuda/cpu), dtype, trạng thái bộ nhớ backbone, danh sách adapter đã cache/nạp và trạng thái Hub."],
            ["GET /v1/hub-status", "Tùy chọn ?refresh=true", "Kiểm tra trực tiếp quyền truy cập và tính công khai/riêng tư của kho gamusa/crossvqa-checkpoints (ẩn hoàn toàn HF_TOKEN)."],
            ["GET /v1/models", "Tùy chọn ?group=main|few_shot", "Liệt kê toàn bộ 19 cấu hình (11 main gồm B3_2ep, B6, M1 + 8 few-shot) kèm điểm chuẩn NEW_test và cờ is_cached."],
            ["POST /v1/preload", "JSON {\"model_keys\": [\"B4\", \"M1\"]}", "Nạp sẵn SmolVLM-500M-Base và danh sách LoRA/Dual-LoRA vào VRAM/RAM; trả về HTTP 503 nếu Hub bị chặn truy cập."],
            ["POST /v1/predict", "Multipart (image, question, model_key, max_new_tokens, ground_truths)", "Chạy suy luận đơn mô hình qua run_in_threadpool; trả về PredictResponse gồm đáp án, latency_ms, load_ms, router_weights ([w_doc, w_scene]) và ANLS/VQA-Acc (nếu có nhãn)."],
            ["POST /v1/compare", "Multipart (image, question, model_keys, ...)", "Chạy tuần tự nhiều cấu hình (preset mặc định Z0,B1,B2,B4,B6,M1) và cô lập lỗi từng mô hình."],
            ["GET /v1/benchmark", "Không có", "Phục vụ dữ liệu định lượng đã kiểm chứng từ CROSSVQA_RESULTS_TO_DATE.json (11 cấu hình chính, Few-Shot và Domain Gap)."],
        ],
        col_widths_inches=[1.7, 1.8, 2.9],
    )

    p_flow1_final = _find_paragraph_by_prefix(doc, "Tab 1 (Interactive VQA)", start_idx=150)
    _replace_paragraph_runs(
        p_flow1_final,
        [
            ("Tab 1 (Interactive VQA) & Lưu giữ ảnh xuyên tab: ", True, False),
            (
                "Người dùng tải lên ảnh tài liệu hoặc ảnh cảnh, nhập câu hỏi tự nhiên và chọn bất kỳ cấu hình nào trong 19 mô hình. Hệ thống giữ nguyên ảnh đang xét xuyên suốt Tab 1–3 và lưu 5 ảnh truy cập gần nhất (Recently Accessed Images). Khi truyền đáp án tham chiếu chuẩn (ví dụ schenker | schenker | schenker), giao diện tính trực tiếp ANLS và VQA-Accuracy theo chuẩn EvalAI + 10-way LOO. Trên mẫu textvqa_680 (Hình 4.1), B4 dự đoán chính xác 'schenker' (3 222.1 ms, ANLS 100.00%, VQA-Acc 100.00%).",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    p_tab3_flow = _find_paragraph_by_prefix(doc, "Tab 2 (Cross-Domain Arena)")
    _replace_paragraph_runs(
        p_tab3_flow,
        [
            ("Tab 2 (Cross-Domain Arena) & Tab 3 (Few-Shot Scaling): ", True, False),
            (
                "Trên cùng ảnh textvqa_680 (Hình 4.2), Tab 2 chạy đối chứng trực tiếp 6 cấu hình cốt lõi Z0, B1, B2, B4, B6 và M1 trong ~0.76–2.34 giây/mô hình: Z0 không đọc được nhãn (rỗng), B1 đọc 'cargolux' theo chữ lớn trên đuôi máy bay, B2 đọc 'LXSCV', B4 đạt 'schenker' (100.00%); đồng thời bộ định tuyến Dual-LoRA bộc lộ sự khác biệt rõ rệt giữa chế độ cứng B6 ([w=0.00/1.00], 'carolgoulux') và phối trộn mềm liên tục M1 ([w=0.06/0.94] nhờ label smoothing epsilon = 0.08, 'carolgoux') trên bối cảnh nhiều chữ cạnh tranh. Trên Tab 3 (Hình 4.3), đối chứng ít mẫu 1%–100% cho thấy cả B1 lẫn B4 còn dao động ở vùng 1%–25% ('cargolux'/'lx-scv'/'jetes') trước khi B4 hội tụ tới 'schenker' (100.0/100.0) ở mức 100%, nhất quán với kết quả bác bỏ H4 tại Bảng 3.8.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    p_ch4_fig42_body = _find_paragraph_by_prefix(doc, "Hình 4.2:", start_idx=250)
    _replace_paragraph_runs(
        p_ch4_fig42_body,
        [("Hình 4.2:", True, False), (" Giao diện so sánh đối chứng song song (Tab 2 — Cross-Domain Arena) giữa Z0, B1, B2, B4, B6 và M1 kèm trọng số định tuyến [w_doc/w_scene] trên mẫu textvqa_680.", False, True)],
        size_pt=12.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after_pt=6,
    )

    p_k1 = _find_paragraph_by_prefix(doc, "1. Định lượng khoảng cách miền")
    _replace_paragraph_runs(
        p_k1,
        [
            ("1. Định lượng khoảng cách miền & thiết lập mốc Z0 (H1): ", True, False),
            (
                "Phân tích toàn diện 84 414 câu hỏi cho thấy sự phân kỳ sâu sắc giữa DocVQA và TextVQA về độ phân giải (3.80 vs 0.78 MP), mật độ chữ (158 vs 10 token OCR), tỷ lệ khung hình và bản chất trích xuất; đồng thời chứng minh phân tách tuyến tính rõ nét trên SmolVLM-500M-Base (RKHS MMD = 0.9168, Proxy A-distance = 1.9824, 99.56%) cùng mức neo Z0 trên NEW_test (0.84% DocVQA ANLS / 24.08% TextVQA Official Acc) cung cấp dư địa đo lường rộng hơn hẳn Qwen2-VL-2B đã chạm trần 0.9458 (không suy diễn độ sạch tiền huấn luyện từ Z0).",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )
    p_k2 = _find_paragraph_by_prefix(doc, "2. Chuẩn hóa dữ liệu không tổn hao")
    _replace_paragraph_runs(
        p_k2,
        [
            ("2. Chuẩn hóa dữ liệu & giao thức phân tách ALT_THREE_SPLITS: ", True, False),
            (
                "Hợp nhất 11 bất đồng cấu trúc vào lược đồ 15 cột trên Hugging Face; xử lý 523 bridge documents (13 798 câu hỏi), 81 outlier +3.0 sigma và 85 cặp ảnh gần trùng lặp (pHash + DSU ở ngưỡng d_H <= 3), đạt 0 rò rỉ trong phạm vi các khóa định danh (ucsf_document_id, image_id) và ngưỡng pHash đã kiểm định.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )
    p_k3 = _find_paragraph_by_prefix(doc, "3. Hệ thống thực nghiệm đối chứng")
    _replace_paragraph_runs(
        p_k3,
        [
            ("3. Kết quả thực nghiệm & kiểm định phân cụm trên NEW_test (Z0, B1–B6, B3_2ep, M1): ", True, False),
            (
                "Hoàn tất đánh giá toàn diện 11 cấu hình trên NEW_test theo chuẩn EvalAI + LOO với kiểm định hoán vị ghép cặp theo cụm (G = 602 / G = 2 537): trên nhóm cơ sở, B4 đạt đỉnh liên tiếp TextVQA 58.96% (TG = +4.28%, p = 0.0002) kèm FR = +11.65%, B5 đảo chiều đạt 71.36% DocVQA ANLS (FR = -3.67%), B3 (1 epoch) giảm quên (FR = +4.44%) nhưng thiếu tiếp xúc 0.5x/miền trước khi B3_2ep (2 epoch, 2 212 bước) chứng minh cận trên đồng thời đạt 64.85% HM (71.73% DocVQA / 59.18% TextVQA, p = 0.0002), đồng thời BÁC BỎ Giả thuyết H4 trên ít mẫu TextVQA 1%–25% (-0.43% đến -2.30%, p = 0.0006 tại 25%). Trong nhóm mô-đun bảo toàn trọng số B2, M1 (Dual-LoRA + Soft Router + 1:4 Anchor) đạt Harmonic Mean cao nhất 61.05% (66.50% DocVQA với FR = +1.19% p = 0.0634 n.s.; 56.43% TextVQA với +1.75% TG p = 0.0096), vượt trội rõ rệt so với B6 Hard Router (57.74% HM, p = 0.0002) và M1_hard (59.67% HM).",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )
    p_k4 = _find_paragraph_by_prefix(doc, "4. Thư viện mô-đun hóa")
    _replace_paragraph_runs(
        p_k4,
        [
            ("4. Phân tích lỗi 200/200 hoàn chỉnh, ứng dụng DEMO/ (19 mô hình) & nguyên mẫu Future Work: ", True, False),
            (
                "Hoàn thành 100% kiểm tra trực quan 200/200 mẫu lỗi B4 (E3 65% DocVQA; E1 38% & E2 28% TextVQA; E4 giảm còn 13% sau EvalAI) kèm bộ công cụ kiểm tra mù đôi cho thành viên; nâng cấp ứng dụng Gradio/FastAPI DEMO/ vận hành trực tiếp toàn bộ 19 cấu hình gồm Dual-LoRA (B6, M1) kèm trọng số định tuyến; đồng bộ 172 tệp trọng số/log (1 868.01 MB) lên gamusa/crossvqa-checkpoints; đồng thời cô lập rõ M2, M3 và Given-OCR ở dạng nguyên mẫu mã nguồn Future Work đã kiểm thử đơn vị.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_rec1 = _find_paragraph_by_prefix(doc, "Về kiểm soát dữ liệu và mô hình nền:")
    _replace_paragraph_runs(
        p_rec1,
        [
            ("Về kiểm soát dữ liệu và chọn mô hình nền: ", True, False),
            (
                "Mọi bài toán VQA đa tài liệu cần bắt buộc nhóm nguyên tử theo ucsf_document_id và image_id kết hợp lọc pHash + DSU ở ngưỡng Hamming kiểm soát để tránh rò rỉ đánh giá; đồng thời dùng điểm Zero-Shot Z0 để đo dư địa cải thiện thực nghiệm chứ không suy luận tình trạng sạch hay rò rỉ của tập dữ liệu tiền huấn luyện.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    p_lim = _find_paragraph_by_prefix(doc, "Thứ nhất, do giới hạn ngân sách GPU")
    _replace_paragraph_runs(
        p_lim,
        [
            (
                "Thứ nhất, toàn bộ thực nghiệm chạy trên một hạt giống cố định (seed = 42), nên khoảng tin cậy phản ánh độ bất định lấy mẫu ở cấp cụm trên tập kiểm thử chứ chưa đo phương sai tối ưu hóa đa seed. Thứ hai, dù đã hoàn tất B3_2ep (2 epoch), B6 và M1 trên GPU L4, các nhánh mở rộng bậc cao M2 (MK-MMD/InfoNCE), M3 (Curriculum 3D) và Given-OCR hiện mới dừng ở mức nguyên mẫu mã nguồn đã kiểm thử đơn vị trên CPU (Future Work) và chưa được đánh giá trên GPU quy mô đầy đủ.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_fut1 = _find_paragraph_by_prefix(doc, "1. Huấn luyện GPU và đánh giá chính thức bộ kiến trúc")
    _replace_paragraph_runs(
        p_fut1,
        [
            ("1. Đánh giá chuyển giao trên mô hình nền tảng quy mô lớn hơn (SmolVLM-2.2B & Qwen2-VL-2B): ", True, False),
            (
                "Mở rộng từ mốc đối chứng ban đầu trên Qwen2-VL-2B và SmolVLM-Base sang tinh chỉnh có kiểm soát bằng QLoRA 4-bit chọn lọc nhằm định lượng tác động của dung lượng tham số đối với đánh đổi Transfer Gain – Forgetting Rate.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )
    p_fut2 = _find_paragraph_by_prefix(doc, "2. Thực hiện đầy đủ chuỗi nghiên cứu loại trừ")
    _replace_paragraph_runs(
        p_fut2,
        [
            ("2. Mở rộng kiểm chứng các nguyên mẫu M2, M3, Given-OCR và InfoNCE sau khi hoàn thành đồ án: ", True, False),
            (
                "Đánh giá có kiểm soát vai trò căn chỉnh phân phối MK-MMD / InfoNCE (M2), biến đổi giả lập phối cảnh 3D theo giáo trình (M3) và đầu vào hỗ trợ OCR không gian (Given-OCR) trên nền kết quả chuẩn hóa của B6 và M1.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )
    p_fut3 = _find_paragraph_by_prefix(doc, "3. Mở rộng đa hạt giống", start_idx=300)
    _replace_paragraph_runs(
        p_fut3,
        [
            ("3. Mở rộng đa hạt giống (multi-seed) và khái quát hóa đa kiến trúc: ", True, False),
            (
                "Bổ sung thực nghiệm đa seed (42, 123, 999) cho các cấu hình train, đồng thời thử nghiệm tính chuyển giao của Dual-LoRA trên các xương sống VLM hiện đại khác hoặc sang cặp miền mới (biểu đồ ChartQA, văn bản đa ngôn ngữ).",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )
    p_fut4 = _find_paragraph_by_prefix(doc, "4. Hoàn tất gán nhãn trực quan E1–E7")
    _replace_paragraph_runs(
        p_fut4,
        [
            ("4. Khai thác kết quả đồng thuận mù đôi lỗi E1–E7 và nâng cấp hậu xử lý: ", True, False),
            (
                "Thu thập nhãn đối chứng độc lập từ cả hai thành viên qua Partner Review Kit để tính hệ số Cohen's kappa chính thức, cải thiện chất lượng nhận dạng ký tự nhỏ / bố cục bảng 2D (E1, E3 — chiếm 58% tổng mẫu lỗi B4) và mở rộng dịch vụ DEMO/ lên hạ tầng đám mây đa người dùng.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))

    # Replace stale Ch 3 benchmark PNGs & Ch 4 DEMO PNGs inside word/media/
    fig_test = _PROJECT_ROOT / "EVALUATION/ALT_THREE_SPLITS/figures/test"
    ss_dir = _PROJECT_ROOT / "DEMO/assets/screenshots"
    media_replacements = {
        "media/image8.png": fig_test / "fig_baseline_grouped_bars.png",
        "media/image9.png": fig_test / "fig_transfer_vs_forgetting.png",
        "media/image10.png": fig_test / "fig_few_shot_learning_curve.png",
        "media/image11.png": fig_test / "fig_training_dynamics.png",
        "media/image12.png": fig_test / "fig_pareto_tradeoff.png",
        "media/image13.png": fig_test / "fig_subgroup_breakdown.png",
        "media/image14.png": fig_test / "fig_error_taxonomy_B4.png",
        "media/image15.png": ss_dir / "tab1_single_vqa.png",
        "media/image16.png": ss_dir / "tab2_arena.png",
        "media/image17.png": ss_dir / "tab3_few_shot.png",
        "media/image18.png": ss_dir / "tab4_benchmarks.png",
        "media/image19.png": ss_dir / "fastapi_swagger_docs.png",
    }
    _postprocess_docx_zip(output_path, media_replacements=media_replacements, remove_wip_header=remove_wip_header)
    return output_path


def validate_thesis_docx(orig_path: Path, new_path: Path, remove_wip_header: bool = False) -> None:
    with zipfile.ZipFile(orig_path) as z_old, zipfile.ZipFile(new_path) as z_new:
        old_xml = z_old.read("word/document.xml")
        new_xml = z_new.read("word/document.xml")
        old_omath = old_xml.count(b"<m:oMath")
        new_omath = new_xml.count(b"<m:oMath")
        settings_xml = z_new.read("word/settings.xml").decode("utf-8")

    assert new_omath >= old_omath, f"oMath count shrank unexpectedly: {new_omath} < {old_omath}"
    assert "updateFields" in settings_xml, "Missing updateFields in word/settings.xml"

    new_doc = docx.Document(str(new_path))
    full_text = "\n".join(p.text for p in new_doc.paragraphs)
    for t in new_doc.tables:
        NS_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        full_text += "\n" + "".join(el.text or "" for el in t._tbl.iter(f"{NS_W}t"))

    forbidden = [
        "LUẬN ÁN TỐT NGHIỆP",
        "Tôi xin cam đoan",
        "nền tảng tinh khiết",
        "xác nhận có điều kiện",
        "Chờ kiểm tra trực quan (E1 / E2 / E3 qua Notebook 01)",
        "144/200 mẫu lỗi của B4",
        "DANH MỤC THUẬT NGỮ VÀ CHỮ VIẾT TẮT",
        "đang xếp hàng chờ thực thi GPU",
        "đang chờ lượt chạy Colab",
        "Dự kiến bổ sung",
        "đối chứng điều kiện chưa chạy là B3",
    ]
    for f_txt in forbidden:
        assert f_txt not in full_text, f"Forbidden stale phrase still present: {f_txt!r}"

    required = [
        "ĐỒ ÁN TỐT NGHIỆP ĐẠI HỌC",
        "BẢNG PHÂN CHIA CÔNG VIỆC",
        "TÓM TẮT ĐỒ ÁN",
        "BÁC BỎ Giả thuyết H4",
        "64.85%",
        "71.73%",
        "59.18%",
        "B3_2ep",
        "58.96%",
        "61.05%",
        "66.50%",
        "56.43%",
        "57.74%",
        "49 (24.5%)",
        "Hình 3.9:",
        "biểu đồ ChartQA, văn bản đa ngôn ngữ",
    ]
    for r_txt in required:
        assert r_txt in full_text, f"Required updated phrase missing: {r_txt!r}"

    hdr_txt = " ".join(p.text.strip() for p in new_doc.sections[1].header.paragraphs if p.text.strip())
    if remove_wip_header:
        assert "WIP" not in hdr_txt and "NOT FINAL" not in hdr_txt, f"WIP header was not removed: {hdr_txt!r}"
    else:
        assert "WIP" in hdr_txt and "NOT FINAL" in hdr_txt, f"Expected WIP header to be preserved, got: {hdr_txt!r}"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Update CrossVQA thesis DOCX report.")
    parser.add_argument("--mode", choices=["thesis", "demo"], default="thesis", help="Report build mode (default: thesis).")
    parser.add_argument("--input", default=None, help="Source report path relative to repo root.")
    parser.add_argument("--output", default=None, help="Output report path relative to repo root.")
    parser.add_argument("--screenshots-dir", default="DEMO/assets/screenshots", help="Screenshots directory (demo mode).")
    parser.add_argument("--remove-wip-header", action="store_true", help="Remove 'WIP - NOT FINAL' from Section 1 header for final Dec 17 submission.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.mode == "demo":
        in_rel = args.input or "20261206 - CrossVQAReport.docx"
        out_rel = args.output or datetime.now().strftime("%Y%m%d - %H%M - CrossVQAReport.docx")
        in_path = _PROJECT_ROOT / in_rel
        out_path = Path(out_rel) if Path(out_rel).is_absolute() else (_PROJECT_ROOT / out_rel)
        ss_dir = _PROJECT_ROOT / args.screenshots_dir
        written = update_report(in_path, out_path, ss_dir)
        validate_output_docx(in_path, written, expected_new_images=5)
        print(f"Updated and validated demo report: {written.relative_to(_PROJECT_ROOT)}")
        return

    in_rel = args.input or "20261208 - 0221 - CrossVQAReport.docx"
    out_rel = args.output or "CrossVQA_Report.docx"
    in_path = _PROJECT_ROOT / in_rel
    out_path = Path(out_rel) if Path(out_rel).is_absolute() else (_PROJECT_ROOT / out_rel)
    written = build_final_thesis_report(in_path, out_path, remove_wip_header=bool(args.remove_wip_header))
    validate_thesis_docx(in_path, written, remove_wip_header=bool(args.remove_wip_header))
    disp_path = written.relative_to(_PROJECT_ROOT) if written.is_relative_to(_PROJECT_ROOT) else written
    print(f"Built and validated thesis report: {disp_path} (remove_wip_header={args.remove_wip_header})")


if __name__ == "__main__":
    main()
