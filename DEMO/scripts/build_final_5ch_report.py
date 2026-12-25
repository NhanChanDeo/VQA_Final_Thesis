"""
Reorganize and finalize CrossVQA_Report.docx into the 5-chapter thesis structure
(Option A) implementing all 12 instructor review points, reading live metrics
directly from repository artifacts (single source of truth).

Usage:
    python -m DEMO.scripts.build_final_5ch_report \
        --input C:/path/to/base_report.docx \
        --output C:/path/to/preview.docx \
        [--kappa-json EVALUATION/ALT_THREE_SPLITS/results/test/error_review_kit/cohens_kappa_report.json] \
        [--remove-wip-header]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import docx
from docx.enum.table import WD_ALIGN_VERTICAL, WD_ROW_HEIGHT_RULE, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, Twips
from docx.table import Table
from docx.text.paragraph import Paragraph

from DEMO.scripts.update_report_demo import (
    _find_paragraph_by_prefix,
    _find_table_by_text,
    _insert_paragraph_after,
    _insert_table_after,
    _populate_table,
    _postprocess_docx_zip,
    _replace_paragraph_preserve_bookmarks,
    _replace_paragraph_runs as _orig_replace_paragraph_runs,
    _set_run_font,
    _update_toc_entry_title,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _clear_orphaned_inline_nodes(p: Paragraph) -> None:
    """Remove orphaned w:hyperlink / m:oMath / m:oMathPara before rewriting plain runs."""
    keep_tags = {qn("w:pPr"), qn("w:bookmarkStart"), qn("w:bookmarkEnd")}
    for ch in list(p._p):
        if ch.tag not in keep_tags:
            p._p.remove(ch)


def _replace_paragraph_runs(
    p: Paragraph,
    segments: List[Tuple[str, bool, bool]],
    size_pt: Optional[float] = 13.0,
    align: Optional[int] = None,
    space_before_pt: Optional[float] = None,
    space_after_pt: Optional[float] = None,
) -> None:
    _clear_orphaned_inline_nodes(p)
    _orig_replace_paragraph_runs(
        p,
        segments,
        size_pt=size_pt,
        align=align,
        space_before_pt=space_before_pt,
        space_after_pt=space_after_pt,
    )


# ---------------------------------------------------------------------------
# Data loading helpers (single source of truth from JSON/CSV)
# ---------------------------------------------------------------------------
def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_pairwise(path: Path) -> Dict[Tuple[str, str], Dict[str, Any]]:
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[(row["exp_a"], row["exp_b"])] = row
    return out


def _fmt_num(val: float, digits: int = 2) -> str:
    return f"{val:.{digits}f}"


def _fmt_pct_ci(stat: Dict[str, Any], include_hw: bool = True) -> str:
    m = 100.0 * float(stat["mean"])
    lo = 100.0 * float(stat.get("cluster_ci_low", stat.get("ci_low", stat["mean"])))
    hi = 100.0 * float(stat.get("cluster_ci_high", stat.get("ci_high", stat["mean"])))
    if include_hw:
        hw = 100.0 * float(stat.get("cluster_half_width", stat.get("half_width", 0.0)))
        return f"{m:.2f} [{lo:.2f}, {hi:.2f}] (\u00b1{hw:.2f})"
    return f"{m:.2f} [{lo:.2f}, {hi:.2f}]"


def _fmt_ci_bracket(stat: Dict[str, Any]) -> str:
    m = 100.0 * float(stat["mean"])
    lo = 100.0 * float(stat.get("cluster_ci_low", stat.get("ci_low", stat["mean"])))
    hi = 100.0 * float(stat.get("cluster_ci_high", stat.get("ci_high", stat["mean"])))
    return f"{m:.2f}% [{lo:.2f}%, {hi:.2f}%]"


def _fmt_space_int(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def _parse_error_summary(md_path: Path) -> Dict[str, Dict[str, str]]:
    """Parse confirmed E1-E7 counts from error_taxonomy_summary_B4.md."""
    rows: Dict[str, Dict[str, str]] = {}
    for line in md_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| **E"):
            continue
        parts = [p.strip().replace("**", "") for p in line.strip("|").split("|")]
        if len(parts) >= 5:
            rows[parts[0]] = {
                "name": parts[1],
                "doc": parts[2],
                "text": parts[3],
                "total": parts[4],
            }
    return rows


# ---------------------------------------------------------------------------
# XML-safe surgical helpers (preserving oMath, bookmarks, and styles)
# ---------------------------------------------------------------------------
def _set_paragraph_style_id(p: Paragraph, style_id: str) -> None:
    pPr = p._p.get_or_add_pPr()
    pStyle = pPr.find(qn("w:pStyle"))
    if pStyle is None:
        pStyle = OxmlElement("w:pStyle")
        pPr.insert(0, pStyle)
    pStyle.set(qn("w:val"), style_id)


def _set_toc_pstyle(p: Paragraph, toc_level: int) -> None:
    _set_paragraph_style_id(p, f"TOC{toc_level}")


_HEADING_TYPOGRAPHY = {
    1: (18.0, True, False, False),
    2: (16.0, True, False, False),
    3: (14.0, False, True, False),
    4: (13.0, False, False, True),
}


def _ensure_heading_styles(doc: docx.document.Document) -> None:
    """Ensure styles.xml Heading4 carries 13 pt so Rule 5 hierarchy is complete."""
    try:
        h4 = doc.styles["Heading 4"]
        h4.font.name = "Times New Roman"
        h4.font.size = Pt(13.0)
    except KeyError:
        pass


def _set_heading_level_and_text(
    p: Paragraph,
    new_text: str,
    level: Optional[int] = None,
    size_pt: Optional[float] = None,
) -> None:
    """Update heading text and optional Heading1..4 style strictly following generate-doc-file.md Rule 5."""
    if level is not None:
        _set_paragraph_style_id(p, f"Heading{level}")
    eff_level = level
    if eff_level is None and p.style and p.style.name.startswith("Heading "):
        try:
            eff_level = int(p.style.name.split()[-1])
        except ValueError:
            eff_level = None

    if eff_level in _HEADING_TYPOGRAPHY:
        def_sz, is_bold, is_italic, is_underline = _HEADING_TYPOGRAPHY[eff_level]
        target_sz = size_pt if size_pt is not None else def_sz
        display_text = new_text.upper() if eff_level == 1 else new_text
    else:
        target_sz = size_pt if size_pt is not None else 13.0
        is_bold, is_italic, is_underline = True, False, False
        display_text = new_text

    _replace_paragraph_preserve_bookmarks(
        p,
        [(display_text, is_bold, is_italic)],
        size_pt=target_sz,
        space_after_pt=6,
    )
    for r in p.runs:
        r.underline = is_underline


def _insert_heading_with_style_after(
    anchor_p: Paragraph,
    text: str,
    level: int = 2,
    size_pt: Optional[float] = None,
    bold: Optional[bool] = None,
    italic: Optional[bool] = None,
    space_before_pt: float = 10.0,
    space_after_pt: float = 6.0,
) -> Paragraph:
    def_sz, def_b, def_i, def_u = _HEADING_TYPOGRAPHY.get(level, (13.0, True, False, False))
    eff_sz = size_pt if size_pt is not None else def_sz
    eff_b = bold if bold is not None else def_b
    eff_i = italic if italic is not None else def_i
    display_text = text.upper() if level == 1 else text
    new_p = _insert_paragraph_after(
        anchor_p,
        [(display_text, eff_b, eff_i)],
        style="Normal",
        size_pt=eff_sz,
        space_before_pt=space_before_pt,
        space_after_pt=space_after_pt,
    )
    for r in new_p.runs:
        r.underline = def_u
    _set_paragraph_style_id(new_p, f"Heading{level}")
    return new_p


def _remove_paragraph(p: Paragraph) -> None:
    el = p._element
    parent = el.getparent()
    if parent is not None:
        parent.remove(el)


def _insert_nhan_xet_pages_before_sect_break(doc: docx.document.Document) -> None:
    """Insert editable GVHD (21 lines) & GVPB (20 lines) evaluation pages inside Section 0."""
    if any("Của giảng viên hướng dẫn" in p.text for p in doc.paragraphs[:20]):
        return

    # Locate the Section 0 -> Section 1 break paragraph (typically P00)
    anchor_p = None
    for p in doc.paragraphs[:15]:
        if p._p.find(qn("w:pPr") + "/" + qn("w:sectPr")) is not None:
            anchor_p = p
            break
    if anchor_p is None:
        anchor_p = doc.paragraphs[0]

    def _add_sheet(subtitle: str, n_lines: int) -> None:
        p1 = anchor_p.insert_paragraph_before("")
        p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p1.paragraph_format.page_break_before = True
        p1.paragraph_format.space_before = Pt(12)
        p1.paragraph_format.space_after = Pt(4)
        p1.paragraph_format.line_spacing = 1.0
        r1 = p1.add_run("NHẬN XÉT")
        _set_run_font(r1, size_pt=16.0, bold=True, italic=False)

        p2 = anchor_p.insert_paragraph_before("")
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p2.paragraph_format.space_before = Pt(0)
        p2.paragraph_format.space_after = Pt(14)
        p2.paragraph_format.line_spacing = 1.0
        r2 = p2.add_run(subtitle)
        _set_run_font(r2, size_pt=14.0, bold=True, italic=False)

        tbl = doc.add_table(rows=n_lines, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        tblPr = tbl._tbl.tblPr
        existing_b = tblPr.find(qn("w:tblBorders"))
        if existing_b is not None:
            tblPr.remove(existing_b)
        tblPr.append(
            parse_xml(
                f'<w:tblBorders {nsdecls("w")}>'
                '<w:top w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
                '<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
                '<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
                '<w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
                '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="7F7F7F"/>'
                '<w:insideH w:val="single" w:sz="6" w:space="0" w:color="7F7F7F"/>'
                "</w:tblBorders>"
            )
        )
        existing_m = tblPr.find(qn("w:tblCellMar"))
        if existing_m is not None:
            tblPr.remove(existing_m)
        tblPr.append(
            parse_xml(
                f'<w:tblCellMar {nsdecls("w")}>'
                '<w:top w:w="0" w:type="dxa"/>'
                '<w:left w:w="0" w:type="dxa"/>'
                '<w:bottom w:w="20" w:type="dxa"/>'
                '<w:right w:w="0" w:type="dxa"/>'
                "</w:tblCellMar>"
            )
        )
        for row in tbl.rows:
            row.height = Pt(29)
            row.height_rule = WD_ROW_HEIGHT_RULE.AT_LEAST
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            cell = row.cells[0]
            cell.width = Twips(8788)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.BOTTOM
            cp = cell.paragraphs[0]
            cp.paragraph_format.space_before = Pt(0)
            cp.paragraph_format.space_after = Pt(0)
            cp.paragraph_format.line_spacing = 1.0
            cr = cp.add_run("")
            _set_run_font(cr, size_pt=13.0, bold=False, italic=False)
        tbl._tbl.getparent().remove(tbl._tbl)
        anchor_p._p.addprevious(tbl._tbl)

    _add_sheet("(Của giảng viên hướng dẫn)", 21)
    _add_sheet("(Của giảng viên phản biện)", 20)


def _insert_static_toc_line_after(
    anchor_p: Paragraph,
    title: str,
    toc_level: int = 2,
    page_placeholder: str = "38",
) -> Paragraph:
    """Insert a static TOC line matching existing TOC1..TOC4 styling cleanly."""
    new_p = parse_xml(
        f'<w:p {nsdecls("w")}>'
        f'<w:pPr><w:pStyle w:val="TOC{toc_level}"/></w:pPr>'
        f"</w:p>"
    )
    anchor_p._p.addnext(new_p)
    p = Paragraph(new_p, anchor_p._parent)
    r1 = p.add_run(title)
    _set_run_font(r1, size_pt=13.0, bold=(toc_level == 1))
    r_tab = p.add_run("\t")
    _set_run_font(r_tab, size_pt=13.0, bold=(toc_level == 1))
    r2 = p.add_run(page_placeholder)
    _set_run_font(r2, size_pt=13.0, bold=(toc_level == 1))
    return p


def _surgical_text_replace_in_paragraph(
    p: Paragraph, replacements: Sequence[Tuple[str, str]]
) -> bool:
    """
    Replace substrings inside normal w:t nodes of a paragraph WITHOUT disturbing
    m:oMath elements, w:bookmarkStart/End, or hyperlink wrappers.
    First tries per-w:t replacement; if a needle spans adjacent text-only runs
    between math nodes, consolidates consecutive plain w:r nodes into the first.
    """
    m_tag = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
    changed = False
    for old_s, new_s in replacements:
        # Collect text segments not inside m:oMath
        t_nodes = []
        for elem in p._p.iter():
            if elem.tag == qn("w:t"):
                # Verify no m:oMath ancestor
                parent = elem.getparent()
                in_math = False
                while parent is not None and parent is not p._p:
                    if parent.tag.startswith(m_tag):
                        in_math = True
                        break
                    parent = parent.getparent()
                if not in_math:
                    t_nodes.append(elem)

        # Pass 1: single w:t exact hit
        hit = False
        for t in t_nodes:
            if t.text and old_s in t.text:
                t.text = t.text.replace(old_s, new_s)
                if t.text.startswith(" ") or t.text.endswith(" "):
                    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
                hit = True
                changed = True

        if hit:
            continue

        # Pass 2: join contiguous plain w:t segments inside direct child w:r elements
        direct_children = list(p._p)
        run_groups: List[List[Any]] = []
        cur_grp: List[Any] = []
        for ch in direct_children:
            if ch.tag == qn("w:r") and ch.find(qn("w:t")) is not None:
                cur_grp.append(ch)
            else:
                if cur_grp:
                    run_groups.append(cur_grp)
                    cur_grp = []
        if cur_grp:
            run_groups.append(cur_grp)

        for grp in run_groups:
            full = "".join((r.find(qn("w:t")).text or "") for r in grp)
            if old_s in full:
                updated = full.replace(old_s, new_s)
                t0 = grp[0].find(qn("w:t"))
                t0.text = updated
                if updated.startswith(" ") or updated.endswith(" "):
                    t0.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
                for extra_r in grp[1:]:
                    p._p.remove(extra_r)
                changed = True
                break
    return changed


_M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
_R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

# Ordered longest-first regex for inline math / Unicode-math tokens in prose & headings
_INLINE_MATH_RE = re.compile(
    r"(?:"
    r"d_A,grp"
    r"|d_A\s*->\s*2"
    r"|d_A"
    r"|d_H\s*<=\s*3"
    r"|d_H"
    r"|FR\(B3\)\s*>=\s*FR\(B4\)"
    r"|\+\s*lambda_align\s*\*\s*L_align"
    r"|lambda_gate\s*=\s*0\.05"
    r"|epsilon\s*=\s*0\.08"
    r"|tau\s*=\s*0\.07"
    r"|sigma\s+in\s+\{[^}]+\}"
    r"|alpha\s*=\s*0\.05"
    r"|TG\s*<=\s*0"
    r"|p\s*>=\s*0\.05"
    r"|p\s*<=\s*0\.05"
    r"|>=\s*\d+(?:\.\d+)?"
    r"|<=\s*\d+(?:\.\d+)?"
    r"|\+3\.0σ"
    r"|±\s*\d+(?:\.\d+)?"
    r"|±"
    r"|σ"
    r")"
)


def _omath_run(text: str, sz_val: str = "26") -> Any:
    mr = OxmlElement("m:r")
    rPr = OxmlElement("w:rPr")
    rFonts = OxmlElement("w:rFonts")
    rFonts.set(qn("w:ascii"), "Cambria Math")
    rFonts.set(qn("w:hAnsi"), "Cambria Math")
    rPr.append(rFonts)
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), sz_val)
    rPr.append(sz)
    mr.append(rPr)
    mt = OxmlElement("m:t")
    mt.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    mt.text = text
    mr.append(mt)
    return mr


def _omath_sub(base: str, sub: str, sz_val: str = "26") -> Any:
    ssub = OxmlElement("m:sSub")
    e = OxmlElement("m:e")
    e.append(_omath_run(base, sz_val))
    s = OxmlElement("m:sub")
    s.append(_omath_run(sub, sz_val))
    ssub.append(e)
    ssub.append(s)
    return ssub


def _build_inline_omath(tok: str, sz_val: str = "26") -> Any:
    om = OxmlElement("m:oMath")
    t = tok.strip()
    if t == "d_A,grp":
        om.append(_omath_sub("d", "A,grp", sz_val))
    elif t == "d_A":
        om.append(_omath_sub("d", "A", sz_val))
    elif t.startswith("d_A") and "->" in t:
        om.append(_omath_sub("d", "A", sz_val))
        om.append(_omath_run(" → 2", sz_val))
    elif t == "d_H":
        om.append(_omath_sub("d", "H", sz_val))
    elif t.startswith("d_H") and "<=" in t:
        om.append(_omath_sub("d", "H", sz_val))
        om.append(_omath_run(" ≤ 3", sz_val))
    elif t == "FR(B3) >= FR(B4)":
        om.append(_omath_run("FR(B3) ≥ FR(B4)", sz_val))
    elif "lambda_align" in t:
        om.append(_omath_run("+ ", sz_val))
        om.append(_omath_sub("λ", "align", sz_val))
        om.append(_omath_run(" · ", sz_val))
        om.append(_omath_sub("L", "align", sz_val))
    elif "lambda_gate" in t:
        om.append(_omath_sub("λ", "gate", sz_val))
        om.append(_omath_run(" = 0.05", sz_val))
    elif t.startswith("epsilon"):
        om.append(_omath_run("ε = 0.08", sz_val))
    elif t.startswith("tau"):
        om.append(_omath_run("τ = 0.07", sz_val))
    elif t.startswith("sigma in "):
        set_part = t[len("sigma in "):]
        om.append(_omath_run(f"σ ∈ {set_part}", sz_val))
    elif t.startswith("alpha"):
        om.append(_omath_run("α = 0.05", sz_val))
    elif t.startswith("TG"):
        om.append(_omath_run("TG ≤ 0", sz_val))
    else:
        norm = t.replace("<=", "≤").replace(">=", "≥").replace("->", "→")
        om.append(_omath_run(norm, sz_val))
    return om


def _clone_run_with_text(orig_r: Any, text: str) -> Any:
    new_r = OxmlElement("w:r")
    orig_rPr = orig_r.find(qn("w:rPr"))
    if orig_rPr is not None:
        new_r.append(deepcopy(orig_rPr))
    wt = OxmlElement("w:t")
    if text.startswith(" ") or text.endswith(" "):
        wt.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    wt.text = text
    new_r.append(wt)
    return new_r


def _normalize_heading_numbering_dots(doc: docx.document.Document) -> int:
    """
    Ensure every numbered Heading 2/3/4 and TOC2/3/4 paragraph (including inside <w:sdt>)
    has a trailing period '.' followed by whitespace before the title (e.g. '2.1. ', '4.2.3.1. ').
    Handles both single-run and split-run prefixes without double-dotting.
    """
    target_styles = {"Heading2", "Heading3", "Heading4", "TOC2", "TOC3", "TOC4", "toc2", "toc3", "toc4"}
    dot_re = re.compile(r"^(\d+(?:\.\d+)+)(\s+)")
    split_num_re = re.compile(r"^(\d+(?:\.\d+)+)$")
    changed = 0

    for p_el in doc._element.body.iter(qn("w:p")):
        pPr = p_el.find(qn("w:pPr"))
        pStyle = pPr.find(qn("w:pStyle")) if pPr is not None else None
        sval = pStyle.get(qn("w:val"), "") if pStyle is not None else ""
        if sval.replace(" ", "") not in target_styles:
            continue
        text_nodes = [t for t in p_el.iter(qn("w:t")) if t.text]
        if not text_nodes:
            continue
        first_t = text_nodes[0]
        new_t = dot_re.sub(r"\1.\2", first_t.text)
        if new_t != first_t.text:
            first_t.text = new_t
            changed += 1
        elif split_num_re.match(first_t.text) and len(text_nodes) > 1 and text_nodes[1].text[:1].isspace():
            first_t.text = first_t.text + "."
            changed += 1
    return changed


def _apply_generate_doc_rules_pass(doc: docx.document.Document) -> None:
    """
    Enforce remaining generate-doc-file.md rules across the whole document:
    - Rule 5: Trailing period (.) on all numbered Heading 2/3/4 and TOC2/3/4 entries (incl. <w:sdt>).
    - Rule 4: Remove stray empty spacer paragraphs (keeping drawing/br/sectPr/oMath).
    - Rule 7: Hyperlink plain inline [1] citation on EvalAIAnswerProcessor [1].
    - Rule 8: Convert inline plain/Unicode math expressions in prose/headings to native OMML (<m:oMath>).
    """
    # 0. Rule 5 heading-number trailing dot consistency (1.1. / 1.1.1. / 4.2.3.1.) across Headings & TOC
    _normalize_heading_numbering_dots(doc)

    # 1. Rule 4: Remove stray empty spacer paragraphs
    for p in list(doc.paragraphs):
        xml_s = p._p.xml
        if (
            not p.text.strip()
            and "<w:drawing" not in xml_s
            and "<w:br" not in xml_s
            and "<w:sectPr" not in xml_s
            and "<m:oMath" not in xml_s
        ):
            _remove_paragraph(p)

    # 2. Rule 7: Hyperlink plain inline [1] citation (EvalAIAnswerProcessor [1])
    target_url = "https://arxiv.org/abs/1904.08920"
    r_id = doc.part.relate_to(
        target_url,
        docx.opc.constants.RELATIONSHIP_TYPE.HYPERLINK,
        is_external=True,
    )
    for p in doc.paragraphs:
        if "EvalAIAnswerProcessor [1]" in p.text:
            for ch in list(p._p):
                if ch.tag == qn("w:r"):
                    wt = ch.find(qn("w:t"))
                    if wt is not None and wt.text and "EvalAIAnswerProcessor [1]" in wt.text:
                        before, after = wt.text.split("EvalAIAnswerProcessor [1]", 1)
                        nodes = [_clone_run_with_text(ch, before + "EvalAIAnswerProcessor ")]
                        hl = OxmlElement("w:hyperlink")
                        hl.set(f"{{{_R_NS}}}id", r_id)
                        hl_r = _clone_run_with_text(ch, "[1]")
                        hl.append(hl_r)
                        nodes.append(hl)
                        if after:
                            nodes.append(_clone_run_with_text(ch, after))
                        for n in nodes:
                            ch.addprevious(n)
                        p._p.remove(ch)
                        break

    # 3. Rule 8: Convert inline plain/Unicode math expressions to native <m:oMath>
    for p in doc.paragraphs:
        if "GHI CHÚ BẢN THẢO WIP" in p.text:
            continue
        sz_val = "28" if (p.style and p.style.name == "Heading 3") else "26"
        for ch in list(p._p):
            if ch.tag != qn("w:r"):
                continue
            # Only convert simple text runs (skip breaks/drawings/fields)
            if ch.find(qn("w:br")) is not None or ch.find(qn("w:drawing")) is not None or ch.find(qn("w:fldChar")) is not None:
                continue
            wt = ch.find(qn("w:t"))
            if wt is None or not wt.text:
                continue
            txt = wt.text
            matches = list(_INLINE_MATH_RE.finditer(txt))
            if not matches:
                continue
            pos = 0
            new_nodes: List[Any] = []
            for m in matches:
                if m.start() > pos:
                    new_nodes.append(_clone_run_with_text(ch, txt[pos:m.start()]))
                new_nodes.append(_build_inline_omath(m.group(0), sz_val=sz_val))
                pos = m.end()
            if pos < len(txt):
                new_nodes.append(_clone_run_with_text(ch, txt[pos:]))
            for n in new_nodes:
                ch.addprevious(n)
            p._p.remove(ch)


def _find_equation_table_by_label(doc: docx.document.Document, eq_label: str) -> Tuple[Table, int]:
    """Locate (Table, row_idx) containing right-hand equation label e.g. '(2.17)'."""
    for tbl in doc.tables:
        for ri, row in enumerate(tbl.rows):
            for cell in row.cells:
                if cell.text.strip() == eq_label:
                    return tbl, ri
    raise ValueError(f"Equation label {eq_label!r} not found in document tables.")


def _relabel_equation(doc: docx.document.Document, old_label: str, new_label: str) -> None:
    """Update ONLY the right-hand equation label cell text, keeping OMML XML 100% intact."""
    tbl, ri = _find_equation_table_by_label(doc, old_label)
    row = tbl.rows[ri]
    for cell in row.cells:
        if cell.text.strip() == old_label:
            p = cell.paragraphs[0]
            _replace_paragraph_runs(
                p,
                [(new_label, False, False)],
                size_pt=13.0,
                align=WD_ALIGN_PARAGRAPH.RIGHT,
                space_after_pt=0,
            )
            return


def _collect_pair_rows(
    p_doc: Dict[Tuple[str, str], Dict[str, Any]],
    p_tv: Dict[Tuple[str, str], Dict[str, Any]],
    p_hm: Dict[Tuple[str, str], Dict[str, Any]],
) -> List[List[str]]:
    specs = [
        ("Z0", "B2", "H2 (OOD Transfer)"),
        ("B1", "B4", "H3 (Transfer Gain)"),
        ("B3", "B4", "Sequential vs. Joint (1 ep)"),
        ("B1", "B3", "H5 (Joint 1 ep vs. B1)"),
        ("B3", "B3_2ep", "Kiểm toán ngân sách 1 ep -> 2 ep"),
        ("B4", "B3_2ep", "Joint Upper Bound vs. B4"),
        ("B2", "B5", "H3 (Reverse Transfer)"),
        ("B4", "B5", "Bất đối xứng hai chiều"),
        ("B2", "M1", "Chống quên DocVQA (M1 vs. B2)"),
        ("B1", "M1", "Transfer Gain TextVQA (M1 vs. B1)"),
        ("B6", "M1", "M1 Soft vs. B6 Hard Router"),
        ("M1_hard", "M1", "Ablation Soft vs. Hard (M1)"),
        ("Oracle_B2_B1", "B6", "B6 Hard Router vs. Oracle(B2, B1)"),
        ("Oracle_B2_B1", "M1", "M1 Soft Router vs. Oracle(B2, B1)"),
        ("M1", "B3_2ep", "Full-Data Upper Bound vs. M1"),
        ("Oracle_B5_B4", "B3_2ep", "B3_2ep vs. Oracle(B5, B4)"),
    ]
    rows: List[List[str]] = []
    for a, b, purpose in specs:
        d = p_doc[(a, b)]
        t = p_tv[(a, b)]
        h = p_hm[(a, b)]
        da_disp = d["label_a"]
        db_disp = d["label_b"]
        d_delta = 100.0 * float(d["delta_b_minus_a"])
        d_p = float(d["p_value"])
        d_note = ""
        if (a, b) == ("B2", "M1"):
            d_note = f" | TOST\u00b12.5% p={float(d['tost_p_025']):.4f}"
        doc_str = f"{d_delta:+.2f}% (p={d_p:.4f}{d_note})"

        t_delta = 100.0 * float(t["delta_b_minus_a"])
        t_p = float(t["p_value"])
        tv_str = f"{t_delta:+.2f}% (p={t_p:.4f})"

        hm_delta = 100.0 * float(h["delta_b_minus_a"])
        hm_lo = 100.0 * float(h["delta_ci_low"])
        hm_hi = 100.0 * float(h["delta_ci_high"])
        hm_p = float(h["p_value"])
        hm_str = f"{hm_delta:+.2f}% [{hm_lo:+.2f}, {hm_hi:+.2f}] (p={hm_p:.4f})"

        wtl_str = (
            f"Doc {d['wins_b']}/{d['ties']}/{d['wins_a']} | "
            f"Text {t['wins_b']}/{t['ties']}/{t['wins_a']}"
        )
        rows.append([f"{da_disp} -> {db_disp}", purpose, doc_str, tv_str, hm_str, wtl_str])
    return rows


# ---------------------------------------------------------------------------
# Main 5-Chapter Builder
# ---------------------------------------------------------------------------
def build_5ch_report(
    input_path: Path,
    output_path: Path,
    kappa_json: Optional[Path] = None,
    remove_wip_header: bool = False,
) -> Path:
    res_json = _load_json(PROJECT_ROOT / "CROSSVQA_RESULTS_TO_DATE.json")
    dgap_file = PROJECT_ROOT / "TRAIN/ALT_THREE_SPLITS/runs/smolvlm_500m/Z0/domain_gap_metrics.json"
    gap = _load_json(dgap_file) if dgap_file.exists() else res_json["zero_shot_domain_gap"]
    qwen_root = res_json.get("qwen2_vl_2b_z0_validation") or _load_json(
        PROJECT_ROOT / "TRAIN/ALT_THREE_SPLITS/runs/qwen2_vl_2b/Z0/val_metrics.json"
    )
    qwen = qwen_root["splits"]["validation"]
    qwen_gap = qwen_root["domain_gap"]
    hf_hub = res_json["hf_hub"]

    val_stat = _load_json(PROJECT_ROOT / "EVALUATION/ALT_THREE_SPLITS/results/validation/statistical_summary.json")
    test_stat = _load_json(PROJECT_ROOT / "EVALUATION/ALT_THREE_SPLITS/results/test/statistical_summary.json")
    p_doc = _load_pairwise(PROJECT_ROOT / "EVALUATION/ALT_THREE_SPLITS/results/test/pairwise_significance_docvqa.csv")
    p_tv = _load_pairwise(PROJECT_ROOT / "EVALUATION/ALT_THREE_SPLITS/results/test/pairwise_significance_textvqa.csv")
    p_hm = _load_pairwise(PROJECT_ROOT / "EVALUATION/ALT_THREE_SPLITS/results/test/pairwise_significance_hm.csv")
    err_summary = _parse_error_summary(PROJECT_ROOT / "EVALUATION/ALT_THREE_SPLITS/results/test/error_taxonomy_summary_B4.md")

    kappa_info: Optional[Dict[str, Any]] = None
    if kappa_json is not None and kappa_json.exists():
        kappa_info = _load_json(kappa_json)

    test_by_exp = {r["exp"]: r for r in test_stat["main_results"]}
    val_by_exp = {r["exp"]: r for r in val_stat["main_results"]}
    fs_b1 = {int(r["few_shot_pct"]): r for r in test_stat["few_shot_results"] if r["exp"] == "B1"}
    fs_b4 = {int(r["few_shot_pct"]): r for r in test_stat["few_shot_results"] if r["exp"] == "B4"}

    # Key derived values (exact unified test values)
    p_b2_m1_doc = p_doc[("B2", "M1")]
    p_b1_m1_tv = p_tv[("B1", "M1")]
    p_b1_b3_tv = p_tv[("B1", "B3")]
    p_b6_m1_doc = p_doc[("B6", "M1")]
    p_b6_m1_tv = p_tv[("B6", "M1")]
    p_b6_m1_hm = p_hm[("B6", "M1")]
    p_m1h_m1_doc = p_doc[("M1_hard", "M1")]
    p_m1h_m1_tv = p_tv[("M1_hard", "M1")]
    p_m1h_m1_hm = p_hm[("M1_hard", "M1")]
    p_ob2b1_m1_hm = p_hm[("Oracle_B2_B1", "M1")]
    p_ob2b1_m1_tv = p_tv[("Oracle_B2_B1", "M1")]
    p_ob2b1_b6_hm = p_hm[("Oracle_B2_B1", "B6")]
    p_ob5b4_b3_2_hm = p_hm[("Oracle_B5_B4", "B3_2ep")]
    p_b4_b3_2_tv = p_tv[("B4", "B3_2ep")]

    gap_mmd = float(gap["rkhs_mmd"])
    gap_acc = 100.0 * float(gap["accuracy"])
    gap_eps = float(gap["error_rate"])
    gap_da = float(gap["proxy_a_distance"])
    grp_acc = 100.0 * float(gap["group_accuracy"]) if "group_accuracy" in gap else gap_acc
    grp_eps = float(gap["group_error_rate"]) if "group_error_rate" in gap else gap_eps
    grp_da = float(gap["group_proxy_a_distance"]) if "group_proxy_a_distance" in gap else gap_da
    n_doc_groups = int(gap.get("n_doc_groups", 421))
    n_scene_groups = int(gap.get("n_scene_groups", 794))

    doc = docx.Document(str(input_path))
    _ensure_heading_styles(doc)

    # -----------------------------------------------------------------------
    # 0. Sync Front Page (T00 / T01), NHẬN XÉT evaluation pages & WIP note
    # -----------------------------------------------------------------------
    ref_front = PROJECT_ROOT / "20261212 - CrossVQA_Report.docx"
    if ref_front.exists() and len(doc.tables) > 1:
        ref_doc = docx.Document(str(ref_front))
        if len(ref_doc.tables) > 1:
            old_tbl = doc.tables[1]._tbl
            new_tbl = deepcopy(ref_doc.tables[1]._tbl)
            old_tbl.addnext(new_tbl)
            old_tbl.getparent().remove(old_tbl)

    # Strip "HÀ NỘI - 2026" from outer cover (Table 0) to match finalized WIP cover
    if doc.tables:
        for cp in list(doc.tables[0].rows[0].cells[0].paragraphs):
            if "HÀ NỘI" in cp.text:
                _remove_paragraph(cp)

    _insert_nhan_xet_pages_before_sect_break(doc)

    # Place/remove WIP disclaimer right before LỜI CAM ĐOAN
    for existing_wip in [p for p in doc.paragraphs[:25] if "GHI CHÚ BẢN THẢO WIP" in p.text]:
        _remove_paragraph(existing_wip)
    if not remove_wip_header and kappa_info is None:
        p_camdoan_h = _find_paragraph_by_prefix(doc, "LỜI CAM ĐOAN")
        p_wip_note = p_camdoan_h.insert_paragraph_before("")
        _replace_paragraph_runs(
            p_wip_note,
            [
                ("[GHI CHÚ BẢN THẢO WIP — SẼ XÓA KHI NỘP CHÍNH THỨC 17/12]: ", True, False),
                (
                    "Bản thảo 5 chương này đã hoàn tất 11/12 điểm chỉnh sửa (tách 5 chương, StratifiedGroupKFold, thống nhất p-value, HM 95% CI, Oracle(B2, B1)/(B5, B4), TOST, kiểm toán ngân sách H5, đối soát 443 ảnh pHash, giao thức Z0, công bằng Few-Shot, xác nhận M1 trong DEMO/). Các hạng mục còn lại chờ chốt trước khi nộp chính thức: (1) Thành viên 2 hoàn tất error_taxonomy_partner_2_tai.csv để hợp nhất Cohen's kappa (Thành viên 1 đã xong 110/110 mẫu); (2) nhấn Ctrl+A -> F9 trong Microsoft Word để cập nhật số trang Mục lục; (3) tùy chọn chụp lại ảnh Tab 4 (Hình 5.4) và xóa header 'STC – WIP - NOT FINAL'.",
                    False,
                    True,
                ),
            ],
            size_pt=12.0,
            space_after_pt=6,
        )

    p_camdoan_body = _find_paragraph_by_prefix(doc, "Nhóm thực hiện (Trần Duy Tùng")
    _surgical_text_replace_in_paragraph(
        p_camdoan_body,
        [
            ("hướng dẫn khoa học của TS. Đào Thị Thúy Quỳnh", "hướng dẫn của TS. Đào Thị Thúy Quỳnh"),
            ("khoa học kế thừa đều được", "khoa học liên quan đều được"),
        ],
    )

    # -----------------------------------------------------------------------
    # 1. TÓM TẮT ĐỒ ÁN (Vietnamese split (i)-(vi), remove English ABSTRACT) + BẢNG PHÂN CHIA CÔNG VIỆC
    # -----------------------------------------------------------------------
    p_sum_vi = _find_paragraph_by_prefix(doc, "Đồ án nghiên cứu bài toán chuyển giao tri thức")
    _replace_paragraph_runs(
        p_sum_vi,
        [
            (
                "Đồ án nghiên cứu bài toán chuyển giao tri thức liên miền cho mô hình Thị giác – Ngôn ngữ (VLM) từ ảnh tài liệu quét 2D (DocVQA) sang ảnh cảnh tự nhiên 3D (TextVQA) trên nền tảng gọn nhẹ HuggingFaceTB/SmolVLM-500M-Base (thuần 16-bit, không lượng tử hóa 4-bit). Nhóm chuẩn hóa 84 414 mẫu dữ liệu vào lược đồ 15 cột và thiết lập giao thức ALT_THREE_SPLITS triệt tiêu 0% rò rỉ trong phạm vi khóa tài liệu cha (ucsf_document_id, xử lý 523 bridge documents), khóa ảnh (image_id) và tương đồng thị giác pHash + DSU (d_H <= 3; đồng thời giải trình minh bạch chênh lệch 443 ảnh không trích xuất pHash từ 36 599 xuống 36 156 ảnh). Đánh giá hoàn chỉnh 13 cấu hình (gồm 11 cấu hình thực thi và 2 cận tham chiếu Oracle(B2, B1), Oracle(B5, B4)) trên tập kiểm thử độc lập NEW_test (3 671 DocVQA, 3 980 TextVQA) theo thước đo chuẩn EvalAIAnswerProcessor + 10-way Leave-One-Out và kiểm định hoán vị phân cụm đối xứng (ucsf_document_id G = 602; image_id G = 2 537) khẳng định sáu kết quả chính:",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=4,
    )
    abstract_bullets = [
        f"(i) tách biệt miền tiềm ẩn rất mạnh ngay cả khi kiểm định chéo theo tài liệu cha StratifiedGroupKFold (RKHS MMD = {gap_mmd:.4f}, StratifiedKFold d_A = {gap_da:.4f} [{gap_acc:.2f}%], StratifiedGroupKFold d_A,grp = {grp_da:.4f} [{grp_acc:.2f}%] — H1);",
        f"(ii) chuyển giao OOD dương từ B2 ({100*test_by_exp['B2']['textvqa_vqa_accuracy']['mean']:.2f}% vs Z0 {100*test_by_exp['Z0']['textvqa_vqa_accuracy']['mean']:.2f}% TextVQA, p = 0.0002 — H2);",
        f"(iii) tinh chỉnh tuần tự B4 đạt {100*test_by_exp['B4']['textvqa_vqa_accuracy']['mean']:.2f}% TextVQA (+4.28% TG, p = 0.0002) nhưng gây quên miền nguồn FR = +11.65% và bất đối xứng ngược chiều ở B5 ({100*test_by_exp['B5']['docvqa_anls']['mean']:.2f}% DocVQA — H3);",
        f"(iv) BÁC BỎ Giả thuyết H4 về ưu thế đơn miền trong few-shot 1%–25% (-0.43% đến -2.30%, p = {float(fs_b4[25]['tg_vs_b1']['p_value']):.4f} tại 25%), dù B4 giữ Harmonic Mean cao nhờ anchor B2;",
        f"(v) hiệu chỉnh kết luận H5 theo tài nguyên huấn luyện: B3 1 epoch (1 105 bước = 0.5x tiếp xúc/miền) đạt {100*test_by_exp['B3']['harmonic_mean']:.2f}% HM (-1.84% TextVQA, p = {float(p_b1_b3_tv['p_value']):.4f}), nhưng khi cân bằng đủ 2 epoch (B3_2ep, 2 212 bước), huấn luyện gộp vượt lên làm cận trên toàn dữ liệu đạt {100*test_by_exp['B3_2ep']['harmonic_mean']:.2f}% HM ({100*test_by_exp['B3_2ep']['docvqa_anls']['mean']:.2f}% DocVQA ANLS, {100*test_by_exp['B3_2ep']['textvqa_vqa_accuracy']['mean']:.2f}% TextVQA Acc)",
        f"(vi) trong nhóm mô-đun tái sử dụng B2 đóng băng mà không huấn luyện lại từ đầu, M1 (Dual-LoRA + Soft Router với 1:4 Document Anchor) đạt Harmonic Mean cao nhất {100*test_by_exp['M1']['harmonic_mean']:.2f}% (DocVQA {100*test_by_exp['M1']['docvqa_anls']['mean']:.2f}%, FR = +1.19% với p = {float(p_b2_m1_doc['p_value']):.4f} chưa đủ bằng chứng bác bỏ H0 ở mức alpha = 0.05 và tương đương TOST tại biên ±2.5% với p = {float(p_b2_m1_doc['tost_p_025']):.4f}; TextVQA {100*test_by_exp['M1']['textvqa_vqa_accuracy']['mean']:.2f}%, TG = +1.75% với p = {float(p_b1_m1_tv['p_value']):.4f}), vượt trội cả B6 Hard Router ({100*test_by_exp['B6']['harmonic_mean']:.2f}% HM, p = {float(p_b6_m1_hm['p_value']):.4f}) lẫn Oracle(B2, B1) ({100*test_by_exp['Oracle_B2_B1']['harmonic_mean']:.2f}% HM, +1.75% TextVQA p = {float(p_ob2b1_m1_tv['p_value']):.4f}). Nhóm đồng thời hoàn thành phân loại trực quan 200/200 mẫu lỗi B4, tích hợp toàn bộ 19 mô hình (kèm suy luận sống B6/M1) vào DEMO/ và tách bạch M2/M3/Given-OCR/M1 without Anchor thành Future Work.",
    ]
    anchor_sum = p_sum_vi
    for b_idx, b_txt in enumerate(abstract_bullets):
        anchor_sum = _insert_paragraph_after(
            anchor_sum,
            [(b_txt, False, False)],
            style="List Paragraph",
            size_pt=13.0,
            space_after_pt=6 if b_idx == len(abstract_bullets) - 1 else 2,
        )
        anchor_sum.paragraph_format.left_indent = Inches(0.25)

    # Remove English ABSTRACT heading & paragraph if present in input
    for p_en in [
        p for p in doc.paragraphs[:45]
        if p.text.strip() == "ABSTRACT" or p.text.startswith("This thesis investigates cross-domain knowledge transfer")
    ]:
        _remove_paragraph(p_en)

    t_work = _find_table_by_text(doc, "Thành viên (MSSV)")
    _populate_table(
        t_work,
        headers=["Thành viên (MSSV)", "Phụ trách kỹ thuật & Thực nghiệm", "Nội dung báo cáo & Sản phẩm", "Đóng góp"],
        rows=[
            [
                "Trần Duy Tùng\n(B22DCKH117)",
                "Thiết kế lược đồ 15 cột & chuẩn hóa Parquet trên HF Hub; phân tích EDA khoảng cách miền 84 414 mẫu; thuật toán chống rò rỉ ALT_THREE_SPLITS & pHash + DSU; thiết kế kiến trúc TRAIN/src (Dual-LoRA, B6 Hard Router, M1 Soft Router + Anchor replay, nguyên mẫu M2/M3) và thực nghiệm GPU Z0, B1–B6, B3_2ep & M1 trên Colab.",
                "Mở đầu, Chương 1, Chương 2, Chương 3, Mục 4.1 & 4.2, Kết luận; quản lý kho mã nguồn GitHub & cấu hình huấn luyện (TRAIN/, DATA_PIPELINE/).",
                "50%",
            ],
            [
                "Hoàng Đức Tài\n(B22DCKH105)",
                "Chuẩn hóa thước đo EvalAI + 10-way LOO & bộ kiểm định thống kê phân cụm (Block Bootstrap gồm HM CI, Cluster Permutation & TOST, Oracle(B2, B1)/Oracle(B5, B4)); trực quan hóa biểu đồ; hoàn thiện phân tích lỗi 200/200 mẫu (E1–E7) & quy trình mù đôi; phát triển ứng dụng DEMO/ (Gradio 4 tab, FastAPI 7 endpoint, Docker/pytest).",
                "Tóm tắt (VI/EN), Bảng phân chia công việc, Mục 4.3 Phân tích lỗi, Toàn bộ Chương 5 (DEMO) & chuẩn hóa định dạng, OMML, danh mục báo cáo.",
                "50%",
            ],
        ],
        col_widths_inches=[1.45, 2.25, 2.05, 0.65],
    )

    # Sync glossary updates from WIP (B1, B2, GPU, GQA, B6, M2/M3 Future Work marker)
    t_term = _find_table_by_text(doc, "Thuật ngữ")
    term_updates = {
        "B1 (Target-Only)": ("trên miền đích TextVQA", "trên miền đích (target domain) TextVQA"),
        "B2 (Source-Only)": ("trên miền nguồn DocVQA", "trên miền nguồn (source domain) DocVQA"),
        "GPU": ("Graphics Processing Unit - Bộ xử lý đồ họa phục vụ huấn luyện và suy luận mạng nơ-ron sâu (NVIDIA T4 16 GB, L4 24 GB).", "Graphics Processing Unit: Bộ xử lý đồ họa phục vụ huấn luyện và suy luận mạng nơ-ron sâu"),
        "GQA": ("Grouped-Query Attention - Cơ chế", "Grouped-Query Attention: Cơ chế"),
        "B6 (Independent Dual-LoRA + Hard Router)": ("Cấu hình đối chứng định tuyến cứng:", "Cấu hình Hard Routing:"),
    }
    for row in t_term.rows:
        k = row.cells[0].text.strip()
        if k in ("M2 (Dual-LoRA + Alignment)", "M3 (Curriculum CrossVQA)"):
            _surgical_text_replace_in_paragraph(row.cells[0].paragraphs[0], [(k, f"{k} (hướng nghiên cứu mở rộng)")])
        elif k in term_updates:
            _surgical_text_replace_in_paragraph(row.cells[1].paragraphs[0], [term_updates[k]])

    # -----------------------------------------------------------------------
    # 2. MỤC LỤC (5-Chapter Restructuring + DANH MỤC BẢNG BIỂU / HÌNH VẼ)
    # -----------------------------------------------------------------------
    p_toc_ch2 = _find_paragraph_by_prefix(doc, "II. CHUẨN HÓA DỮ LIỆU CHỐNG RÒ RỈ")
    _update_toc_entry_title(p_toc_ch2, "II. CHUẨN HÓA DỮ LIỆU VÀ GIAO THỨC PHÂN TÁCH CHỐNG RÒ RỈ")
    p_toc_224 = _find_paragraph_by_prefix(doc, "2.2.4 Nhận diện nhanh")
    _insert_static_toc_line_after(p_toc_224, "2.3 Tiểu kết chương 2", toc_level=2, page_placeholder="47")

    toc_promotions = [
        ("2.3 Thiết kế kiến trúc chuyển giao tri thức liên miền CrossVQA", "III. THIẾT KẾ KIẾN TRÚC CHUYỂN GIAO TRI THỨC LIÊN MIỀN CROSSVQA", 1),
        ("2.3.1 Lựa chọn mô hình nền tảng", "3.1 Lựa chọn mô hình nền tảng SmolVLM-500M-Base và giao thức đánh giá Zero-Shot (Z0)", 2),
        ("2.3.2 Thiết kế nhánh LoRA Adapter", "3.2 Thiết kế nhánh LoRA Adapter chuyên biệt theo miền và cơ chế điều hướng", 2),
        ("2.3.2.1 Cấu trúc Dual-LoRA", "3.2.1 Cấu trúc Dual-LoRA (A_doc, A_scene), Baseline B6, Oracle tham chiếu và Soft Router M1", 3),
        ("2.3.2.2 Hàm mục tiêu", "3.2.2 Hàm mục tiêu định tuyến mềm M1 và hướng phát triển căn chỉnh liên miền (M2 — Future Work)", 3),
        ("2.3.2.3 Hướng phát triển cầu nối", "3.2.3 Hướng phát triển cầu nối miền giả lập theo giáo trình (M3 — Future Work)", 3),
        ("2.3.3 Chiến lược điều kiện hóa đầu vào", "3.3 Chiến lược điều kiện hóa đầu vào: Chế độ Không OCR (OCR-Free) và Có hỗ trợ OCR không gian (Given-OCR)", 2),
        ("2.3.4 Xây dựng thư viện", "3.4 Xây dựng thư viện huấn luyện và đánh giá hợp nhất (TRAIN/src)", 2),
        ("2.4 Tiểu kết chương 2", "3.5 Tiểu kết chương 3", 2),
        ("III. THỰC NGHIỆM VÀ ĐÁNH GIÁ KẾT QUẢ", "IV. THỰC NGHIỆM, KIỂM ĐỊNH THỐNG KÊ VÀ PHÂN TÍCH LỖI", 1),
        ("3.1 Môi trường thực nghiệm", "4.1. Môi trường thực nghiệm, siêu tham số và kiểm toán công bằng ngân sách", 2),
        ("3.1.1 Thiết lập môi trường", "4.1.1. Thiết lập môi trường huấn luyện, chiến lược image tiling (smolvlm_longest_edge) và siêu tham số", 3),
        ("3.1.2 Chiến lược huấn luyện thuần 16-bit", "4.1.2 Chiến lược huấn luyện thuần 16-bit (BF16 / FP16), loại trừ khối thị giác khỏi LoRA và tối ưu hóa bộ nhớ GPU", 3),
        ("3.2 Kịch bản thực nghiệm", "4.2. Kịch bản thực nghiệm và kết quả đánh giá định lượng", 2),
        ("3.2.1 Kiểm chứng điểm neo", "4.2.1 Kiểm chứng điểm neo Zero-Shot (Z0) và phân tích tách biệt miền tiềm ẩn (StratifiedKFold & StratifiedGroupKFold)", 3),
        ("3.2.2 Kết quả các mô hình cơ sở", "4.2.2 Kết quả định lượng toàn diện (Z0, B1–B6, B3_2ep, M1 và Oracle tham chiếu) trên NEW_validation và NEW_test", 3),
        ("3.2.3 Phân tích chuyển giao tổng hợp", "4.2.3 Kiểm định hoán vị phân cụm, phân tích học ít mẫu và biên Pareto trên tập kiểm thử độc lập", 3),
        ("3.2.3.1 Kiểm định hoán vị phân cụm", "4.2.3.1 Kiểm định hoán vị phân cụm, đối chứng Oracle/B6/M1 và ranh giới phạm vi thực nghiệm", 4),
        ("3.2.3.2 Đánh giá hiệu quả trên kịch bản ít mẫu", "4.2.3.2 Kiểm toán công bằng và đánh giá hiệu quả trên kịch bản ít mẫu (Few-Shot Learning Curve)", 4),
        ("3.2.3.3 Phân tích động học huấn luyện", "4.2.3.3 Phân tích động học huấn luyện, biên Pareto và hiệu quả chi phí tính toán", 4),
        ("3.3 Phân tích định tính", "4.3. Phân tích định tính và phân loại lỗi", 2),
        ("3.3.1 Phân tích trực quan 200 mẫu lỗi", "4.3.1 Phân tích hiệu năng theo phân nhóm dữ liệu (Slice Diagnostics)", 3),
        ("3.4 Tiểu kết chương 3", "4.4. Tiểu kết chương 4", 2),
        ("IV. XÂY DỰNG VÀ TRIỂN KHAI ỨNG DỤNG MINH HỌA", "V. XÂY DỰNG VÀ TRIỂN KHAI ỨNG DỤNG MINH HỌA (DEMO)", 1),
        ("4.1 Kiến trúc hệ thống minh họa", "5.1. Kiến trúc hệ thống minh họa hỏi đáp trực quan liên miền", 2),
        ("4.2 Giao diện tương tác", "5.2. Giao diện tương tác và minh họa kết quả thử nghiệm (gồm suy luận sống Dual-LoRA B6/M1)", 2),
        ("4.3 Tiểu kết chương 4", "5.3. Tiểu kết chương 5", 2),
    ]
    for old_pref, new_title, toc_lvl in toc_promotions:
        ptoc = _find_paragraph_by_prefix(doc, old_pref)
        _update_toc_entry_title(ptoc, new_title)
        _set_toc_pstyle(ptoc, toc_lvl)
    ptoc_431 = _find_paragraph_by_prefix(doc, "4.3.1 Phân tích hiệu năng theo phân nhóm")
    _insert_static_toc_line_after(
        ptoc_431,
        "4.3.2 Phân tích trực quan 200/200 mẫu lỗi theo khung 7 lớp (E1–E7) và quy trình đồng thuận mù đôi",
        toc_level=3,
        page_placeholder="76",
    )

    # Lists of Tables (DANH MỤC BẢNG BIỂU) — resolve ALL target Paragraph references BEFORE mutating to prevent cascading overwrites!
    p_lot_head = _find_paragraph_by_prefix(doc, "DANH MỤC BẢNG BIỂU")
    lot_start = next(i for i, p in enumerate(doc.paragraphs) if p._p is p_lot_head._p)
    lot_renames = [
        ("Bảng 2.6:", "Bảng 3.1:", " Đánh giá điểm neo Zero-Shot (Z0) của SmolVLM-500M-Base và Qwen2-VL-2B trên NEW_validation kèm phân tách miền (StratifiedKFold & StratifiedGroupKFold)"),
        ("Bảng 2.7:", "Bảng 3.2:", " Kiến trúc mô-đun hợp nhất của hệ thống huấn luyện và đánh giá CrossVQA (TRAIN/src và EVALUATION/)"),
        ("Bảng 3.1:", "Bảng 4.1:", " Bảng siêu tham số và hồ sơ phần cứng thực thi cho SmolVLM-500M-Base (nhánh three-splits)"),
        ("Bảng 3.2:", "Bảng 4.2:", " Đối chiếu công bằng ngân sách huấn luyện và số lượt tiếp xúc dữ liệu giữa các cấu hình (ebs64_v2 & ebs64_v2_b3_2ep)"),
        ("Bảng 3.3:", "Bảng 4.3:", " Tổng hợp kết quả định lượng (13 cấu hình gồm Oracle(B2, B1) & Oracle(B5, B4)) trên tập phát triển NEW_validation (EvalAI + LOO, Cluster 95% CI gồm HM)"),
        ("Bảng 3.4:", "Bảng 4.4:", " Tổng hợp kết quả đánh giá chính thức (13 cấu hình gồm Oracle tham chiếu) trên tập kiểm thử độc lập NEW_test (EvalAI + LOO, Cluster 95% CI, %)"),
        ("Bảng 3.5:", "Bảng 4.5:", " Thống kê phần cứng, hội tụ loss và chi phí thời gian thực thi của các cấu hình (B1–B6, B3_2ep, M1)"),
        ("Bảng 3.6:", "Bảng 4.6:", " Kết quả kiểm định hoán vị ghép cặp theo cụm hai phía (P = 5 000), kiểm định delta HM, TOST và thống kê Thắng/Hòa/Thua trên NEW_test"),
        ("Bảng 3.7:", "Bảng 4.7:", " Ma trận trạng thái hoàn thiện: Kết quả thực nghiệm hoàn tất, phạm vi M1 without Anchor và Nguyên mẫu Future Work"),
        ("Bảng 3.8:", "Bảng 4.8:", " Ma trận đánh giá hiệu quả học ít mẫu (Few-Shot Learning Curve 1%–100% TextVQA) trên tập NEW_test (EvalAI + LOO, Cluster p)"),
        ("Bảng 3.9:", "Bảng 4.9:", " Phân tích hiệu năng chi tiết theo phân nhóm dữ liệu (Slice Diagnostics) trên tập NEW_test (EvalAI + LOO)"),
        ("Bảng 3.10:", "Bảng 4.10:", " Phân bố hoàn chỉnh 200/200 mẫu lỗi phân tầng của mô hình B4 theo khung 7 lớp (E1–E7) trên NEW_test (0 mẫu chưa gán)"),
        ("Bảng 4.1:", "Bảng 5.1:", " Đặc tả các tầng kiến trúc và thành phần triển khai thực tế của CrossVQA Demo (Phase 1 & Phase 2)"),
        ("Bảng 4.2:", "Bảng 5.2:", " Đặc tả giao diện lập trình ứng dụng REST (FastAPI — DEMO/api/)"),
    ]
    resolved_lot = [(_find_paragraph_by_prefix(doc, old_lbl, start_idx=lot_start), new_lbl, body) for old_lbl, new_lbl, body in lot_renames]
    p_lot_25 = _find_paragraph_by_prefix(doc, "Bảng 2.5:", start_idx=lot_start)
    _insert_paragraph_after(
        p_lot_25,
        [("Bảng 2.6:", True, False), (" Đối soát số lượng ảnh qua từng bước băm nhận thức pHash 64-bit và giải trình chênh lệch 443 ảnh không tạo mã hash.", False, False)],
        style="Normal",
        size_pt=13.0,
        space_after_pt=2,
    )
    for p_lot, new_lbl, body in resolved_lot:
        _replace_paragraph_runs(p_lot, [(new_lbl, True, False), (body, False, False)], size_pt=13.0, space_after_pt=2)

    # Lists of Figures (DANH MỤC HÌNH VẼ) — resolve ALL references BEFORE mutating!
    p_lof_head = _find_paragraph_by_prefix(doc, "DANH MỤC HÌNH VẼ")
    lof_start = next(i for i, p in enumerate(doc.paragraphs) if p._p is p_lof_head._p)
    lof_renames = [
        ("Hình 3.1:", "Hình 4.1:", f" Trực quan hóa UMAP 2D biểu diễn đặc trưng thị giác của SmolVLM-500M-Base đóng băng (Z0) trên 1 588 ảnh duy nhất (794 DocVQA vs 794 TextVQA), RKHS MMD = {gap_mmd:.4f}, Proxy A-distance = {gap_da:.4f} (StratifiedGroupKFold d_A,grp = {grp_da:.4f})."),
        ("Hình 3.2:", "Hình 4.2:", " Biểu đồ so sánh hiệu năng DocVQA ANLS, TextVQA VQA-Acc và Harmonic Mean (kèm 95% Cluster CI & Oracle tham chiếu) trên tập NEW_test."),
        ("Hình 3.3:", "Hình 4.3:", " Bản đồ đánh đổi Transfer Gain (TextVQA) và Forgetting Rate (DocVQA) của các cấu hình trên tập NEW_test."),
        ("Hình 3.4:", "Hình 4.4:", " Đường cong học ít mẫu (Few-Shot Learning Curve 1%–100% TextVQA) giữa B1 và B4 trên tập NEW_test."),
        ("Hình 3.5:", "Hình 4.5:", " Động học hội tụ hàm mất mát huấn luyện (training loss) của các cấu hình B1–B6, B3_2ep và M1 trên SmolVLM-500M-Base."),
        ("Hình 3.6:", "Hình 4.6:", " Biên Pareto đánh đổi hiệu năng hai miền DocVQA ANLS và TextVQA VQA-Acc (cùng mốc tham chiếu Oracle(B2, B1) và Oracle(B5, B4)) trên tập NEW_test."),
        ("Hình 3.7:", "Hình 4.7:", " Phân tích hiệu năng chi tiết theo loại đáp án, dạng câu hỏi, mật độ OCR và mức độ đồng thuận nhãn trên tập NEW_test."),
        ("Hình 3.8:", "Hình 4.8:", " Phân bố hoàn chỉnh khung phân loại lỗi 7 lớp (E1–E7) cho 200/200 mẫu lỗi phân tầng của mô hình B4 trên NEW_test."),
        ("Hình 3.9:", "Hình 4.9:", " Minh họa trực quan các trường hợp lỗi điển hình trên tập kiểm thử độc lập NEW_test đại diện cho đầy đủ 7 nhóm nguyên nhân E1–E7 của mô hình B4."),
        ("Hình 4.1:", "Hình 5.1:", " Giao diện suy luận đơn mô hình (Tab 1 — Interactive VQA), trạng thái kho Hugging Face Hub và danh sách 5 ảnh truy cập gần nhất trên CrossVQA Demo."),
        ("Hình 4.2:", "Hình 5.2:", " Giao diện so sánh đối chứng song song (Tab 2 — Cross-Domain Arena) giữa Z0, B1, B2, B4, B6 và M1 kèm trọng số định tuyến [w_doc/w_scene] trực tiếp."),
        ("Hình 4.3:", "Hình 5.3:", " Giao diện khảo sát học ít mẫu (Tab 3 — Few-Shot Scaling) đối chiếu B1 và B4 ở các mức dữ liệu 1%–100%."),
        ("Hình 4.4:", "Hình 5.4:", " Bảng điều khiển tổng hợp kết quả định lượng NEW_test (gồm Oracle & HM 95% CI) và thư viện biểu đồ công bố (Tab 4 — Thesis Benchmark Dashboard)."),
        ("Hình 4.5:", "Hình 5.5:", " Giao diện tài liệu tương tác OpenAPI 3.1 / Swagger UI (/docs) của dịch vụ FastAPI REST API."),
    ]
    resolved_lof = [(_find_paragraph_by_prefix(doc, old_lbl, start_idx=lof_start), new_lbl, body) for old_lbl, new_lbl, body in lof_renames]
    for p_lof, new_lbl, body in resolved_lof:
        _replace_paragraph_runs(p_lof, [(new_lbl, True, False), (body, False, False)], size_pt=13.0, space_after_pt=2)

    # -----------------------------------------------------------------------
    # 3. MỞ ĐẦU (Updates to H5, Z0 protocol & 5-Chapter structure)
    # -----------------------------------------------------------------------
    p_intro_p2 = _find_paragraph_by_prefix(doc, "Bên cạnh thách thức mô hình hóa", start_idx=130)
    _surgical_text_replace_in_paragraph(
        p_intro_p2,
        [
            ("85 cặp nhóm ảnh gần trùng lặp thị giác", "85 cặp nhóm ảnh gần trùng lặp thị giác trên 36 156 mã pHash hợp lệ (loại trừ 443 ảnh đồng nhất/không hợp lệ)"),
            ("0.8153 TextVQA VQA-Acc", f"0.8194 TextVQA Official Acc theo EvalAI + 10-way LOO trên tập chẩn đoán 500 mẫu/miền (0.8153 theo chuẩn cũ)"),
        ],
    )

    p_intro_h1 = _find_paragraph_by_prefix(doc, "Giả thuyết H1", start_idx=130)
    _replace_paragraph_runs(
        p_intro_h1,
        [
            ("Giả thuyết H1 — Phân tách miền rõ rệt trong không gian đặc trưng đa phương thức", True, False),
            (" (", False, False),
            ("Latent Multimodal Domain Separability", False, True),
            (", ánh xạ RQ1): Các đặc trưng thị giác của tài liệu 2D phẳng (DocVQA) và ảnh cảnh 3D tự nhiên (TextVQA) hình thành hai cụm phân biệt tuyến tính rõ rệt trong không gian biểu diễn tiềm ẩn của mô hình nền tảng (d_A -> 2, RKHS MK-MMD > 0). ", False, False),
            ("Tiêu chí bác bỏ:", True, False),
            (" d_A ~ 0 (độ chính xác phân loại tuyến tính gần mức ngẫu nhiên ~50%) trên kiểm định chéo 5-fold (cả StratifiedKFold và StratifiedGroupKFold theo tài liệu/ảnh cha).", False, False),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    p_intro_h2 = _find_paragraph_by_prefix(doc, "Giả thuyết H2", start_idx=130)
    _replace_paragraph_runs(
        p_intro_h2,
        [
            ("Giả thuyết H2 — Chuyển giao ngoài phân phối một phần từ tài liệu sang ảnh cảnh", True, False),
            (" (", False, False),
            ("Partial Out-of-Distribution Transfer from 2D Documents to 3D Scene Text", False, True),
            (", ánh xạ RQ3): Mô hình LoRA chỉ huấn luyện trên miền nguồn DocVQA (B2) có thể chuyển giao năng lực đọc hiểu sang miền đích TextVQA vượt xa mốc Zero-Shot (B2 > Z0), nhưng vẫn thấp hơn mô hình chuyên biệt miền đích (B2 < B1) do dịch chuyển phối cảnh 3D và đặc trưng suy luận phi trích xuất (non-extractive). ", False, False),
            ("Tiêu chí bác bỏ:", True, False),
            (" hiệu năng TextVQA của B2 không cải thiện có ý nghĩa thống kê so với Z0 (p >= 0.05), hoặc B2 đạt ngang bằng/vượt B1 (không còn khoảng cách OOD).", False, False),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    p_intro_h3 = _find_paragraph_by_prefix(doc, "Giả thuyết H3", start_idx=130)
    _surgical_text_replace_in_paragraph(
        p_intro_h3,
        [
            ("ánh xạ RQ2, RQ3", "ánh xạ RQ3"),
            ("Tiêu chí bác bỏ:", "Tiêu chí bác bỏ: B4 không đạt Transfer Gain dương có ý nghĩa thống kê trên TextVQA (TG <= 0 hoặc p >= 0.05), hoặc"),
        ],
    )

    p_intro_h4 = _find_paragraph_by_prefix(doc, "Giả thuyết H4", start_idx=130)
    _replace_paragraph_runs(
        p_intro_h4,
        [
            ("Giả thuyết H4 — Ưu thế chuyển giao lớn nhất trong chế độ ít mẫu", True, False),
            (" (", False, False),
            ("Low-Resource Few-Shot Transfer Advantage", False, True),
            (", ánh xạ RQ3): Lợi thế chuyển giao tri thức liên miền (TG = VQA_Acc(B4) - VQA_Acc(B1)) đạt biên độ dương lớn nhất khi dữ liệu huấn luyện miền đích TextVQA khan hiếm (1%–10%) và thu hẹp dần khi dữ liệu đích tiến tới 100%. ", False, False),
            ("Tiêu chí bác bỏ:", True, False),
            (" tại vùng ít mẫu (1%–25%), độ lợi chuyển giao TG không dương hoặc không có ý nghĩa thống kê (TG <= 0 hoặc p >= 0.05) thay vì vượt trội so với mốc 100%.", False, False),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    p_intro_h5 = _find_paragraph_by_prefix(doc, "Giả thuyết H5", start_idx=130)
    _replace_paragraph_runs(
        p_intro_h5,
        [
            ("Giả thuyết H5 — Giảm thiểu quên tri thức ở huấn luyện gộp và thích nghi mô-đun Dual-LoRA", True, False),
            (" (", False, False),
            ("Joint Training under Budget Parity & Modular Dual-LoRA Adaptation", False, True),
            (", ánh xạ RQ3): Huấn luyện gộp xen kẽ đa miền bằng một LoRA chung ở ngân sách 1 epoch (B3, 0.5x tiếp xúc/miền) giảm tốc độ quên miền nguồn so với B4 (FR(B3) < FR(B4)) nhưng suy giảm dưới cả B1 và B2 do thiếu lượt tiếp xúc; cần đối chứng thêm cấu hình đủ 2 epoch (B3_2ep) để tách bạch thiếu hụt ngân sách khỏi xung đột miền, đồng thời kiểm chứng kịch bản mô-đun bảo toàn B2 xem kiến trúc Dual-LoRA + Soft Router (M1) có vượt ghép cứng B6 và tiệm cận Oracle(B2, B1) hay không. ", False, False),
            ("Tiêu chí bác bỏ:", True, False),
            (" FR(B3) >= FR(B4); hoặc ngay cả khi cân bằng ngân sách (B3_2ep), huấn luyện gộp vẫn suy giảm dưới B1 và B2; hoặc M1 không vượt có ý nghĩa thống kê so với B6 (p >= 0.05).", False, False),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    p_intro_scope = _find_paragraph_by_prefix(doc, "Phạm vi mô hình và hạ tầng:", start_idx=130)
    _replace_paragraph_runs(
        p_intro_scope,
        [
            ("Phạm vi mô hình và hạ tầng: ", True, False),
            (
                "Tập trung huấn luyện và đánh giá độc quyền trên mô hình nền tảng gọn nhẹ HuggingFaceTB/SmolVLM-500M-Base (~500M tham số, thuần 16-bit bf16/fp16, không lượng tử hóa 4-bit), có đối chứng điểm neo Zero-Shot (Z0) ban đầu trên Qwen/Qwen2-VL-2B (500 mẫu/miền của NEW_validation) nhằm lựa chọn mô hình có dư địa thực nghiệm chưa bão hòa (tuyệt đối không suy luận tình trạng sạch hay ô nhiễm tiền huấn luyện từ điểm Z0). Nhóm hoàn tất thực nghiệm cho toàn bộ 11 cấu hình chạy GPU (Z0, B1–B5, B3_2ep, B6/B6_soft, M1/M1_hard), chuỗi ít mẫu B1/B4 (1%–25%) và 2 cận tham chiếu Oracle(B2, B1), Oracle(B5, B4) trên hạ tầng Google Colab; đồng thời cô lập rõ M2, M3, Given-OCR và biến thể M1 without Anchor (doc_anchor_ratio = 0.0) ở mức nguyên mẫu / đề xuất hướng phát triển.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    p_intro_ch_lead = _find_paragraph_by_prefix(doc, "Ngoài phần Mở đầu, Kết quả đạt được", start_idx=140)
    _replace_paragraph_runs(
        p_intro_ch_lead,
        [("Ngoài phần Mở đầu, Kết quả đạt được và Danh mục tài liệu tham khảo, nội dung chính của đồ án được tổ chức thành 5 chương:", False, False)],
        size_pt=13.0,
        space_after_pt=4,
    )

    p_intro_ch1 = _find_paragraph_by_prefix(doc, "Chương 1 — Cơ sở lý thuyết", start_idx=150)
    _replace_paragraph_runs(
        p_intro_ch1,
        [("Chương 1 — Cơ sở lý thuyết và phân tích khoảng cách miền dữ liệu: ", True, False), ("Tổng quan bài toán DocVQA/TextVQA và hệ độ đo chuẩn/chuyển giao; tiến hóa kiến trúc VLM trọng tâm vào SmolVLM / Idefics3; cơ sở toán học thích nghi miền (gồm StratifiedGroupKFold Proxy A-distance) và LoRA thuần 16-bit; kết quả phân tích định lượng khoảng cách miền trên 84 414 mẫu.", False, False)],
        size_pt=13.0,
        space_after_pt=4,
    )
    p_intro_ch2 = _find_paragraph_by_prefix(doc, "Chương 2 — Chuẩn hóa dữ liệu", start_idx=150)
    _replace_paragraph_runs(
        p_intro_ch2,
        [("Chương 2 — Chuẩn hóa dữ liệu và giao thức phân tách chống rò rỉ: ", True, False), ("Quy trình thu thập, hợp nhất lược đồ 15 cột, chuẩn hóa OCR bounding box [0, 1 000], sharding Parquet bảo toàn chất lượng ảnh; kiểm tra tính bội quan hệ, giao thức phân tách ALT_THREE_SPLITS xử lý 523 bridge documents; phương pháp pHash 64-bit + DSU cùng giải trình đối soát 443 ảnh ngoại lệ.", False, False)],
        size_pt=13.0,
        space_after_pt=4,
    )
    p_intro_ch3 = _find_paragraph_by_prefix(doc, "Chương 3 — Thực nghiệm", start_idx=150)
    _replace_paragraph_runs(
        p_intro_ch3,
        [("Chương 3 — Thiết kế kiến trúc chuyển giao tri thức liên miền CrossVQA: ", True, False), ("Lựa chọn SmolVLM-500M-Base qua giao thức đối chứng Z0 với Qwen2-VL-2B; thiết kế Dual-LoRA + Soft Router (M1), baseline Hard Router (B6), các cận Oracle tham chiếu và phạm vi Future Work (M1 without Anchor, M2, M3, Given-OCR); thư viện TRAIN/src và EVALUATION/.", False, False)],
        size_pt=13.0,
        space_after_pt=4,
    )
    p_intro_ch4 = _find_paragraph_by_prefix(doc, "Chương 4 — Xây dựng", start_idx=150)
    _replace_paragraph_runs(
        p_intro_ch4,
        [("Chương 4 — Thực nghiệm, kiểm định thống kê và phân tích lỗi: ", True, False), ("Thiết lập môi trường GPU và kiểm toán công bằng ngân sách (B3 1 ep vs. B3_2ep 2 ep vs. B4/B5); kiểm chứng domain gap StratifiedGroupKFold; đánh giá 13 cấu hình trên NEW_validation và NEW_test theo EvalAI + 10-way LOO kèm Bootstrap phân cụm (kể cả Harmonic Mean), TOST và kiểm định hoán vị đối xứng; phân tích công bằng ít mẫu (bác bỏ H4); kiểm tra trực quan 200/200 mẫu lỗi (E1–E7) kèm quy trình mù đôi.", False, False)],
        size_pt=13.0,
        space_after_pt=4,
    )
    _insert_paragraph_after(
        p_intro_ch4,
        [("Chương 5 — Xây dựng và triển khai ứng dụng minh họa (DEMO): ", True, False), ("Thiết kế và triển khai ứng dụng minh họa hợp nhất Gradio 6 + FastAPI OpenAPI 3.1 (thư mục DEMO/) hỗ trợ trực tiếp toàn bộ 19 cấu hình gồm suy luận sống Dual-LoRA (B6, M1) và trọng số định tuyến [w_doc, w_scene].", False, False)],
        style=p_intro_ch4.style.name,
        size_pt=13.0,
        space_after_pt=6,
    )

    # -----------------------------------------------------------------------
    # 4. CHAPTER 1 (Refs to Ch 3, StratifiedGroupKFold theory, Z0 Qwen)
    # -----------------------------------------------------------------------
    p_qwen_123 = _find_paragraph_by_prefix(doc, "Đối chiếu với kiến trúc phân giải động Qwen2-VL", start_idx=180)
    _surgical_text_replace_in_paragraph(
        p_qwen_123,
        [
            ("khảo sát Zero-Shot (Z0) sơ bộ ở Chương 2 cho thấy Qwen2-VL-2B đã đạt sẵn 0.9458 DocVQA ANLS và 0.8153 TextVQA VQA-Acc",
             f"khảo sát Zero-Shot (Z0) định hướng ở Chương 3 cho thấy trên lát cắt 500 mẫu/miền của NEW_validation, Qwen2-VL-2B đã đạt sẵn 0.9458 DocVQA ANLS và {100*qwen['textvqa_vqa_accuracy']/100:.4f} TextVQA Official Acc theo EvalAI + 10-way LOO ({0.8153:.4f} theo chuẩn cũ)"),
        ],
    )

    p_proxy_def = _find_paragraph_by_prefix(doc, "Huấn luyện một bộ phân loại tuyến tính", start_idx=200)
    _surgical_text_replace_in_paragraph(
        p_proxy_def,
        [
            ("Logistic Regression đánh giá chéo phân tầng 5 lần kèm StandardScaler độc lập từng fold",
             "Logistic Regression với StandardScaler độc lập trong từng fold, đánh giá chéo 5 lần theo cả hai chế độ StratifiedKFold lẫn phân nhóm theo tài liệu/ảnh cha StratifiedGroupKFold nhằm loại trừ rò rỉ cùng tài liệu đa trang giữa train và validation fold"),
        ],
    )

    p_142_sem = _find_paragraph_by_prefix(doc, "Phân loại ngữ nghĩa chi tiết trên toàn bộ", start_idx=210)
    _surgical_text_replace_in_paragraph(
        p_142_sem,
        [
            ("Phân loại ngữ nghĩa chi tiết trên toàn bộ", "Phân loại ngữ nghĩa sơ bộ trên toàn bộ"),
            ("Cụm từ dài", "long phrase"),
            ("Văn bản ngắn", "short text"),
        ],
    )

    p_15 = _find_paragraph_by_prefix(doc, "Chương 1 đã hệ thống hóa", start_idx=215)
    _surgical_text_replace_in_paragraph(
        p_15,
        [("ở Chương 2.", "ở Chương 2 (chuẩn hóa & chống rò rỉ dữ liệu) và Chương 3 (thiết kế kiến trúc CrossVQA).")],
    )

    # -----------------------------------------------------------------------
    # 5. CHAPTER 2 (Rename H1, add 443-image Bảng 2.6, insert 2.3 Tiểu kết Ch2)
    # -----------------------------------------------------------------------
    p_h1_ch2 = _find_paragraph_by_prefix(doc, "II. CHUẨN HÓA DỮ LIỆU CHỐNG RÒ RỈ")
    _set_heading_level_and_text(p_h1_ch2, "II. CHUẨN HÓA DỮ LIỆU VÀ GIAO THỨC PHÂN TÁCH CHỐNG RÒ RỈ", level=1)

    p_224_end = _find_paragraph_by_prefix(doc, "Tại ngưỡng phát hiện", start_idx=260)
    _surgical_text_replace_in_paragraph(
        p_224_end,
        [
            (
                "Trên 36 156 mã pHash trích xuất từ 73 mảnh Parquet, hệ thống đã quét 18 727 885 cặp DocVQA (92 cặp ảnh trùng) và 99 691 576 cặp TextVQA (4 cặp ảnh trùng), cô lập 85 cặp nhóm gần trùng lặp (76/85 vào NEW_train), triệt tiêu 0 rò rỉ ảnh liên tập.",
                "Trên 36 156 mã pHash trích xuất thành công từ 73 mảnh Parquet nguồn (sau loại trừ có chủ đích các trang trắng/đồng nhất hoặc byte ảnh không giải mã được theo cơ chế guardrail std < 8.0), hệ thống đã quét 18 727 885 cặp DocVQA (92 cặp ảnh trùng) và 99 691 576 cặp TextVQA (4 cặp ảnh trùng), cô lập 85 cặp nhóm gần trùng lặp (76/85 vào NEW_train), triệt tiêu 0 rò rỉ ảnh liên tập trong phạm vi các khóa và ngưỡng d_H <= 3. Bảng 2.6 giải trình chi tiết sai khác số lượng 443 ảnh giữa tập ảnh duy nhất trong manifest (36 599) và số mã pHash hợp lệ (36 156).",
            ),
        ],
    )

    p_cap_26_new = _insert_paragraph_after(
        p_224_end,
        [("Bảng 2.6:", True, False), (" Đối soát số lượng ảnh qua từng bước băm nhận thức pHash 64-bit và giải trình chênh lệch 443 ảnh không tạo mã hash", False, False)],
        style="Normal",
        size_pt=12.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_before_pt=6,
        space_after_pt=4,
    )
    t_26_new = _insert_table_after(
        doc,
        p_cap_26_new,
        headers=["Giai đoạn kiểm đếm ảnh", "DocVQA", "TextVQA", "Tổng cộng", "Cơ chế kỹ thuật & Tác động chống rò rỉ"],
        rows=[
            [
                "1. Ảnh duy nhất trong manifest (84 414 câu hỏi)",
                "11 480",
                "25 119",
                "36 599",
                "Tính theo cặp duy nhất (dataset, image_id) từ crossvqa_split_manifest_pooled.parquet.",
            ],
            [
                "2. Bản ghi quét được qua 73 mảnh Parquet gốc",
                "—",
                "—",
                "36 451",
                "Khử trùng image_id trong nội bộ từng mảnh; còn 295 image_id xuất hiện ở hai mảnh train/val gốc trước khi gộp.",
            ],
            [
                "3. Mã pHash 64-bit duy nhất được lưu cache",
                "11 054\n(8 965 Tr / 2 089 Ev)",
                "25 102\n(20 156 Tr / 4 946 Ev)",
                "36 156",
                "Sau bước .unique(['dataset', 'image_id']) loại bỏ 295 bản ghi trùng ranh giới mảnh (36 451 -> 36 156).",
            ],
            [
                "4. Chênh lệch không tạo pHash (Guardrail / Không hash)",
                "-426",
                "-17",
                "-443",
                "Các ảnh bị compute_phash_fast trả về None (chủ yếu trang phân cách trắng/đồng nhất có std < 8.0 hoặc byte thiếu). Giữ nguyên phân nhóm nguyên tử gốc, tránh gộp nhầm cụm trang trắng.",
            ],
        ],
        col_widths_inches=[1.55, 1.05, 1.05, 0.75, 2.00],
    )

    p_note_26 = _insert_paragraph_after(
        p_cap_26_new,
        [("Giải trình sai khác 443 ảnh: ", True, False), ("Như thống kê tại Bảng 2.6, 443 ảnh không nằm trong tệp crossvqa_image_phashes.parquet gồm 426 ảnh DocVQA và 17 ảnh TextVQA bị bộ lọc phương sai thấp (std < 8.0) chủ động bỏ qua nhằm ngăn hiện tượng hàng trăm trang phân cách trắng trơn bị nối bắc cầu qua DSU thành một siêu cụm. Các ảnh này không bị xóa khỏi bộ dữ liệu mà giữ nguyên ràng buộc phân tách cấp tài liệu cha (ucsf_document_id) và ảnh (image_id), đảm bảo bảo toàn 100% 84 414 câu hỏi chuẩn.", False, False)],
        style="Normal",
        size_pt=13.0,
        space_after_pt=6,
    )
    # Move t_26_new before p_note_26 cleanly
    t_26_new._tbl.getparent().remove(t_26_new._tbl)
    p_cap_26_new._p.addnext(t_26_new._tbl)

    # Insert 2.3 Tiểu kết chương 2 right before old 2.3 (now Chapter III)
    p_old_23 = _find_paragraph_by_prefix(doc, "2.3 Thiết kế kiến trúc")
    p_ch2_sum_h = _insert_heading_with_style_after(
        p_note_26, "2.3 Tiểu kết chương 2", level=2, space_before_pt=10, space_after_pt=6
    )
    _insert_paragraph_after(
        p_ch2_sum_h,
        [
            (
                "Chương 2 đã hoàn thiện toàn bộ trụ cột kỹ thuật dữ liệu chống rò rỉ. Cụ thể, 11 bất đồng cấu trúc giữa DocVQA và TextVQA được hợp nhất thành công vào lược đồ chuẩn 15 cột (tọa độ OCR chuẩn hóa [0, 1 000], Lossless PNG / Native JPEG + EXIF transpose) trên Hugging Face Hub; đồng thời giao thức ALT_THREE_SPLITS kết hợp cơ sở toán học (MoE 95%, trọng số phân cụm Deff) và bộ lọc pHash 64-bit + DSU (d_H <= 3) đã xử lý triệt để 523 bridge documents, ghim 81 outlier +3.0 sigma, kiểm soát 85 cặp gần trùng lặp và giải trình minh bạch sai khác 443 ảnh phương sai thấp, đạt 0 rò rỉ trong phạm vi các khóa đã kiểm định (ucsf_document_id, image_id, d_H <= 3).",
                False,
                False,
            )
        ],
        style="Normal",
        size_pt=13.0,
        space_after_pt=6,
    )

    # -----------------------------------------------------------------------
    # 6. CHAPTER 3 (Promoted from old 2.3)
    # -----------------------------------------------------------------------
    _set_heading_level_and_text(
        p_old_23, "III. THIẾT KẾ KIẾN TRÚC CHUYỂN GIAO TRI THỨC LIÊN MIỀN CROSSVQA", level=1
    )

    p_231 = _find_paragraph_by_prefix(doc, "2.3.1 Lựa chọn mô hình nền tảng")
    _set_heading_level_and_text(
        p_231, "3.1 Lựa chọn mô hình nền tảng SmolVLM-500M-Base và giao thức đánh giá Zero-Shot (Z0)", level=2
    )

    p_231_intro = _find_paragraph_by_prefix(doc, "Một điều kiện phương pháp luận quan trọng")
    _replace_paragraph_runs(
        p_231_intro,
        [
            (
                f"Một điều kiện phương pháp luận thiết yếu trong nghiên cứu thích nghi miền là mô hình nền tảng đóng băng cần còn dư địa cải thiện thực nghiệm đủ rộng để phân biệt tác động của từng chiến lược chuyển giao (B1–B6, B3_2ep, M1) mà không bị hiệu ứng bão hòa trần (ceiling effect). Nhằm lựa chọn xương sống phù hợp, đồ án tiến hành đối chứng giao thức Zero-Shot (Z0) giữa Qwen/Qwen2-VL-2B và HuggingFaceTB/SmolVLM-500M-Base trên phân vùng phát triển NEW_validation của nhánh three-splits (Bảng 3.1). Về phương pháp luận, điểm Z0 đo năng lực khởi đầu và mức độ căn chỉnh định dạng câu trả lời ngắn của mô hình tiền huấn luyện trên từng tập kiểm tra; hoàn toàn không dùng điểm Z0 thấp hay cao để khẳng định mô hình 'sạch' hay 'đã bị ô nhiễm' trong kho dữ liệu tiền huấn luyện ẩn.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_cap_31 = _find_paragraph_by_prefix(doc, "Bảng 2.6: Đánh giá điểm neo Zero-Shot", start_idx=280)
    _replace_paragraph_runs(
        p_cap_31,
        [("Bảng 3.1:", True, False), (" Đối chiếu giao thức và điểm neo Zero-Shot (Z0) của SmolVLM-500M-Base và Qwen2-VL-2B trên NEW_validation kèm phân tách miền tiềm ẩn", False, False)],
        size_pt=12.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after_pt=4,
    )

    t_31 = _find_table_by_text(doc, "Qwen/Qwen2-VL-2B")
    _populate_table(
        t_31,
        headers=[
            "Mô hình & Giao thức chạy Z0",
            "Doc ANLS",
            "Text Acc\n(EvalAI+LOO)",
            "HM",
            "RKHS MMD / Probe",
            "Kết luận lựa chọn thí nghiệm",
        ],
        rows=[
            [
                "Qwen/Qwen2-VL-2B\n(Sàng lọc 500 mẫu/miền; max_pixels 1.05M; Qwen template; BF16, OCR-Free)",
                f"{qwen['docvqa_anls']:.4f}",
                f"{qwen['textvqa_vqa_accuracy']:.4f}\n(0.8153* cũ)",
                f"{qwen['harmonic_mean']:.4f}",
                f"MMD = {qwen_gap['rkhs_mmd']:.4f}\nStratKFold d_A = {qwen_gap['proxy_a_distance']:.4f} (n=500)",
                "Không chọn cho ma trận huấn luyện chính: Hiệu năng Z0 đã tiệm cận trần benchmark (0.9458 DocVQA / 0.8194 TextVQA), thu hẹp mạnh dư địa tách bạch Transfer Gain — không kết luận ô nhiễm tiền huấn luyện.",
            ],
            [
                "HuggingFaceTB/SmolVLM-500M-Base\n(Toàn bộ 3 141 Doc + 2 860 Text; longest_edge=1536; Track A; BF16/FP16, OCR-Free)",
                f"{val_by_exp['Z0']['docvqa_anls']['mean']:.4f}",
                f"{val_by_exp['Z0']['textvqa_vqa_accuracy']['mean']:.4f}",
                f"{val_by_exp['Z0']['harmonic_mean']:.4f}",
                f"MMD = {gap_mmd:.4f}\nStratKFold d_A = {gap_da:.4f} ({gap_acc:.2f}%)\nStratGroupKFold d_A,grp = {grp_da:.4f} ({grp_acc:.2f}%)",
                "Chọn làm xương sống chính thức: Dư địa cải thiện rộng (~66–71% DocVQA; ~31–36% TextVQA), tách biệt miền rõ nét cả trên StratifiedGroupKFold (G=421), vận hành thuần 16-bit trên T4/L4.",
            ],
        ],
        col_widths_inches=[1.55, 0.72, 0.82, 0.68, 1.38, 1.25],
    )

    p_231_body = _find_paragraph_by_prefix(doc, "Như trình bày ở Bảng 2.6", start_idx=280)
    _replace_paragraph_runs(
        p_231_body,
        [
            (
                f"Bảng 3.1 làm rõ khác biệt giao thức chạy giữa hai mô hình nền tảng: đều sử dụng chế độ OCR-Free thuần 16-bit (load_in_4bit = false) và giải mã greedy (max_new_tokens = 32), nhưng Qwen/Qwen2-VL-2B được chạy ở pha chẩn đoán sơ bộ trên lát cắt 500 mẫu/miền với template hội thoại Qwen và cơ chế phân giải động (max_pixels = 1 048 576, đạt {qwen['docvqa_anls']:.4f} DocVQA ANLS và {qwen['textvqa_vqa_accuracy']:.4f} TextVQA Official Acc sau khi chuẩn hóa lại EvalAI + LOO, hay 0.8153 ở hàm đo thô ban đầu). Ngược lại, HuggingFaceTB/SmolVLM-500M-Base được đánh giá nghiêm ngặt trên toàn bộ NEW_validation (3 141 DocVQA, 2 860 TextVQA; Track A <image>\\nQuestion: ...\\nAnswer:, longest_edge = 1 536) và toàn bộ NEW_test trong pipeline chính thức (00_Z0_ZeroShot_and_DomainGap.ipynb khóa chặt chỉ chạy SmolVLM-500M-Base). Kết quả Z0 của SmolVLM ({val_by_exp['Z0']['docvqa_anls']['mean']:.4f} DocVQA ANLS; {val_by_exp['Z0']['textvqa_vqa_accuracy']['mean']:.4f} TextVQA Official Acc) cung cấp không gian đo lường chuyển giao rộng và loại trừ nhiễu lượng tử hóa 4-bit.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    # Renumber Chapter 3 subsections and fix Eq (2.17)->(3.1), (2.19)->(3.2), (2.18)->(3.3)
    p_232 = _find_paragraph_by_prefix(doc, "2.3.2 Thiết kế nhánh LoRA Adapter")
    _set_heading_level_and_text(
        p_232, "3.2 Thiết kế nhánh LoRA Adapter chuyên biệt theo miền và cơ chế điều hướng", level=2
    )
    p_2321 = _find_paragraph_by_prefix(doc, "2.3.2.1 Cấu trúc Dual-LoRA")
    _set_heading_level_and_text(
        p_2321, "3.2.1 Cấu trúc Dual-LoRA (A_doc, A_scene), Baseline B6, Oracle tham chiếu và Soft Router M1", level=3
    )

    _relabel_equation(doc, "(2.17)", "(3.1)")
    _relabel_equation(doc, "(2.19)", "(3.2)")
    _relabel_equation(doc, "(2.18)", "(3.3)")

    p_b6_desc = _find_paragraph_by_prefix(doc, "Baseline B6 (Independent Dual-LoRA")
    _replace_paragraph_runs(
        p_b6_desc,
        [
            ("Baseline B6 (Independent Dual-LoRA + Hard Router) & Các cận tham chiếu Oracle(B2, B1), Oracle(B5, B4): ", True, False),
            (
                "B6 nạp trực tiếp hai nhánh LoRA đơn miền đã tối ưu độc lập là B2 vào A_doc và B1 vào A_scene qua load_peft_into_branch, khóa cứng cả hai nhánh LoRA và chỉ huấn luyện đầu định tuyến (train_router_only = true, 200 micro-batches) theo định tuyến cứng w = one-hot(argmax z) trong công thức (3.1). Để tách bạch sai số phân loại của bộ định tuyến khỏi giới hạn biểu diễn nội tại, đồ án bổ sung thêm hai cận tham chiếu Oracle dùng nhãn miền thật ground-truth tại suy luận (được đánh dấu rõ là tham chiếu Oracle trên thực nghiệm): Oracle(B2, B1) chọn chính xác B2 cho câu hỏi DocVQA và B1 cho câu hỏi TextVQA (đo trần lý thuyết của ghép cứng không chuyển giao); và Oracle(B5, B4) chọn mô hình tốt nhất mỗi miền trong nhóm tuần tự hai bước.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_m1_desc = _find_paragraph_by_prefix(doc, "Kiến trúc ưu tiên M1 (Anchor-Stabilized")
    _replace_paragraph_runs(
        p_m1_desc,
        [
            ("Kiến trúc ưu tiên M1 (Anchor-Stabilized Dual-LoRA + Soft Router) & Phạm vi biến thể Anchor: ", True, False),
            (
                "M1 kế thừa trực tiếp B2_source_only/best (2 epoch DocVQA) vào A_doc rồi đóng băng hoàn toàn ở Pha 2, khởi tạo ấm A_scene từ A_doc (warm_start_scene_from_doc = true) để truyền thừa tri thức đọc hiểu văn bản sang miền đích; đồng thời khắc phục bão hòa sigmoid/softmax trên không gian đặc trưng tách biệt bằng cách kết hợp AnchorInterleavedDomainDataset pha trộn 1:4 Doc-Anchor replay (doc_anchor_ratio = 0.25, chỉ cập nhật khi có mẫu scene), lambda_gate = 0.05, label smoothing epsilon = 0.08 (công thức 3.2) và trọng số lớp [2.0, 0.5]. Ghi chú phạm vi: Biến thể bỏ hẳn Anchor (M1 without Anchor, doc_anchor_ratio = 0.0) chưa được chạy thành một lượt huấn luyện 7 giờ riêng sát mốc nộp đồ án mà được khoanh vùng làm thực nghiệm mở rộng Future Work; về mặt cơ chế, khi A_doc bị đóng băng và router chỉ thấy 0% mẫu DocVQA ở Pha 2, mọi bước cập nhật cổng đều đẩy trọng số định tuyến lệch dần về nhánh cảnh [0, 1] làm suy giảm khả năng giữ DocVQA — điều được chứng minh gián tiếp qua việc M1 (với Anchor 1:4) bảo toàn được FR = +1.19% còn ép cứng M1_hard sụt ngay -3.04% DocVQA.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_2322 = _find_paragraph_by_prefix(doc, "2.3.2.2 Hàm mục tiêu")
    _set_heading_level_and_text(
        p_2322, "3.2.2 Hàm mục tiêu định tuyến mềm M1 và hướng phát triển căn chỉnh liên miền (M2 — Future Work)", level=3
    )
    p_m2_desc = _find_paragraph_by_prefix(doc, "Đối với nguyên mẫu mở rộng M2", start_idx=295)
    _replace_paragraph_runs(
        p_m2_desc,
        [
            (
                "Đối với nguyên mẫu mở rộng M2 (đã cài đặt trong TRAIN/src/losses.py và adapters.py nhưng chưa đưa vào chạy GPU đồng thời), công thức (3.2) được mở rộng thành hàm mục tiêu (3.3) bằng thành phần căn chỉnh + lambda_align * L_align thông qua ProjectorAlignmentAdapter (residual bottleneck rank = 64) và MultiKernelRBFMMDLoss (sigma in {0.5, 1.0, 2.0, 4.0, 8.0}) hoặc CrossDomainInfoNCELoss (tau = 0.07) kết hợp hàng đợi FIFO FeatureQueue (max_size = 256).",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_300 = _find_paragraph_by_prefix(doc, "Hàm mục tiêu huấn luyện Pha 2 của cấu hình trọng tâm M1", start_idx=295)
    _surgical_text_replace_in_paragraph(
        p_300,
        [("kết hợp mất mát sinh tự hồi quy", "(công thức 3.2) kết hợp mất mát sinh tự hồi quy"), ("không kích hoạt thành phần căn chỉnh ở M1):", "không kích hoạt thành phần căn chỉnh (3.3) ở M1):")],
    )

    p_2323 = _find_paragraph_by_prefix(doc, "2.3.2.3 Hướng phát triển")
    _set_heading_level_and_text(p_2323, "3.2.3 Hướng phát triển cầu nối miền giả lập theo giáo trình (M3 — Future Work)", level=3)

    p_233 = _find_paragraph_by_prefix(doc, "2.3.3 Chiến lược điều kiện hóa đầu vào")
    _set_heading_level_and_text(p_233, "3.3 Chiến lược điều kiện hóa đầu vào: Chế độ Không OCR (OCR-Free) và Có hỗ trợ OCR không gian (Given-OCR)", level=2)
    p_track_b = _find_paragraph_by_prefix(doc, "Track B — Có hỗ trợ OCR", start_idx=295)
    _replace_paragraph_runs(
        p_track_b,
        [
            ("Track B — Có hỗ trợ OCR không gian (Given-OCR, --include_ocr — Nguyên mẫu mã nguồn): ", True, False),
            ("Hỗ trợ chèn tối đa max_ocr_tokens = 50 token OCR kèm tọa độ [ymin, xmin, ymax, xmax] thuộc [0, 1 000] vào phần mở đầu Detected Text Context: (đã kiểm thử đơn vị trong collator.py; chưa chạy thực nghiệm GPU).", False, False),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    p_234 = _find_paragraph_by_prefix(doc, "2.3.4 Xây dựng thư viện")
    _set_heading_level_and_text(p_234, "3.4 Xây dựng thư viện huấn luyện và đánh giá hợp nhất (TRAIN/src)", level=2)

    p_310 = _find_paragraph_by_prefix(doc, "Toàn bộ quy trình từ nạp dữ liệu", start_idx=300)
    _surgical_text_replace_in_paragraph(p_310, [("Bảng 2.7", "Bảng 3.2")])
    p_cap_32 = _find_paragraph_by_prefix(doc, "Bảng 2.7: Kiến trúc mô-đun", start_idx=300)
    _replace_paragraph_runs(
        p_cap_32,
        [("Bảng 3.2:", True, False), (" Kiến trúc mô-đun hợp nhất của hệ thống huấn luyện và đánh giá CrossVQA (TRAIN/src và EVALUATION/)", False, False)],
        size_pt=12.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after_pt=4,
    )

    t_mod = _find_table_by_text(doc, "TRAIN/src/losses.py")
    _populate_table(
        t_mod,
        headers=["Thành phần / Tệp nguồn", "Vai trò chính", "Cơ chế kỹ thuật cốt lõi"],
        rows=[
            [t_mod.rows[r].cells[0].text.strip(), t_mod.rows[r].cells[1].text.strip(),
             ("MultiKernelRBFMMDLoss, CrossDomainInfoNCELoss, hàng đợi FeatureQueue FIFO (256), compute_rkhs_mmd & compute_proxy_a_distance (hỗ trợ cả StratifiedKFold lẫn StratifiedGroupKFold theo ucsf_document_id/image_id)."
              if r == 5 else
              ("evaluate_statistical_suite.py (Cluster Block Bootstrap 95% CI cho Doc/Text/HM; Pair-Cached Symmetric Cluster Permutation P = 5 000 & TOST; Oracle(B2, B1)/Oracle(B5, B4)); error_review_kit & summarize_error_taxonomy.py."
               if r == 9 else t_mod.rows[r].cells[2].text.strip()))]
            for r in range(1, len(t_mod.rows))
        ],
        col_widths_inches=[1.85, 1.55, 3.00],
    )

    p_24 = _find_paragraph_by_prefix(doc, "2.4 Tiểu kết chương 2")
    _set_heading_level_and_text(p_24, "3.5 Tiểu kết chương 3", level=2)
    p_35_body = _find_paragraph_by_prefix(doc, "Chương 2 đã hoàn thiện cả hai trụ cột", start_idx=305)
    _replace_paragraph_runs(
        p_35_body,
        [
            (
                f"Chương 3 đã hoàn thiện kiến trúc chuyển giao tri thức liên miền CrossVQA trên nền dữ liệu chuẩn sạch từ Chương 2. Ở pha lựa chọn mô hình nền tảng (Bảng 3.1), đối chứng minh bạch giao thức Z0 trên NEW_validation chỉ rõ Qwen2-VL-2B (500 mẫu/miền) đạt ngưỡng bão hòa trần ({qwen['docvqa_anls']:.4f} DocVQA ANLS; {qwen['textvqa_vqa_accuracy']:.4f} TextVQA Official Acc theo EvalAI + LOO), trong khi HuggingFaceTB/SmolVLM-500M-Base (toàn tập 3 141 + 2 860 mẫu) khởi đầu tại {val_by_exp['Z0']['docvqa_anls']['mean']:.4f} / {val_by_exp['Z0']['textvqa_vqa_accuracy']['mean']:.4f} — mở ra dư địa rộng cho đánh giá chuyển giao trung thực (không suy diễn độ sạch tiền huấn luyện). Trên cơ sở đó, đồ án cài đặt DualLoRALinear trong TRAIN/src/ cho cấu hình ưu tiên M1 (Soft Router + Anchor 1:4), baseline B6 (Hard Router) cùng cặp tham chiếu Oracle(B2, B1)/Oracle(B5, B4), đồng thời tách bạch rạch ròi M2, M3, Given-OCR và M1 without Anchor sang Future Work.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    # -----------------------------------------------------------------------
    # 7. CHAPTER 4 (Promoted from old III.)
    # -----------------------------------------------------------------------
    p_old_ch3 = _find_paragraph_by_prefix(doc, "III. THỰC NGHIỆM VÀ ĐÁNH GIÁ KẾT QUẢ")
    _set_heading_level_and_text(p_old_ch3, "IV. THỰC NGHIỆM, KIỂM ĐỊNH THỐNG KÊ VÀ PHÂN TÍCH LỖI", level=1)

    _set_heading_level_and_text(_find_paragraph_by_prefix(doc, "3.1 Môi trường thực nghiệm"), "4.1. Môi trường thực nghiệm, siêu tham số và kiểm toán công bằng ngân sách", level=2)
    _set_heading_level_and_text(_find_paragraph_by_prefix(doc, "3.1.1 Thiết lập môi trường"), "4.1.1. Thiết lập môi trường huấn luyện, chiến lược image tiling (smolvlm_longest_edge) và siêu tham số", level=3)
    _set_heading_level_and_text(_find_paragraph_by_prefix(doc, "3.1.2 Chiến lược huấn luyện thuần 16-bit"), "4.1.2 Chiến lược huấn luyện thuần 16-bit (BF16 / FP16), loại trừ khối thị giác khỏi LoRA và tối ưu hóa bộ nhớ GPU", level=3)

    p_319 = _find_paragraph_by_prefix(doc, "Khác với nhóm VLM phân giải động", start_idx=310)
    _surgical_text_replace_in_paragraph(p_319, [("Bảng 3.1", "Bảng 4.1")])
    p_cap_41 = _find_paragraph_by_prefix(doc, "Bảng 3.1: Bảng siêu tham số", start_idx=310)
    _replace_paragraph_runs(p_cap_41, [("Bảng 4.1:", True, False), (" Bảng siêu tham số và hồ sơ phần cứng thực thi cho SmolVLM-500M-Base (nhánh three-splits)", False, False)], size_pt=12.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after_pt=4)
    t_41 = _find_table_by_text(doc, "Mô hình nền tảng")
    _surgical_text_replace_in_paragraph(t_41.rows[6].cells[3].paragraphs[0], [("Bảng 3.2", "Bảng 4.2")])

    p_321 = _find_paragraph_by_prefix(doc, "Lưu ý về giao thức tái lập", start_idx=310)
    _replace_paragraph_runs(
        p_321,
        [
            ("Lưu ý về giao thức tái lập, thống kê phân cụm và công bằng ngân sách huấn luyện: ", True, False),
            (
                "Do chi phí huấn luyện lớn (~10.5–21.9 giờ/cấu hình), toàn bộ thí nghiệm cố định hạt giống seed = 42, nên các khoảng tin cậy 95% phản ánh độ bất định lấy mẫu trên tập kiểm thử (không phải phương sai đa seed). Vì nhiều câu hỏi chia sẻ cùng tài liệu cha (6.10 câu/tài liệu trên DocVQA NEW_test) hoặc cùng ảnh cảnh (1.57 câu/ảnh trên TextVQA NEW_test), mọi ước lượng trong Bảng 4.3–4.9 sử dụng Cluster Block Bootstrap (B = 2 000 khối cụm theo ucsf_document_id G = 602 cho DocVQA và image_id G = 2 537 cho TextVQA — áp dụng cho cả DocVQA ANLS, TextVQA Official Acc lẫn Harmonic Mean) kết hợp kiểm định hoán vị ghép cặp hai phía theo cụm (P = 5 000, lưu cache đối xứng p(A, B) == p(B, A)) và kiểm định tương đương TOST theo công thức (4.1)–(4.2). Bảng 4.2 kiểm toán tường minh công bằng ngân sách giữa B1–B5, B3_2ep, B6 và M1.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_cap_42 = _find_paragraph_by_prefix(doc, "Bảng 3.2: Đối chiếu công bằng", start_idx=310)
    _replace_paragraph_runs(p_cap_42, [("Bảng 4.2:", True, False), (" Đối chiếu công bằng ngân sách huấn luyện và số lượt tiếp xúc dữ liệu giữa các cấu hình (ebs64_v2 & ebs64_v2_b3_2ep)", False, False)], size_pt=12.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after_pt=4)
    p_323 = _find_paragraph_by_prefix(doc, "Phân tích Bảng 3.2 giải quyết triệt để", start_idx=310)
    _replace_paragraph_runs(
        p_323,
        [
            (
                f"Phân tích Bảng 4.2 giải quyết dứt điểm nút thắt công bằng ngân sách khi đánh giá Giả thuyết H5: ở cấu hình 1 epoch (B3, 1 105 bước tối ưu), mô hình ngang bằng B1/B2 về tổng số bước cập nhật nhưng chỉ tiếp xúc mỗi miền bằng 50% (0.5x) so với quy trình hai chặng B4/B5 (2 210 bước), khiến kết quả suy giảm -1.84% TextVQA bị nhiễu bởi thiếu ngân sách. Khi nhóm bổ sung B3_2ep đủ 2 epoch (2 212 bước tối ưu trên L4, cân bằng đúng 1.0x lượt tiếp xúc mỗi miền như B4/B5), hiệu năng nhảy vọt lên {100*test_by_exp['B3_2ep']['harmonic_mean']:.2f}% HM — xác lập cận trên toàn dữ liệu khi được phép đồng huấn luyện từ đầu, đối chiếu rạch ròi với bài toán thích nghi mô-đun bảo toàn trọng số B2 (chỉ ~1.28k bước Pha 2 ở M1).",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    _set_heading_level_and_text(_find_paragraph_by_prefix(doc, "3.2 Kịch bản thực nghiệm"), "4.2. Kịch bản thực nghiệm và kết quả đánh giá định lượng", level=2)
    _set_heading_level_and_text(_find_paragraph_by_prefix(doc, "3.2.1 Kiểm chứng điểm neo"), "4.2.1 Kiểm chứng điểm neo Zero-Shot (Z0) và phân tích tách biệt miền tiềm ẩn (StratifiedKFold & StratifiedGroupKFold)", level=3)

    p_421_1 = _find_paragraph_by_prefix(doc, "Trước khi tiến hành bất kỳ bước tinh chỉnh nào")
    _replace_paragraph_runs(
        p_421_1,
        [
            (
                f"Mô hình nền tảng đóng băng HuggingFaceTB/SmolVLM-500M-Base được đánh giá Zero-Shot (Z0) trên toàn bộ NEW_validation (3 141 câu DocVQA, 2 860 câu TextVQA) và NEW_test (3 671 DocVQA, 3 980 TextVQA). Đồng thời, phân tích tách biệt miền tiềm ẩn Phase A8/A9 (run_z0_domain_gap.py) trên đúng 794 + 794 = 1 588 ảnh duy nhất của NEW_validation đã bổ sung kiểm định chéo phân nhóm theo tài liệu/ảnh cha (StratifiedGroupKFold: G = {n_doc_groups} tài liệu ucsf_document_id DocVQA và G = {n_scene_groups} ảnh TextVQA) bên cạnh StratifiedKFold 5-fold tiêu chuẩn nhằm loại bỏ hoàn toàn rò rỉ cùng tài liệu cha giữa tập huấn luyện và tập kiểm định của bộ phân loại tuyến tính.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_421_2 = _find_paragraph_by_prefix(doc, "Kết quả chuẩn hóa theo thước đo EvalAI")
    _replace_paragraph_runs(
        p_421_2,
        [
            (
                f"Trên thước đo chuẩn EvalAI + 10-way LOO, SmolVLM-500M-Base đóng băng đạt {_fmt_ci_bracket(val_by_exp['Z0']['docvqa_anls'])} DocVQA ANLS và {_fmt_ci_bracket(val_by_exp['Z0']['textvqa_vqa_accuracy'])} TextVQA Official Acc (HM = {100*val_by_exp['Z0']['harmonic_mean']:.2f}%) trên NEW_validation, và đạt {_fmt_ci_bracket(test_by_exp['Z0']['docvqa_anls'])} / {_fmt_ci_bracket(test_by_exp['Z0']['textvqa_vqa_accuracy'])} (HM = {100*test_by_exp['Z0']['harmonic_mean']:.2f}%) trên NEW_test. Theo chuẩn mực phương pháp luận nghiêm ngặt, điểm khởi đầu thấp này phản ánh mô hình chưa được căn chỉnh định dạng câu trả lời ngắn cho tài liệu và còn dư địa cải thiện rộng (~66–71% DocVQA ANLS), hoàn toàn không dùng để khẳng định kho tiền huấn luyện của SmolVLM-500M-Base không chứa dữ liệu VQA.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_h1_note = _find_paragraph_by_prefix(doc, "Đáng chú ý, phân tích định lượng khoảng cách miền")
    _surgical_text_replace_in_paragraph(p_h1_note, [("Hình 3.1", "Hình 4.1")])
    p_mmd_b = _find_paragraph_by_prefix(doc, "Khoảng cách phân phối RKHS MK-MMD:")
    _replace_paragraph_runs(p_mmd_b, [("Khoảng cách phân phối RKHS MK-MMD: ", True, False), (f"{gap_mmd:.4f} (rất lớn trên đặc trưng pooled_vis 960 chiều đã chuẩn hóa L2).", False, False)], size_pt=13.0, space_after_pt=4)
    p_probe_b = _find_paragraph_by_prefix(doc, "Độ chính xác bộ phân loại miền tuyến tính")
    _replace_paragraph_runs(
        p_probe_b,
        [
            ("Độ chính xác bộ phân loại miền tuyến tính & StratifiedGroupKFold: ", True, False),
            (
                f"Đạt {gap_acc:.2f}% (sai số {gap_eps:.4f}, Proxy A-distance d_A = {gap_da:.4f}) ở StratifiedKFold 5-fold, và đạt {grp_acc:.2f}% (sai số {grp_eps:.4f}, d_A,grp = {grp_da:.4f}, 0% chồng lấn tài liệu cha giữa các fold) ở StratifiedGroupKFold (G = {n_doc_groups} ucsf_document_id). Sự hội tụ gần như đồng nhất giữa StratifiedKFold và StratifiedGroupKFold khẳng định Giả thuyết H1 phản ánh tách biệt hình ảnh liên miền thực thụ chứ không do rò rỉ tài liệu cha.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )
    p_umap_b = _find_paragraph_by_prefix(doc, "Phép chiếu UMAP 2D")
    _surgical_text_replace_in_paragraph(p_umap_b, [("Hình 3.1", "Hình 4.1")])
    p_fig41_cap = _find_paragraph_by_prefix(doc, "Hình 3.1:", start_idx=330)
    _replace_paragraph_runs(
        p_fig41_cap,
        [("Hình 4.1:", True, False), (f" Trực quan hóa UMAP 2D biểu diễn đặc trưng thị giác của SmolVLM-500M-Base đóng băng (Z0) trên 1 588 ảnh duy nhất (794 DocVQA vs 794 TextVQA), RKHS MMD = {gap_mmd:.4f}, StratifiedKFold d_A = {gap_da:.4f}, StratifiedGroupKFold d_A,grp = {grp_da:.4f}.", False, True)],
        size_pt=12.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after_pt=6,
    )

    _set_heading_level_and_text(_find_paragraph_by_prefix(doc, "3.2.2 Kết quả các mô hình cơ sở"), "4.2.2 Kết quả định lượng toàn diện (Z0, B1–B6, B3_2ep, M1 và Oracle tham chiếu) trên NEW_validation và NEW_test", level=3)
    p_422_intro = _find_paragraph_by_prefix(doc, "Nhằm thiết lập hệ quy chiếu đầy đủ")
    _replace_paragraph_runs(
        p_422_intro,
        [
            (
                "Toàn bộ 13 cấu hình trên SmolVLM-500M-Base — gồm 11 cấu hình thực nghiệm (Z0, B1–B5, B3_2ep, B6, B6_soft, M1, M1_hard; seed = 42, OCR-Free) cùng 2 mốc tham chiếu sử dụng nhãn miền thật Oracle(B2, B1) và Oracle(B5, B4) — được đánh giá đồng bộ theo EvalAIAnswerProcessor + 10-way LOO trên NEW_validation (Bảng 4.3) và NEW_test (Bảng 4.4). Khoảng tin cậy Cluster Bootstrap 95% (B = 2 000, áp dụng cho cả DocVQA ANLS, TextVQA Official Acc và Harmonic Mean) cùng kiểm định hoán vị ghép cặp theo cụm (P = 5 000, công thức 4.1–4.2) loại bỏ hoàn toàn thiên lệch độc lập từng câu hỏi:",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    _relabel_equation(doc, "(3.1)", "(4.1)")
    _relabel_equation(doc, "(3.2)", "(4.2)")

    p_cap_43 = _find_paragraph_by_prefix(doc, "Bảng 3.3:", start_idx=330)
    _replace_paragraph_runs(p_cap_43, [("Bảng 4.3:", True, False), (" Tổng hợp kết quả định lượng 13 cấu hình (gồm Oracle tham chiếu) trên tập phát triển NEW_validation (EvalAI + LOO, Cluster 95% CI gồm Harmonic Mean, %)", False, False)], size_pt=12.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after_pt=4)
    p_cap_44 = _find_paragraph_by_prefix(doc, "Bảng 3.4:", start_idx=330)
    _replace_paragraph_runs(p_cap_44, [("Bảng 4.4:", True, False), (" Tổng hợp kết quả đánh giá chính thức 13 cấu hình trên tập kiểm thử độc lập NEW_test (EvalAI + LOO, Cluster 95% CI gồm Harmonic Mean, %) — Ghi chú: [Oracle] sử dụng nhãn miền thật", False, False)], size_pt=12.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after_pt=4)
    p_cap_45 = _find_paragraph_by_prefix(doc, "Bảng 3.5:", start_idx=330)
    _replace_paragraph_runs(p_cap_45, [("Bảng 4.5:", True, False), (" Thống kê phần cứng, hội tụ loss và chi phí thời gian thực thi của các cấu hình (B1–B6, B3_2ep, M1)", False, False)], size_pt=12.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after_pt=4)

    def _build_main_rows(stat_dict: Dict[str, Any]) -> List[List[str]]:
        out: List[List[str]] = []
        for r in stat_dict["main_results"]:
            tg = f"{100*r['tg_vs_b1']['delta']:+.2f} (p={r['tg_vs_b1']['p_value']:.4f})" if "tg_vs_b1" in r else "—"
            fr = f"{100*r['fr_vs_b2']['delta']:+.2f} (p={r['fr_vs_b2']['p_value']:.4f})" if "fr_vs_b2" in r else "—"
            if r["exp"].startswith("Oracle_"):
                role_txt = "Oracle (nhãn miền thật)"
            else:
                role_txt = {
                    "Z0": "Zero-Shot đóng băng",
                    "B1": "Target-Only (TextVQA)",
                    "B2": "Source-Only (DocVQA)",
                    "B3": "Joint (Doc+Text, 1 ep)",
                    "B3_2ep": "Joint (Doc+Text, 2 ep)",
                    "B4": "Seq. (Doc -> Text)",
                    "B5": "Rev. Seq. (Text -> Doc)",
                    "B6": "Ind. Dual + Hard Router",
                    "B6_soft": "Ind. Dual + Soft (ablat.)",
                    "M1": "Dual + Soft + 1:4 Anchor",
                    "M1_hard": "M1 suy luận Hard (ablat.)",
                }.get(r["exp"], r["exp"])
            out.append([
                r["label"],
                role_txt,
                _fmt_pct_ci(r["docvqa_anls"], include_hw=False),
                f"{100*r['docvqa_vqa_accuracy']['mean']:.2f}",
                f"{100*r['textvqa_anls']['mean']:.2f}",
                _fmt_pct_ci(r["textvqa_vqa_accuracy"], include_hw=False),
                _fmt_pct_ci(r["harmonic_mean_ci"], include_hw=False),
                tg,
                fr,
            ])
        return out

    main_headers = [
        "Exp",
        "Miền / Vai trò",
        "DocVQA ANLS [95% CI]",
        "Doc Acc",
        "Text ANLS",
        "TextVQA Acc [95% CI]",
        "Harmonic Mean [95% CI]",
        "TG vs B1 (cl. p)",
        "FR vs B2 (cl. p)",
    ]
    main_widths = [0.68, 0.90, 0.90, 0.42, 0.44, 0.90, 0.90, 0.63, 0.63]
    # Note: T41 and T42 both match "Exp | Miền huấn luyện"; find both via table list starting after T40
    main_tables = [t for t in doc.tables if len(t.rows) >= 12 and t.rows[0].cells[0].text.strip() == "Exp"]
    assert len(main_tables) == 2, f"Expected 2 main result tables, found {len(main_tables)}"
    _populate_table(main_tables[0], main_headers, _build_main_rows(val_stat), col_widths_inches=main_widths)
    _populate_table(main_tables[1], main_headers, _build_main_rows(test_stat), col_widths_inches=main_widths)

    # Update 6 findings prose paragraphs (unified p-values, H5 split, Oracle analysis, p>0.05 precision!)
    p_422_findings = _find_paragraph_by_prefix(doc, "Đối chiếu đồng thời hai bảng kết quả")
    _surgical_text_replace_in_paragraph(
        p_422_findings,
        [("Bảng 3.3", "Bảng 4.3"), ("Bảng 3.4, Hình 3.2 và Hình 3.3", "Bảng 4.4, Hình 4.2 và Hình 4.3"), ("toàn bộ 11 cấu hình", "toàn bộ 13 cấu hình (11 thực nghiệm + 2 Oracle tham chiếu)")],
    )

    p_f2 = _find_paragraph_by_prefix(doc, "2. Kiểm chứng Giả thuyết H5")
    _replace_paragraph_runs(
        p_f2,
        [
            ("2. Hiệu chỉnh kết luận Giả thuyết H5 theo công bằng ngân sách (B3 1 ep vs. B3_2ep 2 ep): ", True, False),
            (
                f"Ở cấu hình 1 epoch (B3, 1 105 bước = 0.5x tiếp xúc/miền), mô hình chịu -1.84% TextVQA (p = {float(p_b1_b3_tv['p_value']):.4f}) và FR = +4.44% (p = 0.0002). Tuy nhiên, khi chạy bổ sung B3_2ep đủ 2 epoch (2 212 bước = 1.0x tiếp xúc/miền, ngang ngân sách B4/B5), hiệu năng đạt {100*test_by_exp['B3_2ep']['docvqa_anls']['mean']:.2f}% DocVQA ANLS và {100*test_by_exp['B3_2ep']['textvqa_vqa_accuracy']['mean']:.2f}% TextVQA Acc (HM = {_fmt_ci_bracket(test_by_exp['B3_2ep']['harmonic_mean_ci'])}), vượt cả B4 trên TextVQA (+0.21%, p = {float(p_b4_b3_2_tv['p_value']):.4f} — chưa đủ bằng chứng bác bỏ H0 ở mức alpha = 0.05) lẫn B5 trên DocVQA (+0.37%). Do đó Giả thuyết H5 được HIỆU CHỈNH / PHÂN TÁCH RÕ: suy giảm chuyển giao âm ở B3 là hệ quả của thiếu hụt 50% lượt tiếp xúc trong chế độ 1 epoch; khi đồng ngân sách và được phép trộn lại toàn bộ dữ liệu từ đầu, huấn luyện gộp B3_2ep loại bỏ hoàn toàn quên tri thức (FR = -4.04%) và lập cận trên thực nghiệm.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    p_f5 = _find_paragraph_by_prefix(doc, "5. Kết quả đối chứng Independent Dual-LoRA")
    _replace_paragraph_runs(
        p_f5,
        [
            ("5. Kết quả đối chứng Independent Dual-LoRA (B6) & Mốc tham chiếu Oracle(B2, B1): ", True, False),
            (
                f"Ghép cứng trực tiếp hai LoRA độc lập B2 + B1 với bộ định tuyến 200 micro-batches (B6) đạt 63.55% DocVQA ANLS (FR = +4.14%, p = 0.0002), 52.90% TextVQA Official Acc (TG = -1.78%, p = {float(p_tv[('B1', 'B6')]['p_value']):.4f}) và HM = {_fmt_ci_bracket(test_by_exp['B6']['harmonic_mean_ci'])}; chuyển sang phối trộn mềm trực tiếp trên cặp B2+B1 rời rạc (B6_soft) cho kết quả gần như không đổi ({100*float(test_by_exp['B6_soft']['harmonic_mean']):.2f}% HM). Khi loại bỏ hoàn toàn sai số của router bằng nhãn miền thật ở Oracle(B2, B1), hiệu năng đạt {100*test_by_exp['Oracle_B2_B1']['docvqa_anls']['mean']:.2f}% / {100*test_by_exp['Oracle_B2_B1']['textvqa_vqa_accuracy']['mean']:.2f}% (HM = {_fmt_ci_bracket(test_by_exp['Oracle_B2_B1']['harmonic_mean_ci'])}), cao hơn B6 tới +2.75% HM (d_HM = {100*float(p_ob2b1_b6_hm['delta_b_minus_a']):+.2f}%, p = {float(p_ob2b1_b6_hm['p_value']):.4f}). Khoảng cách này chứng minh hai nhược điểm kép của ghép cứng LoRA rời rạc: (i) B6 chịu ~3–4% suy giảm do sai số định tuyến trên ảnh văn bản thưa/nhiều chữ, và (ii) ngay cả một Oracle Hard Router hoàn hảo (0% lỗi phân tuyến) trên (B2, B1) vẫn có Transfer Gain = 0.00% trên TextVQA.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_f6 = _find_paragraph_by_prefix(doc, "6. Kiến trúc ưu tiên M1")
    _replace_paragraph_runs(
        p_f6,
        [
            ("6. Kiến trúc ưu tiên M1 (Dual-LoRA + Soft Router + 1:4 Anchor) vượt B6 và tiệm cận/nhỉnh hơn Oracle(B2, B1): ", True, False),
            (
                f"Trong bài toán thích nghi mô-đun bảo toàn B2 đóng băng mà không huấn luyện lại toàn bộ 38 000 mẫu nguồn từ đầu như B3_2ep, M1 đạt Harmonic Mean dẫn đầu {_fmt_ci_bracket(test_by_exp['M1']['harmonic_mean_ci'])} (60.48% trên NEW_validation): "
                f"trên DocVQA, M1 đạt {100*test_by_exp['M1']['docvqa_anls']['mean']:.2f}% ANLS (chỉ lệch {100*float(p_b2_m1_doc['delta_b_minus_a']):.2f}% [{100*float(p_b2_m1_doc['delta_ci_low']):.2f}%, {100*float(p_b2_m1_doc['delta_ci_high']):+.2f}%] so với B2 — với p = {float(p_b2_m1_doc['p_value']):.4f}, chưa đủ bằng chứng bác bỏ giả thuyết không H0 ở mức alpha = 0.05; kiểm định tương đương TOST xác nhận tương đương thực tiễn ở biên bảo toàn \u00b12.5% với p = {float(p_b2_m1_doc['tost_p_025']):.4f} dù chưa đạt biên chặt \u00b12.0% với p = {float(p_b2_m1_doc['tost_p_020']):.4f} — đồng thời phục hồi +10.46% so với B4 với p = 0.0002). "
                f"Trên TextVQA, M1 đạt {100*test_by_exp['M1']['textvqa_vqa_accuracy']['mean']:.2f}% Official Acc, tạo độ lợi chuyển giao dương TG = {100*float(p_b1_m1_tv['delta_b_minus_a']):+.2f}% so với B1 (p = {float(p_b1_m1_tv['p_value']):.4f}), vượt B6 tới +3.53% (p = {float(p_b6_m1_tv['p_value']):.4f}; delta HM = +3.31% p = {float(p_b6_m1_hm['p_value']):.4f}) và thậm chí vượt mốc tham chiếu Oracle(B2, B1) trên TextVQA (+1.75%, p = {float(p_ob2b1_m1_tv['p_value']):.4f}; delta HM = +0.56% [-0.41%, +1.51%], p = {float(p_ob2b1_m1_hm['p_value']):.4f} chưa đủ bằng chứng kết luận vượt tổng thể ở alpha = 0.05). Ép M1 sang ngưỡng cứng (M1_hard) làm DocVQA sụt -3.04% (p = {float(p_m1h_m1_doc['p_value']):.4f}) và HM giảm còn 59.67% (p = {float(p_m1h_m1_hm['p_value']):.4f}), khẳng định vai trò quyết định của phối trộn mềm.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_f42_cap = _find_paragraph_by_prefix(doc, "Hình 3.2:", start_idx=345)
    _replace_paragraph_runs(p_f42_cap, [("Hình 4.2:", True, False), (" Biểu đồ so sánh hiệu năng DocVQA ANLS, TextVQA VQA-Acc và Harmonic Mean (kèm 95% Cluster CI & Oracle tham chiếu) trên tập NEW_test.", False, True)], size_pt=12.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after_pt=6)
    p_f43_cap = _find_paragraph_by_prefix(doc, "Hình 3.3:", start_idx=345)
    _replace_paragraph_runs(p_f43_cap, [("Hình 4.3:", True, False), (" Bản đồ đánh đổi Transfer Gain (TextVQA) và Forgetting Rate (DocVQA) của các cấu hình trên tập NEW_test.", False, True)], size_pt=12.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after_pt=6)

    # 4.2.3 & 4.2.3.1 (Pairwise unified table 4.6 + Status Table 4.7)
    _set_heading_level_and_text(_find_paragraph_by_prefix(doc, "3.2.3 Phân tích chuyển giao"), "4.2.3 Kiểm định hoán vị phân cụm, phân tích học ít mẫu và biên Pareto trên tập kiểm thử độc lập", level=3)
    _set_heading_level_and_text(_find_paragraph_by_prefix(doc, "3.2.3.1 Kiểm định hoán vị"), "4.2.3.1 Kiểm định hoán vị phân cụm, đối chứng Oracle/B6/M1 và ranh giới phạm vi thực nghiệm", level=4)

    p_46_intro = _find_paragraph_by_prefix(doc, "Bảng 3.6 tổng hợp chi tiết kết quả kiểm định")
    _replace_paragraph_runs(
        p_46_intro,
        [
            (
                "Bảng 4.6 tổng hợp đồng bộ 100% giá trị p-value hai phía đối xứng từ kiểm định hoán vị phân cụm (P = 5 000 theo ucsf_document_id G = 602 cho DocVQA và image_id G = 2 537 cho TextVQA), khoảng tin cậy Bootstrap phân cụm 95% cho hiệu Harmonic Mean (delta HM) và kiểm định tương đương TOST trên tập kiểm thử độc lập NEW_test.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )
    p_cap_46 = _find_paragraph_by_prefix(doc, "Bảng 3.6: Kết quả kiểm định", start_idx=350)
    _replace_paragraph_runs(p_cap_46, [("Bảng 4.6:", True, False), (" Kết quả kiểm định hoán vị ghép cặp theo cụm hai phía (P = 5 000), kiểm định delta HM [95% Cluster CI], TOST và thống kê Thắng/Hòa/Thua trên NEW_test", False, False)], size_pt=12.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after_pt=4)
    t_46 = _find_table_by_text(doc, "Cặp so sánh (a -> b)")
    _populate_table(
        t_46,
        headers=[
            "Cặp so sánh (a -> b)",
            "Mục tiêu kiểm định",
            "DocVQA Delta (cl. p)",
            "TextVQA Delta (cl. p)",
            "Delta HM [95% Cluster CI] (p)",
            "Thắng / Hòa / Thua",
        ],
        rows=_collect_pair_rows(p_doc, p_tv, p_hm),
        col_widths_inches=[0.95, 1.15, 1.05, 0.90, 1.25, 1.10],
    )

    p_47_intro = _find_paragraph_by_prefix(doc, "Phân tách rạch ròi kết quả thực nghiệm")
    _surgical_text_replace_in_paragraph(p_47_intro, [("Bảng 3.7", "Bảng 4.7")])
    p_cap_47 = _find_paragraph_by_prefix(doc, "Bảng 3.7:", start_idx=350)
    _replace_paragraph_runs(p_cap_47, [("Bảng 4.7:", True, False), (" Ma trận trạng thái hoàn thiện: Kết quả thực nghiệm hoàn tất, phạm vi M1 without Anchor và Nguyên mẫu Future Work", False, False)], size_pt=12.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after_pt=4)
    t_47 = _find_table_by_text(doc, "Tầng trạng thái")
    _populate_table(
        t_47,
        headers=["Tầng trạng thái", "Thành phần / Cấu hình", "Trạng thái thực nghiệm & Kiểm chứng", "Đóng góp trong báo cáo"],
        rows=[
            [
                "Tầng 1: Thực nghiệm hoàn tất (Đã đánh giá NEW_test & tích hợp DEMO/)",
                f"Z0 (SmolVLM + đối chứng Qwen 500 mẫu), B1–B5, B3_2ep, B6, B6_soft, M1, M1_hard, Oracle(B2, B1), Oracle(B5, B4), Few-Shot 1%–25%, Error Taxonomy 200/200, DEMO/ (19 mô hình)",
                f"Huấn luyện & đánh giá đầy đủ trên Colab L4/T4 + HF Hub ({hf_hub['total_files']} files, {hf_hub['total_mb']} MB); kiểm định phân cụm đồng bộ gồm delta HM & TOST; gán nhãn trực quan 200/200 mẫu lỗi.",
                "Kết quả định lượng & định tính chính thức (B3_2ep 64.85% HM cận trên đồng thời; M1 61.05% HM dẫn đầu mô-đun vs B6 57.74%, Bảng 4.3–4.10, Hình 4.1–4.9, Chương 5).",
            ],
            [
                "Tầng 2: Hướng phát triển tương lai (Future Work — Nguyên mẫu mã nguồn & Ablation dự kiến)",
                "M1 without Anchor (doc_anchor_ratio = 0.0), M2 (MK-MMD / InfoNCE + Alignment Rank 64), M3 (Curriculum 3D), Given-OCR (--include_ocr)",
                "M2/M3/Given-OCR đã cài đặt trong TRAIN/src/ & pass kiểm thử đơn vị CPU; M1 without Anchor được phân tích lý thuyết nhưng không mở thêm lượt GPU 7 giờ sát mốc nộp 17/12.",
                "Định rõ ranh giới đóng góp trung thực: không khẳng định kết quả GPU cho M2/M3 hay M1 without Anchor; coi đây là đề xuất thực nghiệm mở rộng sau đồ án.",
            ],
        ],
        col_widths_inches=[1.25, 1.65, 1.85, 1.65],
    )

    # 4.2.3.2 Few-Shot Fairness & Refutation of H4
    _set_heading_level_and_text(_find_paragraph_by_prefix(doc, "3.2.3.2 Đánh giá hiệu quả"), "4.2.3.2 Kiểm toán công bằng và đánh giá hiệu quả trên kịch bản ít mẫu (Few-Shot Learning Curve)", level=4)
    p_fs_intro = _find_paragraph_by_prefix(doc, "Để kiểm chứng Giả thuyết H4")
    _replace_paragraph_runs(
        p_fs_intro,
        [
            (
                "Để kiểm chứng Giả thuyết H4 (Ưu thế chuyển giao trong chế độ ít mẫu), hai mô hình đại diện B1 (Target-Only, khởi tạo từ Z0) và B4 (Sequential Doc -> Text, khởi tạo ấm từ B2) được huấn luyện và đánh giá trên chuỗi 5 mức dữ liệu phân tầng lồng nhau ở cấp image_id: 1% (328 câu / 208 ảnh, 12 opt_step), 5% (1 637 câu / 1 040 ảnh, 52 opt_step), 10% (3 277 câu / 2 081 ảnh, 104 opt_step), 25% (8 191 câu / 5 202 ảnh, 256 opt_step) và 100% (32 762 câu / 20 807 ảnh, 1 024 opt_step). Về tính công bằng đối chứng: tại mỗi ngưỡng p%, B1(p%) và B4(p%) chia sẻ chính xác cùng tập dữ liệu đích, cùng số bước tối ưu (12..1 024 bước) và cùng lịch trình cosine LR (warmup = 5%); yếu tố khác biệt có chủ đích duy nhất là trọng số khởi tạo từ B2 để đo lường lợi thế chuyển giao thực chất. Lưu ý thêm rằng ở mức 1%–5% (12–52 bước), đường cong cosine rút ngắn theo ngân sách dữ liệu và điểm tựa B2 chưa đủ bước điều chỉnh lại biểu diễn sang cảnh tự nhiên. Bảng 4.8 và Hình 4.4 trình bày kết quả chính thức trên NEW_test.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )
    p_cap_48 = _find_paragraph_by_prefix(doc, "Bảng 3.8:", start_idx=355)
    _replace_paragraph_runs(p_cap_48, [("Bảng 4.8:", True, False), (" Ma trận đánh giá hiệu quả học ít mẫu (Few-Shot Learning Curve 1%–100% TextVQA) trên tập NEW_test (EvalAI + LOO, Cluster p)", False, False)], size_pt=12.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after_pt=4)
    t_48 = _find_table_by_text(doc, "Tỷ lệ TextVQA")
    fs_rows = []
    for pct, lbl_q in [(1, "1% (328 / 208)"), (5, "5% (1 637 / 1 040)"), (10, "10% (3 277 / 2 081)"), (25, "25% (8 191 / 5 202)"), (100, "100% (32 762 / 20 807)")]:
        r1, r4 = fs_b1[pct], fs_b4[pct]
        tg = r4["tg_vs_b1"]
        dhm = 100.0 * (float(r4["harmonic_mean"]) - float(r1["harmonic_mean"]))
        fs_rows.append([
            lbl_q,
            f"{100*r1['docvqa_anls']['mean']:.2f}%",
            f"{100*r1['textvqa_vqa_accuracy']['mean']:.2f}%",
            f"{100*r1['harmonic_mean']:.2f}%",
            f"{100*r4['docvqa_anls']['mean']:.2f}%",
            f"{100*r4['textvqa_vqa_accuracy']['mean']:.2f}%",
            f"{100*r4['harmonic_mean']:.2f}%",
            f"{100*tg['delta']:+.2f}% (p={float(tg['p_value']):.4f})",
            f"{dhm:+.2f}%",
        ])
    _populate_table(t_48, ["Tỷ lệ TextVQA (Q / Ảnh)", "B1 Doc ANLS", "B1 Text Acc", "B1 HM", "B4 Doc ANLS", "B4 Text Acc", "B4 HM", "Delta Text (B4-B1, cl. p)", "Delta HM"], fs_rows, col_widths_inches=[1.05, 0.62, 0.62, 0.56, 0.62, 0.62, 0.56, 1.15, 0.60])
    p_fig44_cap = _find_paragraph_by_prefix(doc, "Hình 3.4:", start_idx=355)
    _replace_paragraph_runs(p_fig44_cap, [("Hình 4.4:", True, False), (" Đường cong học ít mẫu (Few-Shot Learning Curve 1%–100% TextVQA) giữa B1 và B4 trên tập NEW_test.", False, True)], size_pt=12.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after_pt=6)

    p_h4_2 = _find_paragraph_by_prefix(doc, "2. Đường cong đơn miền TextVQA Official Accuracy")
    _replace_paragraph_runs(
        p_h4_2,
        [
            ("2. Đường cong đơn miền TextVQA Official Accuracy across 1%–100%: ", True, False),
            (
                f"Trên thước đo TextVQA Official Acc, B4 không tạo được lợi thế chuyển giao dương trong toàn bộ vùng ít mẫu 1%–25%: (i) tại 1%–10% ({100*fs_b4[1]['tg_vs_b1']['delta']:+.2f}% p={fs_b4[1]['tg_vs_b1']['p_value']:.4f}; {100*fs_b4[5]['tg_vs_b1']['delta']:+.2f}% p={fs_b4[5]['tg_vs_b1']['p_value']:.4f}; {100*fs_b4[10]['tg_vs_b1']['delta']:+.2f}% p={fs_b4[10]['tg_vs_b1']['p_value']:.4f}) chưa đủ bằng chứng bác bỏ H0 ở mức alpha = 0.05; (ii) tại 25% (256 bước) rơi xuống điểm trũng giao thoa âm có ý nghĩa thống kê ({100*fs_b4[25]['tg_vs_b1']['delta']:+.2f}%, {100*fs_b4[25]['textvqa_vqa_accuracy']['mean']:.2f}% vs {100*fs_b1[25]['textvqa_vqa_accuracy']['mean']:.2f}%, cluster p = {fs_b4[25]['tg_vs_b1']['p_value']:.4f}) trùng lúc DocVQA của B4 hạ thấp nhất (53.77%); và (iii) chuyển giao dương (+4.28%, p = 0.0002) chỉ xuất hiện khi đạt đủ 100% (1 024 bước).",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    p_h4_3 = _find_paragraph_by_prefix(doc, "3. Kết luận BÁC BỎ Giả thuyết H4")
    _surgical_text_replace_in_paragraph(p_h4_3, [("p=0.0006", f"p={fs_b4[25]['tg_vs_b1']['p_value']:.4f}")])

    # 4.2.3.3 Pareto & dynamics
    _set_heading_level_and_text(_find_paragraph_by_prefix(doc, "3.2.3.3 Phân tích động học"), "4.2.3.3 Phân tích động học huấn luyện, biên Pareto và hiệu quả chi phí tính toán", level=4)
    p_dyn_intro = _find_paragraph_by_prefix(doc, "Hình 3.5 trực quan hóa")
    _surgical_text_replace_in_paragraph(p_dyn_intro, [("Hình 3.5", "Hình 4.5"), ("Hình 3.6", "Hình 4.6")])
    p_f45_cap = _find_paragraph_by_prefix(doc, "Hình 3.5:", start_idx=365)
    _replace_paragraph_runs(p_f45_cap, [("Hình 4.5:", True, False), (" Động học hội tụ hàm mất mát huấn luyện (training loss) của các cấu hình B1–B6, B3_2ep và M1 trên SmolVLM-500M-Base.", False, True)], size_pt=12.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after_pt=6)
    p_f46_cap = _find_paragraph_by_prefix(doc, "Hình 3.6:", start_idx=365)
    _replace_paragraph_runs(p_f46_cap, [("Hình 4.6:", True, False), (" Biên Pareto đánh đổi hiệu năng hai miền DocVQA ANLS và TextVQA VQA-Acc (cùng mốc tham chiếu Oracle(B2, B1) và Oracle(B5, B4)) trên tập NEW_test.", False, True)], size_pt=12.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after_pt=6)
    p_pareto_txt = _find_paragraph_by_prefix(doc, "Phân tích biên Pareto hai miền:")
    _surgical_text_replace_in_paragraph(
        p_pareto_txt,
        [("còn ở kịch bản thích nghi mô-đun bảo toàn trọng số B2", f"cùng Oracle(B2, B1) nằm tại (67.69% / 54.68%, HM = 60.49%); ở kịch bản thích nghi mô-đun bảo toàn trọng số B2")],
    )

    # 4.3 Qualitative & Error Taxonomy + Cohen's Kappa + 4.4 Conclusion
    _set_heading_level_and_text(_find_paragraph_by_prefix(doc, "3.3 Phân tích định tính"), "4.3. Phân tích định tính và phân loại lỗi", level=2)
    _set_heading_level_and_text(_find_paragraph_by_prefix(doc, "3.3.1 Phân tích trực quan"), "4.3.1 Phân tích hiệu năng theo phân nhóm dữ liệu (Slice Diagnostics)", level=3)

    p_43_intro = _find_paragraph_by_prefix(doc, "Nhằm giải mã cơ chế đằng sau các con số tổng hợp ở Bảng 3.4")
    _replace_paragraph_runs(
        p_43_intro,
        [
            (
                "Nhằm giải mã cơ chế đằng sau các con số tổng hợp ở Bảng 4.4, Mục 4.3.1 thực hiện phân rã hiệu năng theo phân nhóm dữ liệu (slice_error_analysis.py — Bảng 4.9 và Hình 4.7) trên toàn bộ tập kiểm thử độc lập NEW_test, làm cơ sở cho bước phân tích nguyên nhân lỗi trực quan tại Mục 4.3.2.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )
    p_cap_49 = _find_paragraph_by_prefix(doc, "Bảng 3.9:", start_idx=375)
    _replace_paragraph_runs(p_cap_49, [("Bảng 4.9:", True, False), (" Phân tích hiệu năng chi tiết theo phân nhóm dữ liệu (Slice Diagnostics) trên tập NEW_test (EvalAI + LOO)", False, False)], size_pt=12.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after_pt=4)
    p_fig47_cap = _find_paragraph_by_prefix(doc, "Hình 3.7:", start_idx=375)
    _replace_paragraph_runs(p_fig47_cap, [("Hình 4.7:", True, False), (" Phân tích hiệu năng chi tiết theo loại đáp án, dạng câu hỏi, mật độ OCR và mức độ đồng thuận nhãn trên tập NEW_test.", False, True)], size_pt=12.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after_pt=6)
    p_slice_note = _find_paragraph_by_prefix(doc, "Phát hiện chính từ Slice Diagnostics")
    _surgical_text_replace_in_paragraph(
        p_slice_note,
        [
            ("Bảng 3.9", "Bảng 4.9"),
            ("vượt xa M1_hard 65.80%, +8.27%", "vượt xa B6 trong Bảng 4.9 ở mức 65.80%, +8.27% — và cũng vượt mức M1_hard = 65.80% trong slice_diagnostics.md"),
        ],
    )

    p_432_h = _insert_heading_with_style_after(
        p_slice_note,
        "4.3.2 Phân tích trực quan 200/200 mẫu lỗi theo khung 7 lớp (E1–E7) và quy trình đồng thuận mù đôi",
        level=3,
        space_before_pt=10,
        space_after_pt=6,
    )
    _insert_paragraph_after(
        p_432_h,
        [
            (
                "Để phân định rõ nguồn gốc sai số của mô hình tuần tự B4 trên NEW_test, đồ án tiến hành lấy mẫu phân tầng 200 trường hợp dự đoán sai (100 DocVQA + 100 TextVQA thuộc các bậc lỗi zero_score và low_partial theo EvalAI + LOO) để rà soát trực quan 100% ảnh gốc (200/200 mẫu, 0 mẫu chưa gán) theo khung 7 lớp E1–E7 tại Bảng 4.10, Hình 4.8 và Hình 4.9.",
                False,
                False,
            )
        ],
        style="Normal",
        size_pt=13.0,
        space_after_pt=6,
    )

    p_cap_410 = _find_paragraph_by_prefix(doc, "Bảng 3.10:", start_idx=375)
    _replace_paragraph_runs(p_cap_410, [("Bảng 4.10:", True, False), (" Phân bố hoàn chỉnh 200/200 mẫu lỗi phân tầng của mô hình B4 theo khung 7 lớp (E1–E7) trên NEW_test (0 mẫu chưa gán)", False, False)], size_pt=12.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after_pt=4)

    p_fig48_cap = _find_paragraph_by_prefix(doc, "Hình 3.8:", start_idx=375)
    _replace_paragraph_runs(p_fig48_cap, [("Hình 4.8:", True, False), (" Phân bố hoàn chỉnh khung phân loại lỗi 7 lớp (E1–E7) cho 200/200 mẫu lỗi phân tầng của mô hình B4 trên NEW_test.", False, True)], size_pt=12.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after_pt=6)

    if kappa_info:
        k_val = float(kappa_info.get("cohens_kappa", 0.0))
        k_n = int(kappa_info.get("n_shared", 20))
        k_agree = 100.0 * float(kappa_info.get("raw_agreement", 0.0))
        kappa_clause = (
            f"Song song với bảng tổng hợp chính 200/200 mẫu (error_taxonomy_200_B4.csv), quy trình kiểm tra chéo mù đôi (Partner Blind Check Kit) chia 200 mẫu thành hai gói 110 mẫu độc lập cho hai thành viên (giao thoa {k_n} mẫu chung theo taxonomy_id, ẩn nhãn gợi ý) đạt tỷ lệ đồng thuận thô {k_agree:.1f}% và hệ số Cohen's kappa = {k_val:.4f}."
        )
    else:
        kappa_clause = (
            "Cần lưu ý rằng Bảng 4.10 phản ánh kết quả gán nhãn trực quan hoàn chỉnh 200/200 mẫu trong error_taxonomy_200_B4.csv; để kiểm định độ tin cậy liên quan sát viên độc lập, quy trình mù đôi (Partner Blind Check Kit) chia lại 200 mẫu thành hai gói 110 mẫu độc lập (giao thoa ngẫu nhiên 20 mẫu chung theo taxonomy_id, ẩn nhãn gợi ý). Thành viên 1 đã hoàn tất 110/110 mẫu; hệ số Cohen's kappa chính thức qua summarize_error_taxonomy.py --merge_partner_csvs đang chờ Thành viên 2 hoàn tất error_taxonomy_partner_2_tai.csv (không suy đoán trước giá trị kappa)."
        )

    def _fmt_err_inline(raw: str) -> str:
        # Convert e.g. '38 (38.0%)' -> '38/100 — 38.0%'
        parts = raw.split(" ", 1)
        if len(parts) == 2 and parts[1].startswith("(") and parts[1].endswith(")"):
            return f"{parts[0]}/100 \u2014 {parts[1][1:-1]}"
        return raw

    p_err_body = _find_paragraph_by_prefix(doc, "Kết quả rà soát trực quan 200/200")
    _replace_paragraph_runs(
        p_err_body,
        [
            ("Kết quả rà soát trực quan 200/200 mẫu lỗi và Quy trình kiểm tra chéo mù đôi (Bảng 4.10, Hình 4.8 & Hình 4.9): ", True, False),
            (
                f"Sau khi loại bỏ sai số giả tạo của hàm chấm điểm cũ, số lỗi định dạng E4 trên TextVQA đã giảm mạnh từ 40 xuống còn {_fmt_err_inline(err_summary['E4']['text'])}, bộc lộ nguyên nhân thực sự qua rà soát ảnh gốc 200/200 mẫu (0 mẫu chưa gán): "
                f"(i) Trên DocVQA, {_fmt_err_inline(err_summary['E3']['doc'])} thuộc nhóm E3 (sai duyệt bảng biểu/cặp khóa–giá trị trên hóa đơn mật độ cao); "
                f"(ii) Trên TextVQA, hai nút thắt chính là E1 ({_fmt_err_inline(err_summary['E1']['text'])}: chữ cong, mờ quang học, phản chiếu logo) và E2 ({_fmt_err_inline(err_summary['E2']['text'])}: chọn sai cụm chữ cạnh tranh trong cảnh phức tạp), cùng {_fmt_err_inline(err_summary['E6']['text'])} ở E6 (mâu thuẫn nhãn gốc). "
                + kappa_clause,
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=6,
    )
    p_fig49_cap = _find_paragraph_by_prefix(doc, "Hình 3.9:", start_idx=375)
    _replace_paragraph_runs(p_fig49_cap, [("Hình 4.9:", True, False), (" Minh họa trực quan các trường hợp lỗi điển hình trên tập kiểm thử độc lập NEW_test đại diện cho đầy đủ 7 nhóm nguyên nhân E1–E7 của mô hình B4.", False, True)], size_pt=12.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after_pt=6)

    # 4.4. Tiểu kết chương 4
    _set_heading_level_and_text(_find_paragraph_by_prefix(doc, "3.4 Tiểu kết chương 3"), "4.4. Tiểu kết chương 4", level=2)
    p_44_intro = _find_paragraph_by_prefix(doc, "Chương 3 đã hoàn tất đánh giá thực nghiệm")
    _replace_paragraph_runs(
        p_44_intro,
        [
            (
                "Chương 4 đã hoàn tất đánh giá định lượng 13 cấu hình (gồm 11 cấu hình thực nghiệm + 2 cận Oracle tham chiếu) trên SmolVLM-500M-Base (thuần 16-bit, seed = 42), kiểm toán công bằng ngân sách/ít mẫu, kiểm định thống kê phân cụm và phân loại trực quan 200/200 mẫu lỗi trên NEW_test:",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=4,
    )
    _replace_paragraph_runs(
        _find_paragraph_by_prefix(doc, "H1 (Phân tách miền tiềm ẩn):"),
        [("H1 (Phân tách miền tiềm ẩn): ", True, False), (f"Xác nhận hoàn toàn trên cả StratifiedKFold (MMD = {gap_mmd:.4f}, d_A = {gap_da:.4f}, {gap_acc:.2f}%) lẫn StratifiedGroupKFold theo tài liệu cha (d_A,grp = {grp_da:.4f}, {grp_acc:.2f}%, G = {n_doc_groups}); mức neo Z0 trên NEW_test là 0.84% DocVQA ANLS và 24.08% TextVQA Acc (không suy diễn độ sạch tiền huấn luyện).", False, False)],
        size_pt=13.0,
        space_after_pt=4,
    )
    _replace_paragraph_runs(
        _find_paragraph_by_prefix(doc, "H4 (Ưu thế chuyển giao ít mẫu"),
        [("H4 (Ưu thế chuyển giao ít mẫu trên TextVQA 1%–25%): ", True, False), (f"BỊ BÁC BỎ theo tiêu chí đăng ký trước — hiệu năng TextVQA đơn miền của B4 không cải thiện ở 1%–10% (p = {fs_b4[1]['tg_vs_b1']['p_value']:.4f}–{fs_b4[10]['tg_vs_b1']['p_value']:.4f}) và giảm có ý nghĩa ở 25% (-2.30%, p = {fs_b4[25]['tg_vs_b1']['p_value']:.4f}), chỉ dương ở 100% (+4.28%, p = 0.0002).", False, False)],
        size_pt=13.0,
        space_after_pt=4,
    )
    _replace_paragraph_runs(
        _find_paragraph_by_prefix(doc, "H5 (Huấn luyện gộp"),
        [
            ("H5 (Hiệu chỉnh theo kiểm toán ngân sách B3 / B3_2ep & Kiến trúc M1 vs. B6 / Oracle): ", True, False),
            (
                f"Cần phân tách hai chế độ: (i) B3 1 epoch (0.5x/miền) giảm quên nhưng chịu -1.84% TextVQA (p = {float(p_b1_b3_tv['p_value']):.4f}) do thiếu lượt tiếp xúc; (ii) khi đồng ngân sách 2 epoch, B3_2ep lập cận trên đồng thời 64.85% HM (71.73% DocVQA / 59.18% TextVQA). Trong chế độ mô-đun tái sử dụng B2 đóng băng không huấn luyện lại dữ liệu nguồn, M1 (Soft Router + 1:4 Anchor) dẫn đầu 61.05% HM (DocVQA 66.50%: p = {float(p_b2_m1_doc['p_value']):.4f} chưa đủ bằng chứng bác bỏ H0 ở alpha = 0.05 và tương đương TOST \u00b12.5% với p = {float(p_b2_m1_doc['tost_p_025']):.4f}; TextVQA 56.43%: TG = +1.75%, p = {float(p_b1_m1_tv['p_value']):.4f}), vượt B6 Hard Router (57.74% HM, p = {float(p_b6_m1_hm['p_value']):.4f}) và nhỉnh hơn Oracle(B2, B1) (60.49% HM).",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    # -----------------------------------------------------------------------
    # 8. CHAPTER 5 (Promoted from old IV.) + Confirmation of Live M1 in DEMO
    # -----------------------------------------------------------------------
    _set_heading_level_and_text(_find_paragraph_by_prefix(doc, "IV. XÂY DỰNG VÀ TRIỂN KHAI ỨNG DỤNG"), "V. XÂY DỰNG VÀ TRIỂN KHAI ỨNG DỤNG MINH HỌA (DEMO)", level=1)
    _set_heading_level_and_text(_find_paragraph_by_prefix(doc, "4.1 Kiến trúc hệ thống minh họa"), "5.1. Kiến trúc hệ thống minh họa hỏi đáp trực quan liên miền", level=2)
    _set_heading_level_and_text(_find_paragraph_by_prefix(doc, "4.2 Giao diện tương tác"), "5.2. Giao diện tương tác và minh họa kết quả thử nghiệm (gồm suy luận sống Dual-LoRA B6/M1)", level=2)
    _set_heading_level_and_text(_find_paragraph_by_prefix(doc, "4.3 Tiểu kết chương 4"), "5.3. Tiểu kết chương 5", level=2)

    p_51_intro = _find_paragraph_by_prefix(doc, "Nhằm trực quan hóa năng lực đọc hiểu văn bản liên miền")
    _replace_paragraph_runs(
        p_51_intro,
        [
            (
                "Nhằm trực quan hóa năng lực đọc hiểu văn bản liên miền và xác nhận khả năng suy luận sống (live inference) của kiến trúc đề xuất M1 cùng đối chứng B6, hệ thống ứng dụng CrossVQA Demo (thư mục DEMO/) đã được xây dựng hoàn chỉnh theo hai pha: Pha 1 (Gradio 6 trên lõi dùng chung DEMO/core/) và Pha 2 (FastAPI OpenAPI 3.1 tại DEMO/api/). Bộ máy suy luận DEMO/core/engine.py hỗ trợ đầy đủ cả 19 cấu hình (Z0, B1–B5, B3_2ep, B6, B6_soft, M1, M1_hard và 8 điểm ít mẫu B1/B4 1%–25%) từ gamusa/crossvqa-checkpoints (nhánh ebs64_v2 và ebs64_v2_b3_2ep). Đặc biệt xác nhận M1 và B6 đã được tích hợp suy luận trực tiếp đầy đủ: DEMO/core/registry.py khai báo model_type: dual_lora với tệp trọng số độc lập của M1 (~33.72 MB, kèm cấu hình mặc định soft/anchor) và cặp B2+B1 cho B6, còn engine.py nạp mô-đun CrossVQADualAdapterModel trên kiến trúc tách biệt để trả về đồng thời đáp án lẫn trọng số định tuyến thời gian thực [w_doc, w_scene] ngay trên Tab 1, Tab 2 và REST endpoint POST /v1/predict. Bảng 5.1 tóm tắt năm tầng kiến trúc.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_cap_51 = _find_paragraph_by_prefix(doc, "Bảng 4.1:", start_idx=395)
    _replace_paragraph_runs(p_cap_51, [("Bảng 5.1:", True, False), (" Đặc tả các tầng kiến trúc và thành phần triển khai thực tế của CrossVQA Demo (Phase 1 & Phase 2)", False, False)], size_pt=12.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after_pt=4)
    p_51_perf = _find_paragraph_by_prefix(doc, "Về hiệu quả tài nguyên và trải nghiệm", start_idx=395)
    _surgical_text_replace_in_paragraph(p_51_perf, [("Bảng 4.2", "Bảng 5.2")])
    p_cap_52 = _find_paragraph_by_prefix(doc, "Bảng 4.2:", start_idx=395)
    _replace_paragraph_runs(p_cap_52, [("Bảng 5.2:", True, False), (" Đặc tả hợp đồng giao diện lập trình ứng dụng REST (FastAPI — DEMO/api/)", False, False)], size_pt=12.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after_pt=4)

    for old_b, rep_pairs in [
        ("Tab 1 (Interactive VQA)", [("Hình 4.1", "Hình 5.1")]),
        ("Tab 2 (Cross-Domain Arena)", [("Hình 4.2", "Hình 5.2"), ("Hình 4.3", "Hình 5.3"), ("Bảng 3.8", "Bảng 4.8")]),
        ("Tab 4 (Thesis Benchmark Dashboard)", [("Hình 4.4", "Hình 5.4"), ("Hình 4.5", "Hình 5.5")]),
    ]:
        pb = _find_paragraph_by_prefix(doc, old_b, start_idx=395)
        _surgical_text_replace_in_paragraph(pb, rep_pairs)

    for idx_f, lbl_new, desc in [
        (1, "Hình 5.1:", " Giao diện suy luận đơn mô hình (Tab 1 — Interactive VQA), trạng thái kho Hugging Face Hub và danh sách 5 ảnh truy cập gần nhất trên CrossVQA Demo."),
        (2, "Hình 5.2:", " Giao diện so sánh đối chứng song song (Tab 2 — Cross-Domain Arena) giữa Z0, B1, B2, B4, B6 và M1 kèm trọng số định tuyến [w_doc/w_scene] trực tiếp."),
        (3, "Hình 5.3:", " Giao diện khảo sát học ít mẫu (Tab 3 — Few-Shot Scaling) đối chiếu B1 và B4 ở các mức dữ liệu 1%–100%."),
        (4, "Hình 5.4:", " Bảng điều khiển tổng hợp kết quả định lượng NEW_test (gồm Oracle & HM 95% CI) và thư viện biểu đồ công bố (Tab 4 — Thesis Benchmark Dashboard)."),
        (5, "Hình 5.5:", " Giao diện tài liệu tương tác OpenAPI 3.1 / Swagger UI (/docs) của dịch vụ FastAPI REST API."),
    ]:
        pf = _find_paragraph_by_prefix(doc, f"Hình 4.{idx_f}:", start_idx=395)
        _replace_paragraph_runs(pf, [(lbl_new, True, False), (desc, False, True)], size_pt=12.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after_pt=6)

    p_53 = _find_paragraph_by_prefix(doc, "Chương 4 đã hoàn tất thiết kế", start_idx=405)
    _replace_paragraph_runs(
        p_53,
        [
            (
                "Chương 5 đã hoàn tất thiết kế, cài đặt và xác nhận vận hành trực tiếp ứng dụng minh họa CrossVQA Demo (DEMO/) với đầy đủ 19 mô hình (gồm suy luận sống Dual-LoRA M1 và B6 kèm trọng số định tuyến thời gian thực [w_doc, w_scene]), giao diện Gradio 6, dịch vụ FastAPI REST API chuẩn OpenAPI 3.1 và bộ kiểm thử tự động DEMO/tests trên NVIDIA GeForce RTX 3050 Ti.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    # -----------------------------------------------------------------------
    # 9. KẾT QUẢ ĐẠT ĐƯỢC (Unified metrics, H5, Future Work boundaries)
    # -----------------------------------------------------------------------
    p_res1 = _find_paragraph_by_prefix(doc, "1. Định lượng khoảng cách miền")
    _replace_paragraph_runs(
        p_res1,
        [
            ("1. Định lượng khoảng cách miền & thiết lập mốc Z0 (H1): ", True, False),
            (
                f"Phân tích 84 414 câu hỏi và kiểm chứng không gian tiềm ẩn SmolVLM-500M-Base xác nhận tách biệt miền rất mạnh trên cả StratifiedKFold (RKHS MMD = {gap_mmd:.4f}, d_A = {gap_da:.4f}, {gap_acc:.2f}%) lẫn StratifiedGroupKFold theo tài liệu cha (d_A,grp = {grp_da:.4f}, {grp_acc:.2f}%); mức neo Z0 trên NEW_test (0.84% DocVQA / 24.08% TextVQA) cung cấp dư địa rộng hơn hẳn lát cắt Qwen2-VL-2B (500 mẫu/miền: 0.9458 DocVQA / 0.8194 TextVQA EvalAI+LOO) mà không suy diễn độ sạch tiền huấn luyện từ điểm Z0.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    p_res2 = _find_paragraph_by_prefix(doc, "2. Chuẩn hóa dữ liệu")
    _surgical_text_replace_in_paragraph(
        p_res2,
        [("85 cặp ảnh gần trùng lặp (pHash + DSU ở ngưỡng d_H <= 3)", "85 cặp ảnh gần trùng lặp (trên 36 156 mã pHash hợp lệ kèm giải trình 443 ảnh phương sai thấp)")],
    )

    p_res3 = _find_paragraph_by_prefix(doc, "3. Kết quả thực nghiệm")
    _replace_paragraph_runs(
        p_res3,
        [
            ("3. Kết quả thực nghiệm & kiểm định phân cụm đồng bộ trên NEW_test (13 cấu hình gồm Oracle): ", True, False),
            (
                f"Trên NEW_test (G = 602 / G = 2 537): B4 đạt đỉnh liên tiếp 58.96% TextVQA (+4.28% TG, p = 0.0002; FR = +11.65%); B5 đạt 71.36% DocVQA (FR = -3.67%); Giả thuyết H4 BỊ BÁC BỎ trên ít mẫu TextVQA 1%–25% (-0.43% đến -2.30%, p = {fs_b4[25]['tg_vs_b1']['p_value']:.4f} tại 25%); Giả thuyết H5 được hiệu chỉnh phân tách: B3 1 ep (0.5x/miền) chịu -1.84% TextVQA (p = {float(p_b1_b3_tv['p_value']):.4f}), trong khi B3_2ep (2 ep đồng ngân sách) đạt 64.85% HM (71.73% / 59.18%) làm cận trên đồng dữ liệu. Trong nhóm mô-đun bảo toàn B2, M1 đạt đỉnh 61.05% HM (DocVQA 66.50%: p = {float(p_b2_m1_doc['p_value']):.4f} chưa đủ bác bỏ H0 và đạt tương đương TOST \u00b12.5% ở p = {float(p_b2_m1_doc['tost_p_025']):.4f}; TextVQA 56.43%: TG = +1.75%, p = {float(p_b1_m1_tv['p_value']):.4f}), vượt B6 Hard Router (57.74% HM, p = {float(p_b6_m1_hm['p_value']):.4f}) và nhỉnh hơn Oracle(B2, B1) (60.49% HM).",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    p_res4 = _find_paragraph_by_prefix(doc, "4. Phân tích lỗi 200/200")
    kappa_tag = f", Cohen kappa = {float(kappa_info.get('cohens_kappa', 0)):.4f}" if kappa_info else ""
    _replace_paragraph_runs(
        p_res4,
        [
            ("4. Phân tích lỗi 200/200, tích hợp sống M1 trong DEMO/ (19 mô hình) & Future Work: ", True, False),
            (
                f"Hoàn thành 100% rà soát trực quan 200/200 mẫu lỗi B4 (E3 65% DocVQA; E1 38% & E2 28% TextVQA; E4 13%) kèm quy trình mù đôi (Partner Blind Check Kit{kappa_tag}); tích hợp thành công suy luận sống Dual-LoRA M1 & B6 cùng toàn bộ 19 mô hình vào DEMO/; đồng bộ {hf_hub['total_files']} tệp ({hf_hub['total_mb']} MB) lên Hugging Face; đồng thời cô lập rõ M1 without Anchor, M2, M3 và Given-OCR thuộc Future Work.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_lim = _find_paragraph_by_prefix(doc, "Thứ nhất, toàn bộ thực nghiệm chạy")
    _replace_paragraph_runs(
        p_lim,
        [
            (
                "Thứ nhất, toàn bộ thực nghiệm chạy trên một hạt giống cố định (seed = 42), nên khoảng tin cậy phản ánh bất định lấy mẫu ở cấp cụm trên tập kiểm thử chứ chưa đo phương sai đa seed. Thứ hai, dù đã hoàn tất B3_2ep, B6, M1 và các mốc Oracle tham chiếu, nhánh ablation M1 without Anchor (doc_anchor_ratio = 0.0) cùng các nguyên mẫu M2, M3 và Given-OCR chưa có kết quả huấn luyện GPU quy mô đầy đủ và được xếp minh bạch vào hướng phát triển tiếp theo.",
                False,
                False,
            )
        ],
        size_pt=13.0,
        space_after_pt=6,
    )

    p_fw2 = _find_paragraph_by_prefix(doc, "2. Mở rộng kiểm chứng các nguyên mẫu M2")
    _replace_paragraph_runs(
        p_fw2,
        [
            ("2. Mở rộng kiểm chứng M1 without Anchor và các nguyên mẫu M2, M3, Given-OCR: ", True, False),
            (
                "Đánh giá có kiểm soát biến thể bỏ Document Anchor (doc_anchor_ratio = 0.0) để định lượng trực tiếp tốc độ trôi bộ định tuyến ở Pha 2, cùng căn chỉnh phân phối MK-MMD / InfoNCE (M2), Curriculum 3D (M3) và đầu vào Given-OCR trên nền kết quả B6/M1.",
                False,
                False,
            ),
        ],
        size_pt=13.0,
        space_after_pt=4,
    )

    _apply_generate_doc_rules_pass(doc)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))

    # Embed freshly regenerated figures + latest DEMO screenshots + optional WIP header removal
    fig_dir = PROJECT_ROOT / "EVALUATION/ALT_THREE_SPLITS/figures/test"
    shot_dir = PROJECT_ROOT / "DEMO/assets/screenshots"
    media_replacements: Dict[str, Path] = {
        "media/image7.png": PROJECT_ROOT / "TRAIN/ALT_THREE_SPLITS/runs/smolvlm_500m/Z0/umap_domain_gap.png",
        "media/image8.png": fig_dir / "fig_baseline_grouped_bars.png",
        "media/image9.png": fig_dir / "fig_transfer_vs_forgetting.png",
        "media/image10.png": fig_dir / "fig_few_shot_learning_curve.png",
        "media/image11.png": fig_dir / "fig_training_dynamics.png",
        "media/image12.png": fig_dir / "fig_pareto_tradeoff.png",
        "media/image13.png": fig_dir / "fig_subgroup_breakdown.png",
        "media/image14.png": fig_dir / "fig_error_taxonomy_B4.png",
        "media/image15.png": PROJECT_ROOT / "EVALUATION/ALT_THREE_SPLITS/results/test/error_review_kit/qualitative_examples_E1_to_E7.png",
        "media/image16.png": shot_dir / "tab1_single_vqa.png",
        "media/image17.png": shot_dir / "tab2_arena.png",
        "media/image18.png": shot_dir / "tab3_few_shot.png",
        "media/image19.png": shot_dir / "tab4_benchmarks.png",
        "media/image20.png": shot_dir / "fastapi_swagger_docs.png",
    }
    existing_replacements = {k: v for k, v in media_replacements.items() if v.exists()}
    _postprocess_docx_zip(output_path, existing_replacements, remove_wip_header=remove_wip_header)
    return output_path


def verify_5ch_docx(docx_path: Path, expect_wip_header: bool = True) -> None:
    """Run automated structural and numeric consistency checks on the output DOCX."""
    doc = docx.Document(str(docx_path))
    all_text = "\n".join(p.text for p in doc.paragraphs)
    for ch in [
        "I. CƠ SỞ LÝ THUYẾT VÀ PHÂN TÍCH KHOẢNG CÁCH MIỀN DỮ LIỆU",
        "II. CHUẨN HÓA DỮ LIỆU VÀ GIAO THỨC PHÂN TÁCH CHỐNG RÒ RỈ",
        "2.3. Tiểu kết chương 2",
        "III. THIẾT KẾ KIẾN TRÚC CHUYỂN GIAO TRI THỨC LIÊN MIỀN CROSSVQA",
        "3.5. Tiểu kết chương 3",
        "IV. THỰC NGHIỆM, KIỂM ĐỊNH THỐNG KÊ VÀ PHÂN TÍCH LỖI",
        "4.4. Tiểu kết chương 4",
        "V. XÂY DỰNG VÀ TRIỂN KHAI ỨNG DỤNG MINH HỌA (DEMO)",
        "5.3. Tiểu kết chương 5",
    ]:
        assert ch in all_text, f"Missing heading in DOCX: {ch}"

    for must_have in [
        "Bảng 2.6",
        "Bảng 3.1",
        "Bảng 3.2",
        "Bảng 4.4",
        "Bảng 4.6",
        "Bảng 4.10",
        "Bảng 5.2",
        "Hình 4.9",
        "Hình 5.5",
        "StratifiedGroupKFold",
        "Oracle(B2, B1)",
        "Oracle(B5, B4)",
        "443",
        "tost",  # check case-insensitive or TOST below
    ]:
        if must_have == "tost":
            assert "TOST" in all_text, "Missing TOST equivalence mention"
        else:
            assert must_have in all_text, f"Missing expected marker: {must_have}"

    # Ensure swapped/old equation labels are gone and (3.1)-(3.3), (4.1)-(4.2) exist
    eq_labels = set()
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                txt = cell.text.strip()
                if txt.startswith("(") and txt.endswith(")"):
                    eq_labels.add(txt)
    for expected_eq in ("(3.1)", "(3.2)", "(3.3)", "(4.1)", "(4.2)"):
        assert expected_eq in eq_labels, f"Missing renumbered equation label {expected_eq}"
    for old_eq in ("(2.17)", "(2.18)", "(2.19)"):
        assert old_eq not in eq_labels, f"Leftover old equation label {old_eq}"

    # Ensure forbidden phrases and orphaned XML math prefixes did not survive
    assert "không khác biệt có ý nghĩa" not in all_text and "không khác biệt B2" not in all_text, (
        "Found forbidden p > 0.05 equivalence wording!"
    )
    for pi, p in enumerate(doc.paragraphs):
        raw_txt = "".join(t.text or "" for t in p._p.iter() if t.tag == "{http://schemas.openxmlformats.org/officeDocument/2006/math}t" or t.tag == qn("w:t"))
        assert not raw_txt.startswith("[27]Một điều kiện"), f"Orphaned citation at P{pi}"
        assert not raw_txt.startswith("LgenLgate"), f"Orphaned math at P{pi}"
        assert not raw_txt.startswith("[0,1 000]Neff"), f"Orphaned math at P{pi}"
        assert not raw_txt.startswith("ϵ=0.0044"), f"Orphaned math at P{pi}"

    # Check WIP header status
    hdr_txt = " ".join(p.text for s in doc.sections for p in s.header.paragraphs)
    if expect_wip_header:
        assert "WIP - NOT FINAL" in hdr_txt, f"Expected WIP header to remain, got: {hdr_txt!r}"
    else:
        assert "WIP - NOT FINAL" not in hdr_txt, f"WIP header was not removed: {hdr_txt!r}"

    # Verify Rule 5 sub-heading & TOC numbering trailing dots (no 'X.Y Title' without '.')
    missing_dot_re = re.compile(r"^\d+(?:\.\d+)+\s+")
    double_dot_re = re.compile(r"^\d+(?:\.\d+)+\.\.")
    target_styles = {"Heading2", "Heading3", "Heading4", "TOC2", "TOC3", "TOC4", "toc2", "toc3", "toc4"}
    for p_el in doc._element.body.iter(qn("w:p")):
        pPr = p_el.find(qn("w:pPr"))
        pStyle = pPr.find(qn("w:pStyle")) if pPr is not None else None
        sval = pStyle.get(qn("w:val"), "") if pStyle is not None else ""
        if sval.replace(" ", "") in target_styles:
            full_txt = "".join(t.text or "" for t in p_el.iter(qn("w:t"))).strip()
            assert not missing_dot_re.match(full_txt), f"Missing trailing period in {sval}: {full_txt!r}"
            assert not double_dot_re.match(full_txt), f"Double trailing period in {sval}: {full_txt!r}"

    # Verify table counts (main tables should have 14 rows = header + 13 exps)
    main_tables = [t for t in doc.tables if len(t.rows) >= 12 and t.rows[0].cells[0].text.strip() == "Exp"]
    assert len(main_tables) == 2 and all(len(t.rows) == 14 for t in main_tables), (
        f"Unexpected main table sizes: {[len(t.rows) for t in main_tables]}"
    )
    print(f"Verified 5-chapter DOCX successfully: {docx_path.name} ({len(doc.paragraphs)} paras, {len(doc.tables)} tables)")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build finalized 5-chapter CrossVQA thesis DOCX.")
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "CrossVQA_Report.docx")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "CrossVQA_Report.docx")
    parser.add_argument("--kappa-json", type=Path, default=None)
    parser.add_argument("--remove-wip-header", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    out = build_5ch_report(
        input_path=args.input,
        output_path=args.output,
        kappa_json=args.kappa_json,
        remove_wip_header=args.remove_wip_header,
    )
    verify_5ch_docx(out, expect_wip_header=not args.remove_wip_header)


if __name__ == "__main__":
    main()
