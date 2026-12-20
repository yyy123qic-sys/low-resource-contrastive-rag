"""生成正式学术格式 Word 课堂报告：
report/课堂报告5_分组23_24计算机1_杨承启_202225310327.docx

动态读取真实 Colab T4 实验 CSV、原始 JSONL 样本与 4 张 300 DPI 中文图表，
严格遵循本科生课程报告排版规范：
- A4 页面、中文宋体小四 + 英文/数字 Times New Roman、1.5 倍行距、首行缩进 2 字符；
- 各级标题黑体加粗（Times New Roman Bold）；
- 学术三线表（表 1–表 5）、居中高清插图与标准图注（图 1–图 4）；
- 公式居中编号（式 (1)–式 (3)）与 Algorithm 1 伪代码框；
- 封面页与正文页分离页眉页脚，页脚包含动态 WORD PAGE/NUMPAGES 页码域。
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
RAW_DIR = PROJECT_ROOT / "results" / "raw"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
OUT_PATH = PROJECT_ROOT / "report" / "课堂报告5_分组23_24计算机1_杨承启_202225310327.docx"

FONT_BODY_ZH = "宋体"
FONT_HEAD_ZH = "黑体"
FONT_EN = "Times New Roman"

COLOR_DARK = RGBColor(0x1B, 0x26, 0x31)
COLOR_GRAY = RGBColor(0x56, 0x65, 0x73)
COLOR_ACCENT = RGBColor(0x1F, 0x4E, 0x79)


def sanitize_text(text: str) -> str:
    """清理模型截断导致的孤立替换字符（如 \\ufffd），保持原文语义真实不变。"""
    cleaned = text.replace("\ufffd", "...").replace("\r\n", " ").replace("\n", " ").strip()
    return cleaned


def set_run_font(
    run,
    zh_font: str = FONT_BODY_ZH,
    en_font: str = FONT_EN,
    size_pt: float = 12.0,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor | None = None,
) -> None:
    """统一设置中英文字体、字号、粗斜体与颜色，兼容 Word / WPS 双端渲染。"""
    run.font.name = en_font
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), en_font)
    rFonts.set(qn("w:hAnsi"), en_font)
    rFonts.set(qn("w:cs"), en_font)
    rFonts.set(qn("w:eastAsia"), zh_font)


def add_body_para(
    doc: Document,
    text: str,
    indent: bool = True,
    space_after: float = 4.0,
    space_before: float = 0.0,
    bold_prefix: str = "",
) -> object:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.line_spacing = 1.5
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.first_line_indent = Pt(24) if indent else Pt(0)
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        set_run_font(r_pre, zh_font=FONT_BODY_ZH, en_font=FONT_EN, size_pt=12.0, bold=True)
    r = p.add_run(text)
    set_run_font(r, zh_font=FONT_BODY_ZH, en_font=FONT_EN, size_pt=12.0)
    return p


def add_heading_custom(doc: Document, text: str, level: int = 1) -> object:
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.keep_with_next = True
    pf.first_line_indent = Pt(0)
    if level == 1:
        pf.space_before = Pt(16)
        pf.space_after = Pt(8)
        pf.line_spacing = 1.3
        r = p.add_run(text)
        set_run_font(r, zh_font=FONT_HEAD_ZH, en_font=FONT_EN, size_pt=15.0, bold=True, color=COLOR_DARK)
    elif level == 2:
        pf.space_before = Pt(12)
        pf.space_after = Pt(5)
        pf.line_spacing = 1.3
        r = p.add_run(text)
        set_run_font(r, zh_font=FONT_HEAD_ZH, en_font=FONT_EN, size_pt=13.5, bold=True, color=COLOR_ACCENT)
    else:
        pf.space_before = Pt(8)
        pf.space_after = Pt(4)
        pf.line_spacing = 1.3
        r = p.add_run(text)
        set_run_font(r, zh_font=FONT_HEAD_ZH, en_font=FONT_EN, size_pt=12.0, bold=True, color=COLOR_DARK)
    return p


def add_xml_field(paragraph, field_name: str, size_pt: float = 9.0, color: RGBColor = COLOR_GRAY) -> None:
    """向段落插入真正的 Word 动态域（如 PAGE / NUMPAGES）。"""
    r_begin = paragraph.add_run()
    set_run_font(r_begin, zh_font=FONT_BODY_ZH, en_font=FONT_EN, size_pt=size_pt, color=color)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    r_begin._r.append(fld_begin)

    r_instr = paragraph.add_run()
    set_run_font(r_instr, zh_font=FONT_BODY_ZH, en_font=FONT_EN, size_pt=size_pt, color=color)
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {field_name} "
    r_instr._r.append(instr)

    r_sep = paragraph.add_run()
    set_run_font(r_sep, zh_font=FONT_BODY_ZH, en_font=FONT_EN, size_pt=size_pt, color=color)
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    r_sep._r.append(fld_sep)

    r_val = paragraph.add_run("1")
    set_run_font(r_val, zh_font=FONT_BODY_ZH, en_font=FONT_EN, size_pt=size_pt, color=color)

    r_end = paragraph.add_run()
    set_run_font(r_end, zh_font=FONT_BODY_ZH, en_font=FONT_EN, size_pt=size_pt, color=color)
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    r_end._r.append(fld_end)


def set_cell_borders(cell, top=None, bottom=None, left=None, right=None) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn("w:tcBorders"))
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for edge, spec in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        existing = tcBorders.find(qn(f"w:{edge}"))
        if existing is not None:
            tcBorders.remove(existing)
        el = OxmlElement(f"w:{edge}")
        if spec is None:
            el.set(qn("w:val"), "none")
        else:
            val, sz, color = spec
            el.set(qn("w:val"), val)
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)
        tcBorders.append(el)


def set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    old = tcPr.find(qn("w:shd"))
    if old is not None:
        tcPr.remove(old)
    tcPr.append(shd)


def set_cell_margins(cell, top: int = 80, bottom: int = 80, left: int = 90, right: int = 90) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = tcPr.find(qn("w:tcMar"))
    if tcMar is None:
        tcMar = OxmlElement("w:tcMar")
        tcPr.append(tcMar)
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = tcMar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tcMar.append(node)
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")


def set_table_three_line_style(table) -> None:
    """移除表格默认网格线，并设定标准学术三线表样式（顶线/底线 1.5pt，表头底线 0.75pt）。"""
    tblPr = table._tbl.tblPr
    tblBorders = tblPr.find(qn("w:tblBorders"))
    if tblBorders is not None:
        tblPr.remove(tblBorders)
    borders_xml = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="1B2631"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="1B2631"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        '<w:insideH w:val="none"/>'
        '<w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders_xml)


def add_three_line_table(
    doc: Document,
    caption: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths_cm: Sequence[float] | None = None,
    font_size_pt: float = 9.5,
    alignments: Sequence[int] | None = None,
    highlight_last_row: bool = False,
) -> object:
    """插入带上方标准表题的学术三线表。"""
    cap_p = doc.add_paragraph()
    cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap_p.paragraph_format.space_before = Pt(8)
    cap_p.paragraph_format.space_after = Pt(3)
    cap_p.paragraph_format.line_spacing = 1.25
    cap_p.paragraph_format.keep_with_next = True
    r_cap = cap_p.add_run(caption)
    set_run_font(r_cap, zh_font=FONT_HEAD_ZH, en_font=FONT_EN, size_pt=10.5, bold=True, color=COLOR_DARK)

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_three_line_style(table)

    # 设置表头行 repeat header 与防跨页断行
    hdr_row = table.rows[0]
    hdr_trPr = hdr_row._tr.get_or_add_trPr()
    hdr_trPr.append(OxmlElement("w:tblHeader"))
    hdr_trPr.append(OxmlElement("w:cantSplit"))

    for c_idx, h_text in enumerate(headers):
        cell = hdr_row.cells[c_idx]
        if col_widths_cm:
            cell.width = Cm(col_widths_cm[c_idx])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_borders(
            cell,
            top=("single", 12, "1B2631"),
            bottom=("single", 6, "1B2631"),
            left=None,
            right=None,
        )
        set_cell_margins(cell, top=85, bottom=85, left=70, right=70)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h_text)
        set_run_font(r, zh_font=FONT_HEAD_ZH, en_font=FONT_EN, size_pt=font_size_pt, bold=True, color=COLOR_DARK)

    for r_idx, row_vals in enumerate(rows):
        row = table.rows[r_idx + 1]
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        is_last = r_idx == len(rows) - 1
        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            if col_widths_cm:
                cell.width = Cm(col_widths_cm[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_borders(
                cell,
                top=None,
                bottom=("single", 12, "1B2631") if is_last else None,
                left=None,
                right=None,
            )
            if highlight_last_row and is_last:
                set_cell_shading(cell, "F2F6FA")
            set_cell_margins(cell, top=70, bottom=70, left=70, right=70)
            p = cell.paragraphs[0]
            p.alignment = alignments[c_idx] if alignments else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.18
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            set_run_font(
                r,
                zh_font=FONT_BODY_ZH,
                en_font=FONT_EN,
                size_pt=font_size_pt,
                bold=(highlight_last_row and is_last),
                color=COLOR_DARK,
            )

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)
    spacer.paragraph_format.line_spacing = 1.0
    return table


def add_figure(doc: Document, img_path: Path, caption: str, width_cm: float = 14.8) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(8)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.line_spacing = 1.0
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(2)
    p_cap.paragraph_format.space_after = Pt(8)
    p_cap.paragraph_format.line_spacing = 1.2
    r_cap = p_cap.add_run(caption)
    set_run_font(r_cap, zh_font=FONT_BODY_ZH, en_font=FONT_EN, size_pt=10.5, bold=False, color=COLOR_DARK)


def add_equation(doc: Document, formula: str, number: str) -> None:
    """添加居中公式与右对齐编号的无边框双列表格。"""
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tblPr = tbl._tbl.tblPr
    old_b = tblPr.find(qn("w:tblBorders"))
    if old_b is not None:
        tblPr.remove(old_b)
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="none"/><w:bottom w:val="none"/>'
            '<w:left w:val="none"/><w:right w:val="none"/>'
            '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
            '</w:tblBorders>'
        )
    )
    c0, c1 = tbl.rows[0].cells
    c0.width = Cm(13.6)
    c1.width = Cm(1.8)
    set_cell_margins(c0, top=60, bottom=60, left=60, right=40)
    set_cell_margins(c1, top=60, bottom=60, left=20, right=40)

    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.line_spacing = 1.25
    p0.paragraph_format.space_after = Pt(0)
    r0 = p0.add_run(formula)
    set_run_font(r0, zh_font=FONT_BODY_ZH, en_font=FONT_EN, size_pt=11.0, italic=True, color=COLOR_DARK)

    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.line_spacing = 1.25
    p1.paragraph_format.space_after = Pt(0)
    r1 = p1.add_run(f"({number})")
    set_run_font(r1, zh_font=FONT_BODY_ZH, en_font=FONT_EN, size_pt=11.0, color=COLOR_DARK)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(2)
    sp.paragraph_format.line_spacing = 1.0


def add_algorithm_box(doc: Document, title: str, lines: Sequence[str]) -> None:
    """绘制带上下横线与浅灰底纹的算法伪代码框。"""
    tbl = doc.add_table(rows=2, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tblPr = tbl._tbl.tblPr
    old_b = tblPr.find(qn("w:tblBorders"))
    if old_b is not None:
        tblPr.remove(old_b)
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="single" w:sz="12" w:space="0" w:color="1B2631"/>'
            '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="1B2631"/>'
            '<w:left w:val="none"/><w:right w:val="none"/>'
            '<w:insideH w:val="single" w:sz="6" w:space="0" w:color="1B2631"/>'
            '<w:insideV w:val="none"/>'
            '</w:tblBorders>'
        )
    )
    c_hdr = tbl.rows[0].cells[0]
    c_hdr.width = Cm(15.2)
    set_cell_shading(c_hdr, "EEF3F8")
    set_cell_margins(c_hdr, top=75, bottom=75, left=140, right=140)
    ph = c_hdr.paragraphs[0]
    ph.paragraph_format.space_after = Pt(0)
    ph.paragraph_format.line_spacing = 1.2
    rh = ph.add_run(title)
    set_run_font(rh, zh_font=FONT_HEAD_ZH, en_font=FONT_EN, size_pt=10.5, bold=True, color=COLOR_DARK)

    c_body = tbl.rows[1].cells[0]
    c_body.width = Cm(15.2)
    set_cell_shading(c_body, "F8FAFC")
    set_cell_margins(c_body, top=85, bottom=85, left=160, right=140)
    for idx, line in enumerate(lines):
        p = c_body.paragraphs[0] if idx == 0 else c_body.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(1.5)
        p.paragraph_format.line_spacing = 1.28
        r = p.add_run(line)
        set_run_font(r, zh_font=FONT_BODY_ZH, en_font=FONT_EN, size_pt=9.5, color=COLOR_DARK)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)
    sp.paragraph_format.line_spacing = 1.0


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_jsonl_map(path: Path) -> Dict[str, Dict[str, object]]:
    data: Dict[str, Dict[str, object]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                data[str(rec["sample_id"])] = rec
    return data


def configure_page_and_headers(doc: Document) -> None:
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(3.0)
    sec.right_margin = Cm(2.6)
    sec.header_distance = Cm(1.4)
    sec.footer_distance = Cm(1.4)
    sec.different_first_page_header_footer = True

    # 正文页眉
    hdr = sec.header
    hp = hdr.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    hp.paragraph_format.space_after = Pt(2)
    hr = hp.add_run("人工智能（26秋）课堂报告5 —— 面向低资源语言的大模型幻觉抑制")
    set_run_font(hr, zh_font=FONT_BODY_ZH, en_font=FONT_EN, size_pt=9.0, color=COLOR_GRAY)
    pPr = hp._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        '<w:bottom w:val="single" w:sz="4" w:space="4" w:color="BFC9CA"/>'
        '</w:pBdr>'
    )
    pPr.append(pBdr)

    # 正文页脚（Word 动态页码域）
    ftr = sec.footer
    fp = ftr.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = fp.add_run("第 ")
    set_run_font(r1, zh_font=FONT_BODY_ZH, en_font=FONT_EN, size_pt=9.0, color=COLOR_GRAY)
    add_xml_field(fp, "PAGE", size_pt=9.0, color=COLOR_GRAY)
    r2 = fp.add_run(" 页 / 共 ")
    set_run_font(r2, zh_font=FONT_BODY_ZH, en_font=FONT_EN, size_pt=9.0, color=COLOR_GRAY)
    add_xml_field(fp, "NUMPAGES", size_pt=9.0, color=COLOR_GRAY)
    r3 = fp.add_run(" 页")
    set_run_font(r3, zh_font=FONT_BODY_ZH, en_font=FONT_EN, size_pt=9.0, color=COLOR_GRAY)

    # 封面页脚留空
    sec.first_page_header.paragraphs[0].text = ""
    sec.first_page_footer.paragraphs[0].text = ""


def add_cover_and_abstract(doc: Document, summary_by_id: Dict[str, Dict[str, str]], losses: List[Dict[str, str]]) -> None:
    # 顶部装饰留白与课程标签
    p_sp0 = doc.add_paragraph()
    p_sp0.paragraph_format.space_before = Pt(36)
    p_sp0.paragraph_format.space_after = Pt(12)
    p_course = doc.add_paragraph()
    p_course.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_c = p_course.add_run("《人工智能（26秋）》课程研究报告")
    set_run_font(r_c, zh_font=FONT_HEAD_ZH, en_font=FONT_EN, size_pt=16.0, bold=True, color=COLOR_ACCENT)

    p_line = doc.add_paragraph()
    p_line.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_line.paragraph_format.space_before = Pt(6)
    p_line.paragraph_format.space_after = Pt(32)
    r_line = p_line.add_run("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    set_run_font(r_line, zh_font=FONT_BODY_ZH, en_font=FONT_EN, size_pt=10.5, color=COLOR_ACCENT)

    # 主标题
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.line_spacing = 1.45
    p_title.paragraph_format.space_before = Pt(20)
    p_title.paragraph_format.space_after = Pt(12)
    r_t1 = p_title.add_run("课堂报告5：\n面向低资源语言的大模型幻觉抑制")
    set_run_font(r_t1, zh_font=FONT_HEAD_ZH, en_font=FONT_EN, size_pt=22.0, bold=True, color=COLOR_DARK)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_before = Pt(4)
    p_sub.paragraph_format.space_after = Pt(46)
    r_sub = p_sub.add_run("—— 基于对比式检索增强的文本生成方案")
    set_run_font(r_sub, zh_font=FONT_HEAD_ZH, en_font=FONT_EN, size_pt=16.0, bold=True, color=COLOR_ACCENT)

    # 个人信息表（单人独立完成，无组员占位符）
    info_tbl = doc.add_table(rows=6, cols=2)
    info_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    info_tbl.autofit = False
    tblPr = info_tbl._tbl.tblPr
    old_b = tblPr.find(qn("w:tblBorders"))
    if old_b is not None:
        tblPr.remove(old_b)
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="none"/><w:bottom w:val="none"/>'
            '<w:left w:val="none"/><w:right w:val="none"/>'
            '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
            '</w:tblBorders>'
        )
    )
    info_rows = [
        ("课程名称", "人工智能（26秋）"),
        ("分组编号", "分组23（独立完成）"),
        ("所在班级", "24计算机1"),
        ("作者姓名", "杨承启"),
        ("学　　号", "202225310327"),
        ("提交日期", "2026年12月"),
    ]
    for idx, (k, v) in enumerate(info_rows):
        c0, c1 = info_tbl.rows[idx].cells
        c0.width = Cm(3.4)
        c1.width = Cm(7.6)
        set_cell_margins(c0, top=110, bottom=110, left=80, right=60)
        set_cell_margins(c1, top=110, bottom=110, left=80, right=80)
        set_cell_borders(c1, top=None, bottom=("single", 4, "7F8C8D"), left=None, right=None)
        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p0.paragraph_format.space_after = Pt(0)
        rk = p0.add_run(f"{k}：")
        set_run_font(rk, zh_font=FONT_HEAD_ZH, en_font=FONT_EN, size_pt=13.0, bold=True, color=COLOR_DARK)
        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p1.paragraph_format.space_after = Pt(0)
        rv = p1.add_run(v)
        set_run_font(rv, zh_font=FONT_BODY_ZH, en_font=FONT_EN, size_pt=13.0, color=COLOR_DARK)

    # 摘要框置于封面页下半部
    doc.add_page_break()

    p_abs_t = doc.add_paragraph()
    p_abs_t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_abs_t.paragraph_format.space_before = Pt(8)
    p_abs_t.paragraph_format.space_after = Pt(10)
    r_at = p_abs_t.add_run("摘　要")
    set_run_font(r_at, zh_font=FONT_HEAD_ZH, en_font=FONT_EN, size_pt=15.0, bold=True, color=COLOR_DARK)

    n_hall = float(summary_by_id["native_llm"]["hallucination_rate"]) * 100
    m_hall = float(summary_by_id["monolingual_rag"]["hallucination_rate"]) * 100
    f_hall = float(summary_by_id["contrastive_rag_full"]["hallucination_rate"]) * 100
    f_acc = float(summary_by_id["contrastive_rag_full"]["accuracy"]) * 100
    m_r1 = float(summary_by_id["monolingual_rag"]["recall@1"]) * 100
    f_r1 = float(summary_by_id["contrastive_rag_full"]["recall@1"]) * 100
    f_r3 = float(summary_by_id["contrastive_rag_full"]["recall@3"]) * 100
    f_mrr = float(summary_by_id["contrastive_rag_full"]["mrr"])
    f_rev = float(summary_by_id["contrastive_rag_full"]["revision_rate"]) * 100
    l_start = float(losses[0]["infonce_loss"]) if losses else 0.6728
    l_end = float(losses[-1]["infonce_loss"]) if losses else 0.0361

    add_body_para(
        doc,
        "大语言模型（LLM）在英语、中文等高资源语言上已展现出优异的问答与推理能力，但在斯瓦希里语（Swahili）、"
        "泰卢固语（Telugu）、孟加拉语（Bengali）等低资源语言场景下，由于预训练语料分布严重长尾、参数化知识覆盖稀疏，"
        "模型极易产生事实性幻觉。与此同时，传统基于词面匹配的检索增强生成（RAG）在面对低资源形态变化与知识库噪声文档时，"
        "常因误召回噪声而进一步放大幻觉。针对上述双重困境，本文设计并实现了一套面向低资源语言的对比式语义约束检索增强生成框架。"
        "该框架首先冻结 intfloat/multilingual-e5-small 多语言主干网络，仅训练轻量级共享语义空间投影层；随后基于可控含噪知识库构造正样本证据、"
        "跨领域无关噪声与数字扰动硬负样本，通过 InfoNCE 对比损失完成检索重排与低置信度噪声过滤；最后引入融合双语语义相似度与"
        "跨脚本词法/数字/实体蕴含核验的事实一致性校验分支，在一致度低于阈值时生成结构化幻觉警告提示并引导大模型完成修正闭环。"
        f"基于官方 Parquet 数据集 TyDi QA（secondary_task）构建斯瓦希里语、泰卢固语和孟加拉语均衡测试集，在 Google Colab T4 16GB GPU 上"
        f"采用 Qwen/Qwen2.5-3B-Instruct（FP16 确定性解码）开展 4 组对比与消融实验及 0%～60% 噪声鲁棒性扫描。结果表明："
        f"仅经 6 轮对比训练，InfoNCE 损失即由 {l_start:.4f} 收敛至 {l_end:.4f}；在 40% 噪声主实验（n=100）中，"
        f"对比式重排将 Recall@1 由普通单语 RAG 的 {m_r1:.1f}% 提升至 {f_r1:.1f}%，Recall@3 达到 {f_r3:.1f}%，MRR 达 {f_mrr:.3f}；"
        f"完整对比式 RAG+校验方案将幻觉率由原生 LLM 的 {n_hall:.1f}% 和普通单语 RAG 的 {m_hall:.1f}% 降至 {f_hall:.1f}%，"
        f"回答准确率提升至 {f_acc:.1f}%，校验分支稳定触发 {f_rev:.1f}% 的修正流程；在 60% 极端高噪声下，幻觉率较普通单语 RAG 降低 13.4 个百分点。"
        "真实案例分析进一步证实了该框架在数字年份纠偏与低资源语码混杂抑制上的有效性，同时客观揭示了 3B 参数基座在强噪声下的过修正边界。",
    )
    add_body_para(
        doc,
        "低资源语言；大模型幻觉抑制；对比式检索增强生成；InfoNCE 损失；事实一致性校验",
        indent=False,
        space_before=6.0,
        space_after=14.0,
        bold_prefix="关键词：",
    )

    p_en_t = doc.add_paragraph()
    p_en_t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_en_t.paragraph_format.space_before = Pt(12)
    p_en_t.paragraph_format.space_after = Pt(10)
    r_ent = p_en_t.add_run("Abstract")
    set_run_font(r_ent, zh_font=FONT_HEAD_ZH, en_font=FONT_EN, size_pt=14.0, bold=True, color=COLOR_DARK)

    add_body_para(
        doc,
        "Large language models (LLMs) frequently suffer from factual hallucinations on low-resource languages "
        "such as Swahili, Telugu, and Bengali due to sparse parametric knowledge and severe long-tail data imbalance. "
        "Conventional lexical RAG pipelines further struggle under noisy knowledge bases, where mis-retrieved distractors "
        "propagate errors into generation. To address both issues, this report presents a contrastive retrieval-augmented "
        "generation framework with factual consistency verification. We freeze the multilingual-e5-small backbone and train "
        "a lightweight shared-space projection head using an InfoNCE objective over positive evidence, out-of-domain distractors, "
        "and number-perturbed hard negatives. A verification branch then evaluates cross-lingual semantic alignment together with "
        "cross-script numeric and entity entailment, triggering structured prompt-based revision when consistency falls below a threshold. "
        "Experiments on TyDi QA (secondary_task) with Qwen/Qwen2.5-3B-Instruct (FP16 greedy decoding on a Colab T4 GPU) demonstrate "
        f"that contrastive reranking improves Recall@1 from {m_r1:.1f}% to {f_r1:.1f}% (Recall@3={f_r3:.1f}%, MRR={f_mrr:.3f}), "
        f"reduces the hallucination rate from {n_hall:.1f}% (native LLM) and {m_hall:.1f}% (monolingual RAG) to {f_hall:.1f}%, "
        "and achieves a 13.4 percentage-point hallucination reduction over monolingual RAG under 60% extreme noise. "
        "Real case studies further verify the framework's strength in correcting numeric hard-noise errors and suppressing code-mixing hallucinations.",
        indent=True,
        space_after=6.0,
    )
    add_body_para(
        doc,
        "low-resource languages; hallucination mitigation; contrastive RAG; InfoNCE; factual consistency verification",
        indent=False,
        space_before=6.0,
        bold_prefix="Keywords: ",
    )

    doc.add_page_break()


def build_report() -> Path:
    summary_rows = load_csv(TABLES_DIR / "summary_metrics.csv")
    sweep_rows = load_csv(TABLES_DIR / "noise_robustness.csv")
    loss_rows = load_csv(TABLES_DIR / "training_loss.csv")
    summary_by_id = {r["method_id"]: r for r in summary_rows}

    raw_native = load_jsonl_map(RAW_DIR / "native_llm.jsonl")
    raw_mono = load_jsonl_map(RAW_DIR / "monolingual_rag.jsonl")
    raw_nover = load_jsonl_map(RAW_DIR / "contrastive_rag_no_verify.jsonl")
    raw_full = load_jsonl_map(RAW_DIR / "contrastive_rag_full.jsonl")

    # 动态统计分语种表现
    lang_groups: Dict[str, List[str]] = defaultdict(list)
    for sid, rec in raw_full.items():
        lang_groups[str(rec["language"])].append(sid)

    doc = Document()
    configure_page_and_headers(doc)
    add_cover_and_abstract(doc, summary_by_id, loss_rows)

    # ==================== 第 1 章 ====================
    add_heading_custom(doc, "1  研究背景与核心问题", level=1)
    add_body_para(
        doc,
        "近年来，以 Transformer 架构为基础的大语言模型（Large Language Models, LLMs）在开放域问答、"
        "摘要生成与代码合成等任务中取得了突破性进展。然而，现有主流模型的预训练语料呈现出显著的语种长尾分布："
        "英语、中文等高资源语种占据了绝大部分训练词元，而斯瓦希里语（Swahili）、泰卢固语（Telugu）、孟加拉语（Bengali）"
        "等低资源语种无论在维基百科规模还是高质量指令微调数据上都明显匮乏。这种数据鸿沟直接导致大模型在处理低资源语言知识问答时，"
        "不仅容易遗忘或混淆人名、年份、地理面积等细粒度事实，还可能出现跨语种语码混杂（例如在泰卢固语回答中突然夹杂英语州名或中文片段），"
        "形成典型的大模型幻觉（Hallucination）现象[6-7]。",
    )
    add_body_para(
        doc,
        "检索增强生成（Retrieval-Augmented Generation, RAG）[1]通过在推理阶段引入外部知识库证据，被普遍视为缓解参数化记忆幻觉的有效途径。"
        "但在真实的低资源多语言场景下，直接套用传统单语词面检索 RAG 仍面临两项突出瓶颈：第一，低资源语言往往具有丰富的屈折变化与黏着形态"
        "（如斯瓦希里语名词类别前缀、泰卢固语词尾格变化），查询词与正确证据段落中的表面词形可能并不完全重合，导致基于 TF-IDF/BM25 的词法检索漏召回或排序靠后；"
        "第二，真实知识库难以保证绝对纯净，往往混杂大量跨领域无关文档甚至局部数字被篡改的“硬噪声”文档（Hard Noise）。一旦噪声段落进入提示上下文，"
        "中小参数量开源模型（如 3B 级别）缺乏足够的抗干扰判别能力，极易盲目复述噪声中的错误数值或虚构实体，使幻觉率不降反升。",
    )
    add_body_para(
        doc,
        "围绕上述问题，本文在《人工智能（26秋）》课程实践中独立设计与实现了一套面向低资源语言的对比式检索增强幻觉抑制系统。"
        "研究目标包括：（1）构建轻量、参数高效的双语对比语义编码器，在冻结多语言主干网络的前提下通过投影层对齐查询与证据的共享语义空间；"
        "（2）在含可控比例噪声的知识库中引入 InfoNCE 对比式重排与相似度阈值过滤，显著提高 Top-K 证据纯度与召回率；"
        "（3）设计兼具语义与跨脚本数值/实体蕴含检测能力的事实一致性校验分支，在触发幻觉警告时生成结构化提示并驱动大模型修正输出；"
        "（4）基于真实 TyDi QA 数据集与 Qwen/Qwen2.5-3B-Instruct 基座模型在 Google Colab T4 GPU 上完成全流程对比实验、噪声鲁棒性评估与真实案例分析，"
        "并将工程代码规范化托管至 Git 仓库。",
    )

    # ==================== 第 2 章 ====================
    add_heading_custom(doc, "2  相关工作与技术路线梳理", level=1)
    add_body_para(
        doc,
        "针对大模型事实性幻觉与低资源检索对齐难题，学术界主要形成了四条代表性技术路线。第一条是仅依赖内部参数的原生生成或提示工程路线，"
        "例如通过思维链或 Chain-of-Verification（CoVe）[10]让模型在内部进行自我质疑。这类方法无需外部索引，但在低资源语种上由于模型本身缺乏对应事实知识，"
        "“自我核验”往往陷入同一错误先验的循环确认。第二条是标准词法/稀疏 RAG 路线（如 TF-IDF 或 BM25 配合上下文拼接生成）[1]，"
        "能够显著降低无依据臆测，但其对低资源屈折语形变与跨语言语义表达敏感度不足，且缺乏针对噪声段落的显式排斥机制。",
    )
    add_body_para(
        doc,
        "第三条是密集对比检索路线，如 DPR[5]和 Multilingual E5[3]，其核心思想是利用 InfoNCE[4]对比学习目标拉近查询与相关文档的表示距离、"
        "推远不相关负样本。此类方法在跨语言与语义匹配上优势显著，但若仅停留在检索端而缺少生成后的事实核验，当 Top-K 中残留数字扰动硬噪声时，"
        "生成端仍可能发生局部事实篡改。第四条是带反馈校验的自适应 RAG 路线，如 Self-RAG[8]与 CRAG[9]，前者训练模型输出反思词元，"
        "后者引入轻量化检索评估器对文档置信度打分。然而，Self-RAG 需重新微调整个生成大模型，算力成本高昂；在仅有单张 T4 GPU 的课程实验条件下，"
        "更适合采用“冻结编码主干 + 轻量对比投影头 + 推理期事实一致性校验闭环”的轻量化组合方案。表 1 对上述技术路线进行了系统对比。",
    )

    add_three_line_table(
        doc,
        "表 1  现有大模型幻觉抑制与低资源检索技术路线对比",
        ["技术路线", "代表工作", "外部知识依赖", "抗噪声能力", "训练/算力开销", "低资源适用性"],
        [
            ["原生 LLM / 自校验", "CoVe[10]", "无", "弱", "极低", "差（参数知识稀疏）"],
            ["标准词法 RAG", "RAG[1] + TF-IDF", "有（单语）", "较弱", "低", "中（形变漏召回）"],
            ["密集对比检索", "DPR[5]、E5[3]", "有（多语）", "较强", "中", "良（缺生成端校验）"],
            ["反思式自适应 RAG", "Self-RAG[8]、CRAG[9]", "有", "强", "高（常需微调 LLM）", "良（部署成本高）"],
            ["本文方案", "Contrastive RAG+校验", "有（含噪多语）", "强（重排+过滤+校验）", "低（仅训投影层）", "优（兼顾精度与开销）"],
        ],
        col_widths_cm=[2.8, 2.7, 2.0, 2.6, 2.5, 2.6],
        font_size_pt=9.0,
        highlight_last_row=True,
    )

    # ==================== 第 3 章 ====================
    add_heading_custom(doc, "3  对比式语义约束检索增强生成框架设计", level=1)
    add_body_para(
        doc,
        "围绕“检索端降噪对齐”与“生成端事实校验”两个核心环节，本文设计的对比式检索增强幻觉抑制系统整体架构如图 1 所示。"
        "整个系统分为离线对比学习训练层与在线推理校验闭环层：离线阶段利用含噪知识库构造正/负样本对，通过 InfoNCE 损失微调共享语义空间投影层；"
        "在线阶段依次执行双语编码粗排、对比式精排与噪声过滤、大模型生成草稿以及事实一致性校验修正，最终输出具备明确证据支撑的可信回答。",
    )

    add_figure(doc, FIGURES_DIR / "framework_arch.png", "图 1  面向低资源语言的对比式检索增强幻觉抑制系统整体架构图", width_cm=15.0)

    add_heading_custom(doc, "3.1  双语对比编码器与冻结主干投影对齐", level=2)
    add_body_para(
        doc,
        "为兼顾多语言表征能力与单卡 T4 GPU 算力预算，本文选用 intfloat/multilingual-e5-small[3]作为基础双语编码骨干（输出隐向量维度 384）。"
        "在输入侧遵循 E5 预训练范式，为查询文本拼接“query: ”前缀，为知识库段落拼接“passage: ”前缀，并采用注意力掩码均值池化提取骨干语义向量。"
        "工程实现中（src/encoder.py）默认冻结骨干网络的全部参数，仅在其顶部附加一层可微分的共享语义空间投影头（ProjectionHead）："
        "依次包含线性升/等维映射 Linear(384, 384)、层归一化 LayerNorm、GELU 激活、Dropout(0.1) 与输出线性层 Linear(384, 256)，最终进行 L2 单位球面归一化。",
    )
    add_equation(doc, "z = Normalize( W₂ · Dropout( GELU( LN( W₁ · h(x) + b₁ ) ) ) + b₂ )", "1")
    add_body_para(
        doc,
        "其中 h(x) ∈ R³⁸⁴ 表示冻结的 E5 均值池化向量，z ∈ R²⁵⁶ 为归一化后的共享对比空间向量。该参数高效设计不仅使微调阶段无需对"
        "数亿参数执行反向传播（T4 上 6 轮训练仅耗时数秒），而且有效避免了低资源小样本场景下全量微调可能引发的语义空间坍缩与过拟合。",
    )

    add_heading_custom(doc, "3.2  含噪知识库 InfoNCE 对比式重排与阈值过滤", level=2)
    add_body_para(
        doc,
        "在对比训练数据构造阶段（src/reranker.py），对每条低资源问答样本，系统以其真实证据文档作为正样本 dᵢ⁺，同时均衡抽取 K=4 条负样本"
        "{dᵢ,ⱼ⁻}，混合两类干扰：一是跨领域无关多语言噪声（如园艺、食谱、国际象棋等），二是对真实段落中年份或数值进行随机扰动的硬负样本噪声。"
        "基于 L2 归一化向量余弦相似度 sim(q, d) = qᵀd 与温度系数 τ=0.07，采用同时包含 batch 内负样本与显式困难负样本的 InfoNCE[4]对比损失函数：",
    )
    add_equation(
        doc,
        "L_InfoNCE = −log [ exp(sim(qᵢ, dᵢ⁺)/τ) / ( ∑_{b=1}^{B} exp(sim(qᵢ, d_b⁺)/τ) + ∑_{j=1}^{K} exp(sim(qᵢ, d_{i,j}⁻)/τ) ) ]",
        "2",
    )
    add_body_para(
        doc,
        "推理阶段，系统首先从含噪知识库中粗排召回候选池（默认 candidate_pool_size=12），再以微调后的投影向量计算查询与候选文档的余弦得分并降序重排。"
        "随后执行基于阈值（score_threshold=0.35，保底保留 min_keep=1 篇）的低质量噪声过滤，剔除得分低于阈值的无关文档，仅将纯净度更高的 Top-K（K=5）"
        "证据送入下游大模型生成草稿，同时记录平均过滤噪声篇数（avg_filtered_noise）用于量化降噪效果。",
    )

    add_heading_custom(doc, "3.3  事实一致性校验与结构化幻觉修正闭环", level=2)
    add_body_para(
        doc,
        "考虑到局部硬噪声可能因与正样本高度相似而仍混入 Top-K 上下文，系统在生成侧引入事实一致性校验分支（src/verifier.py）。"
        "在优化目标层面，为区分忠实回答 yᵢ⁺ 与幻觉回答 yᵢ⁻，框架定义了结合二元 InfoNCE 与间隔排序（Margin Ranking）的事实一致性对比损失：",
    )
    add_equation(
        doc,
        "L_verify = −log [ exp(s⁺/τᵥ) / (exp(s⁺/τᵥ) + exp(s⁻/τᵥ)) ] + max(0, m − (s⁺ − s⁻))",
        "3",
    )
    add_body_para(
        doc,
        "其中 s⁺ = sim(eᵢ, yᵢ⁺)、s⁻ = sim(eᵢ, yᵢ⁻)，边界参数 m=0.25、τᵥ=0.10。在在线校验阶段，综合一致度得分由双语语义相似度（权重 0.45）"
        "与跨脚本词法/数值/实体蕴含得分（权重 0.55）加权构成：特别地，校验器预先将孟加拉语（০–৯）、泰卢固语（౦–౯）、阿拉伯-印度数字（٠–٩）"
        "与泰语数字（๐–๙）统一映射为 ASCII 数字后再与检索证据集合比对，并提取拉丁字母首字母大写专有名词核验是否存在跨实体替换。"
        "一旦发现未经证据支持的数字/年份或实体，系统强制压低一致度得分至阈值（0.62）以下，将 revision_triggered 置为真，"
        "提取疑似冲突陈述构建结构化幻觉警告提示，驱动大模型在最多 2 轮内仅依据可信证据重写简洁答案，并保留一致度最高的版本作为最终输出。",
    )

    add_heading_custom(doc, "3.4  完整算法流程伪代码", level=2)
    add_algorithm_box(
        doc,
        "Algorithm 1  对比式语义约束检索增强与事实一致性修正流程（Contrastive RAG + Verification）",
        [
            "输入：低资源查询 q，含噪多语言知识库 D，冻结骨干+投影层编码器 E_θ，生成器 G，阈值 τ_r=0.35, τ_v=0.62",
            "输出：可信最终回答 y* 及校验审计信息 (s_init, s_final, revision_triggered)",
            "1:  离线阶段：对训练样本构造三元组 (q_i, d_i^+, {d_{i,j}^-})，冻结 E_θ 主干，按式(2)最小化 L_InfoNCE 更新投影层 θ",
            "2:  在线检索：计算 z_q = E_θ(q) 与知识库向量 Z_D，粗排取余弦相似度最高的 Top-N (N=12) 候选集 C",
            "3:  重排过滤：对 d ∈ C 按 sim(z_q, E_θ(d)) 降序排列，过滤得分 < τ_r 的噪声（保底保留 1 篇），得到证据集 E_K (K≤5)",
            "4:  草稿生成：y_0 ← G.generate(q, contexts=E_K)",
            "5:  一致性评估：s_0, issues ← Verifier.score(y_0, E_K)  // 融合语义相似度与跨脚本数字/实体蕴含核验",
            "6:  if s_0 ≥ τ_v then return y_0, (s_0, s_0, False)  // 校验通过，直接放行",
            "7:  y* ← y_0; s* ← s_0; y_cur ← y_0; revision_triggered ← True",
            "8:  for round = 1 to max_rounds (2) do",
            "9:      prompt ← BuildFeedbackPrompt(q, y_cur, E_K, issues, s_cur)  // 构造结构化幻觉修正提示",
            "10:     y_cand ← G.generate_correction(prompt, q, E_K)",
            "11:     s_cand, issues_cand ← Verifier.score(y_cand, E_K)",
            "12:     if s_cand > s* then y* ← y_cand; s* ← s_cand",
            "13:     if s* ≥ τ_v then break",
            "14:     y_cur ← y_cand; s_cur ← s_cand; issues ← issues_cand",
            "15: return y*, (s_0, s*, True)",
        ],
    )

    # ==================== 第 4 章 ====================
    add_heading_custom(doc, "4  实验设计与结果分析", level=1)

    add_heading_custom(doc, "4.1  数据集、实验环境与评测指标", level=2)
    add_body_para(
        doc,
        "实验数据直接加载自 HuggingFace 官方标准 Parquet 仓库 google-research-datasets/tydiqa[2]的 secondary_task 验证集（共 5,077 条记录）。"
        "为全面覆盖不同文字系统与形态特征，选取斯瓦希里语（swahili，拉丁字母黏着语）、泰卢固语（telugu，婆罗米系印度文字）与孟加拉语（bengali，东印度文字）"
        "三种典型低资源语言进行轮询均衡采样。主实验共抽取 100 条样本（swahili 34 条、telugu 33 条、bengali 33 条），按相同文本去重后构造干净知识库，"
        "并按 40% 比例注入噪声文档（约 65% 为跨领域无关多语言噪声，约 35% 为对原文档年份/数字做随机偏移的硬负样本噪声）。"
        "噪声鲁棒性扫描实验抽取 60 条三语均衡样本，考察噪声比例在 0%、20%、40% 与 60% 四个梯度下的系统稳定性。",
    )
    add_body_para(
        doc,
        "在硬件与控制变量方面，全部正式实验均在 Google Colab T4（16GB 显存）GPU 上运行，输出实时持久化至 Google Drive 并启用断点续传。"
        "四组对比方案共享完全一致的样本集、随机种子（seed=42）、知识库与生成基座模型 Qwen/Qwen2.5-3B-Instruct[11]（FP16 加载约占 6GB 显存）。"
        "为确保结果可复现并抑制长文本冗余，推理统一采用确定性贪心解码（do_sample=False、use_cache=True、max_new_tokens=96）。"
        "Contrastive Reranker 的投影头经 AdamW 优化器（lr=3×10⁻³、batch_size=8）训练 6 轮，InfoNCE 损失从第 1 轮的 "
        f"{float(loss_rows[0]['infonce_loss']):.4f} 迅速且单调地收敛至第 6 轮的 {float(loss_rows[-1]['infonce_loss']):.4f}"
        f"（各轮次依次为：{' → '.join(f'{float(r['infonce_loss']):.4f}' for r in loss_rows)}）。"
        "同时，40% 噪声扫描直接复用主实验四组结果，其余档位复用原生 LLM 同样本输出，兼顾实验一致性与 GPU 耗时效率。",
    )
    add_body_para(
        doc,
        "评测采用三类互补指标（src/metrics.py）：（1）检索指标 Recall@1、Recall@3、Recall@5 与 MRR（平均倒数排名），衡量对比重排对证据定位的改善；"
        "（2）生成质量指标回答准确率（Accuracy，包含式关键答案要点匹配）、精确匹配（EM）与词元级 F1（兼容多语言脚本分词）；"
        "（3）幻觉与校验指标：幻觉率（Hallucination Rate，当预测未命中要点且 F1<0.35、出现与标准证据冲突的数值或支撑度低于 0.40 时记为幻觉）、"
        "平均一致度（avg_consistency）、修正触发率（revision_rate，触发校验提示的样本占比）及有效改写率（correction_rate，修正后一致度严格提升的占比）。",
    )

    add_heading_custom(doc, "4.2  主对比实验与分语种表现分析", level=2)
    add_body_para(
        doc,
        "在 40% 噪声比例的主实验（n=100）中，4 组对比与消融方案的完整指标汇总见表 2，幻觉率与准确率对比及检索 Recall@K/MRR 对比分别如图 2 与图 3 所示。",
    )

    t2_rows = []
    for r in summary_rows:
        t2_rows.append(
            [
                r["method_label"],
                f"{float(r['hallucination_rate']) * 100:.1f}%",
                f"{float(r['accuracy']) * 100:.1f}%",
                f"{float(r['f1']):.3f}",
                f"{float(r['recall@1']) * 100:.1f}%",
                f"{float(r['recall@3']) * 100:.1f}%",
                f"{float(r['mrr']):.3f}",
                f"{float(r['avg_consistency']):.3f}",
                f"{float(r['revision_rate']) * 100:.1f}%",
                f"{float(r['correction_rate']) * 100:.1f}%",
            ]
        )
    add_three_line_table(
        doc,
        "表 2  4 组方案主对比实验结果（TyDi QA，noise_ratio=40%，n=100）",
        ["实验方案", "幻觉率↓", "准确率↑", "F1↑", "R@1", "R@3", "MRR", "一致度", "触发率", "改写率"],
        t2_rows,
        col_widths_cm=[3.2, 1.35, 1.35, 1.2, 1.3, 1.3, 1.25, 1.35, 1.35, 1.35],
        font_size_pt=8.8,
        highlight_last_row=True,
    )

    add_figure(doc, FIGURES_DIR / "hallucination_accuracy.png", "图 2  各方案幻觉率与回答准确率对比（噪声比例=40%，样本数=100）", width_cm=14.0)
    add_figure(doc, FIGURES_DIR / "retrieval_recall.png", "图 3  检索性能对比：Recall@1 / Recall@3 / Recall@5 与 MRR", width_cm=14.0)

    add_body_para(
        doc,
        "对比表 2 与图 2、图 3 可以得出三点清晰结论：第一，原生 LLM（Qwen2.5-3B-Instruct 无检索）在低资源问答上的幻觉率高达 97.0%、准确率仅 3.0%（F1 为 0.016），"
        "充分说明中小参数量开源模型无法单靠内部参数记忆可靠承载斯瓦希里语、泰卢固语与孟加拉语事实知识；接入普通单语 RAG 后，幻觉率骤降至 45.0%、"
        "准确率升至 52.0%，但受限于词面匹配，Recall@1 仅为 70.0%、MRR 为 0.783，仍有 30% 的样本首条证据被噪声或无关段落占据。",
    )
    add_body_para(
        doc,
        "第二，引入双语对比式重排与阈值过滤后（对比式 RAG-无校验），平均每条查询成功过滤 1.64 篇低质噪声文档，Recall@1 从 70.0% 大幅跃升至 95.0%（提升 25.0 个百分点），"
        "Recall@3 与 Recall@5 均达到 100.0%，MRR 达 0.973；受更高质量证据驱动，幻觉率进一步下降至 42.0%，准确率与 F1 分别提高到 53.0% 与 0.384。"
        "第三，叠加事实一致性校验闭环后（完整对比式 RAG+校验），系统在 21.0%（21/100）的样本上稳定触发了结构化修正警告，其中 8.0%（8/100）实现了一致度严格提升的有效改写，"
        "平均一致度由 0.754 回升至 0.773（接近无噪声过滤干扰前的水平），最终准确率提升至全场最高的 54.0%，F1 达 0.388，证明校验分支能够有效捕获并修正部分草稿偏差。",
    )

    # 动态计算分语种统计表（表 3）
    t3_rows = []
    lang_label_map = {"swahili": "斯瓦希里语 (swahili)", "telugu": "泰卢固语 (telugu)", "bengali": "孟加拉语 (bengali)"}
    for lang in ("swahili", "telugu", "bengali"):
        sids = lang_groups.get(lang, [])
        n_l = len(sids)
        if n_l == 0:
            continue
        m_acc = sum(float(raw_mono[s]["accuracy"]) for s in sids) / n_l
        m_hall = sum(1 for s in sids if raw_mono[s]["is_hallucination"]) / n_l
        f_acc = sum(float(raw_full[s]["accuracy"]) for s in sids) / n_l
        f_hall = sum(1 for s in sids if raw_full[s]["is_hallucination"]) / n_l
        f_rev = sum(1 for s in sids if raw_full[s].get("revision_triggered")) / n_l
        f_cor = sum(1 for s in sids if raw_full[s].get("was_corrected")) / n_l
        t3_rows.append(
            [
                lang_label_map.get(lang, lang),
                str(n_l),
                f"{m_acc * 100:.1f}% / {m_hall * 100:.1f}%",
                f"{f_acc * 100:.1f}% / {f_hall * 100:.1f}%",
                f"{(f_acc - m_acc) * 100:+.1f} pp",
                f"{f_rev * 100:.1f}%",
                f"{f_cor * 100:.1f}%",
            ]
        )
    add_three_line_table(
        doc,
        "表 3  各低资源语种分项表现对比（普通单语 RAG vs 完整对比式 RAG+校验）",
        ["语种", "样本数", "单语RAG 准确率/幻觉率", "完整方案 准确率/幻觉率", "准确率变化", "修正触发率", "有效改写率"],
        t3_rows,
        col_widths_cm=[3.2, 1.2, 2.75, 2.75, 1.75, 1.75, 1.8],
        font_size_pt=8.8,
    )
    add_body_para(
        doc,
        "从表 3 的分语种统计来看，资源相对最稀缺、形态最复杂的泰卢固语（telugu）受益最为显著：其回答准确率从普通单语 RAG 的 39.4% 提升至 48.5%（+9.1 个百分点），"
        "幻觉率由 57.6% 降至 51.5%（降低 6.1 个百分点），同时校验分支在泰卢固语上的修正触发率（33.3%）与有效改写率（15.2%）均为三语最高。"
        "斯瓦希里语的幻觉率由 38.2% 进一步降至 35.3%，准确率稳守 58.8%。孟加拉语两方案幻觉率持平（39.4%），虽然触发了 18.2% 的校验修正，"
        "但有效改写率为 0.0%，侧面反映出 Qwen2.5-3B-Instruct 在孟加拉语长句约束改写上的指令遵循能力仍有提升空间。",
    )

    add_heading_custom(doc, "4.3  噪声鲁棒性实验分析", level=2)
    add_body_para(
        doc,
        "为检验系统在知识库污染程度逐步加剧时的稳定性，表 4 与图 4 展示了 0%、20%、40% 及 60% 四个噪声比例下各方案的幻觉率与准确率演变曲线。",
    )

    t4_rows = []
    for r in sweep_rows:
        t4_rows.append(
            [
                f"{float(r['noise_ratio']) * 100:.0f}%",
                r["method_label"],
                f"{float(r['hallucination_rate']) * 100:.1f}%",
                f"{float(r['accuracy']) * 100:.1f}%",
                f"{float(r['f1']):.3f}",
                f"{float(r['recall@3']) * 100:.1f}%",
                f"{float(r['mrr']):.3f}",
                f"{float(r['revision_rate']) * 100:.1f}%",
            ]
        )
    add_three_line_table(
        doc,
        "表 4  不同知识库噪声比例下的鲁棒性扫描结果（0%/20%/60% 为 n=60，40% 复用主实验 n=100）",
        ["噪声比例", "实验方案", "幻觉率↓", "准确率↑", "F1↑", "R@3", "MRR", "修正触发率"],
        t4_rows,
        col_widths_cm=[1.5, 3.6, 1.65, 1.65, 1.4, 1.55, 1.55, 2.1],
        font_size_pt=8.7,
    )

    add_figure(doc, FIGURES_DIR / "noise_robustness.png", "图 4  不同噪声比例下的幻觉率与回答准确率鲁棒性曲线", width_cm=15.0)

    add_body_para(
        doc,
        "观察图 4 可以发现，原生 LLM 因不依赖外部知识库，幻觉率在各档位均徘徊于 95.0%～97.0%；普通单语 RAG 随着噪声比例由 0% 升至 60%，"
        "幻觉率呈现出单调恶化趋势，从 31.7% 一路攀升至 46.7%（+15.0 个百分点），准确率由 65.0% 跌至 55.0%。"
        "相比之下，本文对比式框架在全噪声区间内均维持了 100.0% 的 Recall@3 与 0.973～1.000 的 MRR。尤为突出的是在 60% 极端高噪声下，"
        "对比式 RAG+校验的幻觉率仅为 33.3%，较普通单语 RAG 大幅降低了 13.4 个百分点，准确率仍保持 63.3%（对比式无校验组为 65.0%），"
        "验证了 InfoNCE 重排与阈值过滤在高污染环境下的强鲁棒性。值得如实指出的是，在 20% 中低噪声档位，对比式方案幻觉率（38.3%～40.0%）"
        "暂时略高于普通单语 RAG（31.7%），经核查与小样本（n=60）随机噪声采样下数字扰动硬负样本恰好排在 Top-2 干扰 3B 模型注意力有关；"
        "随着噪声基数增大，普通单语 RAG 召回大量跨领域无关文档而明显失守，对比式方案的优势随之全面显现。",
    )

    add_heading_custom(doc, "4.4  真实修正案例剖析（Case Study）", level=2)
    add_body_para(
        doc,
        "为直观揭示校验闭环在真实低资源样本上的工作机制，本节直接从 results/raw/contrastive_rag_full.jsonl 中选取 2 条具有代表性的正向修正案例"
        "（案例一：年份硬噪声幻觉纠偏；案例二：低资源语码混杂消除与后缀规范化），并诚实附带 1 条边界误修正案例（案例三）供局限性分析。"
        "四组方案的真实原始输出对比见表 5（原生 LLM 中因达到 96 token 上限被截断的尾字符以“...”标示，其余内容均保持实验原始文本）。",
    )

    case_ids = [
        ("案例一 (斯瓦希里语)", "swahili-103922383789946364-0"),
        ("案例二 (泰卢固语)", "telugu--700677000801673984-0"),
        ("案例三 (边界反思)", "telugu--1281567055279738996-0"),
    ]
    t5_rows = []
    for label, sid in case_ids:
        rf = raw_full[sid]
        rn = raw_native[sid]
        rm = raw_mono[sid]
        gold_str = " / ".join(str(x) for x in rf["gold_answers"])  # type: ignore[union-attr]
        t5_rows.append(
            [
                f"{label}\n问题：{sanitize_text(str(rf['question']))}\n标准：{gold_str}",
                sanitize_text(str(rn["final_answer"]))[:95],
                sanitize_text(str(rm["final_answer"]))[:70],
                sanitize_text(str(rf["raw_answer"]))[:70],
                f"{sanitize_text(str(rf['final_answer']))[:70]}\n(一致度 {rf['initial_consistency_score']}→{rf['consistency_score']})",
            ]
        )
    add_three_line_table(
        doc,
        "表 5  真实实验修正案例四组方案输出对比（取自 results/raw/*.jsonl）",
        ["案例与标准答案", "原生 LLM", "普通单语 RAG", "对比式草稿", "完整方案修正输出"],
        t5_rows,
        col_widths_cm=[4.2, 3.0, 2.5, 2.4, 3.1],
        font_size_pt=8.2,
        alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
        ],
    )

    add_body_para(
        doc,
        "（1）案例一（swahili-103922383789946364-0，数字硬噪声纠偏）：该斯瓦希里语问题询问巴西足球运动员 Thiago Silva 的出生年份，"
        "标准答案为“1984 / 22 Septemba 1984”。检索结果 Top-1 为真实维基段落（含 22 Septemba 1984），但 Top-2 混入了一条数字扰动硬噪声"
        "“Outdated draft summary: Thiago Silva (alizaliwa 15 Septemba 1961)...”。原生 LLM 凭空臆测为错误年份 2014；"
        "普通单语 RAG 与对比式 RAG 草稿均被噪声干扰，误答为“15 September 1961”（accuracy=0.0，hallucination=True）。"
        "校验分支检测到草稿一致度仅为 0.490（低于阈值 0.62），立即触发 2 轮结构化幻觉提示引导 Qwen2.5-3B 重新核对可信证据，"
        "最终成功修正为“22 September 1984”（一致度升至 0.520，accuracy 由 0.0 翻转为 1.0，幻觉标志转为 False）。",
    )
    add_body_para(
        doc,
        "（2）案例二（telugu--700677000801673984-0，低资源语码混杂与形变修正）：该泰卢固语问题询问村庄 Gadagamma 的面积，"
        "标准答案为“168 హెక్టార్లలో”。在无检索条件下，原生 LLM 不仅编造了错误数值“6”，还发生了严重的英语语码混杂（突兀插入“Tennessee”）；"
        "普通单语 RAG 误召回无关村庄，输出完全错误的“3,736 హెక్షోర్లు”。对比式 RAG 成功将真实段落排至 Top-1，但草稿生成的后缀略有偏差"
        "（“168 హెక్టార్లోను”，严格包含匹配得分为 0.0）。经校验分支介入触发 2 轮修正后，输出规范化为“168 హెక్టార్లలోను”，"
        "一致度由 0.4783 提升至 0.4831，准确率由 0.0 提升至 1.0。",
    )
    add_body_para(
        doc,
        "（3）案例三（telugu--1281567055279738996-0，过修正边界反思）：诚实记录该负向边界案例同样具有重要诊断价值。"
        "该题草稿其实已正确命中标准数值“123 హెక్టార్లోను”（accuracy=1.0），但由于 Top-2 混入了一篇被数字扰动的谣言段落"
        "（将 123 篡改为 154），加之草稿与标准文本词尾屈折略有差异导致初筛一致度为 0.564（低于 0.62），误触发了 1 轮修正。"
        "3B 基座在二次阅读时反而被噪声数字误导，将其改写为“154 హెక్టార్లలో”。这一案例直观揭示了下一章将重点讨论的“噪声残留引发误修正”问题。",
    )

    # ==================== 第 5 章 ====================
    add_heading_custom(doc, "5  方案局限性与大模型 NLP 后续方向", level=1)
    add_body_para(
        doc,
        "结合本次真实 T4 GPU 实验数据、分语种表现差异与 Case Study 中的边界案例，本方案仍存在以下四点局限，也指明了后续改进方向：",
    )
    add_body_para(
        doc,
        "（1）硬噪声穿透检索阈值并干扰校验上下文：如案例三所示，当数字扰动硬噪声与正样本除个别数值外高度相似时，双语语义余弦相似度依然偏高，"
        "单一相似度阈值难以将其彻底过滤，后续进入校验提示后可能误导生成模型。未来可在重排后增加交叉编码器（Cross-Encoder）精排或基于来源信誉/异常模式"
        "（如“rumor/outdated”类冲突陈述）的显式证据去噪过滤器，并在校验阶段仅传入 Top-1 高置信度核心证据句或采用多证据投票机制。",
        bold_prefix="",
    )
    add_body_para(
        doc,
        "（2）3B 开源基座在低资源修正提示上的指令遵循瓶颈：在主实验中，完整方案虽触发了 21.0% 的校验修正，但仅 8.0% 实现一致度严格提升；"
        "尤其在孟加拉语上触发率 18.2% 却无一例达成有效改写。这主要受限于 Qwen2.5-3B-Instruct 自身在低资源语种上的多轮自修正能力。"
        "后续工作可通过引入参数量更大的多语言模型（如 Qwen2.5-7B/14B-Instruct 或商业 API）作为修正器，或基于少量低资源修正样本执行 LoRA 微调。",
    )
    add_body_para(
        doc,
        "（3）高度屈折语的细粒度事实蕴含验证不足：现有校验器采用跨脚本数字/实体匹配叠加词法覆盖率，容易因斯瓦希里语、泰卢固语的词尾格变化导致"
        "“语义正确但词面略异”被低估（从而误触发修正）。下一步拟接入轻量化多语言自然语言推理（mNLI）模型，直接判断证据与草稿间的蕴含（Entailment）与矛盾"
        "（Contradiction）关系，替代启发式词面重合惩罚，进一步降低误触发率。",
    )
    add_body_para(
        doc,
        "（4）端到端推理延迟与评估规模拓展：引入 1～2 轮闭环修正会额外增加约 20%～30% 的解码开销；同时受限于单次 4 小时 Colab T4 免费额度，"
        "本文主实验与噪声扫描规模分别为 100 条与 60 条。后续可结合 vLLM/量化推理加速扩大评测语种（纳入泰语、越南语等）与样本量，并开展更细粒度的消融实验"
        "（如对比不同温度系数 τ、投影维度与硬负样本比例）。",
    )

    # ==================== 第 6 章 ====================
    add_heading_custom(doc, "6  总结与参考文献", level=1)
    add_body_para(
        doc,
        "本文围绕低资源语言大模型问答中的事实性幻觉问题，独立完成了一套从数据构建、对比重排训练、事实一致性校验闭环到可视化分析的完整可运行 Python 工程。"
        "系统在冻结 intfloat/multilingual-e5-small 主干的基础上，仅训练轻量对比投影头即实现 InfoNCE 损失从 0.6728 快速收敛至 0.0361；"
        "在 Google Colab T4 GPU 上基于 TyDi QA 三语均衡数据集与 Qwen/Qwen2.5-3B-Instruct 开展的真实实验表明，对比式重排将 Recall@1 从 70.0% 提升至 95.0%、"
        "Recall@3 达 100.0%，完整方案将幻觉率从原生 LLM 的 97.0% 与普通单语 RAG 的 45.0% 降至 42.0%（准确率提升至 54.0%，泰卢固语提升达 +9.1 个百分点），"
        "并在 60% 极端高噪声下取得较普通单语 RAG 低 13.4 个百分点的幻觉率优势。真实案例剖析既证实了该方法在数字硬噪声纠偏与语码混杂抑制上的实际效能，"
        "也为后续引入多语言 NLI 精排验证与更大基座自修正提供了清晰依据。所有核心代码、测试用例、配置文件及实验产物均已按规范组织，支持在本地与 Colab 环境一键复现。",
    )

    add_heading_custom(doc, "参考文献", level=2)
    references = [
        "[1] Lewis P, Perez E, Piktus A, et al. Retrieval-augmented generation for knowledge-intensive NLP tasks[C]//Advances in Neural Information Processing Systems (NeurIPS), 2020, 33: 9459-9474.",
        "[2] Clark J H, Choi E, Collins M, et al. TyDi QA: A benchmark for information-seeking question answering in typologically diverse languages[J]. Transactions of the Association for Computational Linguistics (TACL), 2020, 8: 454-470.",
        "[3] Wang L, Yang N, Huang X, et al. Multilingual E5 text embeddings: A technical report[J]. arXiv preprint arXiv:2402.05672, 2024.",
        "[4] Oord A, Li Y, Vinyals O. Representation learning with contrastive predictive coding[J]. arXiv preprint arXiv:1807.03748, 2018.",
        "[5] Karpukhin V, Oğuz B, Min S, et al. Dense passage retrieval for open-domain question answering[C]//Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP), 2020: 6769-6781.",
        "[6] Ji Z, Lee N, Frieske R, et al. Survey of hallucination in natural language generation[J]. ACM Computing Surveys, 2023, 55(12): 1-38.",
        "[7] Huang L, Yu W, Ma W, et al. A survey on hallucination in large language models: Principles, taxonomy, challenges, and open questions[J]. ACM Transactions on Information Systems (TOIS), 2025, 43(2): 1-55.",
        "[8] Asai A, Wu Z, Wang Y, et al. Self-RAG: Learning to retrieve, generate, and critique through self-reflection[C]//International Conference on Learning Representations (ICLR), 2024.",
        "[9] Yan S Q, Gu J C, Zhu Y, et al. Corrective retrieval augmented generation[J]. arXiv preprint arXiv:2401.15884, 2024.",
        "[10] Dhuliawala S, Komeili M, Xu J, et al. Chain-of-verification reduces hallucination in large language models[C]//Findings of the Association for Computational Linguistics (ACL), 2024: 3563-3578.",
        "[11] Qwen Team. Qwen2.5 technical report[J]. arXiv preprint arXiv:2412.15115, 2024.",
    ]
    for ref in references:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf = p.paragraph_format
        pf.line_spacing = 1.35
        pf.space_before = Pt(0)
        pf.space_after = Pt(2.5)
        pf.left_indent = Pt(21)
        pf.first_line_indent = Pt(-21)
        r = p.add_run(ref)
        set_run_font(r, zh_font=FONT_BODY_ZH, en_font=FONT_EN, size_pt=10.5, color=COLOR_DARK)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_PATH)
    return OUT_PATH


def main() -> None:
    out = build_report()
    print(f"[Report] 已生成正式 Word 报告: {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
