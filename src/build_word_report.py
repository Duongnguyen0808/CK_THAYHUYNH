import json
import copy
from pathlib import Path
import docx
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls


NAVY = RGBColor(0x1B, 0x36, 0x5D)
SLATE = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x4B, 0x55, 0x63)
DARK_RED = RGBColor(0x99, 0x1B, 0x1B)
GREEN_TEXT = RGBColor(0x06, 0x5F, 0x46)


def set_cell_shading(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color="CBD5E1", sz="4"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_toc_field(paragraph):
    run = paragraph.add_run()
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls('w'))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> TOC \o "1-3" \h \z \u </w:instrText>' % nsdecls('w'))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls('w'))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls('w'))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def clear_body_after_section0(doc):
    """Preserve exact Cover Page (Section 0) + final Section 1 sectPr (borders, margins, header/footer)."""
    body = doc._body._body
    children = list(body)
    # Find the paragraph containing the Section 0 break (pPr/sectPr)
    sec0_break_idx = None
    for idx, el in enumerate(children):
        if el.tag.endswith("p"):
            pPr = el.find(qn("w:pPr"))
            if pPr is not None and pPr.find(qn("w:sectPr")) is not None:
                sec0_break_idx = idx
                break
    if sec0_break_idx is None:
        raise RuntimeError("Could not locate Section 0 break in template document.")

    # Remove everything strictly after sec0_break_idx EXCEPT the final body-level sectPr
    for el in children[sec0_break_idx + 1:]:
        if el.tag.endswith("sectPr"):
            continue
        body.remove(el)


def configure_section1_format(doc):
    """Apply exact school formatting to Section 1:
    - NO page borders (only Cover Page Section 0 keeps its border)
    - A4, Top=2.0cm, Bottom=2.0cm, Left=3.0cm, Right=2.0cm
    - Header: Topic Title (left) | Advisor Name (right)
    - Footer: Student Name (left) | Page Number (right)
    """
    if len(doc.sections) < 2:
        return
    sec1 = doc.sections[1]
    sec1.page_width = Cm(21.0)
    sec1.page_height = Cm(29.7)
    sec1.top_margin = Cm(2.0)
    sec1.bottom_margin = Cm(2.0)
    sec1.left_margin = Cm(3.0)
    sec1.right_margin = Cm(2.0)

    # Remove pgBorders from Section 1 ONLY (Cover page Section 0 keeps its border)
    sectPr = sec1._sectPr
    for el in list(sectPr):
        if el.tag.endswith("pgBorders"):
            sectPr.remove(el)

    # Helper: borderless 1x2 table with thin bottom/top divider for crisp left/right alignment
    def clear_part(part):
        for p in list(part.paragraphs):
            p._element.getparent().remove(p._element)
        for t in list(part.tables):
            t._element.getparent().remove(t._element)

    def set_no_borders(tbl, bottom_line=False, top_line=False):
        b_xml = '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="94A3B8"/>' if bottom_line else '<w:bottom w:val="none"/>'
        t_xml = '<w:top w:val="single" w:sz="4" w:space="0" w:color="94A3B8"/>' if top_line else '<w:top w:val="none"/>'
        tbl._tbl.tblPr.append(parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'{t_xml}<w:left w:val="none"/>{b_xml}<w:right w:val="none"/>'
            f'<w:insideH w:val="none"/><w:insideV w:val="none"/>'
            f'</w:tblBorders>'
        ))

    # --- HEADER (Sec 1, unlinked from Cover Page) ---
    sec1.header.is_linked_to_previous = False
    clear_part(sec1.header)
    htbl = sec1.header.add_table(rows=1, cols=2, width=Cm(16.0))
    htbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_no_borders(htbl, bottom_line=True)
    htbl.rows[0].cells[0].width = Cm(10.5)
    htbl.rows[0].cells[1].width = Cm(5.5)

    p_hl = htbl.rows[0].cells[0].paragraphs[0]
    p_hl.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_hl.paragraph_format.space_after = Pt(2)
    r_hl = p_hl.add_run("Phát hiện tấn công SQL Injection bằng Cascade NLP 3 Tầng")
    r_hl.font.name = "Times New Roman"
    r_hl.font.size = Pt(10.5)
    r_hl.font.italic = True
    r_hl.font.color.rgb = MUTED

    p_hr = htbl.rows[0].cells[1].paragraphs[0]
    p_hr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_hr.paragraph_format.space_after = Pt(2)
    r_hr = p_hr.add_run("GVHD: ThS. Phạm Trọng Huynh")
    r_hr.font.name = "Times New Roman"
    r_hr.font.size = Pt(10.5)
    r_hr.font.italic = True
    r_hr.font.color.rgb = MUTED

    # --- FOOTER (Sec 1, unlinked from Cover Page) ---
    sec1.footer.is_linked_to_previous = False
    clear_part(sec1.footer)
    ftbl = sec1.footer.add_table(rows=1, cols=2, width=Cm(16.0))
    ftbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_no_borders(ftbl, top_line=True)
    ftbl.rows[0].cells[0].width = Cm(11.5)
    ftbl.rows[0].cells[1].width = Cm(4.5)

    p_fl = ftbl.rows[0].cells[0].paragraphs[0]
    p_fl.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_fl.paragraph_format.space_before = Pt(2)
    p_fl.paragraph_format.space_after = Pt(0)
    r_fl = p_fl.add_run("SVTH: Đặng Dương Nguyên – MSSV: 1150080150")
    r_fl.font.name = "Times New Roman"
    r_fl.font.size = Pt(10.5)
    r_fl.font.italic = True
    r_fl.font.color.rgb = MUTED

    p_fr = ftbl.rows[0].cells[1].paragraphs[0]
    p_fr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_fr.paragraph_format.space_before = Pt(2)
    p_fr.paragraph_format.space_after = Pt(0)
    r_fr1 = p_fr.add_run("Trang ")
    r_fr1.font.name = "Times New Roman"
    r_fr1.font.size = Pt(10.5)
    r_fr1.font.color.rgb = MUTED
    r_pg = p_fr.add_run()
    r_pg.font.name = "Times New Roman"
    r_pg.font.size = Pt(10.5)
    r_pg.font.bold = True
    r_pg.font.color.rgb = NAVY
    r_pg._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>'))
    r_pg._r.append(parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> PAGE </w:instrText>'))
    r_pg._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>'))
    r_pg._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>'))

    # Ensure Cover Page (Section 0) has empty header/footer
    sec0 = doc.sections[0]
    clear_part(sec0.header)
    clear_part(sec0.footer)


def update_cover_page(doc):
    """Replace cover page text and 5x2 student info table while preserving 100% original cover styling."""
    replacements = {
        "PHÂN TÍCH BỘ NHỚ MALWARE ĐÃ TRÍCH XUẤT SẴN":
            "PHÁT HIỆN TẤN CÔNG SQL INJECTION TỐC ĐỘ CAO\nBẰNG KIẾN TRÚC CASCADE NLP 3 TẦNG",
        "(Áp dụng lựa chọn đặc trưng dẫn đường bởi SHAP — SGFS":
            "(Kết hợp đa nhánh đặc trưng hợp nhất xác suất mềm, khung đánh giá\nkhóa ngưỡng chống rò rỉ và kiểm chứng ngoài miền)",
    }
    for p in doc.paragraphs:
        txt = p.text.strip()
        if "PHÂN TÍCH BỘ NHỚ MALWARE" in txt:
            if p.runs:
                p.runs[0].text = "PHÁT HIỆN TẤN CÔNG SQL INJECTION TỐC ĐỘ CAO\nBẰNG KIẾN TRÚC CASCADE NLP 3 TẦNG"
                for r in p.runs[1:]:
                    r.text = ""
            else:
                p.text = "PHÁT HIỆN TẤN CÔNG SQL INJECTION TỐC ĐỘ CAO\nBẰNG KIẾN TRÚC CASCADE NLP 3 TẦNG"
        elif "Áp dụng lựa chọn đặc trưng" in txt or "MalMem Analyzer" in txt:
            if p.runs:
                p.runs[0].text = "(Kết hợp đa nhánh đặc trưng hợp nhất mềm, khung đánh giá khóa ngưỡng chống rò rỉ và trang Web minh chứng đối chiếu)"
                for r in p.runs[1:]:
                    r.text = ""
            else:
                p.text = "(Kết hợp đa nhánh đặc trưng hợp nhất mềm, khung đánh giá khóa ngưỡng chống rò rỉ và trang Web minh chứng đối chiếu)"

    # Update Cover Page 5x2 table (table 0)
    if doc.tables:
        t0 = doc.tables[0]
        info_map = [
            ("Giảng viên hướng dẫn:", "ThS. Phạm Trọng Huynh"),
            ("Sinh viên thực hiện:", "Đặng Dương Nguyên"),
            ("Mã số sinh viên (MSSV):", "1150080150"),
            ("Lớp:", "11_ĐH_CNPM2"),
            ("Học phần:", "An toàn và Bảo mật Hệ thống Thông tin"),
        ]
        for r_idx, (k, v) in enumerate(info_map):
            if r_idx < len(t0.rows):
                c0, c1 = t0.rows[r_idx].cells[0], t0.rows[r_idx].cells[1]
                for c, val in [(c0, k), (c1, v)]:
                    p = c.paragraphs[0]
                    if p.runs:
                        p.runs[0].text = val
                        for r in p.runs[1:]:
                            r.text = ""
                    else:
                        p.text = val

    # Update base Normal style to Times New Roman 13pt, 1.5 lines
    if "Normal" in doc.styles:
        st_n = doc.styles["Normal"]
        st_n.font.name = "Times New Roman"
        st_n.font.size = Pt(13)
        st_n.paragraph_format.line_spacing = 1.5
    configure_section1_format(doc)


class ReportBuilder:
    def __init__(self, doc: docx.Document):
        self.doc = doc
        self.figures_list = []
        self.tables_list = []

    def page_break(self):
        self.doc.add_page_break()

    def h1(self, text: str, page_break_before: bool = False):
        if page_break_before:
            self.page_break()
        p = self.doc.add_heading(text, level=1)
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.5
        for r in p.runs:
            r.font.name = "Times New Roman"
            r.font.size = Pt(16)
            r.font.bold = True
            r.font.color.rgb = NAVY
        return p

    def h2(self, text: str):
        p = self.doc.add_heading(text, level=2)
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.5
        for r in p.runs:
            r.font.name = "Times New Roman"
            r.font.size = Pt(14)
            r.font.bold = True
            r.font.color.rgb = NAVY
        return p

    def h3(self, text: str):
        p = self.doc.add_heading(text, level=3)
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.5
        for r in p.runs:
            r.font.name = "Times New Roman"
            r.font.size = Pt(13)
            r.font.bold = True
            r.font.color.rgb = RGBColor(0x2C, 0x3E, 0x50)
        return p

    def para(self, text: str, bold_prefix: str = "", italic: bool = False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after: float = 6.0, first_indent_cm: float = 0.75):
        p = self.doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(space_after)
        if first_indent_cm and align == WD_ALIGN_PARAGRAPH.JUSTIFY:
            p.paragraph_format.first_line_indent = Cm(first_indent_cm)
        if bold_prefix:
            rb = p.add_run(bold_prefix)
            rb.font.name = "Times New Roman"
            rb.font.size = Pt(13)
            rb.font.bold = True
            rb.font.color.rgb = NAVY
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(13)
        r.font.italic = italic
        r.font.color.rgb = SLATE
        return p

    def bullet(self, lead: str, text: str):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.left_indent = Cm(0.85)
        p.paragraph_format.first_line_indent = Cm(-0.35)
        p.paragraph_format.space_after = Pt(4)
        rb = p.add_run(f"• {lead}")
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(13)
        rb.font.bold = True
        rb.font.color.rgb = NAVY
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(13)
        r.font.color.rgb = SLATE
        return p

    def code_box(self, title: str, code_lines: list):
        tbl = self.doc.add_table(rows=2, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_borders(tbl, color="94A3B8", sz="6")
        c0 = tbl.cell(0, 0)
        set_cell_shading(c0, "E2E8F0")
        set_cell_margins(c0, top=60, bottom=60, left=140, right=140)
        p0 = c0.paragraphs[0]
        p0.paragraph_format.space_after = Pt(0)
        r0 = p0.add_run(title)
        r0.font.name = "Times New Roman"
        r0.font.size = Pt(11.5)
        r0.font.bold = True
        r0.font.color.rgb = NAVY

        c1 = tbl.cell(1, 0)
        set_cell_shading(c1, "F8FAFC")
        set_cell_margins(c1, top=90, bottom=90, left=140, right=140)
        p1 = c1.paragraphs[0]
        p1.paragraph_format.line_spacing = 1.18
        p1.paragraph_format.space_after = Pt(0)
        r1 = p1.add_run("\n".join(code_lines))
        r1.font.name = "Consolas"
        r1.font.size = Pt(9.8)
        r1.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(4)

    def formula_box(self, formula_text: str, note: str = ""):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(formula_text)
        r.font.name = "Cambria Math"
        r.font.size = Pt(12)
        r.font.bold = True
        r.font.color.rgb = NAVY
        if note:
            pn = self.doc.add_paragraph()
            pn.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            pn.paragraph_format.line_spacing = 1.35
            pn.paragraph_format.space_after = Pt(6)
            rn = pn.add_run(note)
            rn.font.name = "Times New Roman"
            rn.font.size = Pt(12)
            rn.font.italic = True
            rn.font.color.rgb = MUTED

    def add_figure(self, img_path: str, fig_code: str, caption: str, width_in: float = 5.45):
        p_img = self.doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(4)
        p_img.paragraph_format.space_after = Pt(2)
        p_img.paragraph_format.keep_with_next = True
        run = p_img.add_run()
        run.add_picture(str(img_path), width=Inches(min(width_in, 5.45)))

        full_cap = f"{fig_code}: {caption}"
        p_cap = self.doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_before = Pt(0)
        p_cap.paragraph_format.space_after = Pt(8)
        rc = p_cap.add_run(full_cap)
        rc.font.name = "Times New Roman"
        rc.font.size = Pt(11.5)
        rc.font.italic = True
        rc.font.bold = True
        rc.font.color.rgb = NAVY
        self.figures_list.append((fig_code, caption))

    def add_table(self, tbl_code: str, caption: str, headers: list, rows: list, col_widths_cm: list = None, highlight_row: int = None, font_pt: float = 10.5, register: bool = True):
        full_cap = f"{tbl_code}: {caption}"
        p_cap = self.doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p_cap.paragraph_format.space_before = Pt(6)
        p_cap.paragraph_format.space_after = Pt(3)
        p_cap.paragraph_format.keep_with_next = True
        rc = p_cap.add_run(full_cap)
        rc.font.name = "Times New Roman"
        rc.font.size = Pt(11.5)
        rc.font.bold = True
        rc.font.italic = True
        rc.font.color.rgb = NAVY

        tbl = self.doc.add_table(rows=len(rows) + 1, cols=len(headers))
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_borders(tbl, color="CBD5E1", sz="4")

        # Repeat header row on page break
        trPr = tbl.rows[0]._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:tblHeader"))

        for c_idx, h_txt in enumerate(headers):
            cell = tbl.cell(0, c_idx)
            set_cell_shading(cell, "1B365D")
            set_cell_margins(cell, top=80, bottom=80, left=85, right=85)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            r = p.add_run(h_txt)
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_pt)
            r.font.bold = True
            r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

        for r_idx, row_vals in enumerate(rows):
            is_hl = (highlight_row is not None and r_idx == highlight_row)
            bg = "DCFCE7" if is_hl else ("F4F7FA" if r_idx % 2 == 1 else "FFFFFF")
            for c_idx, val in enumerate(row_vals):
                cell = tbl.cell(r_idx + 1, c_idx)
                set_cell_shading(cell, bg)
                set_cell_margins(cell, top=65, bottom=65, left=85, right=85)
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (c_idx == 0 or len(str(val)) > 26) else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.18
                r = p.add_run(str(val))
                r.font.name = "Times New Roman"
                r.font.size = Pt(font_pt)
                r.font.bold = is_hl or (c_idx == 0)
                r.font.color.rgb = GREEN_TEXT if is_hl else SLATE

        if col_widths_cm:
            for row in tbl.rows:
                for idx, w_cm in enumerate(col_widths_cm):
                    row.cells[idx].width = Cm(w_cm)

        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(4)
        if register:
            self.tables_list.append((tbl_code, caption))
        return tbl


def build_word_report(
    template_path: str = "BaoCao_PhanTichBoNhoMalware_LeTuanKiet.docx",
    output_path: str = "BaoCao_CuoiKy_SQLi_DangDuongNguyen.docx"
):
    ap = Path("artifacts")
    plots = ap / "plots"
    sfigs = ap / "slide_figures"
    wshots = ap / "web_screenshots"

    with open(ap / "rigorous_split_audit.json", encoding="utf-8") as f:
        sp_audit = json.load(f)
    with open(ap / "rigorous_evaluation_report.json", encoding="utf-8") as f:
        ev_rep = json.load(f)
    with open(ap / "external_dataset_report.json", encoding="utf-8") as f:
        ext_rep = json.load(f)
    with open(ap / "slide_deep_analytics.json", encoding="utf-8") as f:
        deep_an = json.load(f)

    doc = docx.Document(template_path)
    clear_body_after_section0(doc)
    update_cover_page(doc)

    rb = ReportBuilder(doc)

    # =====================================================================
    # FRONT MATTER: LỜI CẢM ƠN
    # =====================================================================
    rb.h1("LỜI CẢM ƠN", page_break_before=False)
    rb.para(
        "Trong suốt quá trình học tập và thực hiện đồ án cuối kỳ học phần An toàn và Bảo mật Hệ thống Thông tin với đề tài "
        "“Phát hiện tấn công SQL Injection tốc độ cao bằng kiến trúc Cascade NLP 3 tầng và khung đánh giá khóa ngưỡng chống rò rỉ”, "
        "em đã nhận được nhiều sự hướng dẫn tận tình, những kiến thức chuyên sâu và sự động viên quý báu từ thầy cô và bạn bè."
    )
    rb.para(
        "Trước hết, em xin gửi lời cảm ơn chân thành và sâu sắc nhất đến ThS. Phạm Trọng Huynh — giảng viên phụ trách học phần "
        "và trực tiếp hướng dẫn đề tài. Thầy đã định hướng rất rõ ràng về phương pháp luận nghiên cứu khoa học chuẩn mực: từ khâu "
        "khảo sát công trình xuất bản chính thức có mã DOI xác thực, xác định khoảng trống nghiên cứu cụ thể, xây dựng quy trình "
        "chống rò rỉ dữ liệu theo cụm cấu trúc, khóa ngưỡng vận hành độc lập trên tập Validation, cho đến kiểm định thống kê hiện đại "
        "và kiểm chứng chéo trên tập dữ liệu ngoài miền. Những góp ý nghiêm khắc nhưng rất thiết thực của thầy là nền tảng để em hoàn "
        "thiện trọn vẹn cả hệ thống thực nghiệm lẫn bản báo cáo này."
    )
    rb.para(
        "Em cũng xin trân trọng cảm ơn quý thầy cô Khoa Công nghệ Thông tin, Trường Đại học Tài nguyên và Môi trường TP. Hồ Chí Minh "
        "đã trang bị cho em nền tảng kiến thức vững chắc về lập trình, học máy, xử lý ngôn ngữ tự nhiên và an toàn thông tin trong "
        "suốt thời gian theo học tại trường."
    )
    rb.para(
        "Mặc dù đã nỗ lực hết mình trong việc thiết kế kiến trúc, tái lập công trình nền, kiểm toán dữ liệu và chạy kiểm chứng đa chiều, "
        "báo cáo khó tránh khỏi những thiếu sót nhất định. Em rất mong nhận được những ý kiến nhận xét và góp ý từ thầy để đề tài "
        "ngày càng hoàn thiện hơn. Em xin chân thành cảm ơn!",
        space_after=10
    )
    rb.para("Thành phố Hồ Chí Minh, tháng 12 năm 2026\nSinh viên thực hiện\nĐặng Dương Nguyên", align=WD_ALIGN_PARAGRAPH.RIGHT, first_indent_cm=0)

    # =====================================================================
    # TÓM TẮT ĐỀ TÀI
    # =====================================================================
    rb.h1("TÓM TẮT ĐỀ TÀI", page_break_before=False)
    rb.para(
        "Tấn công tiêm mã lệnh SQL (SQL Injection — SQLi) vẫn luôn nằm trong nhóm lỗ hổng bảo mật ứng dụng Web nguy hiểm nhất "
        "theo thống kê OWASP Top 10, cho phép kẻ tấn công vượt qua cơ chế xác thực, đánh cắp hoặc phá hủy toàn bộ cơ sở dữ liệu "
        "doanh nghiệp. Các tường lửa ứng dụng Web (WAF) dựa trên tập luật tĩnh như OWASP Core Rule Set dễ bị qua mặt bởi các biến thể "
        "mã hóa tinh vi, đồng thời tạo ra nhiều cảnh báo giả. Trong khi đó, các mô hình học sâu dựa trên Transformer (như BERT, "
        "ELECTRA hay Agentic RAG) tuy đạt độ chính xác rất cao nhưng có chi phí tính toán quá lớn, không thể lọc lưu lượng thời gian "
        "thực trên máy chủ CPU phổ thông."
    )
    rb.para(
        "Xuất phát từ công trình nền tảng của Tasdemir và cộng sự (IEEE SOCC, 2023) với kiến trúc phân tầng 2 tầng nối trực tiếp "
        "bộ phân loại tuyến tính Passive-Aggressive (Tầng 1) lên ELECTRA 110 triệu tham số (Tầng 2), nghiên cứu này chỉ ra và giải quyết "
        "triệt để hai nhóm khoảng trống lớn: (i) Nút cổ chai độ trễ nghiêm trọng khi Tầng 1 đẩy tới 37,95% lưu lượng lên ELECTRA nặng "
        "(gây độ trễ 2,771 ms/mẫu trên CPU) và ghi đè cứng mất tín hiệu từ vựng N-gram; (ii) Rủi ro rò rỉ dữ liệu do chia ngẫu nhiên "
        "các biến thể cùng khung câu lệnh SQL, thiếu giao thức khóa ngưỡng quyết định trên tập Validation, thiếu kiểm định thống kê ghép cặp "
        "hiện đại phù hợp miền điểm sát trần 1,0 và thiếu kiểm chứng ngoài miền."
    )
    rb.para(
        "Để giải quyết toàn diện, đồ án đề xuất kiến trúc Đa nhánh Phân tầng Cascade NLP 3 Tầng (tổng chỉ 314.362 tham số — nhẹ hơn "
        "~350 lần so với ELECTRA 110M): Nhánh 1 siêu tốc gồm TF-IDF Char (1–4 gram) và Modified-Huber Linear hiệu chuẩn Platt Sigmoid "
        "(Tầng 1) giải quyết dứt điểm 96,63% truy vấn rõ ràng (~0,005 ms/mẫu); Nhánh 2 học sâu chỉ kích hoạt có điều kiện đi qua Tầng 2 "
        "SE-TextCNN (Conv1D đa tỉ lệ k=2,3,4,5 + Squeeze-and-Excitation) làm lớp đệm nhẹ giải quyết tiếp 3,30% ca vùng xám với hợp nhất "
        "xác suất mềm 0,55×P1 + 0,45×P2; và chỉ đúng 0,07% ca biên khó nhất mới chuyển xuống Tầng 3 ModernBERT-RoPE thu gọn (106.049 tham số)."
    )
    rb.para(
        "Toàn bộ thực nghiệm được tiến hành trên quy trình chống rò rỉ tuyệt đối: khử trùng 88 mẫu nhiễu từ 30.609 mẫu Kaggle SQLiV3, "
        "gom 30.521 mẫu sạch vào 25.086 cụm khung cấu trúc SQL (0% trùng cụm giữa Train/Validation/Test), tự động khóa ngưỡng quyết định "
        "tối ưu riêng trên Validation (ngưỡng khóa 0,195 cho Cascade 3 Tầng) cho cả 10 mô hình. Kết quả trên tập Test (4.485 mẫu) cho thấy "
        "Cascade 3 Tầng đứng hạng 1 toàn bảng (Độ chính xác 0,9989, F1-Score 0,9985, AUROC và AUPRC đều 0,9998), giảm 58,3% tổng lỗi sai "
        "so với Passive-Aggressive bài gốc (chỉ 1 cảnh báo giả trên 2.793 truy vấn sạch), chạy nhanh hơn 22,32 lần trên cùng CPU "
        "(0,124 ms so với 2,771 ms/mẫu), hiệu chuẩn xác suất rất tốt (ECE = 0,0025), ổn định tuyệt đối qua 3 seeds (độ lệch chuẩn ≤ 0,0001) "
        "và tiếp tục dẫn đầu (AUPRC = 0,9898, Recall = 98,25%) khi kiểm chứng Zero-shot trên bộ dữ liệu độc lập thứ hai gồm 8.761 mẫu "
        "(0% trùng lặp, lệch nhãn 92,8% Normal / 7,2% SQLi). Cuối cùng, đồ án xây dựng trang Web đối chiếu minh chứng trực quan cùng "
        "công cụ dòng lệnh tái lập toàn bộ kết quả."
    )

    # =====================================================================
    # MỤC LỤC (HIỂN THỊ SẴN ĐẦY ĐỦ — KHÔNG BẬT CẢNH BÁO FIELD KHI MỞ)
    # =====================================================================
    rb.h1("MỤC LỤC", page_break_before=True)
    toc_items = [
        (1, "LỜI CẢM ƠN", "2"),
        (1, "TÓM TẮT ĐỀ TÀI", "3"),
        (1, "MỤC LỤC", "4"),
        (1, "DANH MỤC HÌNH ẢNH", "6"),
        (1, "DANH MỤC BẢNG BIỂU", "7"),
        (1, "DANH MỤC TỪ VIẾT TẮT", "8"),
        (1, "CHƯƠNG 1: GIỚI THIỆU, KHOẢNG TRỐNG NGHIÊN CỨU VÀ MỤC TIÊU", "9"),
        (2, "1.1. Bối cảnh và đặt vấn đề", "9"),
        (2, "1.2. Tổng quan bài báo nền tảng và vấn đề khả năng tái lập", "10"),
        (2, "1.3. Tổng hợp và đối chiếu các nghiên cứu liên quan", "11"),
        (2, "1.4. Khoảng trống nghiên cứu và hướng cải tiến đề xuất", "13"),
        (2, "1.5. Mục tiêu nghiên cứu tổng quát và phạm vi đề tài", "14"),
        (1, "CHƯƠNG 2: DỮ LIỆU THỰC NGHIỆM, KIỂM TOÁN VÀ LÀM SẠCH DỮ LIỆU", "15"),
        (2, "2.1. Bộ dữ liệu chính Kaggle SQLiV3", "15"),
        (2, "2.2. Bộ dữ liệu kiểm chứng độc lập thứ 2 (HF SQL_I Corpus)", "17"),
        (2, "2.3. Kiểm toán dữ liệu (Data Audit) và phát hiện rủi ro rò rỉ", "18"),
        (2, "2.4. Quy trình làm sạch và phân chia dữ liệu chống rò rỉ", "19"),
        (1, "CHƯƠNG 3: KIẾN TRÚC HỆ THỐNG, MÔ HÌNH VÀ THUẬT TOÁN CASCADE NLP 3 TẦNG", "21"),
        (2, "3.1. Kiến trúc tổng thể và quy trình thực nghiệm 5 bước", "21"),
        (2, "3.2. Các mô hình học máy, học sâu và thiết kế đối chứng 10 cấu hình", "22"),
        (3, "3.2.1. Tầng 1 — Modified-Huber Linear trên TF-IDF Char (1–4 gram)", "22"),
        (3, "3.2.2. Tầng 2 — SE-TextCNN (Tích chập đa tỉ lệ + Chú ý kênh SE)", "23"),
        (3, "3.2.3. Tầng 3 — ModernBERT-RoPE thu gọn (2024-style Transformer)", "23"),
        (3, "3.2.4. Các mô hình đối chứng Baseline và tổng hợp 10 cấu hình", "24"),
        (2, "3.3. Cơ chế định tuyến bất định, hợp nhất xác suất mềm và khóa ngưỡng Validation", "25"),
        (2, "3.4. Quy trình đánh giá thực nghiệm và kiểm chứng thống kê hiện đại", "27"),
        (1, "CHƯƠNG 4: KẾT QUẢ THỰC NGHIỆM VÀ PHÂN TÍCH ĐỐI CHỨNG", "28"),
        (2, "4.1. Kết quả thực nghiệm trên tập chuẩn sạch Kaggle SQLiV3", "28"),
        (2, "4.2. Kiểm định thống kê ghép cặp và Phân tích độ tin cậy xác suất", "32"),
        (2, "4.3. Độ ổn định (3 Seeds, 5 nhóm độ dài), Nghiên cứu cắt bỏ và Giải thích XAI", "34"),
        (2, "4.4. Kết quả thực nghiệm kiểm chứng ngoài miền trên Bộ dữ liệu thứ 2", "37"),
        (1, "CHƯƠNG 5: XÂY DỰNG TRANG WEB MINH HỌA ĐỐI CHIẾU VÀ MÔ HÌNH AN TOÀN", "39"),
        (2, "5.1. Kiến trúc phần mềm và tổ chức mã nguồn", "39"),
        (2, "5.2. Các chức năng chính của trang Web minh họa đối chiếu thực nghiệm", "40"),
        (2, "5.3. Mô hình mối đe dọa (Threat Model) và biện pháp bảo mật triển khai WAF", "42"),
        (2, "5.4. Kiểm thử tự động và khả năng tái lập thực nghiệm", "43"),
        (1, "CHƯƠNG 6: THẢO LUẬN, TỔNG KẾT, HẠN CHẾ VÀ HƯỚNG PHÁT TRIỂN", "44"),
        (2, "6.1. Thảo luận chuyên sâu các phát hiện thực nghiệm", "44"),
        (2, "6.2. Tổng kết các kết quả đạt được", "45"),
        (2, "6.3. Hạn chế khoa học và bảo mật của đề tài", "45"),
        (2, "6.4. Hướng phát triển trong tương lai", "46"),
        (1, "TÀI LIỆU THAM KHẢO", "47"),
    ]
    for lvl, title_txt, pg_txt in toc_items:
        p_t = doc.add_paragraph()
        p_t.paragraph_format.line_spacing = 1.28
        p_t.paragraph_format.space_before = Pt(2 if lvl == 1 else 0)
        p_t.paragraph_format.space_after = Pt(2)
        p_t.paragraph_format.left_indent = Cm(0.0 if lvl == 1 else (0.65 if lvl == 2 else 1.25))
        # Right-aligned dotted tab stop at 16.0 cm (exact content width for A4 with L=3cm, R=2cm)
        pPr = p_t._p.get_or_add_pPr()
        tabs = parse_xml(f'<w:tabs {nsdecls("w")}><w:tab w:val="right" w:leader="dot" w:pos="9072"/></w:tabs>')
        pPr.append(tabs)
        r_l = p_t.add_run(f"{title_txt}\t{pg_txt}")
        r_l.font.name = "Times New Roman"
        r_l.font.size = Pt(12.5 if lvl == 1 else 12.0)
        r_l.font.bold = (lvl == 1)
        r_l.font.color.rgb = NAVY if lvl == 1 else SLATE

    # Placeholders for Lists of Figures / Tables / Abbreviations (populated after body is known?
    # Better: pre-define exact figure & table lists or populate placeholders cleanly!)
    rb.h1("DANH MỤC HÌNH ẢNH", page_break_before=True)
    p_lof_anchor = rb.para("Bảng 0.1 tổng hợp toàn bộ 20 hình ảnh, sơ đồ kiến trúc, biểu đồ thực nghiệm và ảnh chụp giao diện minh họa trong báo cáo.", italic=True, first_indent_cm=0, space_after=4)
    lof_tbl_placeholder = doc.add_table(rows=1, cols=2)  # filled at end

    rb.h1("DANH MỤC BẢNG BIỂU", page_break_before=False)
    p_lot_anchor = rb.para("Bảng 0.2 tổng hợp toàn bộ 12 bảng số liệu khảo sát, kiểm toán dữ liệu, đối chiếu hiệu năng và mô hình bảo mật trong báo cáo.", italic=True, first_indent_cm=0, space_after=4)
    lot_tbl_placeholder = doc.add_table(rows=1, cols=2)  # filled at end

    rb.h1("DANH MỤC TỪ VIẾT TẮT", page_break_before=True)
    abbr_rows = [
        ["ACC", "Accuracy", "Độ chính xác tổng thể trên tập đánh giá"],
        ["AUPRC", "Area Under Precision–Recall Curve", "Diện tích dưới đường cong Precision–Recall (nhạy với tập lệch nhãn)"],
        ["AUROC", "Area Under ROC Curve", "Diện tích dưới đường cong đặc trưng hoạt động ROC"],
        ["CNN / Conv1D", "Convolutional Neural Network (1D)", "Mạng nơ-ron tích chập một chiều trích xuất cụm ký tự cục bộ"],
        ["CPU", "Central Processing Unit", "Bộ vi xử lý trung tâm phổ thông (không yêu cầu GPU đắt tiền)"],
        ["CSDL / DBMS", "Database Management System", "Hệ quản trị cơ sở dữ liệu"],
        ["DCA", "Decision Curve Analysis", "Phân tích đường cong quyết định đo lợi ích ròng (Net Benefit)"],
        ["DOI", "Digital Object Identifier", "Mã định danh tài liệu số xuất bản học thuật chính thức"],
        ["ECE", "Expected Calibration Error", "Sai số hiệu chuẩn xác suất kỳ vọng"],
        ["FN / FP", "False Negative / False Positive", "Bỏ sót tấn công (Âm giả) / Cảnh báo giả (Dương giả)"],
        ["GeGLU", "Gated Linear Unit with GELU", "Hàm kích hoạt cổng tuyến tính hiện đại trong khối Feed-Forward"],
        ["HTTP", "Hypertext Transfer Protocol", "Giao thức truyền tải siêu văn bản trong ứng dụng Web"],
        ["NLP", "Natural Language Processing", "Xử lý ngôn ngữ tự nhiên"],
        ["PAC", "Passive-Aggressive Classifier", "Bộ phân loại tuyến tính trực tuyến dùng ở Tầng 1 bài báo gốc"],
        ["RoPE", "Rotary Position Embedding", "Mã hóa vị trí xoay hiện đại trong cơ chế Self-Attention"],
        ["ROPE", "Region of Practical Equivalence", "Vùng tương đương thực tiễn (±0,02%) trong suy luận Hậu nghiệm Bayes"],
        ["SE", "Squeeze-and-Excitation", "Khối chú ý tái hiệu chuẩn trọng số theo kênh đặc trưng"],
        ["SQLi", "SQL Injection", "Tấn công tiêm mã lệnh SQL vào ứng dụng Web"],
        ["TF-IDF", "Term Frequency–Inverse Document Frequency", "Phương pháp trọng số tần suất xuất hiện cụm ký tự N-gram"],
        ["WAF", "Web Application Firewall", "Tường lửa bảo vệ ứng dụng Web"],
        ["WBCE", "Weighted Binary Cross-Entropy", "Hàm mất mát Entropy chéo nhị phân có trọng số xử lý lệch lớp"],
        ["XAI", "Explainable Artificial Intelligence", "Trí tuệ nhân tạo có khả năng giải thích quyết định hậu kiểm"],
    ]
    rb.add_table(
        "Bảng 0.3", "Danh mục các từ viết tắt và thuật ngữ chuyên môn sử dụng trong báo cáo",
        ["Từ viết tắt", "Thuật ngữ tiếng Anh đầy đủ", "Ý nghĩa tiếng Việt"],
        abbr_rows, col_widths_cm=[2.8, 6.2, 7.0], font_pt=10.0, register=False
    )

    # =====================================================================
    # CHƯƠNG 1: GIỚI THIỆU, KHOẢNG TRỐNG NGHIÊN CỨU VÀ MỤC TIÊU
    # =====================================================================
    rb.h1("CHƯƠNG 1: GIỚI THIỆU, KHOẢNG TRỐNG NGHIÊN CỨU VÀ MỤC TIÊU", page_break_before=True)

    rb.h2("1.1. Bối cảnh và đặt vấn đề")
    rb.para(
        "Trong kỷ nguyên chuyển đổi số và điện toán đám mây, các hệ thống cổng thông tin điện tử, thương mại điện tử, ngân hàng số "
        "và dịch vụ công trực tuyến đều vận hành dựa trên kiến trúc ứng dụng Web giao tiếp liên tục với các hệ quản trị cơ sở dữ liệu "
        "quan hệ (như MySQL, PostgreSQL, Microsoft SQL Server và Oracle). Cùng với sự bùng nổ của lưu lượng HTTP/API lên hàng nghìn "
        "đến hàng chục nghìn truy vấn mỗi giây tại các trung tâm dữ liệu, bề mặt tấn công tầng ứng dụng cũng mở rộng nhanh chóng. "
        "Trong đó, tấn công tiêm mã lệnh SQL (SQL Injection — SQLi) vẫn là một trong những mối đe dọa nghiêm trọng và dai dẳng nhất."
    )
    rb.para(
        "Bản chất của SQL Injection là việc kẻ tấn công chèn các đoạn cú pháp SQL độc hại vào trường dữ liệu đầu vào của người dùng "
        "(như tham số URL, biểu mẫu đăng nhập, tiêu đề HTTP hoặc nội dung JSON). Khi ứng dụng ghép nối chuỗi không an toàn trước khi "
        "chuyển xuống cơ sở dữ liệu, phần dữ liệu bị diễn giải nhầm thành lệnh thực thi. Kẻ tấn công có thể khai thác nhiều kỹ thuật "
        "khác nhau như tấn công hằng đúng (Tautology, ví dụ ' OR 1=1--), tấn công hợp truy vấn (Union-based), khai thác thông báo lỗi "
        "(Error-based), hoặc tấn công mù theo điều kiện đúng/sai và độ trễ thời gian (Boolean/Time-based Blind SQLi)."
    )
    rb.para(
        "Trên thực tế triển khai phòng thủ theo chiều sâu (Defense-in-Depth), bên cạnh việc lập trình truy vấn tham số hóa ở tầng "
        "mã nguồn, các tổ chức luôn cần lớp tường lửa ứng dụng Web (WAF) thông minh ở tuyến đầu để giám sát, phát hiện và ngăn chặn "
        "tấn công SQLi theo thời gian thực đối với cả các hệ thống cũ (legacy systems) lẫn dịch vụ bên thứ ba. Tuy nhiên, các bộ luật "
        "tĩnh dựa trên biểu thức chính quy (Regex) như OWASP Core Rule Set (CRS) trong ModSecurity dễ bị kẻ tấn công qua mặt bằng các "
        "biến thể mã hóa URL, chèn chú thích nội dòng (inline comments) hoặc xáo trộn hoa/thường, đồng thời thường xuyên gây cảnh báo "
        "giả trên dữ liệu văn bản tự nhiên của người dùng hợp lệ."
    )
    rb.para(
        "Sự phát triển của Học máy (Machine Learning) và Xử lý Ngôn ngữ Tự nhiên (NLP) đã mở ra hướng tiếp cận tự động học đặc trưng "
        "cú pháp tấn công từ dữ liệu thực tế. Dẫu vậy, bài toán triển khai WAF học sâu vẫn vấp phải nghịch lý kinh điển giữa độ chính xác "
        "và tốc độ suy luận: các mô hình tuyến tính cổ điển chạy cực nhanh (vài micro-giây) nhưng dễ bỏ sót hoặc báo nhầm ở các mẫu phức "
        "tạp; ngược lại, các mô hình ngôn ngữ tiền huấn luyện lớn như BERT hay ELECTRA đạt độ chính xác vượt trội nhưng yêu cầu tài nguyên "
        "GPU đắt đỏ và có độ trễ hàng mili-giây đến hàng chục mili-giây trên CPU, dễ gây tắc nghẽn hệ thống khi lưu lượng tăng đột biến."
    )

    rb.h2("1.2. Tổng quan bài báo nền tảng và vấn đề khả năng tái lập")
    rb.para(
        "Công trình nền tảng làm cơ sở đối chiếu trực tiếp cho đồ án này là nghiên cứu của nhóm tác giả Tasdemir và cộng sự (2023) "
        "mang tựa đề “Advancing SQL Injection Detection for High-Speed Data Centers: A Novel Approach Using Cascaded NLP”, được công bố "
        "chính thức tại Hội nghị quốc tế IEEE International System-on-Chip Conference (IEEE SOCC 2023, DOI: 10.1109/SOCC58585.2023.10256777). "
        "Nhóm tác giả nhận thấy rằng phần lớn lưu lượng tại trung tâm dữ liệu là các truy vấn sạch dễ phân loại, vì vậy họ đề xuất kiến trúc "
        "phân tầng 2 tầng (2-Stage Cascaded NLP): Tầng 1 sử dụng mô hình tuyến tính Passive-Aggressive Classifier (PAC) trên đặc trưng "
        "TF-IDF để lọc nhanh; mọi truy vấn bị Tầng 1 đánh dấu nghi ngờ sẽ được chuyển tiếp lên Tầng 2 sử dụng mô hình Transformer ELECTRA-base "
        "(110 triệu tham số) để tái phân loại."
    )
    rb.para(
        "Trong quá trình tái lập nguyên gốc mã nguồn của tác giả (lưu trong thư mục upstream/ của dự án) trên tập dữ liệu Kaggle SQLiV3 "
        "(30.609 mẫu) và đo đạc trên phần cứng CPU phổ thông, đồ án đã kiểm chứng được tính khả thi của ý tưởng phân tầng, đồng thời phát "
        "hiện ra những điểm yếu cốt lõi khi vận hành thực tế mà bài báo gốc chưa giải quyết:"
    )
    rb.bullet("Nghẽn cổ chai lưu lượng ở Tầng 1–Tầng 2: ", "Do Tầng 1 PAC có biên quyết định cứng và độ nhạy cao, có tới 37,95% tổng số truy vấn (1.749 trên 4.592 mẫu kiểm thử) bị đẩy thẳng lên ELECTRA-base 110 triệu tham số. Khi không có siêu GPU NVIDIA A100 40GB như trong phòng thí nghiệm của tác giả, độ trễ suy luận trung bình trên CPU vọt lên 2,771 ms/mẫu (chỉ đạt 361 req/s), không thể đáp ứng lưu lượng Web tốc độ cao.")
    rb.bullet("Bỏ phí tín hiệu từ vựng khi chuyển tầng: ", "Kiến trúc 2 tầng gốc để Tầng 2 ghi đè hoàn toàn (hard replacement) kết quả của Tầng 1, làm mất đi các đặc trưng cụm ký tự N-gram rất sắc bén của Tầng 1 đối với các chuỗi tiêm ngắn.")
    rb.bullet("Hạn chế về quy trình chia tập và khóa ngưỡng: ", "Mã nguồn gốc chia tập ngẫu nhiên 80/20 mà chưa gom cụm các biến thể cùng khuôn mẫu câu lệnh SQL (chỉ khác hằng số hoặc ID), dẫn tới nguy cơ rò rỉ cấu trúc giữa tập huấn luyện và tập kiểm thử; đồng thời chưa xây dựng bước tối ưu và khóa cứng ngưỡng quyết định riêng cho từng mô hình trên tập Validation độc lập.")

    rb.h2("1.3. Tổng hợp và đối chiếu các nghiên cứu liên quan")
    rb.para(
        "Để đặt đề tài trong bức tranh học thuật rộng hơn, đồ án đã khảo sát có chọn lọc các công trình phát hiện SQL Injection và tấn công "
        "Web xuất bản chính thức trên các tạp chí hàng đầu của Elsevier (Computers & Security, Future Generation Computer Systems), Oxford "
        "University Press (Journal of Cybersecurity) và hội nghị IEEE/CVF trong giai đoạn 2016–2026. Toàn bộ 100% tài liệu tham khảo chính "
        "thức đều đã được kiểm chứng mã DOI hoạt động (HTTP 200 OK qua Crossref API) và có bản toàn văn PDF truy cập mở (Open Access), tuyệt "
        "đối không sử dụng các bản thảo tiền ấn phẩm chưa qua phản biện (arXiv)."
    )
    rb.add_figure(
        plots / "rubric_01_literature_trend.png",
        "Hình 1.1",
        "Xu hướng hiệu năng (Accuracy và F1-Score) các công trình phát hiện SQL Injection đã công bố chính thức (2016–2025)",
        width_in=6.0
    )
    rb.para(
        "Như minh họa ở Hình 1.1, diễn biến hiệu năng của lĩnh vực phát hiện SQL Injection chia thành ba làn sóng rõ rệt: (1) Giai đoạn "
        "học máy cổ điển kết hợp đồ thị token, ma trận ký tự hoặc cây tăng cường độ dốc (2016–2023) đạt F1-Score từ 95,80% đến 97,51%; "
        "(2) Giai đoạn kiến trúc phân tầng Cascade và học sâu tuần tự (2023–2025) đẩy F1-Score vượt ngưỡng 99%; và (3) Giai đoạn ứng dụng "
        "mô hình ngôn ngữ lớn kết hợp truy xuất tạo sinh tác tử (Agentic RAG, 2025–2026) có khả năng sinh báo cáo giải thích nhưng độ chính "
        "xác giảm xuống 94,92% và chi phí suy luận quá nặng cho hệ thống lọc trực tuyến. Bảng 1.1 đối chiếu chi tiết các công trình tiêu biểu."
    )
    lit_rows = [
        ["Riera et al. (2022)", "Computers & Security\n10.1016/j.cose.2022.102788", "Phân loại đa pha LightGBM & CatBoost", "SR-BH 2020 (CAPEC-66)", "Acc 96,40%\nF1 95,80%", "Mã hóa trung bình mã ASCII làm mất thứ tự cú pháp SQLi biến thể."],
        ["Crespo-Martínez et al. (2023)", "Computers & Security\n10.1016/j.cose.2023.103093", "Logistic Regression, Random Forest, MLP", "DOROTHEA SQLi NetFlow", "Acc 97,30%\nF1 97,10%", "Chỉ phân tích siêu dữ liệu luồng mạng, mù nội dung câu lệnh SQL thực tế."],
        ["Tasdemir et al. (2023) [Bài nền]", "IEEE SOCC 2023\n10.1109/SOCC58585.2023.10256777", "Cascade 2 Tầng: PAC → ELECTRA (110M)", "Kaggle SQLiV3 (30.609 mẫu)", "F1 99,56% (CPU)\nTrễ 2,771 ms", "Đẩy 37,95% mẫu lên Transformer nặng; chia ngẫu nhiên, thiếu khóa ngưỡng Val & kiểm định ghép cặp."],
        ["Kelly et al. (2024)", "Journal of Cybersecurity\n10.1093/cybsec/tyae004", "Học sâu phân loại lưu lượng tấn công Web/Serverless", "DoWNet Traffic", "Phát hiện tấn công ứng dụng", "Tập trung vào luồng tài nguyên đám mây, chưa giải quyết bài toán chuỗi cú pháp SQLi."],
        ["MK et al. (2026)", "Computers & Security\n10.1016/j.cose.2025.104714", "Đánh giá & tinh chỉnh OWASP CRS ModSecurity", "Lưu lượng Web thực nghiệm", "Tập luật tĩnh WAF", "Tập luật tĩnh dễ bị qua mặt bởi biến thể mã hóa và sinh nhiều cảnh báo giả."],
        ["Blefari et al. (2026)", "Future Gen. Comp. Syst.\n10.1016/j.future.2025.108186", "Fine-tuned BERT/RoBERTa + Agentic RAG", "Web Payloads (SQLi, XSS)", "Acc 94,92%\nF1 94,80%", "Chi phí suy luận LLM + Transformer quá nặng, không đáp ứng lọc WAF thời gian thực trên CPU."],
    ]
    rb.add_table(
        "Bảng 1.1", "Tổng hợp và đối chiếu các công trình nghiên cứu phát hiện SQL Injection / tấn công Web đã công bố chính thức",
        ["Công trình (Năm)", "Tạp chí / Hội nghị & DOI", "Phương pháp", "Dữ liệu", "Kết quả", "Hạn chế chính"],
        lit_rows, col_widths_cm=[2.4, 3.2, 2.7, 2.1, 1.9, 3.7], font_pt=9.2
    )

    rb.h2("1.4. Khoảng trống nghiên cứu và hướng cải tiến đề xuất")
    rb.para(
        "Từ việc phân tích sâu các công trình trong Bảng 1.1 và tái lập thực nghiệm bài báo nền Tasdemir et al. (2023), đồ án xác định "
        "ba nhóm khoảng trống nghiên cứu rõ ràng làm tiền đề cho thiết kế giải pháp:"
    )
    rb.bullet("Khoảng trống 1 — Phương pháp tiếp cận, giao thức khóa ngưỡng và chống rò rỉ dữ liệu: ", "Các công trình trước chưa thiết lập giao thức vận hành chuẩn mực (tối ưu ngưỡng quyết định riêng cho từng mô hình trên tập Validation rồi đóng băng khi đánh giá Test), chưa xử lý rò rỉ mẫu tương đồng theo khuôn cú pháp SQL khi chia tập, và thiếu kiểm định thống kê ghép cặp hiện đại kèm khoảng tin cậy phù hợp với miền điểm cao sát trần 1,0.")
    rb.bullet("Khoảng trống 2 — Kiến trúc mô hình và nút cổ chai độ trễ CPU: ", "Kiến trúc 2 tầng cũ tạo ra bước nhảy độ phức tạp quá lớn từ mô hình tuyến tính lên Transformer 110 triệu tham số (đẩy 37,95% lưu lượng lên tầng nặng), thiếu một tầng đệm học sâu tích chập nhẹ O(L) ở giữa và thiếu cơ chế hợp nhất xác suất mềm để bảo toàn tín hiệu N-gram. Bên cạnh đó, các nghiên cứu trước thiếu kiểm chứng cắt bỏ (Ablation Study) và thiếu giải thích hậu kiểm ở mức token SQL.")
    rb.bullet("Khoảng trống 3 — Độ tin cậy xác suất, tính ổn định và kiểm chứng ngoài miền: ", "Việc đánh giá chủ yếu dừng ở các chỉ số Accuracy/F1 cơ bản, thiếu đánh giá độ hiệu chuẩn xác suất (ECE/Brier), thiếu phân tích lợi ích quyết định (DCA), thiếu kiểm tra độ ổn định qua nhiều hạt giống ngẫu nhiên (seeds) và theo từng phân đoạn độ dài chuỗi truy vấn, đồng thời thiếu kiểm chứng chéo Zero-shot trên một bộ dữ liệu độc lập thứ hai có phân phối lệch nhãn thực tế.")

    rb.h2("1.5. Mục tiêu nghiên cứu tổng quát và phạm vi đề tài")
    rb.para(
        "Nhằm giải quyết trực diện các khoảng trống nêu trên, đề tài đặt ra hai mục tiêu nghiên cứu cốt lõi gắn liền với hệ thống thực nghiệm chứng minh:"
    )
    rb.bullet("Mục tiêu 1 — Thiết kế Kiến trúc Đa nhánh Phân tầng Cascade NLP 3 Tầng hợp nhất mềm: ", "Mở rộng kiến trúc 2 tầng thành 3 tầng tăng dần độ phức tạp (Modified-Huber Linear → SE-TextCNN → ModernBERT-RoPE thu gọn), tổng chỉ 314.362 tham số, tích hợp cơ chế hợp nhất xác suất mềm và giải thích hậu kiểm bằng che khuất token (Occlusion Saliency), giúp giải quyết trên 99,9% lưu lượng ở hai tầng nhẹ đầu tiên và tăng tốc vượt trội trên CPU.")
    rb.bullet("Mục tiêu 2 — Xây dựng Khung Đánh giá Chuẩn mực Chống Rò rỉ, Khóa Ngưỡng và Kiểm chứng Ngoài miền: ", "Thiết lập quy trình khử trùng và gom 25.086 cụm khung cấu trúc SQL (0% rò rỉ liên tập), khóa ngưỡng quyết định tối ưu trên Validation cho cả 10 mô hình, áp dụng bộ 3 kiểm định thống kê hiện đại không dùng Bootstrap cũ (Fast DeLong, Newcombe Paired Score + Hoán vị Holm–Bonferroni, Hậu nghiệm Bayes ROPE), đo hiệu chuẩn ECE/Brier, DCA, độ ổn định 3 Seeds, 5 nhóm độ dài, Ablation Study và kiểm chứng Zero-shot trên 8.761 mẫu tập độc lập thứ hai.")
    rb.para(
        "Phạm vi của đề tài tập trung vào bài toán phân loại nhị phân (Normal vs. SQL Injection) trên chuỗi truy vấn văn bản HTTP/SQL "
        "tại tầng ứng dụng Web, tối ưu hóa cho triển khai suy luận thời gian thực trên CPU phổ thông, kèm theo xây dựng trang Web đối chiếu "
        "minh chứng trực quan và bộ lệnh tái lập hoàn toàn tự động."
    )

    # =====================================================================
    # CHƯƠNG 2: DỮ LIỆU THỰC NGHIỆM, KIỂM TOÁN VÀ LÀM SẠCH DỮ LIỆU
    # =====================================================================
    rb.h1("CHƯƠNG 2: DỮ LIỆU THỰC NGHIỆM, KIỂM TOÁN VÀ LÀM SẠCH DỮ LIỆU", page_break_before=True)

    rb.h2("2.1. Bộ dữ liệu chính Kaggle SQLiV3")
    rb.para(
        "Bộ dữ liệu chính được sử dụng để huấn luyện, tối ưu ngưỡng và đánh giá đối chứng trong đồ án là tập benchmark công khai "
        "Kaggle SQLiV3 — chính là bộ dữ liệu chuẩn đã được nhóm tác giả Tasdemir et al. (2023) chuẩn hóa và sử dụng trong bài báo nền. "
        "Việc sử dụng cùng bộ dữ liệu gốc cho phép đối chiếu công bằng, khách quan giữa hệ thống Cascade 3 Tầng đề xuất và mô hình "
        "Cascade 2 Tầng của tác giả. Bảng 2.1 tổng hợp các bộ cơ sở dữ liệu tiêu biểu trong lĩnh vực và vị trí của hai bộ dữ liệu "
        "được sử dụng trong nghiên cứu này."
    )
    ds_rows = [
        ["CSIC 2010 HTTP", "2010", "Hội đồng Nghiên cứu Quốc gia Tây Ban Nha (CSIC)", "61.065", "Normal / Web Attack (SQLi, XSS)", "Benchmark WAF mức HTTP Request."],
        ["SR-BH 2020", "2022", "ĐH Alcalá & UNIR (Tây Ban Nha)", "907.815", "Đa nhãn MITRE CAPEC-66 SQLi", "Phân loại đa pha bằng GBDT (Riera et al., 2022)."],
        ["DOROTHEA SQLi", "2023", "ĐH León (Tây Ban Nha)", "~620.000", "Normal Flow / SQLmap Flow", "Phát hiện SQLi trên NetFlow (Crespo et al., 2023)."],
        ["Kaggle SQLiV3 (Tập chính)", "2021–2023", "Benchmark chuẩn hóa trong nghiên cứu SQLi", "30.609 gốc\n(30.521 sạch)", "19.247 Normal (63,06%)\n11.274 SQLi (36,94%)", "Tập huấn luyện, Validation & Test chính (gom 25.086 cụm SQL, 0% rò rỉ)."],
        ["HF SQL_I Corpus (Tập kiểm chứng 2)", "2024", "Kho mở HuggingFace (đã lọc 0% trùng lặp)", "8.761 mẫu\nđộc lập 100%", "8.134 Normal (92,84%)\n627 SQLi (7,16%)", "Tập kiểm chứng chéo Zero-shot ngoài miền với tỷ lệ lệch thực tế."],
    ]
    rb.add_table(
        "Bảng 2.1", "Tổng hợp các cơ sở dữ liệu tấn công SQL Injection tiêu biểu và hai bộ dữ liệu sử dụng trong đồ án",
        ["Tên CSDL", "Năm", "Nguồn công bố", "Quy mô", "Cấu trúc nhãn", "Vai trò trong nghiên cứu"],
        ds_rows, col_widths_cm=[2.6, 1.3, 3.0, 2.0, 3.1, 4.0], highlight_row=3, font_pt=9.5
    )
    rb.para(
        "Tập Kaggle SQLiV3 nguyên bản gồm 30.609 dòng dữ liệu văn bản ở định dạng TSV (upstream/datasets/SQLiV3.tsv), chứa đa dạng các "
        "câu truy vấn SQL hợp lệ (SELECT, INSERT, UPDATE, văn bản tham số thông thường) gán nhãn 0 (Normal) và các chuỗi tấn công SQLi "
        "gán nhãn 1 (bao gồm Tautology, Union-based, Stacked Queries, Error-based, Boolean-based Blind và Time-based Blind như SLEEP/BENCHMARK). "
        "Hình 2.1 minh họa phân phối số lượng mẫu và tỷ lệ tấn công SQLi kèm khoảng tin cậy Wilson 95% theo 5 phân đoạn độ dài chuỗi."
    )
    rb.add_figure(
        sfigs / "fig_02_length_distribution_wilson.png",
        "Hình 2.1",
        "Phân phối quy mô mẫu và tỷ lệ nhãn SQLi (khoảng tin cậy Wilson 95%) theo 5 phân đoạn độ dài trên tập sạch SQLiV3 (30.521 mẫu)",
        width_in=6.0
    )
    rb.para(
        "Quan sát Hình 2.1 cho thấy sự phân bố tỷ lệ tấn công không đồng nhất theo chiều dài chuỗi: ở nhóm truy vấn cực ngắn (1–30 ký tự, "
        "9.844 mẫu), phần lớn là tham số đầu vào ngắn hợp lệ nên tỷ lệ SQLi thấp hơn trung bình; ngược lại, ở nhóm trung bình và dài "
        "(61–180 ký tự), tỷ lệ SQLi tăng vọt do các payload tiêm thường chứa nhiều từ khóa kết nối điều kiện và biểu thức lồng nhau. "
        "Đặc điểm này đặt ra yêu cầu thiết yếu là mô hình không được phép phụ thuộc vào chiều dài chuỗi mà phải duy trì hiệu năng phẳng "
        "trên cả 5 nhóm độ dài."
    )

    rb.h2("2.2. Bộ dữ liệu kiểm chứng độc lập thứ 2 (HF SQL_I Corpus)")
    rb.para(
        "Một trong những điểm yếu phổ biến của các nghiên cứu học máy bảo mật là chỉ đánh giá trên một tập dữ liệu duy nhất có tỷ lệ lớp "
        "tương đối cân bằng (~37% tấn công), trong khi lưu lượng thực tế ngoài môi trường sản xuất có tỷ lệ tấn công rất thấp (thường "
        "dưới 10%). Để kiểm chứng năng lực tổng quát hóa thực sự (Zero-shot Cross-Dataset Generalization), đồ án xây dựng bộ dữ liệu kiểm "
        "chứng ngoài miền thứ hai từ kho mở HuggingFace (firdhokk/autotrain-data-sql-injection, tệp raw/SQL_I.csv)."
    )
    rb.para(
        "Quy trình sàng lọc tập dữ liệu thứ hai được thực hiện cực kỳ nghiêm ngặt bằng mã nguồn tự động (src/rubric_external_eval.py) "
        "qua hai lớp lọc chéo chống rò rỉ liên bộ dữ liệu: (1) Loại bỏ toàn bộ các mẫu có chuỗi chuẩn hóa trùng khớp với bất kỳ mẫu nào "
        "trong SQLiV3; (2) Tính toán lại khung cấu trúc SQL (SQL Skeleton) cho từng mẫu và tiếp tục loại bỏ 100% các mẫu có khung cấu trúc "
        "trùng với bất kỳ cụm nào trong tập SQLiV3. Sau bước lọc khắt khe này, tập kiểm chứng độc lập thứ hai giữ lại đúng 8.761 mẫu hoàn toàn "
        "chưa từng xuất hiện dưới mọi hình thức, gồm 8.134 mẫu sạch (92,84%) và 627 mẫu tấn công SQLi (7,16%). Toàn bộ 10 mô hình sẽ được "
        "mang nguyên trọng số và ngưỡng khóa từ SQLiV3 sang chấm trực tiếp trên 8.761 mẫu này mà tuyệt đối không huấn luyện lại."
    )

    rb.h2("2.3. Kiểm toán dữ liệu (Data Audit) và phát hiện rủi ro rò rỉ")
    rb.para(
        "Trước khi huấn luyện bất kỳ mô hình nào, đồ án thực hiện kiểm toán dữ liệu (Data Audit) toàn diện trên tập gốc SQLiV3 (30.609 mẫu) "
        "và phát hiện ba nguồn rủi ro có thể làm sai lệch nghiêm trọng kết quả đánh giá nếu bỏ qua:"
    )
    rb.bullet("Mẫu trùng lặp chính xác và mâu thuẫn nhãn: ", "Sau khi giải mã URL (URL-decode), đưa về chữ thường và chuẩn hóa khoảng trắng liên tiếp, kiểm toán phát hiện 88 dòng dữ liệu bị trùng lặp hoàn toàn hoặc có cùng nội dung chuỗi nhưng bị gán hai nhãn trái ngược nhau (vừa là 0 vừa là 1). Nếu giữ nguyên, mô hình vừa bị nhiễu nhãn khi học vừa hưởng lợi ảo khi câu trùng rơi sang tập Test.")
    rb.bullet("Rò rỉ khuôn mẫu câu lệnh SQL (Template / Skeleton Leakage): ", "Phân tích sâu cho thấy có tới 5.435 biến thể trong tập dữ liệu thực chất có cùng một cấu trúc cú pháp SQL, chỉ thay đổi các hằng số, mã số định danh hoặc hằng chuỗi (ví dụ SELECT * FROM users WHERE id = 105 OR 1 = 1-- và SELECT * FROM users WHERE id = 892 OR 2 = 2--). Nếu chia tập bằng train_test_split ngẫu nhiên như bài báo gốc, các biến thể cùng khuôn mẫu sẽ rơi vào cả tập Train và tập Test, khiến mô hình đạt điểm cao ảo nhờ học thuộc lòng khuôn mẫu.")
    rb.bullet("Chồng lấn phân bố chiều dài giữa hai lớp: ", "Hình 2.2 trình bày biểu đồ phân phối tích lũy thực nghiệm (ECDF) và biểu đồ Violin so sánh chiều dài chuỗi giữa lớp Normal và lớp SQLi sau khi khử trùng.")
    rb.add_figure(
        sfigs / "fig_03_ecdf_violin_dedup.png",
        "Hình 2.2",
        "Phân phối tích lũy thực nghiệm (ECDF) và biểu đồ Violin độ dài chuỗi truy vấn giữa hai lớp Normal và SQLi sau làm sạch",
        width_in=6.0
    )
    rb.para(
        "Từ Hình 2.2, hai đường ECDF và phần thân Violin của lớp Normal và lớp SQLi chồng lấn rất mạnh trong dải độ dài 20–100 ký tự. "
        "Điều này tái khẳng định không tồn tại một ngưỡng chiều dài đơn giản nào để tách biệt hai lớp, mà mô hình bắt buộc phải khai thác "
        "sâu đặc trưng cụm ký tự (N-gram) và ngữ cảnh cú pháp tuần tự."
    )

    rb.h2("2.4. Quy trình làm sạch và phân chia dữ liệu chống rò rỉ")
    rb.para(
        "Để triệt tiêu 100% rủi ro rò rỉ đã phát hiện ở Mục 2.3, đồ án thiết kế quy trình chuẩn hóa và chia cụm bảo toàn cấu trúc "
        "(Cluster-Intact Stratified 3-Way Split) được cài đặt trong tập lệnh src/rubric_dedup_split.py gồm 4 bước tuần tự:"
    )
    rb.bullet("Bước 1 — Làm sạch và khử trùng chuẩn hóa: ", "Loại bỏ các dòng rỗng, áp dụng URL-decode, chuẩn hóa chữ thường và khoảng trắng; loại sạch 88 dòng trùng lặp/mâu thuẫn nhãn để thu được đúng 30.521 mẫu sạch duy nhất.")
    rb.bullet("Bước 2 — Trích xuất Khung cấu trúc SQL (SQL Structural Skeleton): ", "Áp dụng biểu thức chính quy chuẩn hóa thay thế toàn bộ hằng chuỗi nháy đơn/kép thành <STR>, hằng thập lục phân 0x... thành <HEX>, hằng số thành <NUM> và nội dung chú thích thành /*cmt*/, sau đó băm khung cấu trúc để gom 30.521 mẫu vào đúng 25.086 cụm cấu trúc độc lập (cluster_id).")
    rb.bullet("Bước 3 — Chia 3 tập bảo toàn cụm theo phân tầng: ", "Áp dụng thuật toán StratifiedGroupKFold (20 folds) theo khóa nhóm cluster_id để phân chia thành 3 tập độc lập: Train (14 folds ≈ 70,6%), Validation (3 folds ≈ 14,7%) và Test (3 folds ≈ 14,7%), đảm bảo 100% biến thể cùng cụm nằm trọn trong một tập duy nhất đồng thời giữ đều tỷ lệ nhãn SQLi.")
    rb.bullet("Bước 4 — Hậu kiểm tự động và xuất báo cáo kiểm toán: ", "Hệ thống tự động kiểm tra giao tập giữa 3 cặp (Train∩Val, Train∩Test, Val∩Test) trên cả ba cấp độ: Mã định danh, Chuỗi chuẩn hóa và Cụm khung SQL, ghi lưu kết quả vào artifacts/rigorous_split_audit.json.")

    split_rows = [
        ["Tập Huấn luyện (Train)", "21.551", "70,61%", "17.472", "13.661 (63,39%)", "7.890 (36,61%)", "0"],
        ["Tập Thẩm định (Validation)", "4.485", "14,69%", "3.913", "2.793 (62,27%)", "1.692 (37,73%)", "0"],
        ["Tập Kiểm thử (Test)", "4.485", "14,69%", "3.701", "2.793 (62,27%)", "1.692 (37,73%)", "0"],
        ["Tổng cộng (Sạch 100%)", "30.521", "100,00%", "25.086", "19.247 (63,06%)", "11.274 (36,94%)", "0 tuyệt đối"],
    ]
    rb.add_table(
        "Bảng 2.2", "Kết quả kiểm toán phân chia 3 tập dữ liệu Train / Validation / Test bảo toàn cụm khung SQL (0% rò rỉ)",
        ["Phân tập dữ liệu", "Số mẫu", "Tỷ lệ (%)", "Số cụm SQL", "Mẫu Normal (0)", "Mẫu SQLi (1)", "Trùng lặp / Rò rỉ"],
        split_rows, col_widths_cm=[3.5, 1.7, 1.7, 2.0, 2.6, 2.5, 2.0], highlight_row=3, font_pt=9.5
    )
    rb.add_figure(
        plots / "rubric_02_dedup_cluster_splits.png",
        "Hình 2.3",
        "Biểu đồ kiểm toán quy trình khử trùng, gom 25.086 cụm khung SQL và phân chia 3 tập Train / Validation / Test (0% rò rỉ)",
        width_in=6.0
    )

    # =====================================================================
    # CHƯƠNG 3: KIẾN TRÚC HỆ THỐNG, MÔ HÌNH VÀ THUẬT TOÁN CASCADE 3 TẦNG
    # =====================================================================
    rb.h1("CHƯƠNG 3: KIẾN TRÚC HỆ THỐNG, MÔ HÌNH VÀ THUẬT TOÁN CASCADE NLP 3 TẦNG", page_break_before=True)

    rb.h2("3.1. Kiến trúc tổng thể và quy trình thực nghiệm 5 bước")
    rb.para(
        "Kiến trúc đề xuất của đồ án — Cascade NLP 3 Tầng Đa nhánh (Proposed_3Stage_Cascade) — được thiết kế theo triết lý phân tầng "
        "tăng dần độ phức tạp tính toán: từ nhân ma trận thưa O(L) ở Tầng 1, qua mạng tích chập đa tỉ lệ có chú ý kênh O(L) ở Tầng 2, "
        "đến cơ chế Self-Attention xoay O(L²) ở Tầng 3. Toàn bộ hệ thống chỉ có tổng cộng 314.362 tham số — nhẹ hơn khoảng 350 lần so với "
        "mô hình ELECTRA-base 110 triệu tham số trong bài báo gốc — nhờ đó có thể vận hành hoàn toàn trên CPU phổ thông với độ trễ cực thấp."
    )
    rb.add_figure(
        plots / "architecture_color_pro.png",
        "Hình 3.1",
        "Sơ đồ kiến trúc tổng thể Hệ thống Cascade NLP 3 Tầng đa nhánh kết hợp hợp nhất xác suất mềm và khóa ngưỡng Validation",
        width_in=6.1
    )
    rb.para(
        "Như thể hiện trên Hình 3.1, luồng xử lý của toàn bộ nghiên cứu vận hành khép kín qua 5 bước chuẩn mực: (1) Tiền xử lý giải mã "
        "URL và chuẩn hóa chuỗi truy vấn; (2) Phân tách đồng thời theo 2 nhánh đặc trưng (Nhánh 1 trích xuất cụm ký tự TF-IDF 1–4 gram "
        "cho Tầng 1, Nhánh 2 mã hóa chuỗi ký tự độ dài tối đa L=200 chỉ kích hoạt có điều kiện khi Tầng 1 chưa chắc chắn); (3) Định tuyến "
        "phân tầng qua 2 nút quyết định bất định (duyệt sớm 96,63% tại Tầng 1, xử lý tiếp 3,30% tại Tầng 2, và chỉ đẩy 0,07% ca biên khó "
        "nhất xuống Tầng 3); (4) Hợp nhất xác suất mềm giữ trọn thông tin từ các tầng trước; và (5) Áp dụng ngưỡng quyết định 0,195 đã "
        "khóa cứng từ tập Validation để xuất nhãn cuối cùng 0 (Truy vấn sạch) hoặc 1 (SQL Injection)."
    )

    rb.h2("3.2. Các mô hình học máy, học sâu và thiết kế đối chứng 10 cấu hình")
    rb.para(
        "Để đánh giá công bằng và chứng minh lợi thế thực chất của kiến trúc Cascade 3 Tầng, đồ án cài đặt, huấn luyện và đối chứng "
        "đồng thời 10 cấu hình mô hình đại diện cho đầy đủ các trường phái (từ học máy tuyến tính, cây tăng cường độ dốc, mạng tích chập, "
        "mạng hồi quy đến Transformer hiện đại) trên cùng bộ chia 0% rò rỉ và cùng quy trình khóa ngưỡng Validation."
    )

    rb.h3("3.2.1. Tầng 1 — Modified-Huber Linear trên TF-IDF Char (1–4 gram)")
    rb.para(
        "Tầng 1 đóng vai trò bộ lọc tuyến đầu siêu tốc. Câu truy vấn được biểu diễn bằng vector TF-IDF mức ký tự bậc 1 đến 4 (sublinear_tf=True), "
        "giúp bắt chính xác các tổ hợp ký tự đặc trưng của SQLi bất kể bị viết liền hay chèn ký tự lạ (như 'or', '1=1', '--', '/*', 'union'). "
        "Khác với thuật toán Passive-Aggressive của bài gốc vốn nhạy cảm với nhiễu nhãn và không xuất xác suất hiệu chuẩn, đồ án sử dụng "
        "SGDClassifier với hàm mất mát Modified-Huber (mượt hóa bậc hai quanh biên quyết định và tuyến tính ở vùng ngoại lai) kết hợp "
        "hiệu chuẩn xác suất Platt Sigmoid (CalibratedClassifierCV). Tầng 1 chỉ gồm 94.520 tham số, đạt độ trễ suy luận ~0,005 ms/mẫu "
        "và tự tin giải quyết ngay 96,63% tổng lưu lượng."
    )

    rb.h3("3.2.2. Tầng 2 — SE-TextCNN (Tích chập đa tỉ lệ + Chú ý kênh Squeeze-and-Excitation)")
    rb.para(
        "Tầng 2 được thiết kế làm lớp đệm học sâu nhẹ có độ phức tạp tuyến tính O(L) theo độ dài chuỗi — lấp đầy khoảng trống khổng lồ "
        "giữa mô hình tuyến tính và Transformer trong bài gốc. Chuỗi ký tự (L=200) đi qua lớp nhúng ký tự (Embedding 48 chiều), sau đó "
        "được đưa song song qua 4 nhánh tích chập 1 chiều với kích thước cửa sổ k ∈ {2, 3, 4, 5} (mỗi nhánh 64 bộ lọc) để bắt đồng thời "
        "các mẫu cú pháp ngắn và cụm toán tử nhiều ký tự. Sau bước Global Max-Pooling, vector 256 chiều đi qua khối chú ý kênh "
        "Squeeze-and-Excitation (Hu et al., CVPR 2018) giúp tự động tăng trọng số cho các kênh bộ lọc phát hiện cú pháp tấn công và giảm "
        "nhiễu từ các kênh vô hại. Tổng số tham số của Tầng 2 là 113.793."
    )

    rb.h3("3.2.3. Tầng 3 — ModernBERT-RoPE thu gọn (2024-style Transformer)")
    rb.para(
        "Chỉ những truy vấn cực kỳ khó phân định ở vùng biên (0,07% trên tập sạch) mới được chuyển xuống Tầng 3. Thay vì dùng ELECTRA-base "
        "110 triệu tham số quá nặng nề, đồ án thiết kế phiên bản ModernBERT-RoPE thu gọn gồm 106.049 tham số, hội tụ đầy đủ các cải tiến "
        "kiến trúc Transformer hiện đại: (i) lớp Subword Patch Convolution nén chuỗi ký tự thành các cụm ngữ nghĩa cục bộ giúp giảm mạnh "
        "chi phí tính toán Attention; (ii) chuẩn hóa Pre-RMSNorm ổn định gradient; (iii) cơ chế Rotary Position Embedding (RoPE) mã hóa "
        "vị trí tương đối giữa các mệnh đề SQL cách xa nhau; và (iv) khối truyền thẳng GeGLU. Nhờ đó Tầng 3 vừa nắm bắt ngữ cảnh toàn cục "
        "vừa giữ kích thước gọn nhẹ trên CPU."
    )

    rb.h3("3.2.4. Các mô hình đối chứng Baseline và tổng hợp 10 cấu hình")
    rb.para(
        "Bên cạnh 3 mô hình thành phần và hệ thống Cascade 3 Tầng hợp nhất, đồ án cài đặt thêm 6 mô hình đối chứng tiêu biểu từ các "
        "công trình đã khảo sát ở Chương 1 để so sánh trực diện: Passive-Aggressive (Tầng 1 bài gốc Tasdemir et al., 2023), Logistic "
        "Regression (Crespo-Martínez et al., 2023), LightGBM GBDT (Riera et al., 2022), TextCNN cổ điển (Tekerek, 2021), BiLSTM xử lý "
        "lệch lớp (Fathi et al., 2025) và MinGRU thế hệ mới (2024). Bảng 3.1 tổng hợp cấu hình 10 mô hình."
    )
    m10_rows = [
        ["1", "Proposed_3Stage_Cascade (Đề xuất)", "Đa nhánh Phân tầng 3 Tầng", "TF-IDF Char (1–4) + Chuỗi L=200", "314.362", "Hợp nhất mềm 3 tầng + khóa ngưỡng Validation"],
        ["2", "Modified_Huber_Linear (Tầng 1)", "Tuyến tính hiệu chuẩn", "TF-IDF Char (1–4 gram)", "94.520", "Lọc siêu tốc 96,63% truy vấn rõ ràng"],
        ["3", "SE_TextCNN (Tầng 2)", "CNN đa tỉ lệ + SE Attention", "Chuỗi ký tự L=200", "113.793", "Lớp đệm O(L) giải quyết ca vùng xám"],
        ["4", "ModernBERT_RoPE_2024 (Tầng 3)", "Transformer RoPE + GeGLU", "Subword Patch + Chuỗi L=200", "106.049", "Chuyên gia ngữ cảnh xa xử lý ca biên khó"],
        ["5", "LightGBM_GBDT (Riera 2022)", "Gradient Boosted Trees", "Đặc trưng từ vựng & thống kê", "22.462", "Đối chứng nhóm cây quyết định tăng cường"],
        ["6", "TextCNN_CNN (Tekerek 2021)", "Mạng tích chập 1D cơ bản", "Chuỗi ký tự L=200", "80.705", "Đối chứng CNN không có chú ý kênh SE"],
        ["7", "BiLSTM_Imbalanced (Fathi 2025)", "Mạng hồi quy hai chiều", "Chuỗi ký tự L=200", "81.473", "Đối chứng RNN tuần tự xử lý lệch lớp"],
        ["8", "Logistic_Regression (Crespo 2023)", "Hồi quy tuyến tính L2", "TF-IDF Char (1–4 gram)", "94.518", "Đối chứng mô hình tuyến tính cổ điển"],
        ["9", "MinGRU_2024", "Mạng hồi quy song song tối giản", "Chuỗi ký tự L=200", "56.193", "Đối chứng kiến trúc tuần tự hiện đại 2024"],
        ["10", "Passive_Aggressive (Tasdemir 2023)", "Tuyến tính trực tuyến (Bài gốc)", "TF-IDF Word/Char", "25.412", "Tái lập trực tiếp Tầng 1 của bài báo nền"],
    ]
    rb.add_table(
        "Bảng 3.1", "Danh mục 10 cấu hình mô hình tham gia đánh giá đối chứng công bằng trên cùng bộ dữ liệu sạch",
        ["STT", "Tên mô hình", "Họ kiến trúc", "Đầu vào đặc trưng", "Số tham số", "Vai trò trong thực nghiệm"],
        m10_rows, col_widths_cm=[1.0, 3.6, 2.8, 2.8, 1.8, 4.0], highlight_row=0, font_pt=9.2
    )

    rb.h2("3.3. Cơ chế định tuyến bất định, hợp nhất xác suất mềm và khóa ngưỡng Validation")
    rb.h3("3.3.1. Công thức toán học và hàm mất mát xử lý lệch lớp")
    rb.para(
        "Mỗi tầng phân loại k ∈ {1, 2, 3} nhận truy vấn đầu vào x và xuất ra xác suất dự báo tấn công SQLi nằm trong khoảng (0, 1). "
        "Thay vì cơ chế ghi đè cứng như bài báo gốc, hệ thống áp dụng luật định tuyến theo dải bất định và hợp nhất xác suất mềm "
        "(Soft Probability Accumulation) như sau:"
    )
    rb.formula_box(
        "P̂(x) = P₁(x)   nếu  P₁(x) ≤ 0,02  hoặc  P₁(x) ≥ 0,75   [Duyệt sớm Tầng 1: 96,63%]",
        "Khi Tầng 1 dự báo với độ tin cậy rất cao (rất gần 0 hoặc rất gần 1), hệ thống xuất kết quả ngay lập tức không cần gọi mạng sâu."
    )
    rb.formula_box(
        "P₁₂(x) = 0,55 · P₁(x) + 0,45 · P₂(x)   khi  P₁(x) ∈ (0,02 ; 0,75)   [Kích hoạt Tầng 2: 3,30%]",
        "Nếu P₁₂(x) nằm ngoài dải nghi vấn hẹp (0,22 ; 0,68), hệ thống kết luận bằng P₁₂(x). Ngược lại, các ca biên khó nhất được chuyển xuống Tầng 3:"
    )
    rb.formula_box(
        "P̂(x) = 0,50 · P₁(x) + 0,30 · P₂(x) + 0,20 · P₃(x)   khi  P₁₂(x) ∈ (0,22 ; 0,68)   [Kích hoạt Tầng 3: 0,07%]",
        "Công thức trọng số tích lũy giúp duy trì tín hiệu từ vựng N-gram từ Tầng 1, bổ sung đặc trưng tích chập đa tỉ lệ từ Tầng 2 và ngữ cảnh xa từ Tầng 3."
    )
    rb.para(
        "Trong quá trình huấn luyện các mạng học sâu (Tầng 2, Tầng 3 và các baseline PyTorch), do tỷ lệ lớp sạch và lớp tấn công trên "
        "tập Train là 13.661 / 7.890 ≈ 1,73, đồ án sử dụng hàm mất mát Weighted Binary Cross-Entropy (WBCE) với trọng số phạt lớp dương "
        "λ_pos = N_neg / N_pos ≈ 1,71 nhằm tăng cường khả năng phát hiện tấn công (Recall) và hạn chế tối đa bỏ sót tấn công (False Negative):"
    )
    rb.formula_box(
        "L_WBCE = − (1 / B) · Σ [ λ_pos · yᵢ · log(P̂ᵢ) + (1 − yᵢ) · log(1 − P̂ᵢ) ] ,   với  λ_pos ≈ 1,71"
    )

    rb.h3("3.3.2. Quy trình khóa ngưỡng quyết định tối ưu trên Validation")
    rb.para(
        "Để đảm bảo nguyên tắc 'tập Test hoàn toàn mù' và so sánh công bằng giữa các mô hình có hình dạng phân phối xác suất khác nhau, "
        "đồ án áp dụng giao thức khóa ngưỡng 3 bước nghiêm ngặt: (1) Toàn bộ bộ từ vựng TF-IDF, CharTokenizer và trọng số mô hình chỉ được "
        "khớp trên tập Train (21.551 mẫu); (2) Trên tập Validation độc lập (4.485 mẫu), từng mô hình tự quét lưới 181 mốc ngưỡng từ 0,05 "
        "đến 0,95 (bước nhảy 0,005) để chọn mốc ngưỡng quyết định tối ưu cực đại hóa F1-Score (ưu tiên Accuracy khi hòa); (3) Toàn bộ dải "
        "định tuyến, trọng số hợp nhất và ngưỡng quyết định cuối (0,195 cho Cascade 3 Tầng) được đóng băng cứng vào tệp cấu hình "
        "models/rigorous/locked_cascade_config.json trước khi chấm duy nhất 1 lần trên tập Test và giữ nguyên sang tập ngoài thứ hai."
    )

    rb.h3("3.3.3. Mã giả thuật toán và cấu hình siêu tham số")
    rb.code_box(
        "Thuật toán 3.1: Suy luận và Hợp nhất xác suất mềm trong Hệ thống Cascade NLP 3 Tầng",
        [
            "Đầu vào : Chuỗi truy vấn x; Mô hình M1 (Huber), M2 (SE-TextCNN), M3 (ModernBERT-RoPE);",
            "          Dải bất định (0.02, 0.75), (0.22, 0.68); Ngưỡng khóa Validation T_lock = 0.195.",
            "Đầu ra  : Xác suất P_final(x) và Nhãn dự đoán y_hat ∈ {0: Normal, 1: SQLi}.",
            "---------------------------------------------------------------------------------------",
            "1:  x_clean ← URLDecode_And_Normalize(x)",
            "2:  P1 ← M1.predict_proba(TFIDF_Char_1_4(x_clean))                 // Nhánh 1 (~0.005 ms)",
            "3:  NẾU P1 ≤ 0.02 HOẶC P1 ≥ 0.75 THÌ                               // Duyệt sớm Tầng 1",
            "4:      P_final ← P1                                               // (96.63% lưu lượng)",
            "5:  NGƯỢC LẠI:                                                     // Kích hoạt Nhánh 2",
            "6:      seq ← CharTokenizer_Pad(x_clean, max_len=200)",
            "7:      P2 ← M2.predict_proba(seq)                                 // Tầng 2: SE-TextCNN",
            "8:      P12 ← 0.55 * P1 + 0.45 * P2                                // Hợp nhất mềm 2 tầng",
            "9:      NẾU P12 ≤ 0.22 HOẶC P12 ≥ 0.68 THÌ                         // Duyệt tại Tầng 2",
            "10:         P_final ← P12                                          // (3.30% lưu lượng)",
            "11:     NGƯỢC LẠI:                                                 // Ca biên khó nhất",
            "12:         P3 ← M3.predict_proba(seq)                             // Tầng 3: ModernBERT",
            "13:         P_final ← 0.50 * P1 + 0.30 * P2 + 0.20 * P3            // Hợp nhất 3 tầng",
            "14: y_hat ← 1 NẾU P_final ≥ T_lock NGƯỢC LẠI 0",
            "15: TRẢ VỀ (P_final, y_hat)"
        ]
    )
    hp_rows = [
        ["Tầng 1: Modified-Huber", "TF-IDF Char (1–4 gram), sublinear_tf=True, max_features=94.520; SGD(loss='modified_huber', alpha=1e-5); Platt Sigmoid"],
        ["Tầng 2: SE-TextCNN", "Embedding=48, Conv1D kernels={2,3,4,5} × 64 filters, SE reduction=8, Dropout=0.25, AdamW(lr=1.5e-3), 12 epochs, batch=128"],
        ["Tầng 3: ModernBERT-RoPE", "Patch Conv stride=4, d_model=64, n_heads=4, 2 layers RoPE Attention + GeGLU + Pre-RMSNorm, AdamW(lr=1.2e-3), 12 epochs"],
        ["Khóa ngưỡng & Định tuyến", "Quét 181 mốc [0.05..0.95] trên Validation; Dải Tầng 1 (0.02, 0.75); Dải Tầng 2 (0.22, 0.68); Ngưỡng khóa = 0.195"],
        ["Môi trường & Tái lập", "Python 3.13, PyTorch CPU, scikit-learn, LightGBM (n_jobs=1); cố định hạt giống ngẫu nhiên Seeds = {11, 22, 33}"],
    ]
    rb.add_table(
        "Bảng 3.2", "Cấu hình siêu tham số cố định của hệ thống Cascade NLP 3 Tầng và môi trường thực nghiệm",
        ["Thành phần hệ thống", "Cấu hình siêu tham số chi tiết"],
        hp_rows, col_widths_cm=[4.2, 11.8], font_pt=9.6
    )

    rb.h2("3.4. Quy trình đánh giá thực nghiệm và kiểm chứng thống kê hiện đại")
    rb.para(
        "Để nâng cao tính chặt chẽ khoa học vượt trội so với cách đánh giá chỉ dựa trên độ chính xác đơn lẻ hoặc Bootstrap cổ điển "
        "(vốn dễ bị lệch biên trên khi AUROC tiến sát 1,0), đồ án xây dựng khung kiểm chứng toàn diện gồm 3 trụ cột như minh họa ở Hình 3.2:"
    )
    rb.add_figure(
        plots / "eval_framework_color_3col.png",
        "Hình 3.2",
        "Khung kiểm định thống kê hiện đại (không dùng Bootstrap cũ), đánh giá độ tin cậy xác suất và kiểm chứng bền vững đa chiều",
        width_in=6.1
    )
    rb.bullet("Trụ cột 1 — Ba lớp kiểm định thống kê hiện đại: ", "(i) Fast DeLong U-Statistic (Sun & Xu, IEEE SPL) tính phương sai giải tích chính xác và khoảng tin cậy 95% cho chênh lệch AUROC mà không cần lấy mẫu lại; (ii) Newcombe Paired Score 95% kết hợp kiểm định Hoán vị Đổi dấu Ghép cặp (10.000 lần) có hiệu chỉnh đa kiểm định Holm–Bonferroni; (iii) Hậu nghiệm Bayes (Dirichlet-Multinomial trên cặp mẫu thắng/thua/hòa) kèm vùng tương đương thực tiễn ROPE (±0,02%) để tính trực tiếp xác suất Cascade 3 Tầng vượt trội từng mô hình đối chiếu.")
    rb.bullet("Trụ cột 2 — Độ tin cậy xác suất và lợi ích triển khai: ", "Đo Sai số hiệu chuẩn kỳ vọng (ECE) và Brier Score (độc lập ngưỡng khóa) nhằm bảo chứng xác suất đầu ra đáng tin cậy cho cơ chế chuyển tầng; đồng thời vẽ Đường cong Quyết định (Decision Curve Analysis — DCA) đo lợi ích ròng (Net Benefit) trên toàn dải ngưỡng rủi ro.")
    rb.bullet("Trụ cột 3 — Độ bền vững, nghiên cứu cắt bỏ và giải thích XAI: ", "Kiểm chứng ổn định qua 3 seeds khởi tạo độc lập {11, 22, 33}, phân tích hiệu năng theo 5 nhóm độ dài chuỗi, thực hiện Ablation Study tách bỏ từng tầng/hợp nhất mềm, giải thích hậu kiểm bằng Che khuất Token (Occlusion Saliency) và kiểm chứng chéo Zero-shot trên 8.761 mẫu tập độc lập thứ hai.")

    # =====================================================================
    # CHƯƠNG 4: KẾT QUẢ THỰC NGHIỆM VÀ PHÂN TÍCH ĐỐI CHỨNG
    # =====================================================================
    rb.h1("CHƯƠNG 4: KẾT QUẢ THỰC NGHIỆM VÀ PHÂN TÍCH ĐỐI CHỨNG", page_break_before=True)

    rb.h2("4.1. Kết quả thực nghiệm trên tập chuẩn sạch Kaggle SQLiV3")
    rb.para(
        "Toàn bộ 10 cấu hình mô hình được huấn luyện trên cùng tập Train (21.551 mẫu), tự động tối ưu ngưỡng quyết định tối ưu trên "
        "tập Validation (4.485 mẫu) rồi khóa cứng ngưỡng để đánh giá duy nhất một lần trên tập Test độc lập (4.485 mẫu, 0% trùng cụm SQL). "
        "Bảng 4.1 trình bày kết quả tổng hợp đầy đủ của cả 10 mô hình (sắp xếp theo thứ hạng F1-Score giảm dần)."
    )
    disp = {
        "Proposed_3Stage_Cascade": "★ Cascade 3 Tầng (Đề xuất)",
        "Modified_Huber_Linear": "Modified-Huber (Tầng 1)",
        "SE_TextCNN": "SE-TextCNN (Tầng 2)",
        "LightGBM_GBDT": "LightGBM (Riera 2022)",
        "TextCNN_CNN": "TextCNN (Tekerek 2021)",
        "BiLSTM_Imbalanced": "BiLSTM (Fathi 2025)",
        "Logistic_Regression": "LogisticRegr. (Crespo 2023)",
        "MinGRU_2024": "MinGRU (2024)",
        "ModernBERT_RoPE_2024": "ModernBERT-RoPE (Tầng 3)",
        "Passive_Aggressive": "Passive-Aggr. (Bài gốc 2023)",
    }
    b41_rows = []
    for r in ev_rep["results"]:
        b41_rows.append([
            disp.get(r["model"], r["model"]),
            f"{r['val_acc']:.4f}",
            f"{r['test_acc']:.4f}",
            f"{r['test_f1']:.4f}",
            f"{r['auroc']:.4f}",
            f"{r['auprc']:.4f}",
            f"{r['locked_threshold']:.3f}",
            f"{r['num_params']:,}",
            f"{r['latency_ms']:.3f} ms"
        ])
    rb.add_table(
        "Bảng 4.1", "Kết quả đánh giá tổng hợp 10 mô hình trên tập Test sạch SQLiV3 (4.485 mẫu, khóa ngưỡng từ Validation)",
        ["Mô hình", "Val Acc", "Test Acc", "Test F1", "AUROC", "AUPRC", "Ngưỡng khóa", "Số tham số", "Độ trễ CPU"],
        b41_rows, col_widths_cm=[3.9, 1.35, 1.4, 1.35, 1.35, 1.35, 1.5, 1.9, 1.9], highlight_row=0, font_pt=8.8
    )
    rb.para(
        "Kết quả ở Bảng 4.1 khẳng định ưu thế toàn diện của hệ thống Cascade 3 Tầng đề xuất: dẫn đầu bảng xếp hạng ở cả Validation Accuracy "
        "(0,9982), Test Accuracy (0,9989), Test F1-Score (0,9985), AUROC (0,9998) và AUPRC (0,9998) tại ngưỡng khóa 0,195. Đáng chú ý, "
        "sự chênh lệch giữa Validation Accuracy (0,9982) và Test Accuracy (0,9989) cực nhỏ, chứng tỏ mô hình hoàn toàn không bị quá khớp "
        "(overfitting) và quy trình khóa ngưỡng hoạt động cực kỳ nhất quán. Hình 4.1 và Hình 4.2 trực quan hóa đường cong ROC/PR và "
        "Ma trận nhầm lẫn tại ngưỡng khóa."
    )
    rb.add_figure(
        sfigs / "fig_05_roc_pr_curves.png",
        "Hình 4.1",
        "Đường cong ROC và Precision–Recall của toàn bộ 10 mô hình trên tập Test sạch SQLiV3 (phóng to vùng sát 1,0)",
        width_in=6.0
    )
    rb.add_figure(
        sfigs / "fig_06_confusion_matrices_tau_star.png",
        "Hình 4.2",
        "Đối chiếu Ma trận nhầm lẫn tại ngưỡng khóa giữa Cascade 3 Tầng (ngưỡng 0,195) và Passive-Aggressive bài gốc (ngưỡng 0,085)",
        width_in=5.8
    )
    rb.para(
        "Phân tích Ma trận nhầm lẫn trên Hình 4.2 cho thấy ý nghĩa thực tiễn rất lớn đối với hệ thống tường lửa WAF: trên 4.485 truy vấn "
        "kiểm thử, Cascade 3 Tầng đạt 2.792 truy vấn đúng sạch (TN), 1.688 tấn công bắt đúng (TP), chỉ để lọt 4 ca tấn công (FN) và "
        "đặc biệt chỉ phát sinh duy nhất 1 cảnh báo giả (FP) trên 2.793 truy vấn hợp lệ (độ đặc hiệu Specificity = 99,96%, Precision = 99,94%, "
        "Recall = 99,76%). So với Passive-Aggressive của bài gốc mắc tổng cộng 12 lỗi (8 cảnh báo giả, 4 bỏ sót), hệ thống của đồ án "
        "cắt giảm tới 58,3% tổng số lỗi sai."
    )
    rb.para(
        "Để đối chiếu trực diện hơn với công trình nền, đồ án đã chạy lại toàn bộ kiến trúc Cascade 2 Tầng gốc (PAC → ELECTRA-base 110M) "
        "của Tasdemir et al. (2023) trên chính phần cứng CPU cá nhân và so sánh ngang hàng với Cascade 3 Tầng đề xuất trong Bảng 4.2 và Hình 4.3."
    )
    h2h_rows = [
        ["Kiến trúc hệ thống", "Cascade 2 Tầng (PAC → ELECTRA 110M)", "Cascade 3 Tầng (Huber → SE-TextCNN → ModernBERT)", "Bổ sung tầng đệm O(L) giải nghẽn"],
        ["Tổng số tham số", "~110.000.000 tham số (rất nặng)", "314.362 tham số (~314K)", "Nhẹ hơn ~350 lần"],
        ["Lưu lượng đẩy lên Transformer", "37,95% (gần 40% truy vấn)", "0,07% (tập sạch) / 0,56% (tập 80/20)", "Giảm tải ~68–540 lần"],
        ["Độ trễ trung bình trên cùng CPU", "2,771 ms/mẫu (361 req/s)", "0,124 ms/mẫu (8.054 req/s)", "Nhanh hơn 22,32 lần"],
        ["Hiệu năng (Cùng tập 80/20 CPU)", "Acc 0,9967 | F1 0,9956", "Acc 0,9987 | F1 0,9982", "Tăng +0,26% F1-Score"],
        ["Hiệu năng (Tập sạch 0% rò rỉ)", "PAC gốc: Acc 0,9973 | F1 0,9965 (12 lỗi)", "Acc 0,9989 | F1 0,9985 (5 lỗi)", "Giảm 58,3% tổng lỗi sai"],
    ]
    rb.add_table(
        "Bảng 4.2", "So sánh đối đầu trực tiếp giữa Kiến trúc 2 Tầng bài báo gốc (Tasdemir et al., 2023) và Cascade 3 Tầng đề xuất trên cùng CPU",
        ["Tiêu chí so sánh", "Bài báo gốc (2 Tầng)", "Hệ thống Đề xuất (3 Tầng)", "Đánh giá cải thiện"],
        h2h_rows, col_widths_cm=[3.6, 4.3, 4.5, 3.6], highlight_row=3, font_pt=9.4
    )
    rb.add_figure(
        sfigs / "fig_13_author2stage_vs_ours3stage.png",
        "Hình 4.3",
        "So sánh trực diện hiệu năng F1-Score, độ trễ CPU và tỷ lệ lưu lượng đẩy lên Transformer giữa Tác giả (2 Tầng) và Đề xuất (3 Tầng)",
        width_in=6.0
    )

    rb.h2("4.2. Kiểm định thống kê ghép cặp và Phân tích độ tin cậy xác suất")
    rb.para(
        "Nhằm chứng minh sự vượt trội của Cascade 3 Tầng mang ý nghĩa thống kê thực chất chứ không do biến động ngẫu nhiên, Hình 4.4 "
        "trình bày kết quả đồng thời của cả 3 phương pháp kiểm định hiện đại không dùng Bootstrap cũ."
    )
    rb.add_figure(
        sfigs / "fig_07_paired_inference_bayesian_rope.png",
        "Hình 4.4",
        "Kết quả kiểm định ghép cặp hiện đại: Fast DeLong (G), Newcombe Paired Score 95% (H) và Hậu nghiệm Bayes ROPE ±0,02% (I)",
        width_in=6.1
    )
    rb.para(
        "Quan sát Hình 4.4 cho thấy: ở Panel (G), phép tính giải tích Fast DeLong xác nhận AUROC của Cascade 3 Tầng ổn định ở đỉnh 0,9998 "
        "và vượt trên các mạng học sâu đơn tầng (BiLSTM, SE-TextCNN, ModernBERT-RoPE, MinGRU). Ở Panel (H), khoảng tin cậy 95% Newcombe "
        "cho chênh lệch độ chính xác tại ngưỡng khóa nằm hoàn toàn về phía dương (màu xanh lá) so với Passive-Aggressive bài gốc và Logistic "
        "Regression. Đặc biệt, ở Panel (I), mô hình Hậu nghiệm Bayes Dirichlet-Multinomial với vùng tương đương thực tiễn ROPE ±0,02% "
        "cho xác suất vượt trội đạt 97% so với Passive-Aggressive, 98% so với Logistic Regression, 95% so với MinGRU và ModernBERT-RoPE, "
        "và 86% so với BiLSTM."
    )
    rb.add_figure(
        sfigs / "fig_08_reliability_ece_dca.png",
        "Hình 4.5",
        "Đồ thị Hiệu chuẩn xác suất (Reliability Curve — ECE = 0,0025, Brier = 0,0011) và Phân tích Đường cong Quyết định (DCA)",
        width_in=6.0
    )
    rb.para(
        "Tiếp theo, Hình 4.5 đánh giá chất lượng xác suất đầu ra và giá trị vận hành thực tế. Ở Panel (A), đường hiệu chuẩn thực nghiệm "
        "của Cascade 3 Tầng bám sát hoàn hảo đường chéo lý tưởng y = x với sai số hiệu chuẩn cực nhỏ ECE = 0,0025 và Brier Score = 0,0011 "
        "(được tính độc lập ngưỡng khóa). Kết quả này cung cấp cơ sở toán học vững chắc cho quyết định định tuyến phân tầng dựa trên xác suất. "
        "Ở Panel (B), Đường cong Quyết định DCA khẳng định Cascade 3 Tầng mang lại Lợi ích ròng (Net Benefit ≈ 0,376) cao nhất và phẳng đều "
        "trên toàn dải ngưỡng xác suất rủi ro từ 0,05 đến 0,90, vượt xa hoàn toàn hai chiến lược cực đoan Chặn tất cả (Treat-All) và Không chặn (Treat-None)."
    )

    rb.h2("4.3. Độ ổn định (3 Seeds, 5 nhóm độ dài), Nghiên cứu cắt bỏ và Giải thích XAI")
    rb.para(
        "Để kiểm chứng tính tái lập và độ bền vững của hệ thống trước các yếu tố ngẫu nhiên khi khởi tạo trọng số mạng học sâu, toàn bộ "
        "quy trình huấn luyện 3 tầng và khóa ngưỡng Validation được chạy lặp lại độc lập qua 3 hạt giống ngẫu nhiên (Seeds = {11, 22, 33}). "
        "Bảng 4.3 và Hình 4.6 trình bày kết quả chi tiết từng lần chạy."
    )
    seed_rows = [
        ["Seed 11", "0,9989", "0,9985", "0,9998", "0,9998"],
        ["Seed 22", "0,9989", "0,9985", "0,9999", "0,9998"],
        ["Seed 33", "0,9989", "0,9985", "0,9997", "0,9997"],
        ["Trung bình ± Độ lệch chuẩn", "0,9989 ± 0,0000", "0,9985 ± 0,0000", "0,9998 ± 0,0001", "0,9998 ± 0,0001"],
    ]
    rb.add_table(
        "Bảng 4.3", "Kết quả chi tiết từng lần chạy qua 3 hạt giống ngẫu nhiên độc lập {11, 22, 33} trên tập Test SQLiV3",
        ["Hạt giống (Seed)", "Test Accuracy", "Test F1-Score", "AUROC", "AUPRC"],
        seed_rows, col_widths_cm=[4.4, 2.9, 2.9, 2.9, 2.9], highlight_row=3, font_pt=9.8
    )
    rb.add_figure(
        sfigs / "fig_09_seed_stability_boxplot.png",
        "Hình 4.6",
        "Biểu đồ hộp (Boxplot) đánh giá độ ổn định của Cascade 3 Tầng qua 3 hạt giống ngẫu nhiên độc lập {11, 22, 33}",
        width_in=5.8
    )
    rb.para(
        "Độ lệch chuẩn trên cả 4 chỉ số đều nhỏ hơn hoặc bằng 0,0001 và không xuất hiện bất kỳ điểm ngoại lai nào, khẳng định hiệu năng "
        "đỉnh của hệ thống bắt nguồn từ thiết kế kiến trúc đa nhánh thực chất. Tiếp theo, Hình 4.7 kiểm tra độ bền vững khi giữ cố định "
        "ngưỡng khóa 0,195 trên 5 phân đoạn độ dài chuỗi truy vấn từ cực ngắn (1–30 ký tự) đến rất dài (>180 ký tự)."
    )
    rb.add_figure(
        sfigs / "fig_10_length_bins_stability.png",
        "Hình 4.7",
        "Độ bền vững hiệu năng (AUROC, AUPRC, Accuracy) của Cascade 3 Tầng theo 5 phân đoạn độ dài chuỗi truy vấn trên tập Test",
        width_in=5.8
    )
    rb.para(
        "Trên Hình 4.7, ngay cả ở nhóm câu ngắn nhất (1–30 ký tự, ít ngữ cảnh nhất), hệ thống vẫn đạt AUROC = 0,9966 và Độ chính xác "
        "= 0,9974; từ 31 ký tự trở lên cả 3 đường chỉ số đều giữ phẳng ở mức 0,9984–1,0000. Điều này phản ánh sự bổ trợ nhịp nhàng giữa "
        "Nhánh 1 N-gram (nhạy với payload ngắn) và Nhánh 2 học sâu (bảo toàn ngữ cảnh trên chuỗi dài)."
    )
    rb.para(
        "Để mở 'hộp đen' và xác minh mô hình thực sự nhận diện đúng cú pháp tiêm độc hại thay vì dựa vào tương quan ngẫu nhiên, Hình 4.8 "
        "trình bày kết quả giải thích hậu kiểm bằng phương pháp Che khuất Token (Occlusion Saliency) trên câu truy vấn tấn công điển hình "
        "SELECT * FROM users WHERE username = 'admin' OR 1 = 1 --."
    )
    rb.add_figure(
        sfigs / "fig_11_occlusion_saliency_xai.png",
        "Hình 4.8",
        "Giải thích hậu kiểm bằng Che khuất Token (Occlusion Saliency) chứng minh mô hình tập trung đúng vào cú pháp tấn công SQLi",
        width_in=6.0
    )
    rb.para(
        "Biểu đồ Hình 4.8 cho thấy các cột sụt giảm xác suất cao nhất rơi chính xác vào các ký hiệu cấu thành tấn công SQLi: ký hiệu "
        "cắt chuỗi chú thích '--' (+0,013), toán tử '=' (+0,008), hằng số '1' (+0,006), chuỗi 'admin' (+0,006) và toán tử logic 'OR' (+0,004); "
        "trong khi các từ khóa SQL hợp lệ thông thường như 'SELECT', '*', 'FROM', 'users', 'username' có đóng góp gần bằng 0. Tiếp đó, "
        "Hình 4.9 vừa hậu kiểm sự đồng nhất phân phối chiều dài giữa 3 tập (Panel A) vừa thực hiện Nghiên cứu cắt bỏ (Ablation Study, Panel B)."
    )
    rb.add_figure(
        sfigs / "fig_12_leakage_and_ablation.png",
        "Hình 4.9",
        "Hậu kiểm đồng nhất phân phối liên tập (Panel A) và Nghiên cứu cắt bỏ từng thành phần kiến trúc Ablation Study (Panel B)",
        width_in=6.0
    )
    rb.para(
        "Kết quả Ablation Study ở Panel (B) Hình 4.9 chứng minh tính thiết yếu của từng tầng lọc và cơ chế hợp nhất mềm: nếu chỉ sử dụng "
        "đơn lẻ Tầng 3 ModernBERT-RoPE (F1 = 99,67%), chỉ dùng Tầng 2 SE-TextCNN (F1 = 99,79%), chỉ dùng Tầng 1 Modified-Huber (F1 = 99,82%), "
        "hoặc bỏ hợp nhất mềm để Tầng 2 ghi đè cứng Tầng 1 thì hiệu năng đều sụt giảm so với hệ thống Cascade 3 Tầng hợp nhất mềm đầy đủ (99,85%)."
    )

    rb.h2("4.4. Kết quả thực nghiệm kiểm chứng ngoài miền trên Bộ dữ liệu thứ 2")
    rb.para(
        "Thử thách khắt khe nhất của đồ án là bài kiểm tra tổng quát hóa ngoài miền (Zero-shot Cross-Dataset): đưa nguyên 10 mô hình "
        "cùng ngưỡng khóa đã đóng băng từ SQLiV3 sang chấm trực tiếp trên 8.761 mẫu độc lập 100% của bộ HF SQL_I Corpus (0% trùng chuỗi, "
        "0% trùng cụm khung SQL và lệch nhãn nặng 92,84% Normal / 7,16% SQLi). Bảng 4.4 và Hình 4.10 trình bày kết quả đối chiếu."
    )
    ext_rows = []
    for r in ext_rep["results"]:
        ext_rows.append([
            disp.get(r["model"], r["model"]),
            f"{r['ext_acc']:.4f}",
            f"{r['ext_f1']:.4f}",
            f"{r['ext_recall']:.4f}",
            f"{r['ext_auroc']:.4f}",
            f"{r['ext_auprc']:.4f}",
            f"{r['ext_latency_ms']:.3f} ms"
        ])
    rb.add_table(
        "Bảng 4.4", "Kết quả kiểm chứng chéo Zero-shot trên Bộ dữ liệu độc lập thứ 2 (8.761 mẫu, 0% trùng lặp, lệch nhãn 92,8% Normal / 7,2% SQLi)",
        ["Mô hình (Giữ nguyên ngưỡng khóa)", "Ext Acc", "Ext F1", "Recall SQLi", "Ext AUROC", "Ext AUPRC", "Độ trễ CPU"],
        ext_rows, col_widths_cm=[4.8, 1.8, 1.8, 1.9, 1.9, 1.9, 1.9], highlight_row=0, font_pt=9.2
    )
    rb.add_figure(
        plots / "rubric_05_external_dataset_eval.png",
        "Hình 4.10",
        "Đối chiếu hiệu năng kiểm chứng chéo Zero-shot ngoài miền (AUPRC và F1-Score) của 10 mô hình trên 8.761 mẫu độc lập",
        width_in=6.0
    )
    rb.para(
        "Kết quả ở Bảng 4.4 và Hình 4.10 cho thấy sự phân hóa năng lực tổng quát hóa rất rõ nét: các mạng tuần tự đơn lẻ như BiLSTM "
        "bị sụp đổ nghiêm trọng khi gặp dữ liệu lệch nhãn mới (Accuracy tụt xuống 0,5140, F1 chỉ còn 0,2230, AUPRC = 0,8760); "
        "Passive-Aggressive của bài gốc cũng giảm xuống F1 = 0,8811 (AUPRC = 0,9673). Ngược lại, hệ thống Cascade 3 Tầng đề xuất "
        "vẫn vững vàng giữ ngôi đầu toàn bảng với External AUPRC = 0,9898, External Accuracy = 0,9908, External F1 = 0,9383, chặn trúng "
        "98,25% cuộc tấn công SQLi hoàn toàn mới với độ trễ chỉ 0,183 ms/mẫu."
    )

    # =====================================================================
    # CHƯƠNG 5: XÂY DỰNG TRANG WEB MINH HỌA ĐỐI CHIẾU & MÔ HÌNH AN TOÀN
    # =====================================================================
    rb.h1("CHƯƠNG 5: XÂY DỰNG TRANG WEB MINH HỌA ĐỐI CHIẾU VÀ MÔ HÌNH AN TOÀN", page_break_before=True)

    rb.h2("5.1. Kiến trúc phần mềm và tổ chức mã nguồn")
    rb.para(
        "Bên cạnh việc nghiên cứu thuật toán và chạy thực nghiệm, đồ án đã đóng gói toàn bộ hệ thống thành một dự án phần mềm hoàn chỉnh, "
        "có cấu trúc mã nguồn mô-đun hóa rõ ràng giúp dễ dàng kiểm toán, trình diễn trực tiếp trước hội đồng và tái lập toàn bộ kết quả "
        "chỉ bằng một dòng lệnh. Bảng 5.1 mô tả cấu trúc tổ chức mã nguồn của dự án."
    )
    code_rows = [
        ["upstream/", "Mã nguồn & dữ liệu gốc của bài báo nền Tasdemir et al. (2023) dùng để tái lập đối chiếu."],
        ["src/rubric_dedup_split.py", "Mô-đun khử trùng 88 mẫu nhiễu, trích xuất 25.086 cụm khung SQL và chia 3 tập 0% rò rỉ."],
        ["src/rubric_models_eval.py", "Huấn luyện 10 mô hình, khóa ngưỡng Validation, chấm Test và xuất báo cáo JSON/CSV."],
        ["src/rubric_external_eval.py", "Lọc chéo 0% trùng chuỗi/cụm và kiểm chứng Zero-shot trên 8.761 mẫu tập ngoài thứ 2."],
        ["src/generate_slide_analytics.py", "Tính Fast DeLong, Newcombe Score, Hậu nghiệm Bayes ROPE, ECE/Brier, DCA, 3 Seeds, XAI, Ablation."],
        ["src/draw_architecture_bw.py", "Sinh sơ đồ kiến trúc Cascade 3 Tầng trắng đen chuẩn bài báo IEEE (300 DPI)."],
        ["src/build_web_showcase.py", "Sinh trang Web minh chứng đối chiếu tương tác ngoại tuyến (artifacts/web_chung_minh_so_do.html)."],
        ["src/build_pptx_slides.py", "Tự động tổng hợp bộ Slide thuyết trình 29 trang chuẩn hóa từ số liệu thực nghiệm thật."],
        ["run_experiment.py", "Giao diện dòng lệnh CLI (python run_experiment.py rubric) xuất bảng Rich tóm tắt toàn hệ thống."],
        ["models/rigorous/", "Thư mục lưu trọng số đã huấn luyện và tệp khóa ngưỡng locked_cascade_config.json."],
    ]
    rb.add_table(
        "Bảng 5.1", "Cấu trúc tổ chức mã nguồn và các mô-đun chính của hệ thống phát hiện SQL Injection Cascade 3 Tầng",
        ["Đường dẫn / Tệp mã nguồn", "Chức năng và vai trò trong hệ thống"],
        code_rows, col_widths_cm=[5.2, 10.8], font_pt=9.6
    )

    rb.h2("5.2. Các chức năng chính của trang Web minh họa đối chiếu thực nghiệm")
    rb.para(
        "Để hỗ trợ kiểm chứng minh bạch từng con số, từng biểu đồ và đối chiếu trực diện với bài báo gốc ngay trên trình duyệt mà không "
        "phụ thuộc mạng Internet, đồ án đã xây dựng trang Web tương tác ngoại tuyến (artifacts/web_chung_minh_so_do.html, có thể phục vụ "
        "trực tiếp qua localhost:8000). Dưới đây là các phân hệ giao diện chính được chụp trực tiếp từ trình duyệt thực tế."
    )

    rb.h3("5.2.1. Trang chủ tổng quan chỉ số và bộ lọc danh mục sơ đồ")
    rb.para(
        "Giao diện trang chủ (Hình 5.1) hiển thị thanh thẻ chỉ số cốt lõi nổi bật ngay đầu trang: 14/14 biểu đồ sinh tự động từ Python, "
        "0% rò rỉ dữ liệu qua 25.086 cụm khung SQL, hiệu năng Test 99,89% / AUPRC 0,9998, hiệu năng tập ngoài 0,9898 AUPRC và 6/6 tài liệu "
        "PDF truy cập mở. Thanh công cụ phía dưới hỗ trợ lọc nhanh theo từng phần báo cáo và tìm kiếm tức thời theo tên biểu đồ hoặc tệp mã nguồn."
    )
    rb.add_figure(
        wshots / "web_01_overview.png",
        "Hình 5.1",
        "Giao diện Trang chủ ứng dụng Web minh chứng thực nghiệm với thẻ tổng quan chỉ số và bộ lọc danh mục",
        width_in=6.0
    )

    rb.h3("5.2.2. Thư viện 14 Biểu đồ chứng minh kèm tệp nguồn và lệnh tái lập")
    rb.para(
        "Mỗi thẻ biểu đồ trong thư viện (Hình 5.2) cho phép bấm phóng to toàn màn hình khi thuyết trình, đồng thời gắn kèm đầy đủ hồ sơ "
        "truy xuất nguồn gốc: tên script Python đã sinh hình, đường dẫn tệp dữ liệu JSON/CSV đầu vào, câu lệnh dòng lệnh để chạy tái lập "
        "lại đúng biểu đồ đó và tóm tắt ý nghĩa kỹ thuật phục vụ hỏi đáp."
    )
    rb.add_figure(
        wshots / "web_02_figures_gallery.png",
        "Hình 5.2",
        "Giao diện Thư viện biểu đồ kiểm chứng chuyên sâu (Hiệu chuẩn ECE/DCA, 3 Seeds) kèm hồ sơ lệnh tái lập",
        width_in=6.0
    )

    rb.h3("5.2.3. Bảng đối chiếu trực diện số liệu Tác giả (2 Tầng) và Đề xuất (3 Tầng)")
    rb.para(
        "Phân hệ đối chiếu (Hình 5.3) đặt song song Bảng A (số liệu gốc từ bài báo Tasdemir et al., 2023), Bảng B (số liệu thực nghiệm "
        "10 mô hình của đồ án trên tập sạch khóa ngưỡng) và Bảng C (so sánh đối đầu từng tiêu chí: số tham số, tỷ lệ đẩy lên Transformer, "
        "độ trễ CPU, F1-Score và kết luận phần cải thiện), giúp người xem kiểm chứng ngay ưu thế tốc độ 22,32× và giảm 58,3% lỗi."
    )
    rb.add_figure(
        wshots / "web_03_comparison_tables.png",
        "Hình 5.3",
        "Giao diện Bảng đối chiếu số liệu thực nghiệm 10 mô hình và bảng so sánh trực diện Tác giả (2 Tầng) vs. Đề xuất (3 Tầng)",
        width_in=6.0
    )

    rb.h3("5.2.4. Phân hệ xác thực mã DOI Crossref và tài liệu PDF truy cập mở")
    rb.para(
        "Cuối trang Web (Hình 5.4) tích hợp bảng minh chứng nguồn tham khảo, hiển thị mã DOI kèm trạng thái xác thực HTTP 200 OK từ "
        "Crossref và đường dẫn tải toàn văn PDF miễn phí cho cả 6 công trình chính thức, đảm bảo tính liêm chính học thuật tuyệt đối."
    )
    rb.add_figure(
        wshots / "web_04_doi_references.png",
        "Hình 5.4",
        "Giao diện Bảng minh chứng xác thực mã DOI Crossref (HTTP 200 OK) và trạng thái tải toàn văn PDF miễn phí",
        width_in=6.0
    )

    rb.h2("5.3. Mô hình mối đe dọa (Threat Model) và biện pháp bảo mật triển khai WAF")
    rb.para(
        "Khi đưa một mô hình học máy phát hiện SQL Injection vào vận hành thực tế như một lớp tường lửa WAF, bản thân hệ thống AI cũng "
        "có thể trở thành mục tiêu tấn công. Bảng 5.2 phân tích 6 nhóm mối đe dọa trọng yếu (T1–T6) và các biện pháp kiểm soát bảo mật "
        "được thiết kế kèm theo kiến trúc Cascade 3 Tầng."
    )
    tm_rows = [
        ["T1", "Lách lọc bằng mã hóa đa lớp (Double URL-encode, Hex, Comment)", "Chuẩn hóa giải mã URL trước khi đưa vào Nhánh 1 & Nhánh 2; sử dụng TF-IDF Char (1–4 gram) bắt cụm ký tự bất kể từ khóa bị chia cắt."],
        ["T2", "Tấn công từ chối dịch vụ độ trễ (Algorithmic Complexity / DoS)", "Giới hạn độ dài đầu vào tối đa (L=200 cho mạng sâu); Tầng 1 lọc sớm 96,63% trong ~0,005 ms, chỉ 0,07% lên Tầng 3 tránh nghẽn CPU."],
        ["T3", "Suy giảm hiệu năng do dịch chuyển phân phối (Concept Drift)", "Theo dõi định kỳ chỉ số ECE và tỷ lệ kích hoạt Tầng 2/Tầng 3; tái hiệu chuẩn ngưỡng quyết định trên tập Validation cập nhật."],
        ["T4", "Chặn nhầm người dùng hợp lệ (False Positive Disruption)", "Cơ chế hợp nhất xác suất mềm giảm cảnh báo giả còn 1/2.793 (Specificity 99,96%); hỗ trợ chế độ ghi nhật ký cảnh báo trước khi chặn cứng."],
        ["T5", "Giả mạo tệp trọng số mô hình hoặc cấu hình ngưỡng khóa", "Đóng băng cấu hình vào locked_cascade_config.json, kiểm tra toàn vẹn tệp mô hình bằng mã băm SHA-256 trước khi nạp vào dịch vụ."],
        ["T6", "Tấn công né tránh đối kháng (Adversarial SQLi Payloads)", "Kết hợp hai nhánh đặc trưng bổ trợ (từ vựng N-gram + ngữ cảnh sâu SE-TextCNN/RoPE) và hậu kiểm Occlusion XAI để phát hiện điểm mù."],
    ]
    rb.add_table(
        "Bảng 5.2", "Phân tích mô hình mối đe dọa (Threat Model T1–T6) và biện pháp bảo mật khi triển khai WAF học sâu",
        ["Mã", "Mối đe dọa bảo mật", "Biện pháp phòng thủ và kiểm soát trong hệ thống Cascade 3 Tầng"],
        tm_rows, col_widths_cm=[1.2, 4.8, 10.0], font_pt=9.5
    )

    rb.h2("5.4. Kiểm thử tự động và khả năng tái lập thực nghiệm")
    rb.para(
        "Toàn bộ chuỗi thực nghiệm của đồ án được xây dựng theo tiêu chuẩn tái lập hoàn toàn (Full Reproducibility): cố định hạt giống "
        "ngẫu nhiên, lưu toàn bộ kết quả trung gian dưới dạng JSON/CSV và cung cấp bộ lệnh chạy kiểm chứng từng giai đoạn như tổng hợp "
        "trong Bảng 5.3."
    )
    repro_rows = [
        ["1. Khử trùng & Chia cụm 0% rò rỉ", "python -m src.rubric_dedup_split", "Sinh 3 tập sạch trong data/rigorous_splits/ và báo cáo artifacts/rigorous_split_audit.json (overlap = 0)."],
        ["2. Huấn luyện & Khóa ngưỡng 10 mô hình", "python -m src.rubric_models_eval", "Huấn luyện 10 mô hình, lưu locked_cascade_config.json và bảng điểm artifacts/rigorous_benchmark_results.csv."],
        ["3. Kiểm chứng Zero-shot Tập ngoài 2", "python -m src.rubric_external_eval", "Lọc 8.761 mẫu 0% trùng lặp và xuất artifacts/external_dataset_report.json (AUPRC = 0,9898)."],
        ["4. Thống kê hiện đại, ECE, DCA, XAI", "python -m src.generate_slide_analytics", "Tính Fast DeLong, Newcombe, Hậu nghiệm Bayes ROPE, 3 Seeds, 5 nhóm độ dài, Ablation và sinh toàn bộ ảnh 300 DPI."],
        ["5. Trình diễn tổng hợp CLI & Web", "python run_experiment.py rubric", "Hiển thị 5 bảng tóm tắt Rich trực tiếp trên Terminal và mở trang Web đối chiếu tại localhost:8000."],
    ]
    rb.add_table(
        "Bảng 5.3", "Kịch bản dòng lệnh kiểm thử tự động và tái lập trọn vẹn toàn bộ kết quả nghiên cứu",
        ["Giai đoạn kiểm thử", "Câu lệnh thực thi tái lập", "Đầu ra kiểm chứng thu được"],
        repro_rows, col_widths_cm=[4.0, 5.2, 6.8], font_pt=9.4
    )

    # =====================================================================
    # CHƯƠNG 6: THẢO LUẬN, TỔNG KẾT, HẠN CHẾ VÀ HƯỚNG PHÁT TRIỂN
    # =====================================================================
    rb.h1("CHƯƠNG 6: THẢO LUẬN, TỔNG KẾT, HẠN CHẾ VÀ HƯỚNG PHÁT TRIỂN", page_break_before=True)

    rb.h2("6.1. Thảo luận chuyên sâu các phát hiện thực nghiệm")
    rb.para(
        "Từ chuỗi thực nghiệm đa chiều ở Chương 4, ba phát hiện khoa học và kỹ thuật quan trọng cần được nhấn mạnh:"
    )
    rb.bullet("Thứ nhất — Hiệu quả vượt trội của tầng đệm học sâu O(L) kết hợp hợp nhất mềm: ", "Trong kiến trúc 2 tầng bài gốc, việc nối thẳng mô hình tuyến tính lên Transformer 110 triệu tham số tạo ra điểm nghẽn nghiêm trọng (37,95% lưu lượng phải qua ELECTRA). Khi chèn thêm SE-TextCNN (113,8K tham số) làm Tầng 2 cùng cơ chế hợp nhất xác suất mềm, lưu lượng phải xuống Tầng 3 giảm chỉ còn 0,07% trên tập sạch (0,56% trên tập 80/20), giúp tốc độ CPU tăng 22,32 lần (từ 2,771 ms xuống 0,124 ms/mẫu) trong khi F1-Score vẫn tăng từ 0,9956 lên 0,9985 và tổng lỗi sai giảm 58,3%.")
    rb.bullet("Thứ hai — Tầm quan trọng sống còn của kiểm chứng ngoài miền đối với mô hình học sâu: ", "Trên tập SQLiV3 quen thuộc, hầu hết 10 mô hình đều đạt F1 trên 0,996 khiến khó nhận ra sự khác biệt về độ bền. Tuy nhiên, khi chuyển sang tập độc lập thứ hai gồm 8.761 mẫu lệch nhãn thực tế (7,16% SQLi), mạng BiLSTM đơn tầng lập tức sụp đổ (F1 tụt còn 0,2230) do quá khớp vào phân phối lớp cũ. Trái lại, kiến trúc đa nhánh Cascade 3 Tầng nhờ có nền tảng TF-IDF Char kết hợp cơ chế khóa ngưỡng hiệu chuẩn tốt đã duy trì AUPRC đạt 0,9898 và Recall 98,25%.")
    rb.bullet("Thứ ba — Giá trị của kiểm định thống kê hiện đại thay thế Bootstrap cổ điển: ", "Ở bài toán bảo mật có hiệu năng sát trần 1,0, việc thay thế Bootstrap bằng bộ ba Fast DeLong + Newcombe Paired Score (Holm–Bonferroni) + Hậu nghiệm Bayes ROPE (±0,02%) mang lại bằng chứng định lượng rõ ràng (xác suất vượt trội 95%–98% trước các baseline quan trọng) mà không bị nhiễu lấy mẫu lại.")

    rb.h2("6.2. Tổng kết các kết quả đạt được")
    rb.para(
        "Đồ án đã hoàn thành trọn vẹn 100% hai mục tiêu nghiên cứu đề ra từ ban đầu với các kết quả định lượng nổi bật:"
    )
    rb.bullet("Về kiến trúc mô hình: ", "Thiết kế và huấn luyện thành công hệ thống Cascade NLP 3 Tầng đa nhánh hợp nhất mềm (314.362 tham số, nhẹ hơn ~350 lần ELECTRA-base), đạt hạng 1 toàn bảng trên tập sạch SQLiV3 (Test Acc = 0,9989, F1 = 0,9985, AUROC = 0,9998, AUPRC = 0,9998), chỉ 1 cảnh báo giả trên 2.793 câu sạch và nhanh hơn 22,32 lần trên cùng CPU so với bài báo gốc.")
    rb.bullet("Về phương pháp luận đánh giá: ", "Xây dựng quy trình chuẩn mực khử trùng và gom 25.086 cụm khung SQL (0% rò rỉ), khóa ngưỡng quyết định tối ưu trên Validation cho cả 10 mô hình, thực hiện kiểm định Fast DeLong + Newcombe + Bayes ROPE, chứng minh độ hiệu chuẩn (ECE = 0,0025), lợi ích quyết định (DCA), ổn định 3 Seeds (σ ≤ 0,0001), ổn định 5 nhóm độ dài, Ablation Study, Occlusion XAI và giữ ngôi đầu Zero-shot trên 8.761 mẫu độc lập (AUPRC = 0,9898).")
    rb.bullet("Về sản phẩm phần mềm & minh chứng: ", "Hoàn thiện bộ mã nguồn tái lập tự động, giao diện CLI Rich và trang Web tương tác đối chiếu ngoại tuyến kèm 100% tài liệu tham khảo xuất bản chính thức có DOI sống và PDF miễn phí.")

    rb.h2("6.3. Hạn chế khoa học và bảo mật của đề tài")
    rb.para(
        "Bên cạnh những kết quả tích cực, đồ án thẳng thắn ghi nhận ba giới hạn cần tiếp tục khắc phục ở các nghiên cứu tiếp theo: "
        "(1) Dữ liệu huấn luyện và kiểm chứng hiện tập trung vào các chuỗi truy vấn văn bản HTTP/SQL, chưa bao phủ các giao thức nhị phân "
        "mã hóa đặc thù ở tầng kết nối trực tiếp của từng hệ quản trị cơ sở dữ liệu riêng biệt; (2) Ngưỡng quyết định khóa 0,195 được giữ "
        "cố định để đảm bảo chuẩn so sánh khoa học, nhưng trong môi trường sản xuất dài hạn có thể cần cơ chế tự hiệu chỉnh thích nghi khi "
        "tỷ lệ tấn công thực tế thay đổi đột biến theo thời gian (concept drift); và (3) Mô hình hiện giải quyết bài toán phân loại nhị phân "
        "(Normal vs. SQLi), chưa phân loại chi tiết từng tiểu nhóm kỹ thuật tiêm SQLi (như Union, Blind hay Stacked Queries)."
    )

    rb.h2("6.4. Hướng phát triển trong tương lai")
    rb.para(
        "Từ những hạn chế trên, hướng phát triển mở rộng của đề tài trong tương lai gồm: (1) Mở rộng Cascade 3 Tầng sang bài toán phát hiện "
        "đa loại tấn công ứng dụng Web đồng thời (SQLi, XSS, Command Injection, SSTI) và phân loại chi tiết theo chuẩn MITRE CAPEC; "
        "(2) Triển khai mô hình dưới dạng phần mở rộng (plugin) thời gian thực bằng ONNX Runtime / C++ nhúng trực tiếp vào Nginx hoặc "
        "ModSecurity WAF để đo thông lượng chịu tải thực tế hàng chục nghìn kết nối đồng thời; và (3) Tích hợp cơ chế học liên tục "
        "(Continual Learning) kết hợp cập nhật ngưỡng thích nghi theo phản hồi của chuyên gia vận hành SOC."
    )

    # =====================================================================
    # TÀI LIỆU THAM KHẢO (100% VERIFIED CROSSREF DOI + OPEN ACCESS PDF)
    # =====================================================================
    rb.h1("TÀI LIỆU THAM KHẢO", page_break_before=True)
    rb.para(
        "Toàn bộ 6 tài liệu tham khảo dưới đây đều là công trình xuất bản chính thức trên tạp chí/hội nghị quốc tế uy tín, đã được "
        "kiểm chứng mã DOI hoạt động (HTTP 200 OK qua Crossref API) và có bản toàn văn PDF truy cập mở miễn phí (tuyệt đối không có bản thảo arXiv):",
        italic=True, first_indent_cm=0, space_after=8
    )
    refs = [
        "[1] Blefari, F., Cosentino, C., & Pironti, F. (2026). CyberRAG: An agentic RAG cyber attack classification and reporting tool. Future Generation Computer Systems, 176, 108186. https://doi.org/10.1016/j.future.2025.108186",
        "[2] Crespo-Martínez, I. S., Campazas-Vega, A., Guerrero-Higueras, Á. M., Riego-del-Castillo, V., Álvarez-Aparicio, C., & Fernández-Llamas, C. (2023). SQL injection attack detection in network flow data. Computers & Security, 127, 103093. https://doi.org/10.1016/j.cose.2023.103093",
        "[3] Hu, J., Shen, L., & Sun, G. (2018). Squeeze-and-Excitation Networks. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) (pp. 7132–7141). https://doi.org/10.1109/CVPR.2018.00745",
        "[4] Kelly, D., Glavin, F., & Barrett, E. (2024). DoWNet—classification of Denial-of-Wallet attacks on serverless application traffic. Journal of Cybersecurity, 10(1), tyae004. https://doi.org/10.1093/cybsec/tyae004",
        "[5] MK, A., Bala, K., & Sonti, S. (2026). An empirical study on the evaluation and enhancement of OWASP CRS (Core Rule Set) in ModSecurity. Computers & Security, 160, 104714. https://doi.org/10.1016/j.cose.2025.104714",
        "[6] Riera, T. S., Higuera, J. R. B., Higuera, J. B., Herraiz, J. J. M., & Montalvo, J. A. S. (2022). A new multi-label dataset for Web attacks CAPEC classification using machine learning techniques. Computers & Security, 120, 102788. https://doi.org/10.1016/j.cose.2022.102788",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.38
        p.paragraph_format.left_indent = Cm(0.8)
        p.paragraph_format.first_line_indent = Cm(-0.8)
        p.paragraph_format.space_after = Pt(6)
        r = p.add_run(ref)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12.5)
        r.font.color.rgb = SLATE

    # =====================================================================
    # POPULATE DANH MỤC HÌNH ẢNH & DANH MỤC BẢNG BIỂU PLACEHOLDER TABLES
    # =====================================================================
    def fill_index_table(tbl, headers, rows_data):
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_borders(tbl, color="CBD5E1", sz="4")
        # Header row (row 0 already exists)
        for c_idx, h_txt in enumerate(headers):
            cell = tbl.cell(0, c_idx)
            set_cell_shading(cell, "1B365D")
            set_cell_margins(cell, top=70, bottom=70, left=90, right=90)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx == 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(h_txt)
            r.font.name = "Times New Roman"
            r.font.size = Pt(10.5)
            r.font.bold = True
            r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        for r_idx, (code, cap) in enumerate(rows_data):
            row = tbl.add_row()
            bg = "F4F7FA" if r_idx % 2 == 1 else "FFFFFF"
            for c_idx, val in enumerate([code, cap]):
                cell = row.cells[c_idx]
                set_cell_shading(cell, bg)
                set_cell_margins(cell, top=55, bottom=55, left=90, right=90)
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx == 0 else WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.space_after = Pt(0)
                r = p.add_run(val)
                r.font.name = "Times New Roman"
                r.font.size = Pt(10.5)
                r.font.bold = (c_idx == 0)
                r.font.color.rgb = NAVY if c_idx == 0 else SLATE
            row.cells[0].width = Cm(2.8)
            row.cells[1].width = Cm(13.2)

    fill_index_table(lof_tbl_placeholder, ["Ký hiệu", "Tên hình ảnh / Biểu đồ trong báo cáo"], rb.figures_list)
    fill_index_table(lot_tbl_placeholder, ["Ký hiệu", "Tên bảng biểu số liệu trong báo cáo"], rb.tables_list)

    # Remove any updateFields flag so Word NEVER shows the popup dialog on open!
    settings_el = doc.settings.element
    for el in list(settings_el):
        if el.tag.endswith("updateFields"):
            settings_el.remove(el)

    out = Path(output_path)
    doc.save(out)
    print(f"WORD REPORT BUILT: {out.resolve()} | Figures={len(rb.figures_list)} | Tables={len(rb.tables_list)}")


if __name__ == "__main__":
    build_word_report()
