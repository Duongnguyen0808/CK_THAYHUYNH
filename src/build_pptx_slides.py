import json
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE


C_NAVY = RGBColor(15, 23, 42)
C_BLUE = RGBColor(29, 78, 216)
C_RED = RGBColor(185, 28, 28)
C_DARK = RGBColor(30, 41, 59)
C_MUTED = RGBColor(100, 116, 139)
C_GREEN = RGBColor(5, 150, 105)
C_LIGHT_BG = RGBColor(248, 250, 252)
C_HEADER_TBL = RGBColor(30, 58, 138)
C_ROW_ALT = RGBColor(239, 246, 255)
C_ROW_HIGHLIGHT = RGBColor(220, 252, 231)
C_WHITE = RGBColor(255, 255, 255)


def add_header_bar(slide, section_title: str, subtitle: str = "", page_num: int = 1, total_pages: int = 30):
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_BLUE
    bar.line.fill.background()

    # University / Course badge top-left
    badge = slide.shapes.add_textbox(Inches(0.35), Inches(0.16), Inches(3.2), Inches(0.45))
    tf_b = badge.text_frame
    tf_b.word_wrap = True
    p_b = tf_b.paragraphs[0]
    r_b = p_b.add_run()
    r_b.text = "AT&BMHTTT • BÁO CÁO CUỐI KỲ"
    r_b.font.name = "Segoe UI"
    r_b.font.size = Pt(10.5)
    r_b.font.bold = True
    r_b.font.color.rgb = C_BLUE

    # Red main section header centered-left like sample slides
    title_box = slide.shapes.add_textbox(Inches(0.45), Inches(0.48), Inches(12.4), Inches(0.62))
    tf_t = title_box.text_frame
    tf_t.word_wrap = True
    p_t = tf_t.paragraphs[0]
    r_t = p_t.add_run()
    r_t.text = section_title
    r_t.font.name = "Segoe UI"
    r_t.font.size = Pt(22)
    r_t.font.bold = True
    r_t.font.color.rgb = C_RED

    if subtitle:
        sub_box = slide.shapes.add_textbox(Inches(0.45), Inches(1.02), Inches(12.4), Inches(0.38))
        tf_s = sub_box.text_frame
        tf_s.word_wrap = True
        p_s = tf_s.paragraphs[0]
        r_s = p_s.add_run()
        r_s.text = f"❑ {subtitle}"
        r_s.font.name = "Segoe UI"
        r_s.font.size = Pt(15)
        r_s.font.bold = True
        r_s.font.color.rgb = C_NAVY

    # Footer page number
    foot = slide.shapes.add_textbox(Inches(11.6), Inches(7.08), Inches(1.4), Inches(0.3))
    p_f = foot.text_frame.paragraphs[0]
    p_f.alignment = PP_ALIGN.RIGHT
    r_f = p_f.add_run()
    r_f.text = f"Trang {page_num} / {total_pages}"
    r_f.font.name = "Segoe UI"
    r_f.font.size = Pt(9.5)
    r_f.font.color.rgb = C_MUTED


def add_bullets(slide, left: float, top: float, width: float, height: float, items: list, font_pt: float = 13.5):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(6)
        if isinstance(item, tuple):
            lead, body, is_red = item[0], item[1], (item[2] if len(item) > 2 else False)
            r1 = p.add_run()
            r1.text = lead
            r1.font.name = "Segoe UI"
            r1.font.size = Pt(font_pt)
            r1.font.bold = True
            r1.font.color.rgb = C_RED if is_red else C_NAVY

            r2 = p.add_run()
            r2.text = body
            r2.font.name = "Segoe UI"
            r2.font.size = Pt(font_pt)
            r2.font.color.rgb = C_RED if is_red else C_DARK
        else:
            r = p.add_run()
            r.text = str(item)
            r.font.name = "Segoe UI"
            r.font.size = Pt(font_pt)
            r.font.color.rgb = C_DARK


def add_styled_table(slide, left: float, top: float, width: float, height: float, headers: list, rows: list, col_widths: list | None = None, highlight_row: int | None = None, font_pt: float = 10.5):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    if col_widths:
        for idx, cw in enumerate(col_widths):
            tbl.columns[idx].width = Inches(cw)

    for c_idx, h_text in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_HEADER_TBL
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h_text
        r.font.name = "Segoe UI"
        r.font.size = Pt(font_pt)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    for r_idx, row_vals in enumerate(rows):
        is_hl = (highlight_row is not None and r_idx == highlight_row)
        bg = C_ROW_HIGHLIGHT if is_hl else (C_ROW_ALT if r_idx % 2 == 1 else C_WHITE)
        for c_idx, val in enumerate(row_vals):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            r.font.name = "Segoe UI"
            r.font.size = Pt(font_pt - 0.5)
            r.font.bold = is_hl or (c_idx == 0)
            r.font.color.rgb = C_GREEN if is_hl else C_DARK


def build_presentation(
    output_pptx: str = "BaoCao_CuoiKy_SQLi_Cascade3Tang.pptx",
    artifacts_dir: str = "artifacts"
) -> str:
    ap = Path(artifacts_dir)
    plots = ap / "plots"
    sfigs = ap / "slide_figures"

    with open(ap / "rigorous_split_audit.json", "r", encoding="utf-8") as f:
        sp_audit = json.load(f)
    with open(ap / "rigorous_evaluation_report.json", "r", encoding="utf-8") as f:
        ev_rep = json.load(f)
    with open(ap / "external_dataset_report.json", "r", encoding="utf-8") as f:
        ext_rep = json.load(f)
    with open(ap / "slide_deep_analytics.json", "r", encoding="utf-8") as f:
        deep_an = json.load(f)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    TOTAL_SLIDES = 29

    # -----------------------------------------------------------------
    # SLIDE 1: COVER SLIDE
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    bg_top = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg_top.fill.solid()
    bg_top.fill.fore_color.rgb = C_NAVY
    bg_top.line.fill.background()

    accent = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.35), Inches(1.6), Inches(0.08))
    accent.fill.solid()
    accent.fill.fore_color.rgb = RGBColor(56, 189, 248)
    accent.line.fill.background()

    tb = s.shapes.add_textbox(Inches(0.8), Inches(0.65), Inches(11.8), Inches(0.6))
    r = tb.text_frame.paragraphs[0].add_run()
    r.text = "HỌC PHẦN: AN TOÀN & BẢO MẬT HỆ THỐNG THÔNG TIN — BÁO CÁO ĐỒ ÁN CUỐI KỲ"
    r.font.name = "Segoe UI"
    r.font.size = Pt(14)
    r.font.bold = True
    r.font.color.rgb = RGBColor(147, 197, 253)

    tb2 = s.shapes.add_textbox(Inches(0.8), Inches(1.75), Inches(11.8), Inches(2.6))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    r2 = tf2.paragraphs[0].add_run()
    r2.text = "PHÁT HIỆN TẤN CÔNG SQL INJECTION TỐC ĐỘ CAO\nBẰNG KIẾN TRÚC ĐA NHÁNH PHÂN TẦNG (CASCADE NLP 3 TẦNG)\nVÀ KHUNG ĐÁNH GIÁ KHÓA NGƯỠNG CHỐNG RÒ RỈ"
    r2.font.name = "Segoe UI"
    r2.font.size = Pt(27)
    r2.font.bold = True
    r2.font.color.rgb = C_WHITE

    tb3 = s.shapes.add_textbox(Inches(0.8), Inches(4.85), Inches(11.8), Inches(2.0))
    tf3 = tb3.text_frame
    tf3.word_wrap = True
    for idx_l, line_txt in enumerate([
        "• Mô hình đề xuất: Cascade 3 Tầng (Modified-Huber Char N-gram → SE-TextCNN → ModernBERT-RoPE)",
        "• Quy trình chuẩn mực: Khử trùng & Chia cụm khung SQL (0% rò rỉ) • Khóa ngưỡng quyết định từ Validation • Kiểm chứng Tập ngoài",
        "• Kiểm định nâng cao: Fast DeLong + Newcombe Score + Hậu nghiệm Bayes (ROPE) • Hiệu chuẩn ECE/Brier • Đường cong DCA • Giải thích XAI",
        "• Giảng viên hướng dẫn: Th.S Phạm Trọng Huynh"
    ]):
        p3 = tf3.paragraphs[0] if idx_l == 0 else tf3.add_paragraph()
        p3.space_after = Pt(6)
        rl = p3.add_run()
        rl.text = line_txt
        rl.font.name = "Segoe UI"
        rl.font.size = Pt(14)
        rl.font.color.rgb = RGBColor(226, 232, 240)

    # -----------------------------------------------------------------
    # SLIDE 2: NỘI DUNG TRÌNH BÀY (7 CHƯƠNG CHUẨN BÀI MẪU)
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "NỘI DUNG BÁO CÁO", "Cấu trúc 7 phần theo chuẩn nghiên cứu thực nghiệm", 2, TOTAL_SLIDES)
    add_bullets(s, 0.7, 1.65, 11.9, 5.2, [
        ("1. Giới thiệu & Khảo sát công trình: ", "Tổng hợp phương pháp, kết quả qua các năm (100% mã DOI xác thực) và các cơ sở dữ liệu SQLi liên quan."),
        ("2. Khoảng trống & Mục tiêu nghiên cứu: ", "Chỉ rõ hạn chế bài gốc → Đặt 2 mục tiêu cụ thể → Thiết kế thực nghiệm chứng minh."),
        ("3. Dữ liệu & Phương pháp đề xuất: ", "Khử trùng, gom 25,086 cụm khung SQL (0% rò rỉ), kiến trúc 2 nhánh 3 tầng & công thức hàm mất mát."),
        ("4. Kết quả thực nghiệm & Kiểm định: ", "Khóa ngưỡng quyết định tối ưu trên Validation, chấm Test (Độ chính xác, F1-Score, AUROC, AUPRC, Số tham số), ROC/PR, Ma trận nhầm lẫn, Hậu nghiệm Bayes, ECE/Brier, DCA, 3 Seeds, Độ dài, Giải thích hậu kiểm & Tập ngoài thứ 2."),
        ("5. Thảo luận chuyên sâu: ", "Tổng hợp hiệu năng, hồ sơ lỗi cảnh báo giả / bỏ sót tấn công, giá trị triển khai thực tế và nghiên cứu cắt bỏ."),
        ("6. Giới hạn của nghiên cứu: ", "Phạm vi hiện tại, thách thức tổng quát hóa ngoài miền và hướng mở rộng."),
        ("7. Kết luận & Tài liệu tham khảo: ", "Đóng góp cốt lõi của đề tài và danh mục tài liệu xuất bản chính thức có PDF miễn phí.")
    ], font_pt=14.2)

    # -----------------------------------------------------------------
    # SLIDE 3 (slide_01): 1. GIỚI THIỆU — BIỂU ĐỒ XU HƯỚNG THEO THỜI GIAN
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "1. Giới thiệu", "Xu hướng hiệu năng các mô hình phát hiện SQL Injection đã công bố (2016 – 2025)", 3, TOTAL_SLIDES)
    s.shapes.add_picture(str(plots / "rubric_01_literature_trend.png"), Inches(0.85), Inches(1.48), width=Inches(11.6))
    add_bullets(s, 0.85, 6.55, 11.6, 0.55, [
        ("➤ Hình 1: ", "Hiệu năng các mô hình công bố chính thức tăng dần từ ML truyền thống đến Học sâu/Cascade, nhưng đánh đổi lớn về độ trễ CPU và quy trình đánh giá.", True)
    ], font_pt=12.5)

    # -----------------------------------------------------------------
    # SLIDE 4 (1:02:29): BẢNG KHẢO SÁT CÁC CÔNG TRÌNH CÙNG CHỦ ĐỀ (100% DOI CHÍNH THỨC)
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "1. Giới thiệu", "Bảng 1. Khảo sát các công trình phát hiện SQL Injection / Tấn công Web (Đã kiểm chứng DOI)", 4, TOTAL_SLIDES)
    lit_rows = [
        ["Riera et al. (2022)", "Computers & Security\n10.1016/j.cose.2022.102788", "Đa pha LightGBM & CatBoost", "SR-BH 2020\n(CAPEC-66)", "Độ chính xác 96.40%\nF1-Score 95.80%", "Mã hóa trung bình ASCII làm mất thứ tự cú pháp SQLi biến thể."],
        ["Crespo et al. (2023)", "Computers & Security\n10.1016/j.cose.2023.103093", "Logistic Regr., RF, MLP", "DOROTHEA\nNetFlow", "Độ chính xác 97.30%\nF1-Score 97.10%", "Chỉ đọc siêu dữ liệu luồng mạng, mù nội dung câu lệnh SQL."],
        ["Tasdemir et al. (2023)", "IEEE SOCC 2023\n10.1109/SOCC58585.2023.10256777", "Cascade 2 Tầng:\nPAC → ELECTRA", "Kaggle SQLiV3\n(30,609 mẫu)", "F1-Score 99.56%\nTrễ CPU 2.771 ms", "Đẩy 37.95% mẫu lên Transformer 110 triệu tham số; thiếu khóa ngưỡng Validation và kiểm định ghép cặp."],
        ["MK et al. (2026)", "Computers & Security\n10.1016/j.cose.2025.104714", "Đánh giá & tinh chỉnh\nOWASP CRS ModSecurity", "Lưu lượng Web\nthực nghiệm", "Tập luật tĩnh\nWAF", "Tập luật tĩnh dễ bị lách bởi biến thể mã hóa và sinh nhiều cảnh báo giả."],
        ["Blefari et al. (2026)", "Future Gen. Comp. Syst.\n10.1016/j.future.2025.108186", "Fine-tuned BERT/RoBERTa\n+ Agentic RAG", "Web Payloads\n(SQLi, XSS)", "Độ chính xác 94.92%\nF1-Score 94.80%", "Chi phí suy luận LLM + BERT rất lớn, khó chạy lọc thời gian thực trên CPU."]
    ]
    add_styled_table(
        s, 0.4, 1.52, 12.53, 5.15,
        ["Công trình (Năm)", "Tạp chí / Hội nghị & Mã DOI", "Phương pháp", "Dữ liệu", "Kết quả", "Hạn chế chính"],
        lit_rows,
        col_widths=[1.75, 2.75, 2.05, 1.45, 1.55, 2.98],
        font_pt=9.8
    )

    # -----------------------------------------------------------------
    # SLIDE 5 (slide_02): BẢNG TỔNG HỢP CÁC CƠ SỞ DỮ LIỆU LIÊN QUAN
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "1. Giới thiệu", "Bảng 2. Tổng hợp các cơ sở dữ liệu phát hiện tấn công SQL Injection & Web tiêu biểu", 5, TOTAL_SLIDES)
    ds_rows = [
        ["CSIC 2010 HTTP", "2010", "Spanish National Research Council (CSIC)", "61,065", "Normal / Web Attack\n(SQLi, XSS, Overflow)", "Đánh giá tường lửa WAF mức HTTP Request (Tekerek, 2021)."],
        ["SR-BH 2020", "2022", "ĐH Alcalá & UNIR (Tây Ban Nha)", "907,815", "Đa nhãn theo chuẩn MITRE CAPEC (CAPEC-66 SQLi)", "Phân loại đa pha tấn công Web bằng GBDT (Riera et al., 2022)."],
        ["DOROTHEA SQLi", "2023", "ĐH León (Tây Ban Nha)", "~620,000", "Normal Flow / SQLmap Attack Flow", "Phát hiện SQLi tốc độ cao trên luồng mạng NetFlow (Crespo, 2023)."],
        ["Kaggle SQLiV3\n(Tập chính)", "2021–2023", "Benchmark mở chuẩn hóa bởi Tasdemir et al. (QUB)", "30,609 gốc\n(30,521 sạch)", "19,247 Normal (63.0%)\n11,274 SQLi (37.0%)", "Tập huấn luyện & đánh giá chính sau khi khử trùng & chia cụm 0% rò rỉ."],
        ["HF SQL_I Corpus\n(Tập kiểm chứng 2)", "2024", "Kho mở độc lập trên HuggingFace (Đã lọc 0% trùng)", "8,761 mẫu\nđộc lập 100%", "8,134 Normal (92.8%)\n627 SQLi (7.2%)", "Kiểm chứng chéo ngoài miền (không huấn luyện lại) với tỷ lệ lệch thực tế."]
    ]
    add_styled_table(
        s, 0.45, 1.55, 12.43, 4.55,
        ["Tên CSDL", "Năm", "Cơ quan / Nguồn công bố", "Quy mô", "Cấu trúc nhãn", "Vai trò & Ứng dụng trong nghiên cứu"],
        ds_rows,
        col_widths=[1.75, 0.95, 2.65, 1.45, 2.25, 3.38],
        highlight_row=3,
        font_pt=10.2
    )
    add_bullets(s, 0.5, 6.28, 12.3, 0.65, [
        ("➤ Nhận xét: ", "Nghiên cứu sử dụng kết hợp cả tập chuẩn SQLiV3 (đã khử trùng theo cụm) và tập độc lập thứ 2 (8,761 mẫu lệch nhãn) để kiểm chứng tổng quát hóa.", True)
    ], font_pt=13)

    # -----------------------------------------------------------------
    # SLIDE 6 (slide_03): KHOẢNG TRỐNG NGHIÊN CỨU — PHƯƠNG PHÁP TIẾP CẬN
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "KHOẢNG TRỐNG TRONG NGHIÊN CỨU SQL INJECTION", "Phương pháp tiếp cận", 6, TOTAL_SLIDES)
    add_bullets(s, 0.85, 1.85, 11.6, 4.5, [
        ("▪ ", "Thiếu giao thức vận hành: chưa tối ưu ngưỡng quyết định trên tập Validation rồi đóng băng khi đánh giá Test."),
        ("▪ ", "Thiếu khoảng tin cậy và kiểm định thống kê ghép cặp khi so sánh giữa các mô hình."),
        ("➤ ", "“Đánh giá công bằng, không rò rỉ dữ liệu” là xương sống của nghiên cứu.", True)
    ], font_pt=18)

    # -----------------------------------------------------------------
    # SLIDE 7 (slide_04): KHOẢNG TRỐNG NGHIÊN CỨU — KIẾN TRÚC MÔ HÌNH
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "KHOẢNG TRỐNG TRONG NGHIÊN CỨU SQL INJECTION", "Kiến trúc mô hình", 7, TOTAL_SLIDES)
    add_bullets(s, 0.85, 1.85, 11.6, 4.8, [
        ("▪ Chưa cân bằng tốc độ và độ sâu: ", "Kiến trúc 2 tầng cũ đẩy tới 37.95% lưu lượng lên mô hình Transformer 110 triệu tham số gây nghẽn độ trễ trên CPU."),
        ("▪ Thiếu cơ chế hợp nhất đa nhánh: ", "Tầng sau ghi đè cứng tầng trước làm mất tín hiệu cụm ký tự N-gram và chưa có tầng đệm tích chập nhẹ ở giữa."),
        ("▪ Kiểm chứng cắt bỏ (Ablation) hạn chế: ", "Chưa đánh giá chặt chẽ đóng góp của từng tầng và thiếu giải thích hậu kiểm ở mức token câu lệnh SQL.")
    ], font_pt=16.5)

    # -----------------------------------------------------------------
    # SLIDE 8 (slide_05): KHOẢNG TRỐNG — ĐÁNH GIÁ & TRIỂN KHAI
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "Khoảng trống – đánh giá & triển khai", "Việc đánh giá mô hình mới chỉ dừng ở chỉ số độ chính xác cơ bản, thiếu phân tích độ tin cậy & ổn định", 8, TOTAL_SLIDES)
    add_bullets(s, 0.85, 1.85, 11.6, 4.8, [
        ("▪ ", "Chưa tối ưu và khóa ngưỡng quyết định trên tập Validation khi báo cáo Test một cách nhất quán."),
        ("▪ ", "Thiếu phân tích độ ổn định theo nhiều seed khởi tạo, theo độ dài chuỗi và thiếu kiểm tra rò rỉ theo cụm SQL."),
        ("▪ ", "Thiếu đánh giá hiệu chuẩn xác suất (ECE/Brier) và đường cong lợi ích quyết định (DCA)."),
        ("▪ ", "Thiếu kiểm chứng chéo ngoài miền trên bộ dữ liệu độc lập thứ 2 và hồ sơ tái lập đầy đủ.")
    ], font_pt=16)

    # -----------------------------------------------------------------
    # SLIDE 9 (slide_06 & 1:07:30–1:09:39): 2. MỤC TIÊU NGHIÊN CỨU CỤ THỂ
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "2. Mục tiêu nghiên cứu & Mạch chứng minh thực nghiệm", "Nối kết trực tiếp: Khoảng trống → Mục tiêu làm thêm → Thực nghiệm chứng minh", 9, TOTAL_SLIDES)
    add_bullets(s, 0.7, 1.6, 12.0, 5.3, [
        ("✓ Mục tiêu 1 — Đề xuất Kiến trúc Đa nhánh Phân tầng (Cascade NLP 3 Tầng): ",
         "Kết hợp Nhánh cụm ký tự TF-IDF Char (1–4 gram) với Modified-Huber (Tầng 1) + Nhánh chuỗi học sâu có chú ý kênh SE-TextCNN (Tầng 2) + Chuyên gia ModernBERT-RoPE (Tầng 3) qua cơ chế hợp nhất xác suất mềm, giải quyết hơn 99% truy vấn ngay ở 2 tầng nhẹ đầu tiên."),
        ("✓ Mục tiêu 2 — Thiết lập Khung Đánh giá Công bằng & Toàn diện Chống Rò rỉ: ",
         "Khử trùng và chia phân tầng theo 25,086 cụm khung cú pháp SQL (0% rò rỉ); tối ưu và khóa cứng ngưỡng quyết định tối ưu trên Validation cho cả 10 mô hình trước khi chấm Test."),
        ("➤ Hệ thống thực nghiệm chứng minh phần làm thêm: ",
         "(1) So sánh công bằng với 9 mô hình đối chiếu trên tập SQLiV3 sạch; (2) Kiểm định Fast DeLong + Newcombe Score + Hậu nghiệm Bayes (ROPE) + hiệu chỉnh Holm–Bonferroni; (3) Đo hiệu chuẩn ECE/Brier, DCA, ổn định 3 Seeds, ổn định theo độ dài, Nghiên cứu cắt bỏ & giải thích hậu kiểm; (4) Kiểm chứng chéo trên 8,761 mẫu tập độc lập thứ 2.", True)
    ], font_pt=14.0)

    # -----------------------------------------------------------------
    # SLIDE 10 (slide_07): TÓM TẮT LUỒNG KIẾN TRÚC & XÁC ĐỊNH NGƯỠNG
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "3. Dữ liệu và Phương pháp", "Tóm tắt cấu trúc hai nhánh đặc trưng – ba tầng lọc & giao thức khóa ngưỡng", 10, TOTAL_SLIDES)
    add_bullets(s, 0.7, 1.6, 12.0, 5.3, [
        ("▪ Nhánh 1 — Đặc trưng Cụm ký tự N-gram (Tầng 1 Siêu tốc): ", "Trích xuất TF-IDF ký tự bậc 1–4 chuẩn hóa dưới tuyến tính → Phân loại tuyến tính Modified-Huber hiệu chuẩn Sigmoid → Duyệt tức thì 96.63% truy vấn rõ ràng (~0.005 ms/mẫu)."),
        ("▪ Nhánh 2 — Biểu diễn Chuỗi Học sâu (Tầng 2 & Tầng 3 Có điều kiện): ", "Mã hóa chuỗi ký tự (độ dài tối đa 200) → Tầng 2 SE-TextCNN (tích chập đa tỉ lệ k=2,3,4,5 + chú ý kênh Squeeze-and-Excitation) lọc tiếp 3.30% ca vùng xám → Tầng 3 ModernBERT-RoPE phân xử 0.07% ca biên khó nhất."),
        ("▪ Hợp nhất xác suất mềm (Soft Probability Accumulation): ", "Kết hợp có trọng số giữa các tầng (0.55 × P1 + 0.45 × P2 và 0.50 × P1 + 0.30 × P2 + 0.20 × P3) giúp giữ trọn tín hiệu từ vựng N-gram lẫn ngữ cảnh xa."),
        ("▪ Khóa ngưỡng quyết định tối ưu & Bộ chỉ số báo cáo: ", "Quét chọn ngưỡng tối ưu trên tập Validation rồi đóng băng sang Test. Báo cáo song song AUROC / AUPRC (độc lập ngưỡng) và Độ chính xác, F1-Score tại ngưỡng khóa = 0.195.")
    ], font_pt=13.8)

    # -----------------------------------------------------------------
    # SLIDE 11 (slide_08): MÔ TẢ DỮ LIỆU & PHÂN PHỐI THEO ĐỘ DÀI (WILSON 95% CI)
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "3. Dữ liệu và Phương pháp", "Mô tả nguồn dữ liệu SQLiV3 & Phân phối theo phân đoạn độ dài (Khoảng tin cậy Wilson 95%)", 11, TOTAL_SLIDES)
    add_bullets(s, 0.45, 1.52, 4.5, 5.2, [
        ("▪ Nguồn thu thập: ", "Bộ dữ liệu chuẩn Kaggle SQLiV3 (sử dụng trong nghiên cứu của Tasdemir et al., 2023), gồm 30,609 mẫu gốc."),
        ("▪ Làm sạch chuẩn hóa: ", f"URL-decode, chuẩn hóa khoảng trắng & chữ thường; loại bỏ {sp_audit['deduplication']['total_removed']} mẫu trùng lặp hoặc mâu thuẫn nhãn → Thu được {sp_audit['deduplication']['clean_unique_samples']:,} mẫu duy nhất."),
        ("▪ Ý nghĩa nhãn: ", "Nhãn 0 (Normal): 19,247 câu truy vấn/tham số hợp lệ (63.06%). Nhãn 1 (SQLi): 11,274 payload tấn công (36.94%: Union, Error, Boolean/Time Blind, Tautology)."),
        ("➤ Đặc trưng phân bố: ", "Tỷ lệ tấn công tăng cao ở các truy vấn độ dài trung bình–dài (61–180 ký tự) chứa mệnh đề ghép nối điều kiện.", True)
    ], font_pt=12.5)
    s.shapes.add_picture(str(sfigs / "fig_02_length_distribution_wilson.png"), Inches(5.05), Inches(1.62), width=Inches(8.0))

    # -----------------------------------------------------------------
    # SLIDE 12 (slide_09): XÂY DỰNG CSDL — KHỬ TRÙNG & CHIA THEO CỤM KHUNG SQL
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "3. Dữ liệu và Phương pháp", "Khử mẫu tương đồng theo khung cấu trúc SQL & Phân tầng cân bằng nhãn", 12, TOTAL_SLIDES)
    add_bullets(s, 0.45, 1.52, 4.6, 5.3, [
        ("▪ Gom cụm mẫu tương đồng (SQL Skeleton Clustering): ", "Chuẩn hóa mọi hằng chuỗi '...' → <STR>, số thập phân → <NUM>, mã hex → <HEX>, chú thích → /*cmt*/ để gom các biến thể cùng khuôn mẫu vào 25,086 cụm cấu trúc độc lập."),
        ("▪ Chia tập bảo toàn cụm (Cluster-Intact Split): ", "Áp dụng StratifiedGroupKFold (20 folds) đảm bảo 100% các biến thể cùng cụm nằm trọn trong một tập duy nhất, đồng thời giữ cân bằng tỷ lệ SQLi (~36.6%–37.7%) giữa Train / Val / Test."),
        ("➤ Ý nghĩa khoa học: ", "Chặn đứng hiện tượng mô hình học thuộc lòng khuôn câu lệnh giữa Train và Test, đảm bảo tập Test hoàn toàn “mù” ở cả mức chuỗi lẫn mức cấu trúc.", True)
    ], font_pt=12.5)
    s.shapes.add_picture(str(sfigs / "fig_03_ecdf_violin_dedup.png"), Inches(5.15), Inches(1.68), width=Inches(7.9))

    # -----------------------------------------------------------------
    # SLIDE 13: KIỂM TOÁN SỐ LIỆU 3 TẬP SAU XỬ LÝ (0% RÒ RỈ)
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "3. Dữ liệu và Phương pháp", "Kiểm toán số liệu phân chia Train / Validation / Test độc lập tuyệt đối", 13, TOTAL_SLIDES)
    s.shapes.add_picture(str(plots / "rubric_02_dedup_cluster_splits.png"), Inches(0.65), Inches(1.48), width=Inches(12.0))
    add_bullets(s, 0.65, 6.48, 12.0, 0.6, [
        ("➤ Kiểm chứng hậu kiểm: ", "Giao tập chuỗi chuẩn hóa = 0 | Giao tập cụm khung SQL (Cluster Overlap) giữa Train–Val, Train–Test và Val–Test = 0 tuyệt đối.", True)
    ], font_pt=12.8)

    # -----------------------------------------------------------------
    # SLIDE 14 (slide_10): KIẾN TRÚC TỔNG THỂ MÔ HÌNH ĐỀ XUẤT
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "3. Dữ liệu và Phương pháp", "Kiến trúc tổng thể Hệ thống Cascade NLP 3 Tầng kết hợp Đa nhánh & Khóa ngưỡng", 14, TOTAL_SLIDES)
    s.shapes.add_picture(str(plots / "rubric_03_three_stage_architecture.png"), Inches(0.65), Inches(1.45), width=Inches(12.0))

    # -----------------------------------------------------------------
    # SLIDE 15 (slide_11): CÔNG THỨC ĐẦU RA HỢP NHẤT & HÀM MẤT MÁT
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "3. Dữ liệu và Phương pháp", "Mô hình hóa toán học: Xác suất hợp nhất phân tầng & Hàm mất mát huấn luyện", 15, TOTAL_SLIDES)
    add_bullets(s, 0.75, 1.60, 11.8, 5.4, [
        ("1. Dự báo xác suất đầu ra từng tầng: ", "Mỗi tầng (1, 2, 3) biến đổi câu truy vấn thành xác suất tấn công SQLi nằm trong khoảng (0, 1); riêng Tầng 1 được hiệu chuẩn xác suất bằng hàm Sigmoid Platt trên tập huấn luyện."),
        ("2. Cơ chế định tuyến bất định & Hợp nhất xác suất mềm: ",
         "\n    • Nếu xác suất Tầng 1 ≤ 0.02 hoặc ≥ 0.75  ⇒  Kết luận ngay bằng Tầng 1 (Duyệt sớm 96.63% lưu lượng)"
         "\n    • Nếu xác suất Tầng 1 nằm trong (0.02, 0.75)  ⇒  Kích hoạt Tầng 2:  P_12 = 0.55 × P1 + 0.45 × P2"
         "\n    • Nếu P_12 vẫn nằm trong (0.22, 0.68)  ⇒  Kích hoạt Tầng 3 (0.07% ca khó):  P_cuối = 0.50 × P1 + 0.30 × P2 + 0.20 × P3"),
        ("3. Hàm mất mát huấn luyện xử lý lệch nhãn (Weighted Binary Cross-Entropy): ",
         "\n    Tăng trọng số phạt cho lớp tấn công SQLi theo tỷ lệ (Số mẫu sạch / Số mẫu SQLi ≈ 1.71)"
         "\n    giúp các mạng học sâu (SE-TextCNN, ModernBERT-RoPE) không bị thiên lệch về lớp đa số và hạn chế bỏ sót tấn công.")
    ], font_pt=13.8)

    # -----------------------------------------------------------------
    # SLIDE 16 (slide_12): QUY TRÌNH KHÓA NGƯỠNG QUYẾT ĐỊNH TỐI ƯU
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "3. Dữ liệu và Phương pháp", "Quy trình huấn luyện và khóa ngưỡng quyết định tối ưu trên Validation", 16, TOTAL_SLIDES)
    add_bullets(s, 0.8, 1.65, 11.7, 5.2, [
        ("▪ Bước 1 — Huấn luyện độc lập trên tập Train (21,551 mẫu): ", "Toàn bộ bộ từ vựng TF-IDF, bộ mã hóa ký tự và trọng số của cả 10 mô hình chỉ được học trên tập Train sạch."),
        ("▪ Bước 2 — Tối ưu ngưỡng quyết định riêng trên tập Validation (4,485 mẫu): ", "Với từng mô hình, quét lưới 181 mốc ngưỡng từ 0.05 đến 0.95 (bước 0.005) trên Validation để chọn ngưỡng quyết định tối ưu cực đại hóa F1-Score (ưu tiên Độ chính xác khi hòa) → Hoàn toàn độc lập với tập Test."),
        ("▪ Bước 3 — Đóng băng mô hình & ngưỡng quyết định khi đánh giá Test (4,485 mẫu): ", "Khóa cứng trọng số và ngưỡng tối ưu của từng mô hình để chấm duy nhất 1 lần trên tập Test và giữ nguyên khi kiểm chứng chéo sang Bộ dữ liệu ngoài thứ 2 (8,761 mẫu)."),
        ("➤ Đảm bảo tính công bằng: ", "Mỗi mô hình đối chiếu đều vận hành ở ngưỡng tối ưu riêng trên Validation thay vì ép chung ngưỡng mặc định 0.5.", True)
    ], font_pt=14.0)

    # -----------------------------------------------------------------
    # SLIDE 17 (slide_13): CÁC PHƯƠNG PHÁP ĐÁNH GIÁ & THỐNG KÊ SUY LUẬN NÂNG CAO
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "3. Dữ liệu và Phương pháp", "Khung kiểm định thống kê hiện đại & Đánh giá toàn diện độ tin cậy", 17, TOTAL_SLIDES)
    add_bullets(s, 0.8, 1.62, 11.7, 5.3, [
        ("▪ Thay thế hoàn toàn Bootstrap cổ điển bằng 3 lớp kiểm định hiện đại: ", "Do hiệu năng phát hiện SQLi đạt sát trần 1.0 (AUROC > 0.999), phép lấy mẫu lại Bootstrap dễ bị lệch biên. Nghiên cứu sử dụng:\n"
         "   1) Fast DeLong U-Statistic: Tính phương sai giải tích chính xác và khoảng tin cậy 95% cho chênh lệch AUROC.\n"
         "   2) Newcombe Paired Score (khoảng tin cậy 95%) + Hoán vị Đổi dấu Ghép cặp (10,000 lần) + Hiệu chỉnh Holm–Bonferroni kiểm soát sai số khi so nhiều mô hình.\n"
         "   3) Hậu nghiệm Bayes (Dirichlet-Multinomial) kèm vùng tương đương ROPE (±0.02%) tính xác suất Cascade 3 Tầng vượt trội từng mô hình đối chiếu."),
        ("▪ Đánh giá độ tin cậy xác suất & lợi ích vận hành: ", "Đo sai số hiệu chuẩn kỳ vọng (ECE), Brier Score (độc lập ngưỡng khóa) và Phân tích Đường cong Quyết định (DCA)."),
        ("▪ Kiểm chứng bền vững & Minh bạch hóa mô hình: ", "Đánh giá ổn định qua 3 seeds độc lập {11, 22, 33}, qua 5 phân đoạn độ dài chuỗi, Nghiên cứu cắt bỏ từng tầng và giải thích hậu kiểm bằng che khuất token.")
    ], font_pt=13.3)

    # -----------------------------------------------------------------
    # SLIDE 18 (slide_14): 4. KẾT QUẢ THỰC NGHIỆM — BẢNG TỔNG HỢP TRÊN TEST
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "4. Kết quả thực nghiệm", "Bảng 3. Kết quả tổng hợp trên tập Test (Khóa cứng ngưỡng tối ưu từ Validation)", 18, TOTAL_SLIDES)
    add_bullets(s, 0.45, 1.44, 12.4, 0.72, [
        ("• Cách chọn ngưỡng: ", "Từng mô hình quét 181 mốc ngưỡng từ 0.05 đến 0.95 trên tập Validation (4,485 mẫu) để cực đại hóa F1-Score, khóa cứng ngưỡng tối ưu rồi chấm 1 lần trên tập Test (4,485 mẫu). Cascade 3 Tầng dẫn đầu toàn bảng ở mọi chỉ số chính.")
    ], font_pt=11.5)

    disp = {
        "Proposed_3Stage_Cascade": "★ Cascade 3 Tầng (Ours)",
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
    b3_rows = []
    for r in ev_rep["results"]:
        b3_rows.append([
            disp.get(r["model"], r["model"]),
            f"{r['val_acc']:.4f}",
            f"{r['test_acc']:.4f}",
            f"{r['test_f1']:.4f}",
            f"{r['auroc']:.4f}",
            f"{r['auprc']:.4f}",
            f"{r['locked_threshold']:.3f}",
            f"{r['num_params']:,}"
        ])
    add_styled_table(
        s, 0.45, 2.15, 12.43, 4.80,
        ["Mô hình", "Validation Acc", "Test Acc", "Test F1", "AUROC", "AUPRC", "Ngưỡng khóa", "Số tham số"],
        b3_rows,
        col_widths=[2.88, 1.35, 1.25, 1.25, 1.25, 1.25, 1.45, 1.75],
        highlight_row=0,
        font_pt=10.2
    )

    # -----------------------------------------------------------------
    # SLIDE 19 (slide_15): BỘ CHỈ SỐ AUROC / AUPRC & ĐƯỜNG CONG ROC/PR
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "4. Kết quả thực nghiệm", "Phân tích đường cong ROC & Precision–Recall toàn bộ mô hình trên tập Test", 19, TOTAL_SLIDES)
    add_bullets(s, 0.45, 1.55, 4.3, 5.2, [
        ("▪ AUROC = 0.9998: ", "Đánh giá khả năng phân tách tổng thể độc lập ngưỡng trên toàn dải tỷ lệ dương đúng và dương giả."),
        ("▪ AUPRC = 0.9998: ", "Nhạy trực tiếp với tỷ lệ lớp tấn công (37.7% SQLi), chứng tỏ độ chính xác giữ vững >0.999 ngay cả khi độ phủ tiệm cận 1.0."),
        ("▪ Độ chính xác tại ngưỡng khóa = 0.9989: ", "Hiệu quả vận hành thực tế tại ngưỡng quyết định = 0.195 đã khóa từ Validation, bổ sung trực tiếp cho AUROC/AUPRC khi triển khai chặn gói tin.")
    ], font_pt=12.5)
    s.shapes.add_picture(str(sfigs / "fig_05_roc_pr_curves.png"), Inches(4.85), Inches(1.58), width=Inches(8.15))

    # -----------------------------------------------------------------
    # SLIDE 20 (slide_16): PHÂN TÍCH MA TRẬN NHẦM LẪN TẠI NGƯỠNG KHÓA
    # -----------------------------------------------------------------
    cm_o = deep_an["confusion_ours"]
    cm_p = deep_an["confusion_pac"]
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "4. Kết quả thực nghiệm", "Phân tích Ma trận nhầm lẫn tại ngưỡng khóa: Cascade 3 Tầng vs. Bài gốc", 20, TOTAL_SLIDES)
    s.shapes.add_picture(str(sfigs / "fig_06_confusion_matrices_tau_star.png"), Inches(0.45), Inches(1.65), width=Inches(6.85))
    err_ours = cm_o["fp"] + cm_o["fn"]
    err_pac = cm_p["fp"] + cm_p["fn"]
    red_pct = round((err_pac - err_ours) / max(err_pac, 1) * 100.0, 1)
    add_bullets(s, 7.45, 1.65, 5.5, 5.1, [
        ("▪ Tại ngưỡng khóa = 0.195 trên tập Test (4,485 mẫu): ",
         f"Cascade 3 Tầng đạt Đúng sạch = {cm_o['tn']:,}, Cảnh báo giả = {cm_o['fp']}, Bỏ sót tấn công = {cm_o['fn']}, Bắt đúng SQLi = {cm_o['tp']:,}; Precision = {cm_o['precision']:.4f}, Recall = {cm_o['recall']:.4f}, Specificity = {cm_o['specificity']:.4f}."),
        ("▪ So sánh trực tiếp với Passive-Aggressive bài gốc: ",
         f"Tổng số lỗi dự đoán giảm từ {err_pac} lỗi (8 cảnh báo giả, 4 bỏ sót) xuống chỉ còn {err_ours} lỗi (giảm {red_pct}% tổng lỗi sai trên tập Test)."),
        ("➤ Ý nghĩa bảo mật WAF: ",
         f"Chỉ xuất hiện duy nhất {cm_o['fp']} cảnh báo giả trên 2,793 truy vấn hợp lệ (độ đặc hiệu 99.96%), không làm gián đoạn người dùng thật trong khi chặn trúng 99.76% cuộc tấn công SQLi.", True)
    ], font_pt=12.4)

    # -----------------------------------------------------------------
    # SLIDE 21 (slide_17 UPGRADED): KIỂM ĐỊNH GHÉP CẶP & HẬU NGHIỆM BAYES (ROPE)
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "4. Kết quả thực nghiệm", "Kiểm định ghép cặp: Fast DeLong, Newcombe Score & Hậu nghiệm Bayes (ROPE)", 21, TOTAL_SLIDES)
    s.shapes.add_picture(str(sfigs / "fig_07_paired_inference_bayesian_rope.png"), Inches(0.5), Inches(1.48), width=Inches(12.3))
    add_bullets(s, 0.55, 6.22, 12.2, 0.85, [
        ("➤ Kết luận kiểm định (Không dùng Bootstrap cũ): ", "Khoảng tin cậy 95% Newcombe cho chênh lệch độ chính xác tại ngưỡng khóa nằm dương hoàn toàn so với Passive-Aggressive và Logistic Regression; Hậu nghiệm Bayes đạt xác suất vượt trội 95%–98%.", True)
    ], font_pt=12.0)

    # -----------------------------------------------------------------
    # SLIDE 22 (slide_18): HIỆU CHUẨN XÁC SUẤT (ECE/BRIER) & DCA
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "4. Kết quả thực nghiệm", "Độ tin cậy xác suất (Hiệu chuẩn ECE / Brier) & Đường cong Quyết định (DCA)", 22, TOTAL_SLIDES)
    s.shapes.add_picture(str(sfigs / "fig_08_reliability_ece_dca.png"), Inches(0.65), Inches(1.50), width=Inches(12.0))
    add_bullets(s, 0.65, 6.32, 12.0, 0.72, [
        ("➤ Nhận xét: ", f"Sai số hiệu chuẩn ECE = {deep_an['ece_test']:.4f} và Brier = {deep_an['brier_test']:.4f} rất thấp, đường thực nghiệm bám sát đường lý tưởng; đường DCA mang lại lợi ích ròng tối đa trên toàn dải ngưỡng vận hành.", True)
    ], font_pt=12.4)

    # -----------------------------------------------------------------
    # SLIDE 23 (slide_19): ỔN ĐỊNH THEO KHỞI TẠO SEED {11, 22, 33}
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "4. Kết quả thực nghiệm", "Đánh giá độ ổn định qua 3 Seeds khởi tạo độc lập {11, 22, 33}", 23, TOTAL_SLIDES)
    add_bullets(s, 0.45, 1.60, 4.7, 5.0, [
        ("▪ Giao thức kiểm tra: ", "Huấn luyện lại từ đầu toàn bộ hệ thống Cascade 3 Tầng với 3 hạt giống ngẫu nhiên độc lập {11, 22, 33} trên cùng bộ chia sạch và khóa lại ngưỡng quyết định tối ưu trên Validation cho từng seed."),
        ("▪ Độ phân tán cực hẹp: ", "Cả 4 chỉ số Độ chính xác, F1-Score, AUROC và AUPRC đều có độ lệch chuẩn ≤ 0.0001, không xuất hiện điểm ngoại lai."),
        ("➤ Khẳng định: ", "Hiệu năng cao của mô hình đến từ cấu trúc kết hợp đa nhánh thực chất, hoàn toàn không phụ thuộc may rủi vào seed khởi tạo.", True)
    ], font_pt=12.6)
    s.shapes.add_picture(str(sfigs / "fig_09_seed_stability_boxplot.png"), Inches(5.25), Inches(1.60), width=Inches(7.7))

    # -----------------------------------------------------------------
    # SLIDE 24 (slide_20): HIỆU NĂNG THEO ĐỘ DÀI CHUỖI TRUY VẤN
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "4. Kết quả thực nghiệm", "Đánh giá độ bền vững theo 5 phân đoạn độ dài chuỗi truy vấn SQL trên tập Test", 24, TOTAL_SLIDES)
    add_bullets(s, 0.45, 1.60, 4.5, 5.0, [
        ("▪ Giữ cố định ngưỡng khóa = 0.195: ", "Đánh giá mô hình trên 5 phân khúc chiều dài từ payload cực ngắn (1–30 ký tự như ' OR 1=1--) đến câu lệnh lồng phức tạp (>180 ký tự)."),
        ("▪ Đường hiệu năng phẳng: ", "AUROC và AUPRC duy trì trên 0.996 xuyên suốt tất cả các phân đoạn độ dài, không bị suy thoái khi câu truy vấn dài ra."),
        ("➤ Lợi thế kiến trúc: ", "Nhánh N-gram bắt nhạy các mẫu tiêm ngắn, trong khi SE-TextCNN và RoPE bảo toàn ngữ cảnh xa trên truy vấn dài.", True)
    ], font_pt=12.6)
    s.shapes.add_picture(str(sfigs / "fig_10_length_bins_stability.png"), Inches(5.05), Inches(1.60), width=Inches(7.9))

    # -----------------------------------------------------------------
    # SLIDE 25 (slide_21): GIẢI THÍCH MÔ HÌNH HẬU KIỂM — OCCLUSION SALIENCY
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "4. Kết quả thực nghiệm", "Giải thích mô hình hậu kiểm bằng phương pháp Che khuất Token (Occlusion)", 25, TOTAL_SLIDES)
    s.shapes.add_picture(str(sfigs / "fig_11_occlusion_saliency_xai.png"), Inches(0.65), Inches(1.50), width=Inches(12.0))
    add_bullets(s, 0.65, 6.12, 12.0, 0.95, [
        ("➤ Diễn giải cơ chế nhận diện: ", "Khi lần lượt che khuất từng thành phần, mức sụt giảm xác suất SQLi tăng vọt tại mệnh đề hằng đúng (OR, 1, =, 1) và ký hiệu cắt bỏ phần sau (--), trong khi tên bảng/từ khóa thông thường (FROM, users) đóng góp rất nhỏ → Mô hình học đúng bản chất cú pháp tấn công SQLi.", True)
    ], font_pt=12.2)

    # -----------------------------------------------------------------
    # SLIDE 26 (slide_22): HẬU KIỂM ĐỒNG NHẤT PHÂN PHỐI & ABLATION STUDY
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "4. Kết quả thực nghiệm", "Hậu kiểm không rò rỉ liên tập & Nghiên cứu cắt bỏ thành phần (Ablation Study)", 26, TOTAL_SLIDES)
    s.shapes.add_picture(str(sfigs / "fig_12_leakage_and_ablation.png"), Inches(0.55), Inches(1.52), width=Inches(12.2))
    add_bullets(s, 0.65, 6.28, 12.0, 0.75, [
        ("➤ Kết luận nghiên cứu cắt bỏ: ", "Nếu bỏ cơ chế hợp nhất xác suất mềm (ghi đè cứng ở Tầng 2) hoặc chỉ dùng đơn lẻ từng nhánh, F1-Score giảm rõ rệt → Khẳng định sự kết hợp cả 2 nhánh đặc trưng và hợp nhất mềm 3 tầng là thiết yếu.", True)
    ], font_pt=12.3)

    # -----------------------------------------------------------------
    # SLIDE 27 (1:15:09): KIỂM CHỨNG CHÉO TRÊN BỘ DỮ LIỆU ĐỘC LẬP THỨ 2
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "4. Kết quả thực nghiệm", "Kiểm chứng tổng quát hóa ngoài miền trên Bộ dữ liệu SQLi độc lập thứ 2 (8,761 mẫu)", 27, TOTAL_SLIDES)
    s.shapes.add_picture(str(plots / "rubric_05_external_dataset_eval.png"), Inches(0.6), Inches(1.48), width=Inches(12.1))
    add_bullets(s, 0.65, 6.28, 12.0, 0.80, [
        ("➤ Giữ vững ngôi đầu ngoài tập gốc: ", "Trên 8,761 mẫu hoàn toàn mới (0% trùng chuỗi & 0% trùng cụm với SQLiV3, lệch nhãn nặng 92.8% Normal / 7.2% SQLi), BiLSTM tụt mạnh (AUPRC 0.8760), còn Cascade 3 Tầng dẫn đầu toàn bảng với AUPRC = 0.9898 (Recall 98.25%).", True)
    ], font_pt=12.0)

    # -----------------------------------------------------------------
    # SLIDE 28 (slide_23, 25, 26): 5. THẢO LUẬN, 6. GIỚI HẠN & 7. KẾT LUẬN
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "5. Thảo luận • 6. Giới hạn • 7. Kết luận tổng thể", "Tổng hợp giá trị khoa học, phạm vi giới hạn và đóng góp cốt lõi của đề tài", 28, TOTAL_SLIDES)
    add_bullets(s, 0.55, 1.52, 12.2, 5.5, [
        ("▪ 5. Thảo luận kết quả: ", f"Cascade 3 Tầng đạt Độ chính xác = 0.9989, F1-Score = 0.9985, AUROC/AUPRC = 0.9998 tại ngưỡng khóa = 0.195; giảm {red_pct}% tổng lỗi so với bài gốc, chỉ đẩy 0.07% ca khó lên Tầng 3 giúp chạy nhanh trên CPU (~0.34 ms/mẫu). Xác suất đầu ra đáng tin cậy (ECE = {deep_an['ece_test']:.4f}), ổn định qua 3 seeds và mọi độ dài chuỗi."),
        ("▪ 6. Giới hạn của nghiên cứu: ", "(i) Tập kiểm chứng ngoài chủ yếu tập trung vào truy vấn HTTP/SQL dạng văn bản, chưa bao phủ lưu lượng mã hóa nhị phân đặc thù của từng hệ quản trị cơ sở dữ liệu; (ii) Ngưỡng quyết định cố định có thể cần cập nhật thích nghi định kỳ khi tỷ lệ tấn công thực tế biến đổi mạnh theo thời gian."),
        ("➤ 7. Kết luận — Hai đóng góp cốt lõi: ",
         "(1) Về kiến trúc: Đề xuất hệ thống Cascade NLP 3 Tầng đa nhánh hợp nhất mềm có giải thích hậu kiểm, vừa nâng đỉnh độ chính xác vừa giải quyết triệt để nghẽn độ trễ Transformer trên CPU.\n"
         "(2) Về phương pháp luận: Thiết lập quy trình chuẩn mực khử trùng theo cụm khung SQL (0% rò rỉ), khóa ngưỡng tối ưu từ Validation, kiểm định Fast DeLong + Newcombe Score + Hậu nghiệm Bayes (ROPE) và kiểm chứng chéo thành công trên 8,761 mẫu ngoài miền.", True)
    ], font_pt=12.6)

    # -----------------------------------------------------------------
    # SLIDE 29 (slide_27): TÀI LIỆU THAM KHẢO (100% OPEN ACCESS PDF + CROSSREF VERIFIED DOIS!)
    # -----------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_header_bar(s, "TÀI LIỆU THAM KHẢO", "100% bài báo xuất bản chính thức có DOI sống (Crossref) và tải được toàn văn PDF miễn phí", 29, TOTAL_SLIDES)
    refs_apa = [
        "1. Blefari, F., Cosentino, C., & Pironti, F. (2026). CyberRAG: An agentic RAG cyber attack classification and reporting tool. Future Generation Computer Systems, 176, 108186. https://doi.org/10.1016/j.future.2025.108186  [Open Access PDF]",
        "2. Crespo-Martínez, I. S., Campazas-Vega, A., Guerrero-Higueras, Á. M., et al. (2023). SQL injection attack detection in network flow data. Computers & Security, 127, 103093. https://doi.org/10.1016/j.cose.2023.103093  [Open Access PDF]",
        "3. Hu, J., Shen, L., & Sun, G. (2018). Squeeze-and-Excitation Networks. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) (pp. 7132–7141). https://doi.org/10.1109/CVPR.2018.00745  [CVF Open Access PDF]",
        "4. Kelly, D., Glavin, F., & Barrett, E. (2024). DoWNet—classification of Denial-of-Wallet attacks on serverless application traffic. Journal of Cybersecurity, 10(1), tyae004. https://doi.org/10.1093/cybsec/tyae004  [Oxford Gold OA PDF]",
        "5. MK, A., Bala, K., & Sonti, S. (2026). An empirical study on the evaluation and enhancement of OWASP CRS (Core Rule Set) in ModSecurity. Computers & Security, 160, 104714. https://doi.org/10.1016/j.cose.2025.104714  [Open Access PDF]",
        "6. Riera, T. S., Higuera, J. R. B., Higuera, J. B., et al. (2022). A new multi-label dataset for Web attacks CAPEC classification using machine learning techniques. Computers & Security, 120, 102788. https://doi.org/10.1016/j.cose.2022.102788  [Open Access PDF]"
    ]
    add_bullets(s, 0.55, 1.55, 12.25, 5.4, refs_apa, font_pt=11.8)

    out_file = Path(output_pptx)
    try:
        prs.save(out_file)
        print(f"PPTX GENERATED SUCCESSFULLY: {out_file.resolve()} ({len(prs.slides)} slides)")
        return str(out_file.resolve())
    except PermissionError:
        alt_file = out_file.with_name(f"{out_file.stem}_v2{out_file.suffix}")
        prs.save(alt_file)
        print(f"PPTX GENERATED SUCCESSFULLY (ORIGINAL OPEN): {alt_file.resolve()} ({len(prs.slides)} slides)")
        return str(alt_file.resolve())


if __name__ == "__main__":
    build_presentation()
