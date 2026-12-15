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
C_HEADER_TBL = RGBColor(30, 58, 138)
C_ROW_ALT = RGBColor(239, 246, 255)
C_ROW_HL = RGBColor(220, 252, 231)
C_WHITE = RGBColor(255, 255, 255)


def add_header(slide, title: str, page_num: int, total: int):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_BLUE
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.45), Inches(0.22), Inches(12.2), Inches(0.65))
    tf = tb.text_frame
    tf.word_wrap = True
    r = tf.paragraphs[0].add_run()
    r.text = title
    r.font.name = "Segoe UI"
    r.font.size = Pt(22)
    r.font.bold = True
    r.font.color.rgb = C_RED

    ft = slide.shapes.add_textbox(Inches(11.6), Inches(7.10), Inches(1.4), Inches(0.28))
    pf = ft.text_frame.paragraphs[0]
    pf.alignment = PP_ALIGN.RIGHT
    rf = pf.add_run()
    rf.text = f"{page_num} / {total}"
    rf.font.name = "Segoe UI"
    rf.font.size = Pt(10)
    rf.font.color.rgb = C_MUTED


def add_short_bullets(slide, left, top, width, height, items, font_pt=15.5):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        if isinstance(item, tuple):
            lead, body = item[0], item[1]
            is_accent = item[2] if len(item) > 2 else False
            r1 = p.add_run()
            r1.text = lead
            r1.font.name = "Segoe UI"
            r1.font.size = Pt(font_pt)
            r1.font.bold = True
            r1.font.color.rgb = C_RED if is_accent else C_BLUE
            r2 = p.add_run()
            r2.text = body
            r2.font.name = "Segoe UI"
            r2.font.size = Pt(font_pt)
            r2.font.color.rgb = C_DARK
        else:
            r = p.add_run()
            r.text = str(item)
            r.font.name = "Segoe UI"
            r.font.size = Pt(font_pt)
            r.font.color.rgb = C_DARK


def add_table(slide, left, top, width, height, headers, rows, col_widths, highlight_row=None, font_pt=10.5):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    for idx, cw in enumerate(col_widths):
        tbl.columns[idx].width = Inches(cw)
    for c_idx, h in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_HEADER_TBL
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h
        r.font.name = "Segoe UI"
        r.font.size = Pt(font_pt)
        r.font.bold = True
        r.font.color.rgb = C_WHITE
    for r_idx, rvals in enumerate(rows):
        is_hl = (highlight_row is not None and r_idx == highlight_row)
        bg = C_ROW_HL if is_hl else (C_ROW_ALT if r_idx % 2 == 1 else C_WHITE)
        for c_idx, val in enumerate(rvals):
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


def add_pill_card(slide, left, top, width, height, title, bullets, hdr_rgb, bg_rgb):
    bg = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    bg.fill.solid()
    bg.fill.fore_color.rgb = bg_rgb
    bg.line.color.rgb = hdr_rgb
    bg.line.width = Pt(1.8)

    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.55))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = hdr_rgb
    hdr.line.fill.background()
    ph = hdr.text_frame.paragraphs[0]
    ph.alignment = PP_ALIGN.CENTER
    rh = ph.add_run()
    rh.text = title
    rh.font.name = "Segoe UI"
    rh.font.size = Pt(14)
    rh.font.bold = True
    rh.font.color.rgb = C_WHITE

    add_short_bullets(slide, left + 0.18, top + 0.70, width - 0.36, height - 0.85, bullets, font_pt=13.5)


def build_lowtext_deck(output_pptx: str = "BaoCao_CuoiKy_SQLi_ItChu_CoMau.pptx"):
    ap = Path("artifacts")
    plots = ap / "plots"
    sfigs = ap / "slide_figures"
    wshots = ap / "web_screenshots"
    pfigs = ap / "paper_figures"

    with open(ap / "rigorous_evaluation_report.json", encoding="utf-8") as f:
        ev_rep = json.load(f)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    TOTAL = 25

    # SLIDE 1: COVER
    s = prs.slides.add_slide(blank)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = C_NAVY
    bg.line.fill.background()

    tb = s.shapes.add_textbox(Inches(0.8), Inches(0.7), Inches(11.8), Inches(0.6))
    r = tb.text_frame.paragraphs[0].add_run()
    r.text = "TRƯỜNG ĐẠI HỌC TÀI NGUYÊN VÀ MÔI TRƯỜNG TP.HCM • AN TOÀN & BẢO MẬT HTTT"
    r.font.name = "Segoe UI"
    r.font.size = Pt(14)
    r.font.bold = True
    r.font.color.rgb = RGBColor(147, 197, 253)

    tb2 = s.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.8), Inches(2.5))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    r2 = tf2.paragraphs[0].add_run()
    r2.text = "PHÁT HIỆN TẤN CÔNG SQL INJECTION TỐC ĐỘ CAO\nBẰNG KIẾN TRÚC CASCADE NLP 3 TẦNG\nVÀ KHUNG ĐÁNH GIÁ KHÓA NGƯỠNG CHỐNG RÒ RỈ"
    r2.font.name = "Segoe UI"
    r2.font.size = Pt(28)
    r2.font.bold = True
    r2.font.color.rgb = C_WHITE

    tb3 = s.shapes.add_textbox(Inches(0.8), Inches(4.85), Inches(11.8), Inches(1.8))
    tf3 = tb3.text_frame
    tf3.word_wrap = True
    for i, ln in enumerate([
        "Sinh viên thực hiện: Đặng Dương Nguyên  •  MSSV: 1150080150  •  Lớp: 11_ĐH_CNPM2",
        "Giảng viên hướng dẫn: ThS. Phạm Trọng Huynh"
    ]):
        p = tf3.paragraphs[0] if i == 0 else tf3.add_paragraph()
        p.space_after = Pt(8)
        rl = p.add_run()
        rl.text = ln
        rl.font.name = "Segoe UI"
        rl.font.size = Pt(16)
        rl.font.color.rgb = RGBColor(226, 232, 240)

    # SLIDE 2: MỤC LỤC NGẮN GỌN
    s = prs.slides.add_slide(blank)
    add_header(s, "NỘI DUNG TRÌNH BÀY", 2, TOTAL)
    add_short_bullets(s, 0.9, 1.35, 11.5, 5.5, [
        ("1. Giới thiệu & Khảo sát: ", "Bài báo nền (IEEE SOCC 2023), xu hướng 2016–2025 & CSDL SQLi"),
        ("2. Khoảng trống & Mục tiêu: ", "Nghẽn CPU 2 tầng → Đề xuất Cascade 3 Tầng + Khung đánh giá sạch"),
        ("3. Dữ liệu & Kiến trúc 3 Tầng: ", "25,086 cụm SQL (0% rò rỉ), Sơ đồ đa nhánh & Khóa ngưỡng Validation"),
        ("4. Kết quả & Kiểm định: ", "10 Mô hình, ROC/PR, Ma trận lỗi, Bayes ROPE, ECE/DCA, XAI, Tập ngoài"),
        ("5. Minh chứng Web & Kết luận: ", "Giao diện đối chiếu trực quan, Giới hạn & Tài liệu tham khảo (DOI sống)")
    ], font_pt=17.5)

    # SLIDE 3: BÀI BÁO NỀN + ẢNH GỐC TỪ PDF TÁC GIẢ
    s = prs.slides.add_slide(blank)
    add_header(s, "1. Bài báo nền tảng: Tasdemir et al. (IEEE SOCC 2023)", 3, TOTAL)
    add_short_bullets(s, 0.5, 1.3, 4.7, 5.4, [
        ("• Kiến trúc gốc: ", "Cascade 2 Tầng (PAC → ELECTRA 110M)"),
        ("• Điểm mạnh: ", "Lọc nhanh câu sạch bằng Tầng 1"),
        ("• Điểm nghẽn: ", "Đẩy tới 37.95% mẫu lên ELECTRA nặng → trễ 2.77 ms trên CPU", True),
        ("• Hạn chế đánh giá: ", "Chia ngẫu nhiên, thiếu khóa ngưỡng Validation")
    ], font_pt=14.5)
    pfig = pfigs / "paper_fig1_cascade2_arch_1.png"
    if pfig.exists():
        s.shapes.add_picture(str(pfig), Inches(5.35), Inches(1.45), width=Inches(7.6))

    # SLIDE 4: XU HƯỚNG 2016–2025 (ẢNH TO)
    s = prs.slides.add_slide(blank)
    add_header(s, "1. Xu hướng hiệu năng các công trình SQLi (2016–2025)", 4, TOTAL)
    s.shapes.add_picture(str(plots / "rubric_01_literature_trend.png"), Inches(0.85), Inches(1.10), width=Inches(11.6))
    add_short_bullets(s, 0.85, 6.42, 11.6, 0.6, [
        ("➤ Nhận xét: ", "Hiệu năng vượt 99% nhưng đánh đổi lớn về độ trễ CPU và thiếu quy trình khóa ngưỡng.", True)
    ], font_pt=13.5)

    # SLIDE 5: BẢNG KHẢO SÁT GỌN (5 BÀI CHÍNH THỨC)
    s = prs.slides.add_slide(blank)
    add_header(s, "1. Tổng hợp công trình cùng chủ đề (100% DOI xác thực)", 5, TOTAL)
    add_table(s, 0.45, 1.20, 12.43, 5.4,
              ["Công trình", "Nguồn & DOI", "Phương pháp", "Kết quả", "Hạn chế chính"],
              [
                  ["Riera (2022)", "Computers & Security\n10.1016/j.cose.2022.102788", "LightGBM & CatBoost", "F1 95.80%", "Mất thứ tự cú pháp SQLi"],
                  ["Crespo (2023)", "Computers & Security\n10.1016/j.cose.2023.103093", "LogReg, RF, MLP", "F1 97.10%", "Mù nội dung câu SQL (chỉ NetFlow)"],
                  ["Tasdemir (2023)", "IEEE SOCC 2023\n10.1109/SOCC58585.2023.10256777", "Cascade 2 Tầng:\nPAC → ELECTRA", "F1 99.56%\n2.771 ms CPU", "Đẩy 37.95% lên Transformer 110M; thiếu khóa ngưỡng Val"],
                  ["MK (2026)", "Computers & Security\n10.1016/j.cose.2025.104714", "OWASP CRS ModSecurity", "Tập luật tĩnh", "Dễ bị lách mã hóa, nhiều cảnh báo giả"],
                  ["Blefari (2026)", "FGCS\n10.1016/j.future.2025.108186", "BERT + Agentic RAG", "F1 94.80%", "LLM cực nặng, không chạy WAF thời gian thực"]
              ],
              col_widths=[1.8, 3.0, 2.3, 1.7, 3.63], highlight_row=2, font_pt=10.5)

    # SLIDE 6: MẠCH NGHIÊN CỨU — KHOẢNG TRỐNG -> MỤC TIÊU -> CHỨNG MINH (HÌNH MÀU FULL!)
    s = prs.slides.add_slide(blank)
    add_header(s, "2. Khoảng trống nghiên cứu → Mục tiêu → Thực nghiệm chứng minh", 6, TOTAL)
    s.shapes.add_picture(str(plots / "gaps_to_objectives_color.png"), Inches(0.45), Inches(1.25), width=Inches(12.4))

    # SLIDE 7: KIẾN TRÚC TỔNG THỂ CASCADE 3 TẦNG (HÌNH MÀU RỰC RỠ FULL!)
    s = prs.slides.add_slide(blank)
    add_header(s, "3. Kiến trúc đề xuất: Cascade NLP 3 Tầng Đa nhánh (314K tham số)", 7, TOTAL)
    s.shapes.add_picture(str(plots / "architecture_color_pro.png"), Inches(0.35), Inches(1.05), width=Inches(12.6))

    # SLIDE 8: MÔ TẢ DỮ LIỆU & PHÂN PHỐI WILSON 95%
    s = prs.slides.add_slide(blank)
    add_header(s, "3. Dữ liệu SQLiV3 & Phân phối theo độ dài", 8, TOTAL)
    add_short_bullets(s, 0.45, 1.45, 4.3, 5.2, [
        ("• Nguồn: ", "Kaggle SQLiV3 (30,609 gốc)"),
        ("• Làm sạch: ", "Loại 88 mẫu trùng → 30,521 sạch"),
        ("• Tỷ lệ nhãn: ", "63.1% Normal / 36.9% SQLi"),
        ("• Đặc trưng: ", "SQLi tăng mạnh ở đoạn 61–180 ký tự", True)
    ], font_pt=14.5)
    s.shapes.add_picture(str(sfigs / "fig_02_length_distribution_wilson.png"), Inches(4.85), Inches(1.40), width=Inches(8.1))

    # SLIDE 9: GOM 25,086 CỤM KHUNG SQL & ECDF/VIOLIN
    s = prs.slides.add_slide(blank)
    add_header(s, "3. Gom 25,086 cụm khung SQL (0% rò rỉ)", 9, TOTAL)
    add_short_bullets(s, 0.45, 1.45, 4.3, 5.2, [
        ("• Chuẩn hóa khung: ", "'...'→<STR>, số→<NUM>, hex→<HEX>"),
        ("• Gom cụm: ", "25,086 cụm cấu trúc độc lập"),
        ("• Bảo toàn cụm: ", "StratifiedGroupKFold (0% rò rỉ)"),
        ("• ECDF/Violin: ", "Độ dài 2 lớp chồng lấn → phải học cú pháp", True)
    ], font_pt=14.5)
    s.shapes.add_picture(str(sfigs / "fig_03_ecdf_violin_dedup.png"), Inches(4.85), Inches(1.45), width=Inches(8.1))

    # SLIDE 10: KIỂM TOÁN 3 TẬP (ẢNH TO)
    s = prs.slides.add_slide(blank)
    add_header(s, "3. Kiểm toán chia 3 tập Train / Validation / Test", 10, TOTAL)
    s.shapes.add_picture(str(plots / "rubric_02_dedup_cluster_splits.png"), Inches(0.65), Inches(1.10), width=Inches(12.0))
    add_short_bullets(s, 0.65, 6.40, 12.0, 0.6, [
        ("➤ Hậu kiểm: ", "Trùng chuỗi = 0  |  Trùng cụm khung SQL giữa 3 tập = 0 tuyệt đối.", True)
    ], font_pt=14)

    # SLIDE 11: QUY TRÌNH KHÓA NGƯỠNG VALIDATION (HÌNH MÀU 4 BƯỚC FULL!)
    s = prs.slides.add_slide(blank)
    add_header(s, "3. Quy trình khóa ngưỡng quyết định trên Validation", 11, TOTAL)
    s.shapes.add_picture(str(plots / "pipeline_threshold_lock_color.png"), Inches(0.45), Inches(1.35), width=Inches(12.4))

    # SLIDE 12: KHUNG KIỂM ĐỊNH THỐNG KÊ HIỆN ĐẠI (HÌNH MÀU 3 CỘT FULL!)
    s = prs.slides.add_slide(blank)
    add_header(s, "3. Khung kiểm định thống kê hiện đại & Đánh giá độ tin cậy", 12, TOTAL)
    s.shapes.add_picture(str(plots / "eval_framework_color_3col.png"), Inches(0.45), Inches(1.12), width=Inches(12.4))

    # SLIDE 13: BẢNG 3 — KẾT QUẢ 10 MÔ HÌNH TRÊN TEST
    s = prs.slides.add_slide(blank)
    add_header(s, "4. Kết quả thực nghiệm — Bảng đối chứng 10 mô hình (Test)", 13, TOTAL)
    add_short_bullets(s, 0.45, 0.95, 12.4, 0.55, [
        ("• Khóa ngưỡng: ", "Quét 181 mốc [0.05–0.95] trên Validation (4,485 mẫu) cho từng mô hình → khóa cứng chấm Test.")
    ], font_pt=12.0)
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
    b3 = [[disp.get(r["model"], r["model"]), f"{r['val_acc']:.4f}", f"{r['test_acc']:.4f}", f"{r['test_f1']:.4f}",
           f"{r['auroc']:.4f}", f"{r['auprc']:.4f}", f"{r['locked_threshold']:.3f}", f"{r['num_params']:,}"]
          for r in ev_rep["results"]]
    add_table(s, 0.45, 1.55, 12.43, 5.25,
              ["Mô hình", "Val Acc", "Test Acc", "Test F1", "AUROC", "AUPRC", "Ngưỡng khóa", "Số tham số"],
              b3, col_widths=[3.1, 1.25, 1.25, 1.25, 1.25, 1.25, 1.45, 1.63], highlight_row=0, font_pt=10.2)

    # SLIDE 14: SO SÁNH TRỰC DIỆN 2 TẦNG TÁC GIẢ VS 3 TẦNG ĐỀ XUẤT (HÌNH TO!)
    s = prs.slides.add_slide(blank)
    add_header(s, "4. Đối chiếu trực tiếp: Bài gốc 2 Tầng vs. Đề xuất 3 Tầng (Cùng CPU)", 14, TOTAL)
    s.shapes.add_picture(str(sfigs / "fig_13_author2stage_vs_ours3stage.png"), Inches(0.55), Inches(1.10), width=Inches(12.2))
    add_short_bullets(s, 0.55, 6.40, 12.2, 0.6, [
        ("➤ Vượt trội toàn diện: ", "Nhanh hơn 22.32× trên cùng CPU (0.124 ms vs 2.771 ms) • Nhẹ hơn ~350× • F1 tăng lên 99.85%.", True)
    ], font_pt=13.5)

    # SLIDE 15: ĐƯỜNG CONG ROC & PR
    s = prs.slides.add_slide(blank)
    add_header(s, "4. Đường cong ROC & Precision–Recall (Tập Test)", 15, TOTAL)
    add_short_bullets(s, 0.45, 1.65, 3.9, 4.5, [
        ("• AUROC: ", "0.9998"),
        ("• AUPRC: ", "0.9998"),
        ("• Test Acc: ", "0.9989 (ngưỡng 0.195)"),
        ("➤ ", "Precision giữ >0.999 khi Recall tiến sát 1.0", True)
    ], font_pt=15.0)
    s.shapes.add_picture(str(sfigs / "fig_05_roc_pr_curves.png"), Inches(4.55), Inches(1.25), width=Inches(8.4))

    # SLIDE 16: MA TRẬN NHẦM LẪN
    s = prs.slides.add_slide(blank)
    add_header(s, "4. Ma trận nhầm lẫn tại ngưỡng khóa (Cascade 3 Tầng vs. Bài gốc)", 16, TOTAL)
    s.shapes.add_picture(str(sfigs / "fig_06_confusion_matrices_tau_star.png"), Inches(0.45), Inches(1.30), width=Inches(7.3))
    add_short_bullets(s, 7.95, 1.65, 5.0, 4.8, [
        ("• Cascade 3 Tầng: ", "Chỉ 5 lỗi (1 cảnh báo giả, 4 bỏ sót)"),
        ("• Bài gốc (PAC): ", "12 lỗi (8 cảnh báo giả, 4 bỏ sót)"),
        ("• Cải thiện: ", "Giảm 58.3% tổng lỗi sai", True),
        ("• Bảo mật WAF: ", "Độ đặc hiệu 99.96% — không chặn nhầm người dùng thật")
    ], font_pt=14.5)

    # SLIDE 17: KIỂM ĐỊNH GHÉP CẶP & HẬU NGHIỆM BAYES (ROPE)
    s = prs.slides.add_slide(blank)
    add_header(s, "4. Kiểm định thống kê hiện đại: DeLong, Newcombe & Bayes (ROPE)", 17, TOTAL)
    s.shapes.add_picture(str(sfigs / "fig_07_paired_inference_bayesian_rope.png"), Inches(0.45), Inches(1.15), width=Inches(12.4))
    add_short_bullets(s, 0.55, 6.28, 12.2, 0.7, [
        ("➤ Kết quả Bayes (ROPE ±0.02%): ", "Xác suất Cascade 3 Tầng vượt trội đạt 97% (vs Bài gốc), 98% (vs LogReg), 95% (vs MinGRU & RoPE).", True)
    ], font_pt=13.2)

    # SLIDE 18: HIỆU CHUẨN XÁC SUẤT (ECE/BRIER) & DCA
    s = prs.slides.add_slide(blank)
    add_header(s, "4. Độ tin cậy xác suất (ECE / Brier) & Đường cong Quyết định (DCA)", 18, TOTAL)
    s.shapes.add_picture(str(sfigs / "fig_08_reliability_ece_dca.png"), Inches(0.65), Inches(1.15), width=Inches(12.0))
    add_short_bullets(s, 0.65, 6.32, 12.0, 0.65, [
        ("➤ Tin cậy cao: ", "ECE = 0.0025, Brier = 0.0011 (bám khít đường lý tưởng) • DCA đạt Lợi ích ròng tối đa (~0.376).", True)
    ], font_pt=13.5)

    # SLIDE 19: ỔN ĐỊNH 3 SEEDS
    s = prs.slides.add_slide(blank)
    add_header(s, "4. Độ ổn định qua 3 hạt giống khởi tạo độc lập {11, 22, 33}", 19, TOTAL)
    add_short_bullets(s, 0.45, 1.75, 4.3, 4.5, [
        ("• Lặp độc lập: ", "3 Seeds {11, 22, 33}"),
        ("• Test Acc / F1: ", "0.9989 / 0.9985 cả 3 lần"),
        ("• Độ lệch chuẩn: ", "≤ 0.0001 (0 outlier)", True),
        ("➤ ", "Hiệu năng bền vững, không phụ thuộc may rủi")
    ], font_pt=14.8)
    s.shapes.add_picture(str(sfigs / "fig_09_seed_stability_boxplot.png"), Inches(4.95), Inches(1.25), width=Inches(8.0))

    # SLIDE 20: ỔN ĐỊNH 5 NHÓM ĐỘ DÀI
    s = prs.slides.add_slide(blank)
    add_header(s, "4. Độ bền vững theo 5 phân đoạn độ dài chuỗi truy vấn", 20, TOTAL)
    add_short_bullets(s, 0.45, 1.75, 4.3, 4.5, [
        ("• Cố định ngưỡng: ", "0.195 trên 5 nhóm độ dài"),
        ("• Câu cực ngắn (1–30): ", "AUROC 0.9966, Acc 0.9974"),
        ("• Từ 31 đến >180 ký tự: ", "Phẳng 0.9984 – 1.0000", True),
        ("➤ ", "N-gram bắt chuỗi ngắn • CNN/RoPE giữ chuỗi dài")
    ], font_pt=14.5)
    s.shapes.add_picture(str(sfigs / "fig_10_length_bins_stability.png"), Inches(4.95), Inches(1.25), width=Inches(8.0))

    # SLIDE 21: GIẢI THÍCH HẬU KIỂM OCCLUSION XAI
    s = prs.slides.add_slide(blank)
    add_header(s, "4. Giải thích mô hình hậu kiểm bằng Che khuất Token (Occlusion XAI)", 21, TOTAL)
    s.shapes.add_picture(str(sfigs / "fig_11_occlusion_saliency_xai.png"), Inches(0.65), Inches(1.15), width=Inches(12.0))
    add_short_bullets(s, 0.65, 6.25, 12.0, 0.7, [
        ("➤ Học đúng bản chất: ", "Đóng góp lớn nhất rơi đúng vào '--', '=', '1', 'OR'; từ khóa vô hại (SELECT, FROM, users) ≈ 0.", True)
    ], font_pt=13.5)

    # SLIDE 22: HẬU KIỂM PHÂN PHỐI & ABLATION STUDY
    s = prs.slides.add_slide(blank)
    add_header(s, "4. Hậu kiểm phân phối liên tập & Nghiên cứu cắt bỏ (Ablation Study)", 22, TOTAL)
    s.shapes.add_picture(str(sfigs / "fig_12_leakage_and_ablation.png"), Inches(0.55), Inches(1.15), width=Inches(12.2))
    add_short_bullets(s, 0.55, 6.32, 12.2, 0.65, [
        ("➤ Không tầng nào thừa: ", "Bỏ bất kỳ tầng nào hoặc bỏ hợp nhất mềm đều giảm F1 so với bản đầy đủ 3 tầng (99.85%).", True)
    ], font_pt=13.5)

    # SLIDE 23: KIỂM CHỨNG NGOÀI MIỀN (TẬP THỨ 2 — 8,761 MẪU)
    s = prs.slides.add_slide(blank)
    add_header(s, "4. Kiểm chứng chéo ngoài miền (Zero-shot) — 8,761 mẫu độc lập", 23, TOTAL)
    s.shapes.add_picture(str(plots / "rubric_05_external_dataset_eval.png"), Inches(0.55), Inches(1.10), width=Inches(12.2))
    add_short_bullets(s, 0.55, 6.32, 12.2, 0.7, [
        ("➤ Dẫn đầu ngoài miền: ", "BiLSTM sụp đổ (F1 0.223) • Cascade 3 Tầng hạng 1 (AUPRC 0.9898, Recall 98.25%, 0.183 ms).", True)
    ], font_pt=13.3)

    # SLIDE 24: MINH CHỨNG WEB ĐỐI CHIẾU & TỔNG KẾT 3 THẺ MÀU
    s = prs.slides.add_slide(blank)
    add_header(s, "5. Thảo luận • Giới hạn • Kết luận cốt lõi", 24, TOTAL)
    add_pill_card(s, 0.45, 1.25, 4.0, 5.55, "KẾT QUẢ NỔI BẬT", [
        ("• Hạng #1/10 mô hình: ", "Acc 99.89%, F1 99.85%"),
        ("• Giảm 58.3% lỗi: ", "Chỉ 1 cảnh báo giả"),
        ("• Nhanh hơn 22.3×: ", "0.124 ms/mẫu trên CPU"),
        ("• Tập ngoài 8,761 mẫu: ", "AUPRC 0.9898 (#1)")
    ], RGBColor(29, 78, 216), RGBColor(239, 246, 255))

    add_pill_card(s, 4.66, 1.25, 4.0, 5.55, "GIỚI HẠN & MỞ RỘNG", [
        ("• Phạm vi: ", "Tập trung chuỗi HTTP/SQL văn bản"),
        ("• Ngưỡng khóa: ", "Cố định cho đánh giá chuẩn"),
        ("• Hướng tới: ", "Mở rộng XSS/SSTI đa nhãn"),
        ("• Triển khai: ", "ONNX Runtime nhúng Nginx WAF")
    ], RGBColor(217, 119, 6), RGBColor(255, 251, 235))

    add_pill_card(s, 8.87, 1.25, 4.0, 5.55, "2 ĐÓNG GÓP CHÍNH", [
        ("1. Kiến trúc 3 Tầng: ", "Đa nhánh hợp nhất mềm (314K params) + XAI"),
        ("2. Chuẩn đánh giá: ", "25,086 cụm SQL (0% rò rỉ) + Khóa ngưỡng Val"),
        ("3. Kiểm định mới: ", "Fast DeLong + Newcombe + Bayes ROPE"),
        ("4. Tái lập 100%: ", "Web đối chiếu + CLI")
    ], RGBColor(4, 120, 87), RGBColor(236, 253, 245))

    # SLIDE 25: TÀI LIỆU THAM KHẢO (6/6 DOI SỐNG & PDF MIỄN PHÍ)
    s = prs.slides.add_slide(blank)
    add_header(s, "TÀI LIỆU THAM KHẢO (100% DOI SỐNG & PDF MIỄN PHÍ)", 25, TOTAL)
    refs = [
        "1. Blefari, F., Cosentino, C., & Pironti, F. (2026). CyberRAG: An agentic RAG cyber attack classification and reporting tool. Future Generation Computer Systems, 176, 108186. https://doi.org/10.1016/j.future.2025.108186",
        "2. Crespo-Martínez, I. S., Campazas-Vega, A., Guerrero-Higueras, Á. M., et al. (2023). SQL injection attack detection in network flow data. Computers & Security, 127, 103093. https://doi.org/10.1016/j.cose.2023.103093",
        "3. Hu, J., Shen, L., & Sun, G. (2018). Squeeze-and-Excitation Networks. IEEE/CVF CVPR, 7132–7141. https://doi.org/10.1109/CVPR.2018.00745",
        "4. Kelly, D., Glavin, F., & Barrett, E. (2024). DoWNet—classification of Denial-of-Wallet attacks on serverless application traffic. Journal of Cybersecurity, 10(1), tyae004. https://doi.org/10.1093/cybsec/tyae004",
        "5. MK, A., Bala, K., & Sonti, S. (2026). An empirical study on the evaluation and enhancement of OWASP CRS in ModSecurity. Computers & Security, 160, 104714. https://doi.org/10.1016/j.cose.2025.104714",
        "6. Riera, T. S., Higuera, J. R. B., Higuera, J. B., et al. (2022). A new multi-label dataset for Web attacks CAPEC classification using machine learning techniques. Computers & Security, 120, 102788. https://doi.org/10.1016/j.cose.2022.102788"
    ]
    add_short_bullets(s, 0.55, 1.20, 12.2, 5.7, refs, font_pt=12.0)

    out = Path(output_pptx)
    prs.save(out)
    print(f"SAVED LOW-TEXT COLORFUL PPTX: {out.resolve()} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build_lowtext_deck()
