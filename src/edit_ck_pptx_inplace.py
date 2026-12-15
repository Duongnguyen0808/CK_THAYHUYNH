import shutil
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor


C_NAVY = RGBColor(15, 23, 42)
C_BLUE = RGBColor(29, 78, 216)
C_RED = RGBColor(185, 28, 28)
C_DARK = RGBColor(30, 41, 59)


def set_bullets(shape, lines, font_pt=20, space_after_pt=12, default_color=C_DARK):
    """Replace text frame with crisp, readable, low-text bullets preserving clean styling."""
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    for i, item in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after_pt)
        if isinstance(item, tuple):
            lead, body = item[0], item[1]
            is_red = item[2] if len(item) > 2 else False
            r1 = p.add_run()
            r1.text = lead
            r1.font.name = "Segoe UI"
            r1.font.size = Pt(font_pt)
            r1.font.bold = True
            r1.font.color.rgb = C_RED if is_red else C_BLUE

            r2 = p.add_run()
            r2.text = body
            r2.font.name = "Segoe UI"
            r2.font.size = Pt(font_pt)
            r2.font.color.rgb = C_RED if is_red else default_color
        else:
            r = p.add_run()
            r.text = str(item)
            r.font.name = "Segoe UI"
            r.font.size = Pt(font_pt)
            r.font.color.rgb = default_color


def remove_shape(shape):
    el = shape._element
    el.getparent().remove(el)


def edit_ck_inplace(pptx_path: str = "CK.pptx"):
    p = Path(pptx_path)
    # Keep a silent safety backup in artifacts/
    shutil.copy2(p, Path("artifacts") / "CK_backup_before_edit.pptx")

    ap = Path("artifacts")
    plots = ap / "plots"
    sfigs = ap / "slide_figures"
    pfigs = ap / "paper_figures"
    wshots = ap / "web_screenshots"

    prs = Presentation(p)
    slides = list(prs.slides)

    # SLIDE 1: Fix Cover Title to match actual research topic
    s1 = slides[0]
    for sh in s1.shapes:
        if sh.has_text_frame and "TRUY VẤN THAM SỐ" in sh.text:
            for par in sh.text_frame.paragraphs:
                if par.runs:
                    par.runs[0].text = "PHÁT HIỆN TẤN CÔNG SQL INJECTION TỐC ĐỘ CAO BẰNG KIẾN TRÚC CASCADE NLP 3 TẦNG VÀ KHUNG ĐÁNH GIÁ KHÓA NGƯỠNG CHỐNG RÒ RỈ"
                    for r in par.runs[1:]:
                        r.text = ""
                else:
                    par.text = "PHÁT HIỆN TẤN CÔNG SQL INJECTION TỐC ĐỘ CAO BẰNG KIẾN TRÚC CASCADE NLP 3 TẦNG VÀ KHUNG ĐÁNH GIÁ KHÓA NGƯỠNG CHỐNG RÒ RỈ"
                break

    # SLIDE 3: Cut 771 chars -> 5 short bullets left + Author 2-Stage PDF diagram right
    s3 = slides[2]
    sh3 = s3.shapes[5]
    sh3.left, sh3.top, sh3.width, sh3.height = Inches(0.8), Inches(2.2), Inches(8.8), Inches(7.5)
    set_bullets(sh3, [
        ("• Bài báo nền: ", "Tasdemir et al. (IEEE SOCC 2023)"),
        ("• Kiến trúc gốc: ", "Cascade 2 Tầng (PAC → ELECTRA 110M)"),
        ("• Dữ liệu chuẩn: ", "Kaggle SQLiV3 (30,609 mẫu)"),
        ("• Điểm nghẽn: ", "Đẩy 37.95% mẫu lên ELECTRA → trễ 2.77 ms trên CPU", True),
        ("• Thiếu sót: ", "Chia ngẫu nhiên & chưa khóa ngưỡng Validation")
    ], font_pt=21, space_after_pt=16)
    pfig1 = pfigs / "paper_fig1_cascade2_arch_1.png"
    if pfig1.exists():
        s3.shapes.add_picture(str(pfig1), Inches(10.0), Inches(2.2), width=Inches(9.2))

    # SLIDE 4: Shorten bottom caption
    s4 = slides[3]
    set_bullets(s4.shapes[6], [
        ("➤ Nhận xét: ", "Hiệu năng vượt 99% nhưng đánh đổi lớn về độ trễ CPU và quy trình đánh giá.", True)
    ], font_pt=18, space_after_pt=4)

    # SLIDE 7: Trim Research Gaps to crisp short bullets
    s7 = slides[6]
    set_bullets(s7.shapes[6], [
        ("▪ ", "Chưa tối ưu & khóa ngưỡng quyết định trên Validation trước khi Test."),
        ("▪ ", "Thiếu kiểm định ghép cặp và khoảng tin cậy khi so sánh mô hình."),
        ("➤ ", "“Đánh giá công bằng, 0% rò rỉ” là xương sống của nghiên cứu.", True)
    ], font_pt=19, space_after_pt=8)
    set_bullets(s7.shapes[9], [
        ("▪ Nghẽn CPU (2 tầng cũ): ", "Đẩy 37.95% lưu lượng lên ELECTRA 110M (trễ 2.77 ms)."),
        ("▪ Mất tín hiệu N-gram: ", "Tầng sau ghi đè cứng tầng trước, thiếu tầng đệm nhẹ."),
        ("▪ Thiếu kiểm chứng sâu: ", "Chưa có Ablation, Giải thích XAI và Tập ngoài thứ 2.")
    ], font_pt=19, space_after_pt=8)

    # SLIDE 8: Replace 965-char wall of text with colorful diagram gaps_to_objectives_color.png!
    s8 = slides[7]
    remove_shape(s8.shapes[6])
    s8.shapes.add_picture(str(plots / "gaps_to_objectives_color.png"), Inches(1.0), Inches(3.35), width=Inches(18.0))

    # SLIDE 9: Cut 934 chars -> 4 crisp bullets left + Author 2-stage vs Ours 3-stage chart right!
    s9 = slides[8]
    sh9 = s9.shapes[6]
    sh9.left, sh9.top, sh9.width, sh9.height = Inches(0.7), Inches(3.4), Inches(7.2), Inches(6.8)
    set_bullets(sh9, [
        ("• Tầng 1 (Siêu tốc): ", "TF-IDF + Modified-Huber lọc ngay 96.63% (~0.005 ms)"),
        ("• Tầng 2 (Đệm nhẹ): ", "SE-TextCNN xử lý tiếp 3.30% ca vùng xám"),
        ("• Tầng 3 (Chuyên gia): ", "ModernBERT-RoPE chỉ xử lý 0.07% ca khó nhất"),
        ("• Hợp nhất mềm: ", "Giữ trọn tín hiệu N-gram + khóa ngưỡng 0.195", True)
    ], font_pt=19, space_after_pt=14)
    s9.shapes.add_picture(str(sfigs / "fig_13_author2stage_vs_ours3stage.png"), Inches(8.1), Inches(3.3), width=Inches(11.3))

    # SLIDE 10: Cut 570 chars -> 4 crisp bullets
    s10 = slides[9]
    set_bullets(s10.shapes[8], [
        ("• Nguồn dữ liệu: ", "Kaggle SQLiV3 (30,609 mẫu gốc)"),
        ("• Làm sạch: ", "URL-decode, loại 88 mẫu trùng → 30,521 mẫu sạch"),
        ("• Tỷ lệ nhãn: ", "63.1% Normal (19,247) / 36.9% SQLi (11,274)"),
        ("➤ Xu hướng: ", "Tỷ lệ tấn công tăng mạnh ở đoạn 61–180 ký tự.", True)
    ], font_pt=20, space_after_pt=16)

    # SLIDE 11: Cut 609 chars -> 4 crisp bullets
    s11 = slides[10]
    set_bullets(s11.shapes[8], [
        ("• Chuẩn hóa khung SQL: ", "'...' → <STR>, số → <NUM>, hex → <HEX>"),
        ("• Gom cụm cấu trúc: ", "25,086 cụm khung SQL độc lập"),
        ("• Chia bảo toàn cụm: ", "StratifiedGroupKFold (0% rò rỉ liên tập)"),
        ("➤ ECDF / Violin: ", "Độ dài 2 lớp chồng lấn → phải học cú pháp.", True)
    ], font_pt=20, space_after_pt=16)

    # SLIDE 12: Crisp 1-line bottom conclusion
    s12 = slides[11]
    set_bullets(s12.shapes[10], [
        ("➤ Hậu kiểm 0% rò rỉ: ", "Trùng chuỗi = 0  |  Trùng cụm khung SQL giữa Train / Val / Test = 0 tuyệt đối.", True)
    ], font_pt=18, space_after_pt=4)

    # SLIDE 13: Replace old architecture picture with vibrant colorful architecture_color_pro.png!
    s13 = slides[12]
    for sh in list(s13.shapes):
        if sh.shape_type == 13:
            remove_shape(sh)
    s13.shapes.add_picture(str(plots / "architecture_color_pro.png"), Inches(0.8), Inches(2.6), width=Inches(18.4))

    # SLIDE 14: Cut 864 chars -> super crisp, large-font math formulas (easy to scan!)
    s14 = slides[13]
    set_bullets(s14.shapes[8], [
        ("1. Duyệt sớm Tầng 1 (96.63%): ", "P1 ≤ 0.02 hoặc P1 ≥ 0.75  ⇒  Xuất ngay P1"),
        ("2. Hợp nhất mềm Tầng 2 (3.30%): ", "P12 = 0.55 × P1 + 0.45 × P2"),
        ("3. Hợp nhất 3 Tầng (0.07% ca khó): ", "P_cuối = 0.50 × P1 + 0.30 × P2 + 0.20 × P3"),
        ("4. Hàm mất mát xử lý lệch lớp (WBCE): ", "Phạt lớp SQLi gấp 1.71× để hạn chế bỏ sót tấn công (FN).", True)
    ], font_pt=22, space_after_pt=22)

    # SLIDE 15: Replace 830-char wall of text with colorful 4-step pipeline_threshold_lock_color.png!
    s15 = slides[14]
    remove_shape(s15.shapes[8])
    s15.shapes.add_picture(str(plots / "pipeline_threshold_lock_color.png"), Inches(0.9), Inches(3.0), width=Inches(18.2))

    # SLIDE 16: Replace 973-char wall of text with colorful 3-column eval_framework_color_3col.png!
    s16 = slides[15]
    remove_shape(s16.shapes[8])
    s16.shapes.add_picture(str(plots / "eval_framework_color_3col.png"), Inches(1.1), Inches(2.55), width=Inches(17.8))

    # SLIDE 17: Shorten threshold explanation line
    s17 = slides[16]
    set_bullets(s17.shapes[9], [
        ("• Cách chọn ngưỡng: ", "Quét 181 mốc [0.05–0.95] trên Validation (4,485 mẫu) cho từng mô hình → khóa cứng chấm Test. Cascade 3 Tầng hạng #1 toàn bảng.")
    ], font_pt=17, space_after_pt=4)

    # SLIDE 18: Cut 436 chars -> 4 crisp metric lines
    s18 = slides[17]
    set_bullets(s18.shapes[8], [
        ("• AUROC = 0.9998: ", "Phân tách tổng thể tiệm cận hoàn hảo"),
        ("• AUPRC = 0.9998: ", "Precision giữ >0.999 trên tập lệch nhãn"),
        ("• Test Acc = 0.9989: ", "Đạt đỉnh tại ngưỡng khóa 0.195"),
        ("➤ ", "Đường Cascade 3 Tầng bao trọn góc trên bên trái/phải.", True)
    ], font_pt=20, space_after_pt=16)

    # SLIDE 19: Cut 580 chars -> 4 crisp bullets
    s19 = slides[18]
    set_bullets(s19.shapes[8], [
        ("• Cascade 3 Tầng (0.195): ", "Chỉ 5 lỗi (1 cảnh báo giả, 4 bỏ sót)"),
        ("• Bài gốc PAC (0.085): ", "12 lỗi (8 cảnh báo giả, 4 bỏ sót)"),
        ("• Cải thiện rõ rệt: ", "Giảm 58.3% tổng lỗi trên tập Test", True),
        ("➤ Bảo mật WAF: ", "Độ đặc hiệu 99.96% — không chặn nhầm người dùng thật.")
    ], font_pt=20, space_after_pt=16)

    # SLIDE 20: Fix wrong pasted caption -> crisp Bayesian ROPE / Newcombe takeaway
    s20 = slides[19]
    set_bullets(s20.shapes[9], [
        ("➤ Kiểm định không Bootstrap: ", "Newcombe dương hoàn toàn • Hậu nghiệm Bayes (ROPE ±0.02%): vượt trội 97% (vs Bài gốc), 98% (vs LogReg), 95% (vs MinGRU/RoPE).", True)
    ], font_pt=17, space_after_pt=4)

    # SLIDE 21: Shorten ECE / DCA takeaway
    s21 = slides[20]
    set_bullets(s21.shapes[9], [
        ("➤ Độ tin cậy cao: ", "ECE = 0.0025, Brier = 0.0011 (bám sát đường lý tưởng) • DCA đạt Lợi ích ròng tối đa (~0.376).", True)
    ], font_pt=17.5, space_after_pt=4)

    # SLIDE 22: Cut 488 chars -> 3 crisp bullets
    s22 = slides[21]
    set_bullets(s22.shapes[8], [
        ("• 3 Seeds độc lập: ", "{11, 22, 33}, tự khóa lại ngưỡng"),
        ("• Kết quả ổn định: ", "Acc 0.9989 • F1 0.9985 • AUROC 0.9998"),
        ("➤ Độ lệch chuẩn: ", "≤ 0.0001 (không outlier, không ăn may).", True)
    ], font_pt=20, space_after_pt=18)

    # SLIDE 23: Cut 441 chars -> 3 crisp bullets
    s23 = slides[22]
    set_bullets(s23.shapes[8], [
        ("• Cố định ngưỡng 0.195: ", "Đo trên 5 nhóm từ 1–30 đến >180 ký tự"),
        ("• Đường hiệu năng phẳng: ", "AUROC 0.9966–1.0000 ở mọi độ dài"),
        ("➤ Bổ trợ 2 nhánh: ", "N-gram bắt câu ngắn • CNN/RoPE giữ câu dài.", True)
    ], font_pt=20, space_after_pt=18)

    # SLIDE 24: Shorten Occlusion XAI takeaway
    s24 = slides[23]
    set_bullets(s24.shapes[9], [
        ("➤ Học đúng cú pháp SQLi: ", "Đóng góp lớn nhất rơi đúng vào '--', '=', '1', 'OR'; từ khóa sạch (SELECT, FROM, users) ≈ 0.", True)
    ], font_pt=17.5, space_after_pt=4)

    # SLIDE 25: Shorten Ablation takeaway
    s25 = slides[24]
    set_bullets(s25.shapes[9], [
        ("➤ Không tầng nào thừa: ", "Bỏ bất kỳ tầng nào hoặc bỏ hợp nhất mềm đều giảm F1 so với bản đầy đủ 3 tầng (99.85%).", True)
    ], font_pt=17.5, space_after_pt=4)

    # SLIDE 26: Shorten External Dataset takeaway
    s26 = slides[25]
    set_bullets(s26.shapes[9], [
        ("➤ Hạng #1 ngoài miền (8,761 mẫu, 0% trùng): ", "BiLSTM sụp đổ (F1 0.223) • Cascade 3 Tầng dẫn đầu AUPRC = 0.9898 (Recall 98.25%, 0.183 ms).", True)
    ], font_pt=17.5, space_after_pt=4)

    # SLIDE 27: Cut 1,112 chars -> crisp left summary + Web Showcase screenshot right!
    s27 = slides[26]
    sh27 = s27.shapes[8]
    sh27.left, sh27.top, sh27.width, sh27.height = Inches(0.8), Inches(2.8), Inches(8.8), Inches(7.5)
    set_bullets(sh27, [
        ("• Hiệu năng #1: ", "Acc 99.89%, F1 99.85%, giảm 58.3% lỗi"),
        ("• Tốc độ CPU: ", "Nhanh hơn 22.3× (0.124 ms vs 2.771 ms)"),
        ("• Tập ngoài 8,761 mẫu: ", "AUPRC 0.9898, Recall 98.25%"),
        ("• Giới hạn: ", "Chuỗi HTTP/SQL văn bản & ngưỡng cố định"),
        ("➤ 2 Đóng góp: ", "Kiến trúc Cascade 3 Tầng + Quy trình 0% rò rỉ & XAI.", True)
    ], font_pt=19.5, space_after_pt=16)
    w1 = wshots / "web_01_overview.png"
    if w1.exists():
        s27.shapes.add_picture(str(w1), Inches(9.9), Inches(2.9), width=Inches(9.4))

    # SLIDE 28: Populate empty slide with clean 6 Verified Open-Access DOI References!
    s28 = slides[27]
    tb_t = s28.shapes.add_textbox(Inches(1.0), Inches(0.5), Inches(18.0), Inches(1.0))
    rt = tb_t.text_frame.paragraphs[0].add_run()
    rt.text = "TÀI LIỆU THAM KHẢO (100% DOI SỐNG & PDF MIỄN PHÍ)"
    rt.font.name = "Segoe UI"
    rt.font.size = Pt(28)
    rt.font.bold = True
    rt.font.color.rgb = C_RED

    tb_r = s28.shapes.add_textbox(Inches(1.0), Inches(2.0), Inches(18.0), Inches(8.2))
    set_bullets(tb_r, [
        "1. Blefari, F., Cosentino, C., & Pironti, F. (2026). CyberRAG: An agentic RAG cyber attack classification and reporting tool. Future Generation Computer Systems, 176, 108186. https://doi.org/10.1016/j.future.2025.108186",
        "2. Crespo-Martínez, I. S., Campazas-Vega, A., Guerrero-Higueras, Á. M., et al. (2023). SQL injection attack detection in network flow data. Computers & Security, 127, 103093. https://doi.org/10.1016/j.cose.2023.103093",
        "3. Hu, J., Shen, L., & Sun, G. (2018). Squeeze-and-Excitation Networks. IEEE/CVF CVPR, 7132–7141. https://doi.org/10.1109/CVPR.2018.00745",
        "4. Kelly, D., Glavin, F., & Barrett, E. (2024). DoWNet—classification of Denial-of-Wallet attacks on serverless application traffic. Journal of Cybersecurity, 10(1), tyae004. https://doi.org/10.1093/cybsec/tyae004",
        "5. MK, A., Bala, K., & Sonti, S. (2026). An empirical study on the evaluation and enhancement of OWASP CRS in ModSecurity. Computers & Security, 160, 104714. https://doi.org/10.1016/j.cose.2025.104714",
        "6. Riera, T. S., Higuera, J. R. B., Higuera, J. B., et al. (2022). A new multi-label dataset for Web attacks CAPEC classification using machine learning techniques. Computers & Security, 120, 102788. https://doi.org/10.1016/j.cose.2022.102788"
    ], font_pt=17, space_after_pt=14)

    prs.save(p)
    print(f"UPDATED CK.PPTX IN-PLACE SUCCESSFULLY: {p.resolve()} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    edit_ck_inplace()
