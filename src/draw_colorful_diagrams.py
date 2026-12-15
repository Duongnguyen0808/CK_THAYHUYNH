import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path


def draw_architecture_color(output_path: str = "artifacts/plots/architecture_color_pro.png"):
    """Vibrant, colorful, zero-crossing orthogonal 90-degree 3-stage architecture diagram."""
    fig, ax = plt.subplots(figsize=(15.5, 8.0), dpi=300)
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 84)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    def draw_box(x, y, w, h, title, lines, hdr_bg, body_bg, border_c, header_h=4.2, dashed=False, fs_t=8.8, fs_b=8.2):
        ls = "--" if dashed else "-"
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.9",
            facecolor=body_bg, edgecolor=border_c, linewidth=2.0, linestyle=ls, zorder=3
        )
        ax.add_patch(rect)
        if header_h > 0:
            hdr = patches.Rectangle(
                (x, y + h - header_h), w, header_h,
                facecolor=hdr_bg, edgecolor=border_c, linewidth=1.6, zorder=4
            )
            ax.add_patch(hdr)
            ax.text(
                x + w / 2, y + h - header_h / 2, title,
                ha="center", va="center", fontsize=fs_t, fontweight="bold", color="white", zorder=5
            )
            body_center_y = y + (h - header_h) / 2
        else:
            body_center_y = y + h / 2

        if lines:
            ax.text(
                x + w / 2, body_center_y, lines,
                ha="center", va="center", fontsize=fs_b, color="#0F172A", linespacing=1.35, zorder=5
            )

    def draw_subbox(x, y, w, h, text, border_c="#64748B", bg="white", fs=7.8):
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.5",
            facecolor=bg, edgecolor=border_c, linewidth=1.3, zorder=5
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, fontweight="bold", color="#0F172A", linespacing=1.25, zorder=6)

    def draw_diamond(cx, cy, rx, ry, text, bg="#FFF7ED", ec="#EA580C", tc="#9A3412", fs=7.3):
        pts = [(cx, cy + ry), (cx + rx, cy), (cx, cy - ry), (cx - rx, cy)]
        poly = patches.Polygon(pts, closed=True, facecolor=bg, edgecolor=ec, linewidth=1.9, zorder=4)
        ax.add_patch(poly)
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=5)

    def ortho_arrow(points, label="", label_pos=None, color="#1E293B", dashed=False, lw=1.9):
        ls = "--" if dashed else "-"
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        if len(points) > 2:
            ax.plot(xs[:-1], ys[:-1], color=color, linewidth=lw, linestyle=ls, solid_joinstyle="miter", zorder=2)
        ax.annotate(
            "", xy=points[-1], xytext=points[-2],
            arrowprops=dict(
                arrowstyle="-|>,head_width=0.5,head_length=0.75",
                color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0
            ),
            zorder=2
        )
        if label and label_pos:
            ax.text(
                label_pos[0], label_pos[1], label,
                ha="center", va="center", fontsize=7.9, fontweight="bold", color=color,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, lw=0.7, alpha=0.96),
                zorder=7
            )

    # Single-line bold title
    ax.text(
        80, 81.0,
        "KIẾN TRÚC MÔ HÌNH ĐỀ XUẤT: CASCADE NLP 3 TẦNG ĐA NHÁNH & KHÓA NGƯỠNG VALIDATION",
        ha="center", va="center", fontsize=12.6, fontweight="bold", color="#0F172A"
    )

    # Column 1: Input
    draw_box(
        2, 34, 18, 17,
        "ĐẦU VÀO TRUY VẤN",
        "SQL / HTTP Payload\n↓\nURL-Decode &\nChuẩn hóa chuỗi",
        hdr_bg="#334155", body_bg="#F8FAFC", border_c="#334155", header_h=4.0, fs_t=8.6, fs_b=8.2
    )

    # Column 2: Branch 1 (Royal Blue) & Branch 2 (Amber)
    draw_box(
        26, 48, 24, 21,
        "NHÁNH 1 — TẦNG 1 (SIÊU TỐC)", "",
        hdr_bg="#1D4ED8", body_bg="#EFF6FF", border_c="#1D4ED8", header_h=4.2, fs_t=8.5
    )
    draw_subbox(28, 57.5, 20, 5.2, "TF-IDF Ký tự (1–4 gram)\nChuẩn hóa sublinear_tf", border_c="#3B82F6")
    draw_subbox(28, 49.5, 20, 6.2, "Modified-Huber Linear\n+ Hiệu chuẩn Platt Sigmoid\n(94,520 tham số | ~0.005 ms)", border_c="#3B82F6")
    ortho_arrow([(38, 57.5), (38, 55.7)], color="#1D4ED8", lw=1.4)

    draw_box(
        26, 13, 24, 19,
        "NHÁNH 2 — MÃ HÓA CHUỖI", "",
        hdr_bg="#D97706", body_bg="#FFFBEB", border_c="#D97706", header_h=4.2, fs_t=8.5
    )
    draw_subbox(28, 21.5, 20, 5.0, "Char Tokenizer & Padding\n(Độ dài tối đa L = 200)", border_c="#F59E0B")
    draw_subbox(28, 14.5, 20, 5.2, "Kích hoạt có điều kiện\nkhi P1 trong (0.02–0.75)", border_c="#F59E0B")
    ortho_arrow([(38, 21.5), (38, 19.7)], color="#D97706", lw=1.4)

    # Decision Diamond 1
    draw_diamond(59.5, 58.5, 6.2, 5.2, "P1 rõ ràng?\n≤0.02 | ≥0.75", bg="#FFF7ED", ec="#EA580C", tc="#9A3412")

    # Column 3: Stage 2 (Emerald Green) & Stage 3 (Royal Purple)
    draw_box(
        73, 47, 34, 22,
        "TẦNG 2 — SE-TextCNN (113,793 tham số)", "",
        hdr_bg="#15803D", body_bg="#F0FDF4", border_c="#15803D", header_h=4.2, fs_t=8.5
    )
    draw_subbox(75, 58.2, 30, 5.2, "Multi-scale Conv1D (k = 2, 3, 4, 5) + MaxPool", border_c="#22C55E")
    draw_subbox(75, 52.8, 30, 4.2, "Squeeze-and-Excitation Channel Attention", border_c="#22C55E")
    draw_subbox(75, 48.2, 30, 3.6, "Hợp nhất mềm: P12 = 0.55×P1 + 0.45×P2", border_c="#22C55E", bg="#DCFCE7")
    ortho_arrow([(90, 58.2), (90, 57.0)], color="#15803D", lw=1.3)
    ortho_arrow([(90, 52.8), (90, 51.8)], color="#15803D", lw=1.3)

    # Decision Diamond 2
    draw_diamond(116.5, 58.0, 6.2, 5.2, "P12 rõ ràng?\n≤0.22 | ≥0.68", bg="#FFF7ED", ec="#EA580C", tc="#9A3412")

    draw_box(
        73, 12, 34, 22,
        "TẦNG 3 — ModernBERT-RoPE (106,049 tham số)", "",
        hdr_bg="#7E22CE", body_bg="#FAF5FF", border_c="#7E22CE", header_h=4.2, fs_t=8.0
    )
    draw_subbox(75, 23.2, 30, 5.2, "Subword Patch Conv + Pre-RMSNorm", border_c="#A855F7")
    draw_subbox(75, 17.8, 30, 4.2, "RoPE Multi-Head Self-Attention + GeGLU", border_c="#A855F7")
    draw_subbox(75, 13.2, 30, 3.6, "Hợp nhất 3 tầng: 0.50P1 + 0.30P2 + 0.20P3", border_c="#A855F7", bg="#F3E8FF")
    ortho_arrow([(90, 23.2), (90, 22.0)], color="#7E22CE", lw=1.3)
    ortho_arrow([(90, 17.8), (90, 16.8)], color="#7E22CE", lw=1.3)

    # Column 4: Output Gate (Crimson) & Anti-Leakage Guard (Teal)
    draw_box(
        130, 44, 28, 24,
        "CHỐT NGƯỠNG & ĐẦU RA",
        "• Tầng 1 duyệt sớm: 96.63%\n"
        "• Tầng 2 giải quyết: 3.30%\n"
        "• Tầng 3 xử lý ca biên: 0.07%\n"
        "---------------------------------\n"
        "Ngưỡng khóa Validation = 0.195\n"
        "P ≥ 0.195 → SQL Injection (1)\n"
        "P < 0.195 → Truy vấn sạch (0)",
        hdr_bg="#BE123C", body_bg="#FFF1F2", border_c="#BE123C", header_h=4.2, fs_t=8.6, fs_b=8.0
    )

    draw_box(
        130, 12, 28, 20,
        "CHỐNG RÒ RỈ QUY TRÌNH",
        "1. Khử trùng & Gom 25,086 cụm\n"
        "   khung SQL (0% rò rỉ liên tập)\n"
        "2. Tối ưu ngưỡng CHỈ trên Validation\n"
        "3. Đóng băng ngưỡng 0.195 sang\n"
        "   Test & Tập độc lập thứ 2",
        hdr_bg="#0F766E", body_bg="#F0FDFA", border_c="#0F766E", header_h=4.2, dashed=True, fs_t=8.5, fs_b=7.9
    )

    # Colored Orthogonal Arrows (Zero Crossings!)
    ortho_arrow([(20, 45.0), (23, 45.0), (23, 58.5), (26, 58.5)], label="Nhánh 1", label_pos=(22.3, 62.8), color="#1D4ED8")
    ortho_arrow([(20, 40.0), (23, 40.0), (23, 22.5), (26, 22.5)], label="Nhánh 2", label_pos=(22.3, 18.8), color="#D97706")
    ortho_arrow([(50, 58.5), (53.3, 58.5)], color="#1D4ED8")
    ortho_arrow([(59.5, 63.7), (59.5, 74.5), (144, 74.5), (144, 68.0)], label="Có — Duyệt sớm Tầng 1 (96.63%)", label_pos=(101, 74.5), color="#15803D")
    ortho_arrow([(65.7, 58.5), (73, 58.5)], label="Nghi vấn", label_pos=(69.3, 61.5), color="#DC2626")
    ortho_arrow([(50, 22.5), (69.5, 22.5), (69.5, 52.5), (73, 52.5)], label="Tensor chuỗi", label_pos=(60.2, 25.0), color="#D97706")
    ortho_arrow([(69.5, 22.5), (73, 22.5)], color="#D97706")
    ortho_arrow([(107, 58.0), (110.3, 58.0)], color="#15803D")
    ortho_arrow([(122.7, 58.0), (130, 58.0)], label="3.30%", label_pos=(126.3, 60.8), color="#15803D")
    ortho_arrow([(116.5, 52.8), (116.5, 40.5), (90, 40.5), (90, 34.0)], label="Ca khó (0.07%)", label_pos=(103.5, 40.5), color="#7E22CE")
    ortho_arrow([(107, 22.5), (126.5, 22.5), (126.5, 49.5), (130, 49.5)], label="P123", label_pos=(117.5, 25.0), color="#7E22CE")
    ortho_arrow([(144, 32.0), (144, 44.0)], label="Khóa ngưỡng", label_pos=(144, 38.0), color="#0F766E", dashed=True)

    plt.tight_layout(pad=0.4)
    for p in [output_path, "artifacts/plots/rubric_03_three_stage_architecture.png"]:
        fig.savefig(p, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"SAVED COLOR ARCHITECTURE: {output_path}")


def draw_eval_framework_color(output_path: str = "artifacts/plots/eval_framework_color_3col.png"):
    """Vibrant 3-column evaluation & statistical inference framework."""
    fig, ax = plt.subplots(figsize=(14.5, 6.4), dpi=300)
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 66)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    def draw_col(x, y, w, h, title, items, hdr_c, bg_c, bd_c, header_h=5.2):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.0",
            facecolor=bg_c, edgecolor=hdr_c, linewidth=2.0, zorder=3
        )
        ax.add_patch(rect)
        hdr = patches.Rectangle((x, y + h - header_h), w, header_h, facecolor=hdr_c, edgecolor=hdr_c, linewidth=1.4, zorder=4)
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - header_h / 2, title, ha="center", va="center", fontsize=9.8, fontweight="bold", color="white", zorder=5)

        n = len(items)
        pad_x, pad_t, pad_b, gap = 2.2, 2.3, 2.3, 2.1
        sub_h = ((h - header_h) - pad_t - pad_b - gap * (n - 1)) / n
        top_c = y + h - header_h - pad_t
        for st, sb in items:
            sy = top_c - sub_h
            srect = patches.FancyBboxPatch(
                (x + pad_x, sy), w - 2 * pad_x, sub_h, boxstyle="round,pad=0.0,rounding_size=0.6",
                facecolor="white", edgecolor=bd_c, linewidth=1.3, zorder=5
            )
            ax.add_patch(srect)
            ax.text(x + w / 2, sy + sub_h - 1.5, st, ha="center", va="top", fontsize=8.8, fontweight="bold", color=hdr_c, zorder=6)
            ax.text(x + w / 2, sy + (sub_h - 3.5) / 2 + 0.3, sb, ha="center", va="center", fontsize=8.0, color="#1E293B", linespacing=1.32, zorder=6)
            top_c = sy - gap

    ax.text(75, 62.5, "KHUNG KIỂM ĐỊNH THỐNG KÊ HIỆN ĐẠI & ĐÁNH GIÁ TOÀN DIỆN ĐỘ TIN CẬY",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0F172A")

    col_w, col_h, col_y = 43.0, 44.0, 13.5
    x1, x2, x3 = 3.5, 53.5, 103.5

    draw_col(x1, col_y, col_w, col_h, "1. KIỂM ĐỊNH THỐNG KÊ HIỆN ĐẠI", [
        ("Fast DeLong U-Statistic", "Phương sai giải tích chính xác &\nkhoảng tin cậy 95% cho AUROC\n(không dùng Bootstrap cổ điển)"),
        ("Newcombe Score + Hoán vị 10,000 lần", "Khoảng tin cậy 95% Độ chính xác\ntại ngưỡng khóa + hiệu chỉnh\nđa kiểm định Holm–Bonferroni"),
        ("Hậu nghiệm Bayes (ROPE ±0.02%)", "Mô hình Dirichlet-Multinomial tính\ntrực tiếp xác suất Cascade 3 Tầng\nvượt trội từng Baseline")
    ], hdr_c="#1D4ED8", bg_c="#EFF6FF", bd_c="#60A5FA")

    draw_col(x2, col_y, col_w, col_h, "2. ĐỘ TIN CẬY XÁC SUẤT & DCA", [
        ("Hiệu chuẩn Xác suất (ECE / Brier)", "Đo mức khớp xác suất dự báo\nvới thực tế (ECE = 0.0025),\nbảo chứng căn cứ chuyển tầng"),
        ("Đường cong Quyết định (DCA)", "Định lượng lợi ích ròng (Net Benefit)\nkhi chặn SQLi trên toàn dải ngưỡng,\nvượt xa Chặn hết / Không chặn"),
        ("Khóa Ngưỡng Validation Nhất Quán", "Tối ưu ngưỡng riêng (0.195)\ntrên Validation, đóng băng khi\nchấm Test & Tập ngoài")
    ], hdr_c="#047857", bg_c="#ECFDF5", bd_c="#34D399")

    draw_col(x3, col_y, col_w, col_h, "3. BỀN VỮNG & GIẢI THÍCH XAI", [
        ("Độ ổn định (3 Seeds & 5 Độ dài)", "Lặp qua 3 seeds {11, 22, 33}\nvà kiểm tra từ payload cực ngắn\n(1–30 ký tự) đến rất dài (>180)"),
        ("Nghiên cứu Cắt bỏ (Ablation Study)", "Đo đóng góp riêng của từng tầng\nvà hợp nhất mềm — chứng minh\nkhông có thành phần nào thừa"),
        ("Giải thích XAI & Tập ngoài thứ 2", "Che khuất token (Occlusion)\nchứng minh học đúng cú pháp SQLi\n+ Zero-shot 8,761 mẫu độc lập")
    ], hdr_c="#6D28D9", bg_c="#F5F3FF", bd_c="#A78BFA")

    mid_y = col_y + col_h / 2 - 2.0
    for xa, xb, col in [(x1 + col_w, x2, "#1D4ED8"), (x2 + col_w, x3, "#047857")]:
        ax.annotate("", xy=(xb, mid_y), xytext=(xa, mid_y),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.6,head_length=0.9", color=col, lw=2.2, shrinkA=0, shrinkB=0), zorder=6)

    bot = patches.FancyBboxPatch((3.5, 2.5), 143.0, 7.2, boxstyle="round,pad=0.0,rounding_size=0.8",
                                 facecolor="#1E3A8A", edgecolor="#1E3A8A", linewidth=1.6, zorder=3)
    ax.add_patch(bot)
    ax.text(75, 6.1, "MỤC TIÊU TỔNG THỂ:  Chứng minh hiệu năng vượt trội một cách công bằng, minh bạch, ổn định và sẵn sàng triển khai thực tế",
            ha="center", va="center", fontsize=9.3, fontweight="bold", color="white", zorder=5)

    for cx, col in [(x1 + col_w / 2, "#1D4ED8"), (x2 + col_w / 2, "#047857"), (x3 + col_w / 2, "#6D28D9")]:
        ax.annotate("", xy=(cx, 9.7), xytext=(cx, col_y),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.5,head_length=0.7", color=col, lw=1.8, shrinkA=0, shrinkB=0), zorder=4)

    plt.tight_layout(pad=0.4)
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"SAVED COLOR EVAL FRAMEWORK: {output_path}")


def draw_threshold_pipeline_color(output_path: str = "artifacts/plots/pipeline_threshold_lock_color.png"):
    """Colorful 4-step visual workflow for Anti-Leakage Split & Validation Threshold Locking."""
    fig, ax = plt.subplots(figsize=(14.5, 5.2), dpi=300)
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 54)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(75, 50.5, "QUY TRÌNH CHỐNG RÒ RỈ DỮ LIỆU & KHÓA NGƯỠNG QUYẾT ĐỊNH TRÊN VALIDATION",
            ha="center", va="center", fontsize=12.4, fontweight="bold", color="#0F172A")

    steps = [
        ("BƯỚC 1: KHỬ TRÙNG\n& GOM CỤM SQL", "30,609 mẫu gốc\n↓ Loại 88 mẫu trùng\n30,521 mẫu sạch\n↓ Gom khung cú pháp\n25,086 cụm độc lập\n(0% rò rỉ liên tập)", "#0F766E", "#F0FDFA"),
        ("BƯỚC 2: HUẤN LUYỆN\nTRÊN TẬP TRAIN", "Train = 21,551 mẫu\n(17,472 cụm SQL)\n\nKhớp TF-IDF, Tokenizer\nvà huấn luyện cả 10\nmô hình chỉ trên Train", "#1D4ED8", "#EFF6FF"),
        ("BƯỚC 3: KHÓA NGƯỠNG\nTRÊN VALIDATION", "Validation = 4,485 mẫu\n(3,913 cụm SQL)\n\nQuét 181 mốc [0.05–0.95]\nchọn ngưỡng tối ưu F1\n→ Khóa cứng = 0.195", "#D97706", "#FFFBEB"),
        ("BƯỚC 4: CHẤM 1 LẦN\nTEST & TẬP NGOÀI", "Đóng băng trọng số\n& ngưỡng 0.195\n\n• Test: 4,485 mẫu\n• Tập ngoài: 8,761 mẫu\n(0% trùng, Zero-shot)", "#BE123C", "#FFF1F2"),
    ]

    w, h, y0 = 31.5, 36.0, 9.0
    xs = [3.5, 40.5, 77.5, 114.5]
    for idx, (title, body, hc, bg) in enumerate(steps):
        x = xs[idx]
        rect = patches.FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.0,rounding_size=1.0",
                                      facecolor=bg, edgecolor=hc, linewidth=2.0, zorder=3)
        ax.add_patch(rect)
        hdr = patches.Rectangle((x, y0 + h - 7.5), w, 7.5, facecolor=hc, edgecolor=hc, linewidth=1.4, zorder=4)
        ax.add_patch(hdr)
        ax.text(x + w / 2, y0 + h - 3.75, title, ha="center", va="center", fontsize=8.9, fontweight="bold", color="white", zorder=5)
        ax.text(x + w / 2, y0 + (h - 7.5) / 2, body, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0F172A", linespacing=1.45, zorder=5)
        if idx < 3:
            ax.annotate("", xy=(xs[idx + 1], y0 + h / 2), xytext=(x + w, y0 + h / 2),
                        arrowprops=dict(arrowstyle="-|>,head_width=0.65,head_length=0.9", color=hc, lw=2.4, shrinkA=0, shrinkB=0), zorder=6)

    # Bottom fairness badge
    bot = patches.FancyBboxPatch((3.5, 1.5), 142.5, 5.0, boxstyle="round,pad=0.0,rounding_size=0.7",
                                 facecolor="#1E293B", edgecolor="#1E293B", zorder=3)
    ax.add_patch(bot)
    ax.text(75, 4.0, "NGUYÊN TẮC CÔNG BẰNG:  Mỗi Baseline đều chạy ở ngưỡng tối ưu riêng trên Validation — Tập Test hoàn toàn 'mù' 100%",
            ha="center", va="center", fontsize=9.0, fontweight="bold", color="white", zorder=5)

    plt.tight_layout(pad=0.4)
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"SAVED THRESHOLD PIPELINE: {output_path}")


def draw_gaps_to_objectives_color(output_path: str = "artifacts/plots/gaps_to_objectives_color.png"):
    """Colorful 3-column visual bridge: Research Gaps -> 2 Concrete Objectives -> 4 Proofs."""
    fig, ax = plt.subplots(figsize=(14.5, 5.6), dpi=300)
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 58)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(75, 54.5, "MẠCH NGHIÊN CỨU: KHOẢNG TRỐNG → MỤC TIÊU ĐỀ XUẤT → THỰC NGHIỆM CHỨNG MINH",
            ha="center", va="center", fontsize=12.2, fontweight="bold", color="#0F172A")

    cols = [
        (3.5, 42.0, "KHOẢNG TRỐNG BÀI TRƯỚC", "#BE123C", "#FFF1F2", "#FB7185", [
            ("1. Nghẽn độ trễ CPU (2 tầng cũ)", "Đẩy 37.95% mẫu lên ELECTRA 110M\n→ Trễ 2.77 ms/mẫu, ghi đè mất N-gram"),
            ("2. Rủi ro rò rỉ & thiếu khóa ngưỡng", "Chia ngẫu nhiên trùng khung SQL;\nchưa khóa ngưỡng trên Validation"),
            ("3. Thiếu kiểm định & Tập ngoài", "Dùng Bootstrap cũ lệch biên;\nchưa test Zero-shot lệch nhãn thực tế")
        ]),
        (53.0, 44.0, "2 MỤC TIÊU LÀM THÊM", "#1D4ED8", "#EFF6FF", "#60A5FA", [
            ("Mục tiêu 1: Cascade NLP 3 Tầng", "Modified-Huber → SE-TextCNN (O(L))\n→ ModernBERT-RoPE (314K params)\n+ Hợp nhất xác suất mềm"),
            ("Mục tiêu 2: Khung Đánh giá Sạch", "Gom 25,086 cụm SQL (0% rò rỉ)\n+ Khóa ngưỡng Validation công bằng\ncho toàn bộ 10 mô hình")
        ]),
        (104.5, 42.0, "THỰC NGHIỆM CHỨNG MINH", "#047857", "#ECFDF5", "#34D399", [
            ("1. Đối chiếu 10 mô hình & Bài gốc", "Nhanh hơn 22.3× trên CPU;\ngiảm 58.3% lỗi (chỉ 1 cảnh báo giả)"),
            ("2. Kiểm định hiện đại & Tin cậy", "Fast DeLong + Newcombe + Bayes ROPE;\nECE = 0.0025, DCA, 3 Seeds, 5 Độ dài"),
            ("3. Ablation, XAI & Tập ngoài 2", "Chứng minh không tầng nào thừa;\nZero-shot 8,761 mẫu dẫn đầu (0.9898)")
        ]),
    ]

    y0, h = 4.5, 46.0
    for x, w, title, hc, bg, bd, items in cols:
        rect = patches.FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.0,rounding_size=1.0",
                                      facecolor=bg, edgecolor=hc, linewidth=2.0, zorder=3)
        ax.add_patch(rect)
        hdr = patches.Rectangle((x, y0 + h - 5.5), w, 5.5, facecolor=hc, edgecolor=hc, zorder=4)
        ax.add_patch(hdr)
        ax.text(x + w / 2, y0 + h - 2.75, title, ha="center", va="center", fontsize=9.4, fontweight="bold", color="white", zorder=5)

        n = len(items)
        pad_x, pad_t, pad_b, gap = 2.0, 2.5, 2.5, 2.4
        sub_h = ((h - 5.5) - pad_t - pad_b - gap * (n - 1)) / n
        top_c = y0 + h - 5.5 - pad_t
        for st, sb in items:
            sy = top_c - sub_h
            sr = patches.FancyBboxPatch((x + pad_x, sy), w - 2 * pad_x, sub_h, boxstyle="round,pad=0.0,rounding_size=0.6",
                                        facecolor="white", edgecolor=bd, linewidth=1.3, zorder=5)
            ax.add_patch(sr)
            ax.text(x + w / 2, sy + sub_h - 1.6, st, ha="center", va="top", fontsize=8.8, fontweight="bold", color=hc, zorder=6)
            ax.text(x + w / 2, sy + (sub_h - 3.6) / 2 + 0.2, sb, ha="center", va="center", fontsize=8.1, color="#0F172A", linespacing=1.35, zorder=6)
            top_c = sy - gap

    mid_y = y0 + h / 2 - 2.0
    ax.annotate("", xy=(53.0, mid_y), xytext=(45.5, mid_y),
                arrowprops=dict(arrowstyle="-|>,head_width=0.7,head_length=1.0", color="#BE123C", lw=2.5, shrinkA=0, shrinkB=0), zorder=6)
    ax.annotate("", xy=(104.5, mid_y), xytext=(97.0, mid_y),
                arrowprops=dict(arrowstyle="-|>,head_width=0.7,head_length=1.0", color="#1D4ED8", lw=2.5, shrinkA=0, shrinkB=0), zorder=6)

    plt.tight_layout(pad=0.4)
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"SAVED GAPS TO OBJECTIVES: {output_path}")


if __name__ == "__main__":
    Path("artifacts/plots").mkdir(parents=True, exist_ok=True)
    draw_architecture_color()
    draw_eval_framework_color()
    draw_threshold_pipeline_color()
    draw_gaps_to_objectives_color()
