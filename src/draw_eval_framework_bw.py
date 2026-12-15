import matplotlib.pyplot as plt
import matplotlib.patches as patches


def draw_eval_framework_bw(output_path: str = "artifacts/plots/eval_framework_bw_3col.png"):
    fig, ax = plt.subplots(figsize=(14.5, 6.4), dpi=300)
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 66)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    BLACK = "#111827"
    DARK = "#1F2937"
    GRAY_BG = "#F3F4F6"
    GRAY_LINE = "#4B5563"

    def draw_col_box(x, y, w, h, title, items, header_h=5.2):
        # Outer column container
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.0,rounding_size=1.0",
            facecolor="white", edgecolor=BLACK, linewidth=1.7, zorder=3
        )
        ax.add_patch(rect)

        # Header strip
        hdr = patches.Rectangle(
            (x, y + h - header_h), w, header_h,
            facecolor=GRAY_BG, edgecolor=BLACK, linewidth=1.3, zorder=4
        )
        ax.add_patch(hdr)
        ax.text(
            x + w / 2, y + h - header_h / 2, title,
            ha="center", va="center", fontsize=9.8, fontweight="bold", color=BLACK, zorder=5
        )

        # Sub-boxes inside column
        n = len(items)
        pad_x = 2.2
        pad_top = 2.4
        pad_bot = 2.4
        gap = 2.2
        avail_h = (h - header_h) - pad_top - pad_bot - gap * (n - 1)
        sub_h = avail_h / n
        top_cursor = y + h - header_h - pad_top

        for idx, (sub_t, sub_b) in enumerate(items):
            sy = top_cursor - sub_h
            srect = patches.FancyBboxPatch(
                (x + pad_x, sy), w - 2 * pad_x, sub_h,
                boxstyle="round,pad=0.0,rounding_size=0.6",
                facecolor="white", edgecolor=GRAY_LINE, linewidth=1.15, zorder=5
            )
            ax.add_patch(srect)
            ax.text(
                x + w / 2, sy + sub_h - 1.5, sub_t,
                ha="center", va="top", fontsize=8.8, fontweight="bold", color=BLACK, zorder=6
            )
            ax.text(
                x + w / 2, sy + (sub_h - 3.6) / 2 + 0.3, sub_b,
                ha="center", va="center", fontsize=8.0, color=DARK, linespacing=1.32, zorder=6
            )
            top_cursor = sy - gap

    def arrow_h(x1, x2, y):
        ax.annotate(
            "", xy=(x2, y), xytext=(x1, y),
            arrowprops=dict(
                arrowstyle="-|>,head_width=0.55,head_length=0.85",
                color=BLACK, lw=1.8, shrinkA=0, shrinkB=0
            ),
            zorder=6
        )

    # Single-line clean title
    ax.text(
        75, 62.5,
        "KHUNG KIỂM ĐỊNH THỐNG KÊ HIỆN ĐẠI & ĐÁNH GIÁ TOÀN DIỆN ĐỘ TIN CẬY",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color=BLACK
    )

    # 3 Equal Columns
    col_w = 43.0
    col_h = 44.0
    col_y = 13.5
    x1 = 3.5
    x2 = x1 + col_w + 7.0   # 53.5
    x3 = x2 + col_w + 7.0   # 103.5

    draw_col_box(
        x1, col_y, col_w, col_h,
        "1. KIỂM ĐỊNH THỐNG KÊ HIỆN ĐẠI",
        [
            ("Fast DeLong U-Statistic",
             "Tính phương sai giải tích chính xác\nvà khoảng tin cậy 95% cho chênh lệch AUROC\n(không dùng Bootstrap cổ điển)"),
            ("Newcombe Score + Hoán vị Ghép cặp",
             "Khoảng tin cậy 95% độ chính xác tại ngưỡng khóa,\n10,000 lần hoán vị + hiệu chỉnh Holm–Bonferroni"),
            ("Hậu nghiệm Bayes (ROPE ±0.02%)",
             "Mô hình Dirichlet-Multinomial tính trực tiếp\nxác suất Cascade 3 Tầng vượt trội từng Baseline")
        ]
    )

    draw_col_box(
        x2, col_y, col_w, col_h,
        "2. ĐỘ TIN CẬY XÁC SUẤT & DCA",
        [
            ("Hiệu chuẩn Xác suất (ECE / Brier)",
             "Đo mức khớp giữa xác suất dự báo và thực tế\n(độc lập ngưỡng khóa), bảo chứng căn cứ\nchuyển tầng trong hệ thống Cascade"),
            ("Đường cong Quyết định (DCA)",
             "Định lượng lợi ích ròng (Net Benefit)\nkhi chặn tấn công SQLi trên toàn dải ngưỡng,\nso với chiến lược Chặn hết / Không chặn"),
            ("Khóa Ngưỡng Validation Nhất Quán",
             "Tối ưu ngưỡng riêng trên Validation (0.195),\nđóng băng tuyệt đối khi chấm Test và Tập ngoài")
        ]
    )

    draw_col_box(
        x3, col_y, col_w, col_h,
        "3. BỀN VỮNG & GIẢI THÍCH XAI",
        [
            ("Độ ổn định (3 Seeds & 5 Nhóm độ dài)",
             "Huấn luyện lặp lại với 3 seed {11, 22, 33}\nvà kiểm tra hiệu năng từ payload cực ngắn\n(1–30 ký tự) đến truy vấn phức tạp (>180 ký tự)"),
            ("Nghiên cứu Cắt bỏ (Ablation Study)",
             "Đo đóng góp riêng của từng tầng lọc và\ncơ chế hợp nhất xác suất mềm để chứng minh\nkhông có thành phần nào dư thừa"),
            ("Giải thích Hậu kiểm & Tập ngoài thứ 2",
             "Che khuất từng token (Occlusion) chứng minh\nhọc đúng cú pháp SQLi + kiểm chứng chéo\ntrên 8,761 mẫu độc lập (0% trùng lặp)")
        ]
    )

    # Clean horizontal arrows connecting the 3 pillars
    mid_y = col_y + col_h / 2 - 2.0
    arrow_h(x1 + col_w, x2, mid_y)
    arrow_h(x2 + col_w, x3, mid_y)

    # Bottom summary bar (dashed monochrome frame)
    bot_rect = patches.FancyBboxPatch(
        (3.5, 2.5), 143.0, 7.2,
        boxstyle="round,pad=0.0,rounding_size=0.8",
        facecolor=GRAY_BG, edgecolor=BLACK, linewidth=1.4, linestyle="--", zorder=3
    )
    ax.add_patch(bot_rect)
    ax.text(
        75, 6.1,
        "MỤC TIÊU TỔNG THỂ:  Chứng minh hiệu năng vượt trội một cách công bằng, minh bạch, ổn định và sẵn sàng triển khai thực tế",
        ha="center", va="center", fontsize=9.3, fontweight="bold", color=BLACK, zorder=5
    )

    # Clean vertical connectors from each pillar down to summary bar
    for cx in [x1 + col_w / 2, x2 + col_w / 2, x3 + col_w / 2]:
        ax.annotate(
            "", xy=(cx, 9.7), xytext=(cx, col_y),
            arrowprops=dict(
                arrowstyle="-|>,head_width=0.45,head_length=0.65",
                color=BLACK, lw=1.4, shrinkA=0, shrinkB=0
            ),
            zorder=4
        )

    plt.tight_layout(pad=0.4)
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"SAVED EVAL FRAMEWORK BW: {output_path}")


if __name__ == "__main__":
    draw_eval_framework_bw()
