import matplotlib.pyplot as plt
import matplotlib.patches as patches


def draw_bw_architecture(output_path: str = "artifacts/plots/architecture_bw_ieee.png"):
    fig, ax = plt.subplots(figsize=(15.5, 8.0), dpi=300)
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 84)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    BLACK = "#111827"
    DARK = "#1F2937"
    GRAY_BG = "#F3F4F6"
    GRAY_LINE = "#4B5563"

    def draw_box(x, y, w, h, title, lines, header_h=4.2, dashed=False, fill="white", fs_t=9.2, fs_b=8.2):
        # Outer rectangle
        ls = "--" if dashed else "-"
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.9",
            facecolor=fill, edgecolor=BLACK, linewidth=1.6, linestyle=ls, zorder=3
        )
        ax.add_patch(rect)
        # Subtle light-gray header bar (monochrome)
        if header_h > 0:
            hdr = patches.Rectangle(
                (x, y + h - header_h), w, header_h,
                facecolor=GRAY_BG, edgecolor=BLACK, linewidth=1.2, zorder=4
            )
            ax.add_patch(hdr)
            ax.text(
                x + w / 2, y + h - header_h / 2, title,
                ha="center", va="center", fontsize=fs_t, fontweight="bold", color=BLACK, zorder=5
            )
            body_center_y = y + (h - header_h) / 2
        else:
            ax.text(
                x + w / 2, y + h - 2.3, title,
                ha="center", va="top", fontsize=fs_t, fontweight="bold", color=BLACK, zorder=5
            )
            body_center_y = y + h / 2 - 1.5

        ax.text(
            x + w / 2, body_center_y, lines,
            ha="center", va="center", fontsize=fs_b, color=DARK, linespacing=1.35, zorder=5
        )

    def draw_subbox(x, y, w, h, text, fs=7.8):
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.5",
            facecolor="white", edgecolor=GRAY_LINE, linewidth=1.1, zorder=5
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color=BLACK, linespacing=1.25, zorder=6)

    def draw_diamond(cx, cy, rx, ry, text, fs=7.8):
        pts = [(cx, cy + ry), (cx + rx, cy), (cx, cy - ry), (cx - rx, cy)]
        poly = patches.Polygon(pts, closed=True, facecolor="white", edgecolor=BLACK, linewidth=1.5, zorder=4)
        ax.add_patch(poly)
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, fontweight="bold", color=BLACK, zorder=5)

    def ortho_arrow(points, label="", label_pos=None, dashed=False, lw=1.5):
        ls = "--" if dashed else "-"
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        # Draw all segments except the last tip
        if len(points) > 2:
            ax.plot(xs[:-1], ys[:-1], color=BLACK, linewidth=lw, linestyle=ls, solid_joinstyle="miter", zorder=2)
        # Draw final segment with crisp arrowhead
        ax.annotate(
            "", xy=points[-1], xytext=points[-2],
            arrowprops=dict(
                arrowstyle="-|>,head_width=0.45,head_length=0.7",
                color=BLACK, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0
            ),
            zorder=2
        )
        if label and label_pos:
            ax.text(
                label_pos[0], label_pos[1], label,
                ha="center", va="center", fontsize=7.8, fontweight="bold", color=BLACK,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.95),
                zorder=7
            )

    # 1-Line Clean Title
    ax.text(
        80, 81.0,
        "KIẾN TRÚC MÔ HÌNH ĐỀ XUẤT: CASCADE NLP 3 TẦNG ĐA NHÁNH & KHÓA NGƯỠNG VALIDATION",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color=BLACK
    )

    # ------------------------------------------------------------------
    # COLUMN 1: INPUT & PREPROCESSING
    # ------------------------------------------------------------------
    draw_box(
        2, 34, 18, 17,
        "ĐẦU VÀO TRUY VẤN",
        "SQL / HTTP Payload\n↓\nURL-Decode &\nChuẩn hóa chuỗi",
        header_h=4.0, fs_t=8.8, fs_b=8.2
    )

    # ------------------------------------------------------------------
    # COLUMN 2: BRANCH 1 (STAGE 1) & BRANCH 2 (TOKENIZER/EMBEDDING)
    # ------------------------------------------------------------------
    # Stage 1 container
    draw_box(
        26, 48, 24, 21,
        "NHÁNH 1 — TẦNG 1 (SIÊU TỐC)",
        "",
        header_h=4.2, fs_t=8.8
    )
    draw_subbox(28, 57.5, 20, 5.2, "TF-IDF Ký tự (1–4 gram)\nChuẩn hóa sublinear_tf")
    draw_subbox(28, 49.5, 20, 6.2, "Modified-Huber Linear\n+ Hiệu chuẩn Platt Sigmoid\n(94,520 tham số | ~0.005 ms)")
    ortho_arrow([(38, 57.5), (38, 55.7)], lw=1.2)

    # Branch 2: Sequence Encoding container
    draw_box(
        26, 13, 24, 19,
        "NHÁNH 2 — MÃ HÓA CHUỖI",
        "",
        header_h=4.2, fs_t=8.8
    )
    draw_subbox(28, 21.5, 20, 5.0, "Char Tokenizer & Padding\n(Độ dài tối đa L = 200)")
    draw_subbox(28, 14.5, 20, 5.2, "Kích hoạt có điều kiện\nkhi P1 trong (0.02–0.75)")
    ortho_arrow([(38, 21.5), (38, 19.7)], lw=1.2)

    # Decision Diamond 1 (after Stage 1)
    draw_diamond(59.5, 58.5, 6.2, 5.2, "P1 rõ ràng?\n≤0.02 | ≥0.75", fs=7.2)

    # ------------------------------------------------------------------
    # COLUMN 3: STAGE 2 (SE-TextCNN) & STAGE 3 (ModernBERT-RoPE)
    # ------------------------------------------------------------------
    # Stage 2 container
    draw_box(
        73, 47, 34, 22,
        "TẦNG 2 — SE-TextCNN (113,793 tham số)",
        "",
        header_h=4.2, fs_t=8.8
    )
    draw_subbox(75, 58.2, 30, 5.2, "Multi-scale Conv1D (k = 2, 3, 4, 5) + MaxPool")
    draw_subbox(75, 52.8, 30, 4.2, "Squeeze-and-Excitation Channel Attention")
    draw_subbox(75, 48.2, 30, 3.6, "Hợp nhất mềm: P12 = 0.55×P1 + 0.45×P2")
    ortho_arrow([(90, 58.2), (90, 57.0)], lw=1.1)
    ortho_arrow([(90, 52.8), (90, 51.8)], lw=1.1)

    # Decision Diamond 2 (after Stage 2)
    draw_diamond(116.5, 58.0, 6.2, 5.2, "P12 rõ ràng?\n≤0.22 | ≥0.68", fs=7.2)

    # Stage 3 container
    draw_box(
        73, 12, 34, 22,
        "TẦNG 3 — ModernBERT-RoPE (106,049 tham số)",
        "",
        header_h=4.2, fs_t=8.1
    )
    draw_subbox(75, 23.2, 30, 5.2, "Subword Patch Conv + Pre-RMSNorm")
    draw_subbox(75, 17.8, 30, 4.2, "RoPE Multi-Head Self-Attention + GeGLU")
    draw_subbox(75, 13.2, 30, 3.6, "Hợp nhất 3 tầng: 0.50P1 + 0.30P2 + 0.20P3")
    ortho_arrow([(90, 23.2), (90, 22.0)], lw=1.1)
    ortho_arrow([(90, 17.8), (90, 16.8)], lw=1.1)

    # ------------------------------------------------------------------
    # COLUMN 4: THRESHOLD GATE / OUTPUT & VALIDATION GUARD
    # ------------------------------------------------------------------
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
        header_h=4.2, fs_t=8.8, fs_b=8.0
    )

    draw_box(
        130, 12, 28, 20,
        "CHỐNG RÒ RỈ QUY TRÌNH",
        "1. Khử trùng & Gom 25,086 cụm\n"
        "   khung SQL (0% rò rỉ liên tập)\n"
        "2. Tối ưu ngưỡng CHỈ trên Validation\n"
        "3. Đóng băng ngưỡng 0.195 sang\n"
        "   Test & Tập độc lập thứ 2",
        header_h=4.2, dashed=True, fs_t=8.6, fs_b=7.9
    )

    # ------------------------------------------------------------------
    # ORTHOGONAL WIRES (ZERO CROSSINGS, ZERO OVERLAPS)
    # ------------------------------------------------------------------
    # 1. Input -> Branch 1 (Stage 1)
    ortho_arrow([(20, 45.0), (23, 45.0), (23, 58.5), (26, 58.5)],
                label="Nhánh 1", label_pos=(22.5, 62.5))

    # 2. Input -> Branch 2 (Char Embedding)
    ortho_arrow([(20, 40.0), (23, 40.0), (23, 22.5), (26, 22.5)],
                label="Nhánh 2", label_pos=(22.5, 19.0))

    # 3. Stage 1 -> Diamond 1
    ortho_arrow([(50, 58.5), (53.3, 58.5)])

    # 4. Diamond 1 (YES 96.63%) -> Top bypass corridor -> Output Gate TOP
    ortho_arrow([(59.5, 63.7), (59.5, 74.5), (144, 74.5), (144, 68.0)],
                label="Có — Duyệt sớm Tầng 1 (96.63%)", label_pos=(101, 74.5))

    # 5. Diamond 1 (NO — Nghi vấn) -> Stage 2
    ortho_arrow([(65.7, 58.5), (73, 58.5)],
                label="Nghi vấn", label_pos=(69.3, 61.2))

    # 6. Branch 2 (Embedding) -> splits cleanly at x = 69 -> Stage 2 & Stage 3
    #    Segment to Stage 2 enters at y = 52.5 (below Diamond 1 arrow at y = 58.5 -> zero crossing!)
    ortho_arrow([(50, 22.5), (69.5, 22.5), (69.5, 52.5), (73, 52.5)],
                label="Tensor chuỗi", label_pos=(60.5, 24.8))
    #    Branch directly to Stage 3 along y = 22.5
    ortho_arrow([(69.5, 22.5), (73, 22.5)])

    # 7. Stage 2 -> Diamond 2
    ortho_arrow([(107, 58.0), (110.3, 58.0)])

    # 8. Diamond 2 (YES 3.30%) -> Output Gate LEFT (upper)
    ortho_arrow([(122.7, 58.0), (130, 58.0)],
                label="3.30%", label_pos=(126.3, 60.5))

    # 9. Diamond 2 (NO 0.07% — Ca khó) -> clean middle corridor y = 40.5 -> Stage 3 TOP
    ortho_arrow([(116.5, 52.8), (116.5, 40.5), (90, 40.5), (90, 34.0)],
                label="Ca khó (0.07%)", label_pos=(103.5, 40.5))

    # 10. Stage 3 -> Output Gate LEFT (lower, x = 126.5 is right of 116.5 -> zero crossing!)
    ortho_arrow([(107, 22.5), (126.5, 22.5), (126.5, 49.5), (130, 49.5)],
                label="P123", label_pos=(117.5, 24.8))

    # 11. Validation Guard -> Output Gate BOTTOM (dashed)
    ortho_arrow([(144, 32.0), (144, 44.0)],
                label="Khóa ngưỡng", label_pos=(144, 38.0), dashed=True)

    plt.tight_layout(pad=0.4)
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"SAVED BW ARCHITECTURE: {output_path}")


if __name__ == "__main__":
    draw_bw_architecture()
