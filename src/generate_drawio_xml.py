import xml.etree.ElementTree as ET
from pathlib import Path


def generate_drawio(output_path: str = "artifacts/architecture_bw_ieee.drawio"):
    S = 8.5
    H_CANVAS = 84.0

    def px(x):
        return str(round(x * S))

    def pw(w):
        return str(round(w * S))

    def py_box(y_bot, h):
        return str(round((H_CANVAS - (y_bot + h)) * S))

    def ph(h):
        return str(round(h * S))

    def py_pt(y):
        return str(round((H_CANVAS - y) * S))

    mxfile = ET.Element("mxfile", host="app.diagrams.net", type="device")
    diagram = ET.SubElement(mxfile, "diagram", id="cascade3_bw", name="Cascade_3Stage_IEEE_BW")
    model = ET.SubElement(
        diagram, "mxGraphModel",
        dx="1420", dy="780", grid="1", gridSize="10", guides="1", tooltips="1",
        connect="1", arrows="1", fold="1", page="1", pageScale="1",
        pageWidth="1400", pageHeight="760", math="0", shadow="0"
    )
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", id="0")
    ET.SubElement(root, "mxCell", id="1", parent="0")

    cid = 10

    def next_id():
        nonlocal cid
        cid += 1
        return str(cid)

    def add_text(x, y_top, w, h, value, font_size=14, bold=True):
        cell_id = next_id()
        style = (
            f"text;html=1;align=center;verticalAlign=middle;whiteSpace=wrap;rounded=0;"
            f"fontFamily=Segoe UI;fontSize={font_size};fontStyle={'1' if bold else '0'};"
            f"fontColor=#111827;"
        )
        c = ET.SubElement(root, "mxCell", id=cell_id, value=value, style=style, vertex="1", parent="1")
        ET.SubElement(c, "mxGeometry", x=px(x), y=py_box(y_top - h, h), width=pw(w), height=ph(h), **{"as": "geometry"})
        return cell_id

    def add_group_box(x, y, w, h, title, body="", header_h=4.2, dashed=False, font_t=11, font_b=10):
        # Swimlane style in Draw.io gives exact header bar + crisp border!
        dash_str = "dashed=1;dashPattern=6 4;" if dashed else ""
        style = (
            f"swimlane;whiteSpace=wrap;html=1;startSize={round(header_h * S)};"
            f"rounded=1;arcSize=6;fillColor=#F3F4F6;strokeColor=#111827;strokeWidth=1.8;"
            f"swimlaneFillColor=#FFFFFF;fontFamily=Segoe UI;fontSize={font_t};fontStyle=1;"
            f"fontColor=#111827;collapsible=0;{dash_str}"
        )
        parent_id = next_id()
        c = ET.SubElement(root, "mxCell", id=parent_id, value=title, style=style, vertex="1", parent="1")
        ET.SubElement(c, "mxGeometry", x=px(x), y=py_box(y, h), width=pw(w), height=ph(h), **{"as": "geometry"})

        if body:
            body_id = next_id()
            bstyle = (
                f"text;html=1;align=center;verticalAlign=middle;whiteSpace=wrap;rounded=0;"
                f"fontFamily=Segoe UI;fontSize={font_b};fontColor=#1F2937;"
            )
            bc = ET.SubElement(root, "mxCell", id=body_id, value=body, style=bstyle, vertex="1", parent=parent_id)
            ET.SubElement(
                bc, "mxGeometry",
                x="6", y=str(round(header_h * S) + 4),
                width=str(round(w * S) - 12), height=str(round((h - header_h) * S) - 8),
                **{"as": "geometry"}
            )
        return parent_id

    def add_subbox(parent_id, parent_x, parent_y, parent_h, x, y, w, h, text, font_s=10):
        # Local coordinates inside parent swimlane
        lx = round((x - parent_x) * S)
        ly = round(((parent_y + parent_h) - (y + h)) * S)
        sub_id = next_id()
        style = (
            f"rounded=1;whiteSpace=wrap;html=1;arcSize=10;"
            f"fillColor=#FFFFFF;strokeColor=#4B5563;strokeWidth=1.2;"
            f"fontFamily=Segoe UI;fontSize={font_s};fontColor=#111827;"
        )
        c = ET.SubElement(root, "mxCell", id=sub_id, value=text, style=style, vertex="1", parent=parent_id)
        ET.SubElement(c, "mxGeometry", x=str(lx), y=str(ly), width=pw(w), height=ph(h), **{"as": "geometry"})
        return sub_id

    def add_diamond(cx, cy, rx, ry, text, font_s=9.5):
        did = next_id()
        style = (
            f"rhombus;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#111827;strokeWidth=1.6;"
            f"fontFamily=Segoe UI;fontSize={font_s};fontStyle=1;fontColor=#111827;"
        )
        c = ET.SubElement(root, "mxCell", id=did, value=text, style=style, vertex="1", parent="1")
        ET.SubElement(
            c, "mxGeometry",
            x=px(cx - rx), y=py_box(cy - ry, 2 * ry),
            width=pw(2 * rx), height=ph(2 * ry),
            **{"as": "geometry"}
        )
        return did

    def add_arrow(points, label="", dashed=False, lw=1.6, parent_id="1", relative_to=None):
        eid = next_id()
        dash_str = "dashed=1;dashPattern=6 4;" if dashed else ""
        style = (
            f"endArrow=block;endFill=1;html=1;rounded=0;edgeStyle=none;"
            f"strokeColor=#111827;strokeWidth={lw};{dash_str}"
            f"fontFamily=Segoe UI;fontSize=10;fontStyle=1;fontColor=#111827;"
            f"labelBackgroundColor=#FFFFFF;"
        )
        c = ET.SubElement(root, "mxCell", id=eid, value=label, style=style, edge="1", parent=parent_id)
        geom = ET.SubElement(c, "mxGeometry", relative="1", **{"as": "geometry"})

        def conv(pt):
            if relative_to is None:
                return px(pt[0]), py_pt(pt[1])
            px0, py0, ph0 = relative_to
            return str(round((pt[0] - px0) * S)), str(round(((py0 + ph0) - pt[1]) * S))

        sx, sy = conv(points[0])
        tx, ty = conv(points[-1])
        ET.SubElement(geom, "mxPoint", x=sx, y=sy, **{"as": "sourcePoint"})
        ET.SubElement(geom, "mxPoint", x=tx, y=ty, **{"as": "targetPoint"})
        if len(points) > 2:
            arr = ET.SubElement(geom, "Array", **{"as": "points"})
            for pt in points[1:-1]:
                wx, wy = conv(pt)
                ET.SubElement(arr, "mxPoint", x=wx, y=wy)
        return eid

    # Title
    add_text(10, 83.2, 140, 4.0, "KIẾN TRÚC MÔ HÌNH ĐỀ XUẤT: CASCADE NLP 3 TẦNG ĐA NHÁNH & KHÓA NGƯỠNG VALIDATION", font_size=15, bold=True)

    # Column 1: Input
    add_group_box(
        2, 34, 18, 17,
        "ĐẦU VÀO TRUY VẤN",
        "SQL / HTTP Payload<br>↓<br>URL-Decode &amp;<br>Chuẩn hóa chuỗi",
        header_h=4.0, font_t=10.5, font_b=10.5
    )

    # Column 2: Stage 1 & Branch 2
    p_s1 = add_group_box(26, 48, 24, 21, "NHÁNH 1 — TẦNG 1 (SIÊU TỐC)", header_h=4.2, font_t=10.5)
    add_subbox(p_s1, 26, 48, 21, 28, 57.5, 20, 5.2, "TF-IDF Ký tự (1–4 gram)<br>Chuẩn hóa sublinear_tf", font_s=9.5)
    add_subbox(p_s1, 26, 48, 21, 28, 49.5, 20, 6.2, "Modified-Huber Linear<br>+ Hiệu chuẩn Platt Sigmoid<br>(94,520 tham số | ~0.005 ms)", font_s=9.5)
    add_arrow([(38, 57.5), (38, 55.7)], lw=1.2, parent_id=p_s1, relative_to=(26, 48, 21))

    p_b2 = add_group_box(26, 13, 24, 19, "NHÁNH 2 — MÃ HÓA CHUỖI", header_h=4.2, font_t=10.5)
    add_subbox(p_b2, 26, 13, 19, 28, 21.5, 20, 5.0, "Char Tokenizer &amp; Padding<br>(Độ dài tối đa L = 200)", font_s=9.5)
    add_subbox(p_b2, 26, 13, 19, 28, 14.5, 20, 5.2, "Kích hoạt có điều kiện<br>khi P1 trong (0.02–0.75)", font_s=9.5)
    add_arrow([(38, 21.5), (38, 19.7)], lw=1.2, parent_id=p_b2, relative_to=(26, 13, 19))

    # Diamond 1
    add_diamond(59.5, 58.5, 6.2, 5.2, "P1 rõ ràng?<br>≤0.02 | ≥0.75", font_s=9.2)

    # Column 3: Stage 2 & Stage 3
    p_s2 = add_group_box(73, 47, 34, 22, "TẦNG 2 — SE-TextCNN (113,793 tham số)", header_h=4.2, font_t=10.5)
    add_subbox(p_s2, 73, 47, 22, 75, 58.2, 30, 5.2, "Multi-scale Conv1D (k = 2, 3, 4, 5) + MaxPool", font_s=9.5)
    add_subbox(p_s2, 73, 47, 22, 75, 52.8, 30, 4.2, "Squeeze-and-Excitation Channel Attention", font_s=9.5)
    add_subbox(p_s2, 73, 47, 22, 75, 48.2, 30, 3.6, "Hợp nhất mềm: P12 = 0.55×P1 + 0.45×P2", font_s=9.5)
    add_arrow([(90, 58.2), (90, 57.0)], lw=1.2, parent_id=p_s2, relative_to=(73, 47, 22))
    add_arrow([(90, 52.8), (90, 51.8)], lw=1.2, parent_id=p_s2, relative_to=(73, 47, 22))

    # Diamond 2
    add_diamond(116.5, 58.0, 6.2, 5.2, "P12 rõ ràng?<br>≤0.22 | ≥0.68", font_s=9.2)

    p_s3 = add_group_box(73, 12, 34, 22, "TẦNG 3 — ModernBERT-RoPE (106,049 tham số)", header_h=4.2, font_t=9.8)
    add_subbox(p_s3, 73, 12, 22, 75, 23.2, 30, 5.2, "Subword Patch Conv + Pre-RMSNorm", font_s=9.5)
    add_subbox(p_s3, 73, 12, 22, 75, 17.8, 30, 4.2, "RoPE Multi-Head Self-Attention + GeGLU", font_s=9.5)
    add_subbox(p_s3, 73, 12, 22, 75, 13.2, 30, 3.6, "Hợp nhất 3 tầng: 0.50P1 + 0.30P2 + 0.20P3", font_s=9.5)
    add_arrow([(90, 23.2), (90, 22.0)], lw=1.2, parent_id=p_s3, relative_to=(73, 12, 22))
    add_arrow([(90, 17.8), (90, 16.8)], lw=1.2, parent_id=p_s3, relative_to=(73, 12, 22))

    # Column 4: Output & Validation Guard
    add_group_box(
        130, 44, 28, 24,
        "CHỐT NGƯỠNG &amp; ĐẦU RA",
        "• Tầng 1 duyệt sớm: 96.63%<br>"
        "• Tầng 2 giải quyết: 3.30%<br>"
        "• Tầng 3 xử lý ca biên: 0.07%<br>"
        "---------------------------------<br>"
        "<b>Ngưỡng khóa Validation = 0.195</b><br>"
        "P ≥ 0.195 → SQL Injection (1)<br>"
        "P &lt; 0.195 → Truy vấn sạch (0)",
        header_h=4.2, font_t=10.5, font_b=10.0
    )

    add_group_box(
        130, 12, 28, 20,
        "CHỐNG RÒ RỈ QUY TRÌNH",
        "1. Khử trùng &amp; Gom 25,086 cụm<br>"
        "khung SQL (0% rò rỉ liên tập)<br>"
        "2. Tối ưu ngưỡng CHỈ trên Validation<br>"
        "3. Đóng băng ngưỡng 0.195 sang<br>"
        "Test &amp; Tập độc lập thứ 2",
        header_h=4.2, dashed=True, font_t=10.2, font_b=9.8
    )

    # Exact Orthogonal Arrows (ZERO crossings!)
    add_arrow([(20, 45.0), (23, 45.0), (23, 58.5), (26, 58.5)], label="Nhánh 1")
    add_arrow([(20, 40.0), (23, 40.0), (23, 22.5), (26, 22.5)], label="Nhánh 2")
    add_arrow([(50, 58.5), (53.3, 58.5)])
    add_arrow([(59.5, 63.7), (59.5, 74.5), (144, 74.5), (144, 68.0)], label="Có — Duyệt sớm Tầng 1 (96.63%)")
    add_arrow([(65.7, 58.5), (73, 58.5)], label="Nghi vấn")
    add_arrow([(50, 22.5), (69.5, 22.5), (69.5, 52.5), (73, 52.5)], label="Tensor chuỗi")
    add_arrow([(69.5, 22.5), (73, 22.5)])
    add_arrow([(107, 58.0), (110.3, 58.0)])
    add_arrow([(122.7, 58.0), (130, 58.0)], label="3.30%")
    add_arrow([(116.5, 52.8), (116.5, 40.5), (90, 40.5), (90, 34.0)], label="Ca khó (0.07%)")
    add_arrow([(107, 22.5), (126.5, 22.5), (126.5, 49.5), (130, 49.5)], label="P123")
    add_arrow([(144, 32.0), (144, 44.0)], label="Khóa ngưỡng", dashed=True)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(mxfile)
    ET.indent(tree, space="  ")
    tree.write(out, encoding="utf-8", xml_declaration=True)
    print(f"SAVED DRAWIO XML: {out.resolve()}")


if __name__ == "__main__":
    generate_drawio()
