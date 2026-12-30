"""Sinh các hình draw.io cho slide theo cùng bảng màu với deck mẫu.

Chạy từ gốc repo: python report/scripts/build_diagrams.py
Kết quả: report/diagrams/<tên>.drawio, sau đó xuất PNG bằng report/scripts/export_diagrams.sh
"""
from pathlib import Path
from xml.sax.saxutils import quoteattr

OUT = Path(__file__).resolve().parents[1] / "diagrams"

NAVY = "#243746"
TEAL = "#3E8A83"
BG = "#F7F4EF"
BLUE = ("#DCE7F2", "#8FAECB")
PEACH = ("#F6DFD2", "#D9A688")
GREEN = ("#DFE8D8", "#93AD85")
LAV = ("#E6DFF0", "#AE9CC8")
GRAY = ("#ECE8E2", "#B9B2A8")
WHITE = ("#FFFFFF", "#B9B2A8")
TEALBOX = ("#3E8A83", "#3E8A83")
NAVYBOX = ("#243746", "#243746")
RED = ("#F3C9C2", "#C9675A")
FONT = "Noto Sans"


class Diagram:
    def __init__(self, name, width, height):
        self.name, self.width, self.height = name, width, height
        self.cells, self.n = [], 1

    def _id(self):
        self.n += 1
        return f"c{self.n}"

    def box(self, x, y, w, h, text="", color=BLUE, size=20, bold=False, font_color=NAVY,
            shape="rounded=1;arcSize=12;", align="center", valign="middle", extra=""):
        cid = self._id()
        fill, stroke = color
        style = (f"{shape}whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};strokeWidth=2;"
                 f"fontFamily={FONT};fontSize={size};fontColor={font_color};align={align};"
                 f"verticalAlign={valign};spacing=8;{'fontStyle=1;' if bold else ''}{extra}")
        self.cells.append(f'<mxCell id="{cid}" value={quoteattr(text)} style="{style}" vertex="1" parent="1">'
                          f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        return cid

    def text(self, x, y, w, h, text, size=18, color=NAVY, bold=False, align="center", italic=False):
        style_bits = (1 if bold else 0) + (2 if italic else 0)
        return self.box(x, y, w, h, text, ("none", "none"), size, False, color, shape="text;",
                        align=align, extra=f"fontStyle={style_bits};")

    def circle(self, x, y, d, text="", color=BLUE, size=16, font_color=NAVY, bold=False):
        return self.box(x, y, d, d, text, color, size, bold, font_color, shape="ellipse;")

    def edge(self, src, dst, label="", color=NAVY, width=2.5, dashed=False, size=16,
             style="edgeStyle=orthogonalEdgeStyle;rounded=1;", end="block", exit=None, entry=None):
        cid = self._id()
        ports = ""
        if exit:
            ports += f"exitX={exit[0]};exitY={exit[1]};exitDx=0;exitDy=0;"
        if entry:
            ports += f"entryX={entry[0]};entryY={entry[1]};entryDx=0;entryDy=0;"
        s = (f"{style}html=1;strokeColor={color};strokeWidth={width};endArrow={end};endFill=1;"
             f"fontFamily={FONT};fontSize={size};fontColor={NAVY};labelBackgroundColor={BG};"
             f"{'dashed=1;' if dashed else ''}{ports}")
        self.cells.append(f'<mxCell id="{cid}" value={quoteattr(label)} style="{s}" edge="1" parent="1" '
                          f'source="{src}" target="{dst}"><mxGeometry relative="1" as="geometry"/></mxCell>')
        return cid

    def arrow(self, x1, y1, x2, y2, color=NAVY, width=2.5, label="", dashed=False):
        cid = self._id()
        s = (f"html=1;strokeColor={color};strokeWidth={width};endArrow=block;endFill=1;fontFamily={FONT};"
             f"fontSize=16;fontColor={NAVY};labelBackgroundColor={BG};{'dashed=1;' if dashed else ''}")
        self.cells.append(f'<mxCell id="{cid}" value={quoteattr(label)} style="{s}" edge="1" parent="1">'
                          f'<mxGeometry relative="1" as="geometry"><mxPoint x="{x1}" y="{y1}" as="sourcePoint"/>'
                          f'<mxPoint x="{x2}" y="{y2}" as="targetPoint"/></mxGeometry></mxCell>')
        return cid

    def save(self):
        body = "".join(self.cells)
        xml = (f'<mxfile><diagram name="{self.name}"><mxGraphModel dx="0" dy="0" grid="0" page="0" '
               f'pageWidth="{self.width}" pageHeight="{self.height}" background="{BG}">'
               f'<root><mxCell id="0"/><mxCell id="1" parent="0"/>{body}</root></mxGraphModel></diagram></mxfile>')
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{self.name}.drawio").write_text(xml, encoding="utf-8")


def apk_structure():
    d = Diagram("01-apk-structure", 1500, 640)
    d.box(40, 40, 620, 560, "", GRAY)
    d.box(40, 40, 620, 70, "application.apk", NAVYBOX, 26, True, "#FFFFFF")
    rows = [
        ("AndroidManifest.xml", "Quyền · thành phần · intent", LAV, True),
        ("classes.dex · classes2.dex", "Mã bytecode của ứng dụng", BLUE, True),
        ("res/ · assets/", "Giao diện · tài nguyên", GREEN, False),
        ("lib/", "Thư viện native (.so)", PEACH, False),
        ("META-INF/", "Chữ ký · metadata", WHITE, False),
    ]
    ids = {}
    for i, (name, desc, color, used) in enumerate(rows):
        y = 135 + i * 92
        ids[name] = d.box(70, y, 560, 76, f"<b>{name}</b><br><span style='font-size:17px'>{desc}</span>",
                          color, 21, extra="strokeWidth=3;" if used else "")
    target = d.box(900, 210, 520, 200,
                   "<b>Phân tích tĩnh</b><br><span style='font-size:19px'>Không cần chạy ứng dụng<br>"
                   "Trích đặc trưng từ Manifest và DEX</span>", TEALBOX, 26, font_color="#FFFFFF")
    d.edge(ids["AndroidManifest.xml"], target, color=TEAL, width=3, entry=(0, 0.3))
    d.edge(ids["classes.dex · classes2.dex"], target, color=TEAL, width=3, entry=(0, 0.7))
    d.save()


def gnn_message_passing():
    d = Diagram("02-gnn-message-passing", 1600, 640)
    d.text(40, 20, 560, 40, "① Truyền thông điệp giữa các node", 22, bold=True)
    d.box(40, 70, 560, 530, "", WHITE)
    center = d.circle(275, 270, 90, "v", TEALBOX, 26, "#FFFFFF", True)
    pos = [(120, 110), (440, 110), (80, 380), (460, 380), (285, 440)]
    for i, (x, y) in enumerate(pos):
        n = d.circle(x, y, 70, f"u{i + 1}", BLUE, 20)
        d.edge(n, center, color=TEAL, width=3, style="")
    d.text(60, 545, 520, 40, "h<sub>v</sub> ← tổng hợp h<sub>u</sub> của láng giềng · lặp L lớp", 18)
    pool = d.box(690, 230, 330, 160, "<b>② Gộp toàn đồ thị</b><br>mean · max", LAV, 22)
    cls = d.box(1110, 230, 220, 160, "<b>③ Phân loại</b><br>MLP", PEACH, 22)
    out = d.box(1390, 250, 180, 120, "Mã độc<br>/ Lành tính", NAVYBOX, 22, True, "#FFFFFF")
    d.arrow(600, 310, 690, 310, TEAL, 3)
    d.edge(pool, cls, color=TEAL, width=3)
    d.edge(cls, out, color=TEAL, width=3)
    d.save()


def pipeline():
    d = Diagram("03-apk-to-gnn", 1700, 470)
    a = d.box(30, 130, 210, 150, "<b>APK</b>", GRAY, 26)
    b = d.box(320, 130, 260, 150, "<b>Phân tích tĩnh</b><br>DEX bytecode", BLUE, 22)
    c = d.box(660, 110, 330, 190, "<b>Đồ thị lời gọi hàm</b><br>node = method<br>cạnh = lời gọi", LAV, 22)
    g = d.box(1070, 130, 220, 150, "<b>GNN</b><br>học cấu trúc", TEALBOX, 24, font_color="#FFFFFF")
    o1 = d.box(1380, 60, 300, 120, "<b>Phát hiện</b><br>mã độc / lành tính", PEACH, 22)
    o2 = d.box(1380, 230, 300, 120, "<b>Giải thích</b><br>concept · method", GREEN, 22)
    for s, t in [(a, b), (b, c), (c, g)]:
        d.edge(s, t, color=TEAL, width=3)
    d.edge(g, o1, color=TEAL, width=3)
    d.edge(g, o2, color=TEAL, width=3)
    d.text(640, 330, 370, 90, "Giữ quan hệ gọi hàm mà vector đặc trưng làm mất", 19, italic=True)
    d.save()


def problem():
    d = Diagram("04-problem", 1700, 620)
    d.text(40, 10, 400, 40, "Trục thời gian", 20, bold=True, align="left")
    d.box(40, 60, 700, 90, "<b>2019 – 2021</b> · Huấn luyện", BLUE, 22)
    d.box(750, 60, 260, 90, "<b>2022</b> · Khóa ngưỡng", LAV, 22)
    d.box(1020, 60, 640, 90, "<b>2023 – 2026</b> · Kiểm tra APK chưa từng thấy", PEACH, 22)
    d.arrow(40, 175, 1660, 175, TEAL, 3)
    inp = d.box(40, 260, 330, 200, "<b>Đầu vào</b><br>Đồ thị lời gọi hàm<br>của APK mới", GRAY, 22)
    m = d.box(520, 260, 400, 200, "<b>Một mô hình GNN</b><br>huấn luyện trên quá khứ", TEALBOX, 24,
              font_color="#FFFFFF")
    o1 = d.box(1080, 230, 580, 125, "<b>Phát hiện:</b> có phải mã độc?<br>"
                                     "<span style='font-size:18px'>Bền vững theo thời gian</span>", PEACH, 22)
    o2 = d.box(1080, 375, 580, 125, "<b>Giải thích:</b> vì sao?<br>"
                                     "<span style='font-size:18px'>Trung thực · ổn định giữa các lần huấn luyện</span>",
               GREEN, 22)
    d.edge(inp, m, color=TEAL, width=3)
    d.edge(m, o1, color=TEAL, width=3)
    d.edge(m, o2, color=TEAL, width=3)
    d.save()


def temporal_split():
    d = Diagram("05-temporal-split", 1700, 560)
    d.box(40, 60, 760, 130, "<b>Huấn luyện</b><br>2019 – 2021 · 8.368 APK", BLUE, 24)
    d.box(810, 60, 250, 130, "<b>Validation</b><br>2022 · 584 APK<br><span style='font-size:17px'>284 mã độc</span>", LAV, 24)
    d.box(1070, 60, 590, 130, "<b>Kiểm tra</b><br>2023 – 2026 · 903 APK", PEACH, 24)
    years = [("2023", 372, 157), ("2024", 97, 46), ("2025", 256, 124), ("2026", 178, 89)]
    x = 1070
    for year, total, mal in years:
        w = 140
        d.box(x, 205, w, 110, f"<b>{year}</b><br>{total} APK<br><span style='font-size:15px'>{mal} mã độc</span>",
              WHITE, 18)
        x += w + 10
    d.arrow(40, 345, 1660, 345, TEAL, 3, "")
    d.text(1540, 350, 130, 30, "thời gian", 16, TEAL, italic=True)
    d.text(40, 380, 760, 110, "Học tham số mô hình<br>Học từ điển đặc trưng (vocabulary)", 19)
    d.text(810, 380, 250, 110, "Khóa ngưỡng max-F1<br>Hiệu chỉnh xác suất", 19)
    d.text(1070, 380, 590, 110, "Chỉ đánh giá<br>Không chỉnh mô hình theo kết quả", 19)
    d.save()


def static_analysis():
    d = Diagram("06-static-analysis", 1700, 600)
    apk = d.box(40, 230, 200, 130, "<b>APK</b>", GRAY, 26)
    sa = d.box(310, 230, 250, 130, "<b>Phân tích tĩnh</b>", TEALBOX, 24, font_color="#FFFFFF")
    man = d.box(640, 70, 440, 170, "<b>AndroidManifest.xml</b><br>Quyền · Thành phần<br>Intent · Cấu hình", LAV, 22)
    dex = d.box(640, 350, 440, 170, "<b>DEX bytecode</b><br>Opcode · API<br>Method · Lời gọi hàm", BLUE, 22)
    vec = d.box(1180, 70, 480, 170, "<b>Vector đặc trưng cấp APK</b><br>→ Linear SVM · RF · XGBoost", PEACH, 21)
    fcg = d.box(1180, 350, 480, 170, "<b>Đồ thị lời gọi hàm</b><br>→ GCN · GAT · GIN · GINE · …", GREEN, 21)
    d.edge(apk, sa, color=TEAL, width=3)
    d.edge(sa, man, color=TEAL, width=3)
    d.edge(sa, dex, color=TEAL, width=3)
    d.edge(man, vec, color=TEAL, width=3)
    d.edge(dex, vec, color=TEAL, width=3, dashed=True, exit=(1, 0.3), entry=(0, 0.75))
    d.edge(dex, fcg, color=TEAL, width=3)
    d.save()


def classical():
    d = Diagram("07-classical-features", 1700, 560)
    groups = ["Quyền", "Thành phần", "Intent", "Cấu hình", "Opcode", "API ngoài",
              "Concept bảo mật", "Thống kê FCG", "Độ phủ trích xuất"]
    d.text(40, 10, 520, 40, "9 nhóm đặc trưng cấp APK", 21, bold=True, align="left")
    for i, g in enumerate(groups):
        r, c = divmod(i, 3)
        d.box(40 + c * 175, 60 + r * 95, 165, 80, g, [LAV, BLUE, GREEN][r], 18)
    rec = d.box(600, 120, 240, 160, "<b>Bản ghi</b><br>tên → giá trị", GRAY, 21)
    dv = d.box(900, 120, 270, 160, "<b>DictVectorizer</b><br><span style='font-size:17px'>chỉ fit trên train</span>",
               TEALBOX, 22, font_color="#FFFFFF")
    vec = d.box(1230, 120, 200, 160, "<b>Vector<br>cố định</b>", PEACH, 21)
    d.arrow(565, 200, 600, 200, TEAL, 3)
    d.edge(rec, dv, color=TEAL, width=3)
    d.edge(dv, vec, color=TEAL, width=3)
    for i, m in enumerate(["Linear SVM", "Random Forest", "XGBoost"]):
        b = d.box(1490, 40 + i * 110, 190, 85, m, WHITE, 19)
        d.edge(vec, b, color=TEAL, width=2.5)
    d.text(40, 400, 1640, 60, "Chỉ dùng làm baseline phát hiện · không đánh giá giải thích", 20, TEAL, italic=True)
    d.save()


def fcg_stats():
    d = Diagram("08-fcg-statistics", 1700, 520)
    fcg = d.box(40, 190, 240, 130, "<b>Đồ thị<br>lời gọi hàm</b>", GREEN, 22)
    st = d.box(350, 190, 240, 130, "<b>Thống kê<br>cấu trúc</b>", TEALBOX, 22, font_color="#FFFFFF")
    parts = [("Cấu trúc đồ thị", "13"), ("Bậc vào", "7"), ("Bậc ra", "7"), ("Số vị trí gọi", "7")]
    v = d.box(1100, 190, 260, 130, "<b>Vector<br>34 chiều</b>", PEACH, 24)
    ml = d.box(1430, 190, 240, 130, "Linear SVM<br>RF · XGBoost", WHITE, 20)
    d.edge(fcg, st, color=TEAL, width=3)
    for i, (name, dim) in enumerate(parts):
        b = d.box(680, 30 + i * 118, 330, 100, f"<b>{name}</b><br>{dim} chiều", [BLUE, LAV, LAV, LAV][i], 20)
        d.edge(st, b, color=TEAL, width=2.5, style="", exit=(1, 0.5), entry=(0, 0.5))
        d.edge(b, v, color=TEAL, width=2.5, style="", exit=(1, 0.5), entry=(0, 0.5))
    d.edge(v, ml, color=TEAL, width=3)
    d.text(680, 490, 330, 30, "mean · sd · max · Q25 · Q50 · Q75 · Q95", 15, italic=True)
    d.save()


def fcg_construction():
    d = Diagram("09-fcg-construction", 1700, 560)
    code = ("<div style='text-align:left;font-family:monospace;font-size:24px;line-height:1.5'>"
            "void A() {<br>&nbsp;&nbsp;B();<br>&nbsp;&nbsp;B();<br>&nbsp;&nbsp;B();<br>&nbsp;&nbsp;C();<br>}<br>"
            "void B() {<br>&nbsp;&nbsp;C();<br>}</div>")
    d.box(40, 50, 380, 420, code, WHITE, 22, align="left", valign="top")
    d.arrow(450, 275, 600, 275, TEAL, 4, "dựng đồ thị")
    a = d.circle(700, 70, 120, "<b>A()</b>", BLUE, 26)
    b = d.circle(1080, 70, 120, "<b>B()</b>", BLUE, 26)
    c = d.circle(890, 370, 120, "<b>C()</b>", LAV, 26)
    d.edge(a, b, "3 vị trí gọi", TEAL, 5, style="", size=20)
    d.edge(a, c, "1", TEAL, 2.5, style="", size=20)
    d.edge(b, c, "1", TEAL, 2.5, style="", size=20)
    d.box(1300, 170, 360, 200, "<b>3 node · 3 cạnh</b><br>5 vị trí gọi<br>"
                               "<span style='font-size:17px'>Gộp lời gọi trùng thành 1 cạnh</span>", GREEN, 22)
    d.save()


def features():
    d = Diagram("10-node-edge-features", 1700, 520)
    d.text(40, 10, 900, 40, "Đặc trưng node · 274 chiều", 22, bold=True, align="left")
    segs = [("Loại node", "2", 170, GRAY), ("Thiếu mã", "1", 150, GRAY), ("Cấu trúc", "3", 170, GREEN),
            ("Concept bảo mật", "12", 300, LAV), ("Opcode (log-count)", "256", 830, BLUE)]
    x = 40
    for name, dim, w, color in segs:
        d.box(x, 60, w, 120, f"<b>{dim}</b><br><span style='font-size:16px'>{name}</span>", color, 24,
              shape="rounded=0;")
        x += w
    d.text(40, 290, 900, 40, "Đặc trưng cạnh · 9 chiều", 22, bold=True, align="left")
    edges = ["Số vị trí gọi", "direct", "static", "virtual", "interface", "super", "custom", "polymorphic",
             "unknown"]
    x = 40
    for i, name in enumerate(edges):
        w = 250 if i == 0 else 175
        d.box(x, 340, w, 100, name, PEACH if i == 0 else WHITE, 18, shape="rounded=0;")
        x += w
    d.text(40, 450, 1620, 40, "Kiểu lời gọi invoke-* · chỉ GINE dùng đặc trưng cạnh", 17, TEAL, italic=True)
    d.save()


def core_gcn():
    d = Diagram("11-core-gcn", 1860, 740)
    d.text(320, 20, 900, 40, "Nhánh GCN · khả năng phát hiện", 21, TEAL, True, "left")
    inp = d.box(30, 240, 230, 190, "<b>Đồ thị lời gọi hàm</b><br>node 274 chiều<br>cạnh gọi hàm", GRAY, 20)
    enc = d.box(320, 240, 250, 190, "<b>GCN 2 lớp</b><br>64 chiều", BLUE, 22)
    h = d.box(630, 270, 150, 130, "<b>H</b><br>biểu diễn<br>node", BLUE, 19)
    pool = d.box(870, 80, 250, 120, "<b>Gộp</b><br>mean · max", BLUE, 21)
    mlp = d.box(1180, 80, 170, 120, "<b>MLP</b>", BLUE, 22)
    base = d.box(1450, 90, 210, 100, "logit GCN", WHITE, 20, True)
    con = d.box(300, 530, 300, 120, "<b>11 concept bảo mật</b><br>"
                                    "<span style='font-size:16px'>sms · crypto · reflection · …</span>", LAV, 19)
    node = d.box(900, 480, 300, 150, "<b>Đóng góp từng node</b><br>"
                                     "<span style='font-size:16px'>concept × (H·W)<br>W khởi tạo 0</span>", LAV, 20)
    res = d.box(1250, 515, 150, 80, "Σ node", WHITE, 20, True)
    alpha = d.box(1455, 515, 200, 80, "× α = 0,20", TEALBOX, 20, True, "#FFFFFF")
    plus = d.circle(1520, 300, 70, "<b>+</b>", NAVYBOX, 32, "#FFFFFF")
    out = d.box(1660, 300, 170, 70, "logit", NAVYBOX, 20, True, "#FFFFFF")
    for s_, t in [(inp, enc), (enc, h), (pool, mlp), (mlp, base), (node, res), (res, alpha)]:
        d.edge(s_, t, color=TEAL, width=3)
    d.edge(h, pool, color=TEAL, width=3, exit=(0.5, 0), entry=(0, 0.5))
    d.edge(h, node, color=TEAL, width=3, exit=(0.5, 1), entry=(0, 0.3))
    d.edge(con, node, color=TEAL, width=3, exit=(1, 0.5), entry=(0, 0.75))
    d.edge(base, plus, color=TEAL, width=3, exit=(0.5, 1), entry=(0.5, 0))
    d.edge(alpha, plus, color=TEAL, width=3, exit=(0.5, 0), entry=(0.5, 1))
    d.edge(plus, out, color=NAVY, width=3, exit=(1, 0.5), entry=(0, 0.5))
    d.text(320, 680, 900, 40, "Nhánh concept bảo mật · khả năng giải thích", 21, TEAL, True, "left")
    d.text(900, 640, 760, 40, "Logit concept = tổng đóng góp node → giải thích nội tại", 16, italic=True)
    d.save()


def explanation_output():
    d = Diagram("12-explanation-output", 1700, 600)
    d.text(40, 10, 800, 40, "Tầng node · method nào đẩy quyết định", 21, True, align="left")
    d.box(40, 60, 800, 470, "", WHITE)
    nodes = [(120, 120, RED, "m1"), (330, 90, RED, "m2"), (560, 140, GRAY, "m3"), (720, 300, BLUE, "m4"),
             (480, 330, RED, "m5"), (220, 330, GRAY, "m6"), (360, 440, BLUE, "m7"), (620, 440, GRAY, "m8")]
    ids = [d.circle(x, y, 75, t, c, 18) for x, y, c, t in nodes]
    for a, b in [(0, 1), (1, 2), (2, 3), (1, 4), (4, 3), (0, 5), (5, 6), (4, 7), (6, 4)]:
        d.edge(ids[a], ids[b], color="#8C8C8C", width=2, style="")
    d.box(60, 545, 30, 30, "", RED, shape="ellipse;")
    d.text(95, 540, 280, 40, "đẩy về mã độc", 17, align="left")
    d.box(330, 545, 30, 30, "", BLUE, shape="ellipse;")
    d.text(365, 540, 280, 40, "đẩy về lành tính", 17, align="left")
    d.text(920, 10, 760, 40, "Tầng concept · hành vi nào quan trọng", 21, True, align="left")
    d.box(920, 60, 740, 470, "", WHITE)
    bars = [("sms", 520), ("dynamic_loading", 400), ("crypto", 300), ("reflection", 210), ("network", 120)]
    for i, (name, w) in enumerate(bars):
        y = 95 + i * 85
        d.text(940, y, 200, 60, name, 18, align="right")
        d.box(1150, y + 8, w * 0.95, 46, "", PEACH if i < 3 else GRAY, shape="rounded=0;")
    d.text(920, 540, 740, 40, "Hình minh họa định dạng đầu ra", 16, TEAL, italic=True)
    d.save()


def xai_protocol():
    d = Diagram("13-xai-two-tiers", 1700, 640)
    d.box(40, 30, 790, 470, "", LAV)
    d.text(60, 45, 750, 45, "Tầng 1 · 11 concept bảo mật", 24, True)
    s1 = d.box(80, 110, 710, 90, "Xóa 1 concept trên mọi node → xác suất đổi bao nhiêu?", WHITE, 20)
    m1 = d.box(80, 260, 340, 200, "<b>T1 ΔC</b><br>Trung thực<br><span style='font-size:16px'>"
                                  "so với concept ngẫu nhiên</span>", PEACH, 22)
    k1 = d.box(450, 260, 340, 200, "<b>T1 κ@3</b><br>Ổn định<br><span style='font-size:16px'>"
                                   "top-3 giống nhau giữa 3 seed</span>", GREEN, 22)
    d.box(870, 30, 790, 470, "", BLUE)
    d.text(890, 45, 750, 45, "Tầng 2 · node (method)", 24, True)
    s2 = d.box(910, 110, 710, 90, "Grad×Input chấm node → xóa / giữ top 5 · 10 · 20%", WHITE, 20)
    m2 = d.box(910, 260, 340, 200, "<b>T2 ΔC</b><br>Trung thực<br><span style='font-size:16px'>"
                                   "so với node ngẫu nhiên</span>", PEACH, 22)
    k2 = d.box(1280, 260, 340, 200, "<b>T2 κ@10</b><br>Ổn định<br><span style='font-size:16px'>"
                                    "top-10 giống nhau giữa 3 seed</span>", GREEN, 22)
    for s, t in [(s1, m1), (s1, k1), (s2, m2), (s2, k2)]:
        d.edge(s, t, color=TEAL, width=2.5)
    d.text(40, 530, 1620, 70, "Xác suất hiệu chỉnh Platt trên validation · mọi điểm đã trừ mức ngẫu nhiên · "
                              "cùng APK, seed và cấu hình chấm", 19, TEAL, italic=True)
    d.save()


def why_explain():
    """Slide 6: thông tin chung, không dùng số liệu dự án."""
    d = Diagram("14-why-explain", 1100, 600)
    d.text(20, 10, 1060, 40, "Cùng một cảnh báo, hai cách trả lời", 22, bold=True)
    a1 = d.box(20, 80, 250, 150, "<b>GNN hộp đen</b>", GRAY, 22)
    b1 = d.box(340, 80, 380, 150, "<b>Mã độc</b><br><span style='font-size:18px'>chỉ có nhãn và xác suất</span>",
               PEACH, 22)
    c1 = d.box(790, 80, 290, 150, "<b>Analyst: vì sao?</b><br><span style='font-size:18px'>khó tin · khó xử lý</span>",
               RED, 21)
    d.edge(a1, b1, color=TEAL, width=3)
    d.edge(b1, c1, color=TEAL, width=3)
    a2 = d.box(20, 300, 250, 190, "<b>GNN có<br>giải thích</b>", TEALBOX, 22, font_color="#FFFFFF")
    b2 = d.box(340, 300, 380, 190, "<b>Mã độc</b> + bằng chứng<br><span style='font-size:18px'>"
               "hành vi: gửi SMS · nạp mã động<br>method đóng góp nhiều nhất</span>", GREEN, 22)
    c2 = d.box(790, 300, 290, 190, "<b>Analyst kiểm chứng</b><br><span style='font-size:18px'>"
               "mở đúng chỗ trong mã</span>", BLUE, 21)
    d.edge(a2, b2, color=TEAL, width=3)
    d.edge(b2, c2, color=TEAL, width=3)
    d.text(20, 520, 1060, 60, "Giải thích có ích khi <b>trung thực</b> (đúng thứ mô hình dùng) "
                              "và <b>ổn định</b> (giống nhau giữa các lần huấn luyện)", 19, TEAL)
    d.save()


def concept_drift():
    """Slide 7: thông tin chung về trôi khái niệm, không dùng số liệu dự án."""
    d = Diagram("15-concept-drift", 1100, 600)
    d.text(20, 10, 1060, 40, "Ứng dụng thay đổi theo thời gian", 22, bold=True)
    past = d.box(20, 70, 300, 140, "<b>Quá khứ</b><br><span style='font-size:18px'>mẫu dùng để huấn luyện</span>",
                 BLUE, 22)
    now = d.box(400, 70, 300, 140, "<b>Triển khai</b><br><span style='font-size:18px'>mô hình cố định</span>",
                LAV, 22)
    fut = d.box(780, 70, 300, 140, "<b>Tương lai</b><br><span style='font-size:18px'>"
                "thư viện, SDK mới<br>kỹ thuật né mới</span>", PEACH, 22)
    d.edge(past, now, color=TEAL, width=3)
    d.edge(now, fut, color=TEAL, width=3)
    d.text(20, 225, 1060, 40, "⇣ dữ liệu mới khác dữ liệu huấn luyện → hiệu năng giảm dần", 19, "#B5543A", italic=True)
    d.text(20, 285, 520, 36, "Chia ngẫu nhiên", 20, bold=True, align="left")
    cols = [BLUE, PEACH, BLUE, BLUE, PEACH, BLUE, PEACH, BLUE]
    for i, c in enumerate(cols):
        d.box(20 + i * 64, 330, 56, 70, "", c, extra="arcSize=8;")
    d.text(20, 410, 520, 70, "tương lai lọt vào huấn luyện<br>→ <b>kết quả lạc quan giả</b>", 18, "#B5543A")
    d.text(580, 285, 500, 36, "Chia theo thời gian", 20, bold=True, align="left")
    for i in range(8):
        d.box(580 + i * 62, 330, 54, 70, "", BLUE if i < 5 else PEACH, extra="arcSize=8;")
    d.text(580, 410, 500, 70, "huấn luyện trên quá khứ, kiểm tra trên tương lai<br>→ <b>sát thực tế</b>", 18, TEAL)
    d.box(20, 510, 26, 26, "", BLUE)
    d.text(52, 505, 200, 36, "huấn luyện", 17, align="left")
    d.box(230, 510, 26, 26, "", PEACH)
    d.text(262, 505, 200, 36, "kiểm tra", 17, align="left")
    d.text(450, 505, 630, 36, "theo TESSERACT (USENIX Security 2019)", 17, "#536b7a", italic=True, align="right")
    d.save()


if __name__ == "__main__":
    for build in (apk_structure, gnn_message_passing, pipeline, problem, temporal_split, static_analysis,
                  classical, fcg_stats, fcg_construction, features, core_gcn, explanation_output, xai_protocol, why_explain, concept_drift):
        build()
    print("\n".join(sorted(p.name for p in OUT.glob("*.drawio"))))
