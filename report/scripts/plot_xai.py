"""Hình cho slide giải thích: vị trí CoRe-GCN trong 8 GNN và chênh lệch so với GCN.

Trái: bốn chỉ số giải thích chính của 8 GNN trên test 2023–2026 (trung bình 3 seed),
mỗi hàng một trục riêng; CoRe-GCN và GCN được tô màu.
Phải: Δ CoRe-GCN − GCN kèm CI 95 % bootstrap ghép cặp theo APK.

Nguồn: results/locked-17/leaderboard_v2.md (điểm 8 GNN) và
docs/research/bounded-residual-gcn.md (bảng Δ B2 − GCN).
Chạy từ gốc repo: python report/scripts/plot_xai.py
"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parents[2]
LEADERBOARD = ROOT / "results/locked-17/leaderboard_v2.md"
PAIRED = ROOT / "docs/research/bounded-residual-gcn.md"

GNN = {
    "gcn_res64_s02": "CoRe-GCN",
    "gcn": "GCN",
    "gat": "GAT",
    "graphsage": "GraphSAGE",
    "gin": "GIN",
    "gine": "GINE",
    "gsat_gine_sc": "GSAT-GINE+SC",
    "dual_channel_gine": "Dual-Channel GINE",
}
METRICS = [  # (cột trong leaderboard, cột trong bảng Δ, nhãn)
    ("T1 ΔC", "T1 ΔC", "T1 ΔC · trung thực concept"),
    ("T1 κ@3", "T1 κ@3", "T1 κ@3 · ổn định concept"),
    ("T2 ΔC", "T2 ΔC", "T2 ΔC · trung thực node"),
    ("T2 κ@10", "T2 κ@10", "T2 κ@10 · ổn định node"),
]
NAVY, GREY, TEAL, RED, BLUE = "#243746", "#9AA5AD", "#3E8A83", "#B5543A", "#5B7FA6"
BG = "#F7F4EF"


def num(text: str) -> float:
    return float(text.split("±")[0].strip().replace(",", ".").replace("−", "-"))


def leaderboard() -> dict[str, dict[str, float]]:
    lines = LEADERBOARD.read_text().splitlines()
    start = lines.index("## Metric chính")
    header = None
    scores: dict[str, dict[str, float]] = {}
    for line in lines[start + 1:]:
        if line.startswith("## "):
            break
        if not line.startswith("|") or line.startswith("| ---"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if header is None:
            header = cells
            continue
        key = cells[0].replace("★", "").strip()
        if key in GNN:
            scores[key] = {h: num(c) for h, c in zip(header, cells) if h in {m[0] for m in METRICS}}
    missing = set(GNN) - set(scores)
    if missing:
        raise SystemExit(f"thiếu mô hình trong leaderboard: {missing}")
    return scores


def paired() -> dict[str, tuple[float, float, float]]:
    out = {}
    pattern = re.compile(r"^\| (T[12] [^|]+?) \|.*\| ([+−-][\d,]+) \[([+−-][\d,]+), ([+−-][\d,]+)\] \|$")
    for line in PAIRED.read_text().splitlines():
        m = pattern.match(line)
        if m:
            out[m.group(1).strip()] = tuple(num(g) for g in m.groups()[1:])
    missing = {m[1] for m in METRICS} - set(out)
    if missing:
        raise SystemExit(f"thiếu Δ so với GCN: {missing}")
    return out


def vn(v: float, digits: int = 3, sign: bool = False) -> str:
    s = f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}"
    return s.replace(".", ",").replace("-", "−")


def main() -> None:
    scores, delta = leaderboard(), paired()
    plt.rcParams.update({"font.family": ["Noto Sans", "DejaVu Sans"], "font.size": 14})
    fig = plt.figure(figsize=(16, 6.4), dpi=200)
    fig.patch.set_facecolor(BG)
    grid = GridSpec(4, 2, figure=fig, width_ratios=[1.25, 1], wspace=0.28, hspace=0.95,
                    left=0.03, right=0.985, top=0.88, bottom=0.11)

    fig.text(0.03, 0.955, "Vị trí trong 8 GNN (cao hơn là tốt hơn)", fontsize=17,
             fontweight="bold", color=NAVY)
    for row, (col, _, label) in enumerate(METRICS):
        ax = fig.add_subplot(grid[row, 0])
        ax.set_facecolor(BG)
        values = {k: scores[k][col] for k in GNN}
        best = max(values, key=values.get)
        for key, v in values.items():
            if key in ("gcn_res64_s02", "gcn"):
                continue
            ax.scatter(v, 0, s=70, color=GREY, zorder=2)
        ax.scatter(values["gcn"], 0, s=120, color=BLUE, marker="s", zorder=3)
        ax.scatter(values["gcn_res64_s02"], 0, s=190, color=TEAL, zorder=4, edgecolor="white", lw=1.2)
        rank = sorted(values.values(), reverse=True).index(values["gcn_res64_s02"]) + 1
        ax.set_title(f"{label}   ·   CoRe-GCN hạng {rank}/8", loc="left", fontsize=14, color=NAVY, pad=6)
        if best not in ("gcn_res64_s02", "gcn"):
            ax.annotate(f"cao nhất: {GNN[best]}", (values[best], 0), xytext=(0, 9),
                        textcoords="offset points", ha="right", fontsize=11, color="#6B7780")
        lo, hi = min(values.values()), max(values.values())
        pad = (hi - lo) * 0.06
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(-1, 1)
        ax.set_yticks([])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: vn(v, 2)))
        ax.tick_params(axis="x", colors=NAVY, labelsize=12)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#8C8C8C")
        ax.axhline(0, color="#D8D2C8", lw=1, zorder=1)

    handles = [
        plt.Line2D([], [], marker="o", ls="", ms=12, color=TEAL, label="CoRe-GCN"),
        plt.Line2D([], [], marker="s", ls="", ms=10, color=BLUE, label="GCN"),
        plt.Line2D([], [], marker="o", ls="", ms=8, color=GREY, label="6 GNN khác"),
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.03, 0.0), ncol=3,
               frameon=False, fontsize=13)

    ax = fig.add_subplot(grid[:, 1])
    ax.set_facecolor(BG)
    fig.text(0.585, 0.955, "CoRe-GCN − GCN · CI 95%", fontsize=17, fontweight="bold", color=NAVY)
    labels = [m[2].split(" · ")[0] for m in METRICS]
    label_x = max(v[2] for v in delta.values()) + 0.015
    for i, (_, key, _) in enumerate(METRICS):
        d, lo, hi = delta[key]
        y = len(METRICS) - 1 - i
        color = TEAL if lo > 0 else RED if hi < 0 else GREY
        ax.plot([lo, hi], [y, y], color=color, lw=4, solid_capstyle="round", zorder=2)
        ax.scatter(d, y, s=200, color=color, zorder=3, edgecolor="white", lw=1.2)
        verdict = "tốt hơn" if lo > 0 else "kém hơn" if hi < 0 else "chưa khác biệt"
        ax.text(label_x, y, f"{vn(d, 3, True)}  {verdict}", va="center", ha="left",
                fontsize=13, color=color)
    ax.axvline(0, color=NAVY, lw=1.2, ls="--", zorder=1)
    ax.set_yticks(range(len(METRICS)))
    ax.set_yticklabels(labels[::-1], fontsize=14, color=NAVY)
    ax.set_ylim(-0.6, len(METRICS) - 0.4)
    xmin = min(v[1] for v in delta.values())
    xmax = max(v[2] for v in delta.values())
    ax.set_xlim(xmin - 0.02, xmax + 0.13)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: vn(v, 2, v != 0)))
    ax.tick_params(axis="x", colors=NAVY, labelsize=12)
    ax.set_xlabel("Chênh lệch (dương: CoRe-GCN tốt hơn)", color=NAVY, fontsize=13)
    ax.grid(axis="x", color="#D8D2C8", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#8C8C8C")

    out = ROOT / "report/figures/xai-vs-gnn.png"
    fig.savefig(out, facecolor=BG)
    for key in GNN:
        print(GNN[key], {k: scores[key][k] for k, *_ in METRICS})
    print(delta)


if __name__ == "__main__":
    main()
