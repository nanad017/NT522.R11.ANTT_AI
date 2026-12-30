"""Hai biểu đồ bằng chứng cho phần Bối cảnh.

1. reliance.png: mức đổi xác suất khi xóa khối opcode và khi xóa 11 concept bảo mật,
   bốn GNN baseline trên test (results/locked-17/leaderboard_v2.json, tier1.opcode_reliance và tier1.concept_reliance).
2. graph-size.png: số node trung vị của đồ thị lời gọi hàm theo split
   (docs/RESEARCH_GAP_AND_XAI_V2.md, mục 1.2).
Chạy từ gốc repo: python report/scripts/plot_context.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "report/figures"
BG, NAVY, TEAL = "#F7F4EF", "#243746", "#3E8A83"
BLUE, PEACH, LAV = "#8FAECB", "#D9906B", "#AE9CC8"
plt.rcParams.update({"font.family": "Noto Sans", "font.size": 16, "text.color": NAVY,
                     "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY})
comma = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ","))


def style(ax):
    ax.set_facecolor(BG)
    ax.grid(axis="y", color="#D8D2C8", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#8C8C8C")


def reliance():
    data = json.loads((ROOT / "results/locked-17/leaderboard_v2.json").read_text())
    by_model = {row["model"]: row["tier1"] for row in data["models"]}
    models = [("gcn", "GCN"), ("gat", "GAT"), ("gin", "GIN"), ("gine", "GINE")]
    opcode = [by_model[m]["opcode_reliance"] for m, _ in models]
    concept = [by_model[m]["concept_reliance"] for m, _ in models]
    fig, ax = plt.subplots(figsize=(11, 6), dpi=200)
    fig.patch.set_facecolor(BG)
    style(ax)
    xs = range(len(models))
    ax.bar([x - 0.2 for x in xs], opcode, 0.38, color=BLUE, label="Xóa 256 opcode")
    ax.bar([x + 0.2 for x in xs], concept, 0.38, color=PEACH, label="Xóa 11 concept bảo mật")
    for x, o, c in zip(xs, opcode, concept):
        ax.text(x - 0.2, o + 0.006, f"{o:.2f}".replace(".", ","), ha="center", fontsize=14)
        ax.text(x + 0.2, c + 0.006, f"{c:.2f}".replace(".", ","), ha="center", fontsize=14)
    ax.set_xticks(list(xs), [name for _, name in models])
    ax.set_ylabel("Mức đổi xác suất trung bình")
    ax.yaxis.set_major_formatter(comma)
    ax.set_ylim(0, 0.42)
    ax.legend(frameon=False, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "reliance.png", facecolor=BG)
    return dict(zip([n for _, n in models], zip(opcode, concept)))


def graph_size():
    splits = ["Huấn luyện\n2019–2021", "Validation\n2022", "Kiểm tra\n2023–2026"]
    median = [21123, 5639, 45167]
    fig, ax = plt.subplots(figsize=(11, 6), dpi=200)
    fig.patch.set_facecolor(BG)
    style(ax)
    bars = ax.bar(splits, median, 0.55, color=[BLUE, LAV, PEACH])
    for bar, value in zip(bars, median):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 700, f"{value:,}".replace(",", "."),
                ha="center", fontsize=18, fontweight="bold")
    ax.set_ylabel("Số node trung vị của đồ thị")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    fig.tight_layout()
    fig.savefig(OUT / "graph-size.png", facecolor=BG)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print(reliance())
    graph_size()
