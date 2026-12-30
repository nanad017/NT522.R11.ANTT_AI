"""F1 theo năm trên test 2023–2026 và AUT(F1) cho slide báo cáo.

F1 tính từ TP/FN/FP/TN ở ngưỡng max-F1 khóa trên validation 2022 của từng seed.
AUT(F1) theo TESSERACT: trung bình hình thang của F1 qua N mốc liên tiếp.
Chạy từ gốc repo: python report/scripts/plot_f1_by_year.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCES = [
    ROOT / "results/detection-rates/per-seed.csv",
    ROOT / "results/bounded-16/rates/per-seed.csv",
]
YEARS = ["2023", "2024", "2025", "2026"]
MODELS = {
    "gcn_res64_s02": ("CoRe-GCN (đề xuất)", "#3E8A83", 3.2, "o"),
    "gcn": ("GCN", "#5B7FA6", 2.0, "s"),
    "xgboost": ("XGBoost", "#D9906B", 2.0, "^"),
    "random_forest": ("Random Forest", "#8AA67E", 2.0, "D"),
}


def load() -> pd.DataFrame:
    frames = [pd.read_csv(path, dtype={"year": str}) for path in SOURCES]
    data = pd.concat(frames).drop_duplicates(["model", "seed", "year", "group"])
    data = data[data.group == "all"].copy()
    data["f1"] = 2 * data.tp / (2 * data.tp + data.fp + data.fn)
    return data


def aut(values: list[float]) -> float:
    return sum((values[i] + values[i + 1]) / 2 for i in range(len(values) - 1)) / (len(values) - 1)


def main() -> None:
    data = load()
    rows = []
    for key in MODELS:
        per_seed = data[data.model == key].pivot_table(index="seed", columns="year", values="f1")
        if len(per_seed) != 3:
            raise SystemExit(f"{key}: cần đủ 3 seed, có {len(per_seed)}")
        seed_aut = per_seed[YEARS].apply(lambda r: aut(list(r)), axis=1)
        rows.append({"model": key, **{y: per_seed[y].mean() for y in YEARS},
                     "f1_all": per_seed["all"].mean(), "aut_f1": seed_aut.mean(), "aut_sd": seed_aut.std()})
    table = pd.DataFrame(rows)
    out = ROOT / "report/figures"
    out.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(out / "f1-by-year.csv", index=False)

    plt.rcParams.update({"font.family": "Noto Sans", "font.size": 15})
    fig, ax = plt.subplots(figsize=(12, 6.2), dpi=200)
    bg = "#F7F4EF"
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    for _, row in table.iterrows():
        name, color, width, marker = MODELS[row.model]
        ys = [row[y] for y in YEARS]
        ax.plot(YEARS, ys, color=color, lw=width, marker=marker, ms=9 if width > 3 else 7,
                label=f"{name} · AUT(F1) = {row.aut_f1:.3f}".replace(".", ","), zorder=3 if width > 3 else 2)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 (ngưỡng khóa trên 2022)", color="#243746")
    ax.set_xlabel("Năm của APK kiểm tra", color="#243746")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
    ax.grid(axis="y", color="#D8D2C8", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#8C8C8C")
    ax.tick_params(colors="#243746")
    ax.legend(frameon=False, loc="lower left", fontsize=14)
    fig.tight_layout()
    fig.savefig(out / "f1-by-year.png", facecolor=bg)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
