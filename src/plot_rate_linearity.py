"""短期金利 +0.25%pt の四半期経路: 直接解いた結果 vs 乗数表（+1%pt）×0.25.

入力: output/experiment_rate_linearity.csv（論文と同じ版・2018〜20年基準）
      output/experiment_rate_linearity_v2024_2022Q1_2024Q4.csv（2024年版・2022〜24年基準）
      （どちらも src/experiment_rate_linearity.py で作る）
出力: output/rate_linearity.png

黒い点は、野村総研・木内登英氏のコラム（2026年12月18日）が乗数表から換算した0.25%pt利上げの効果（3年目末）。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
plt.rcParams["font.family"] = "IPAPGothic"

BASES = {
    "experiment_rate_linearity.csv": ("2018〜20年を基準（論文・コラム）", "#257de0"),
    "experiment_rate_linearity_v2024_2022Q1_2024Q4.csv": ("2022〜24年を基準（2024年版データ）", "#f47230"),
}
PANELS = [("GDP", "実質GDP", -0.30), ("CP", "実質個人消費", -0.03), ("IFP", "実質設備投資", -1.60),
          ("PCP", "個人消費デフレーター", -0.11), ("FXS", "ドル円レート（マイナス＝円高）", -0.82),
          ("YWV", "雇用者報酬（名目）", None)]
H = 0.25


def main() -> None:
    data = {f: pd.read_csv(OUT / f) for f in BASES}
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, (var, title, column) in zip(axs.flat, PANELS):
        for f, (label, color) in BASES.items():
            d = data[f]
            d = d[(d.variable == var) & (d.quarter > 0)].sort_values(["year", "quarter"])
            direct = d[d.h == H]["value"].to_numpy()
            scaled = d[d.h == 1.0]["value"].to_numpy() * H
            x = range(1, len(direct) + 1)
            ax.plot(x, direct, "-", color=color, lw=2, label=f"{label}：+0.25%ptで直接解いた")
            ax.plot(x, scaled, "--", color=color, lw=2, label=f"{label}：+1%ptの結果×0.25")
        if column is not None:
            ax.plot(12, column, "o", color="#191919", ms=8, zorder=5, label="コラムの数字（3年目末）")
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_title(title, fontsize=12)
        ax.set_xticks([1, 4, 8, 12])
        ax.set_xticklabels(["1期", "1年目末", "2年目末", "3年目末"])
        ax.set_ylabel("利上げなしとの差（%）", fontsize=9)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=10, frameon=False)
    fig.suptitle("政策金利を0.25%pt上げたときの四半期ごとの効果（内閣府短期マクロモデル2022年版の再現）", fontsize=14)
    fig.tight_layout(rect=[0, 0.1, 1, 0.96])
    fig.savefig(OUT / "rate_linearity.png", dpi=150)
    print(f"→ {(OUT / 'rate_linearity.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
