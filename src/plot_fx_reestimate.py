"""experiment_fx_reestimate.py の結果を図にする（白背景・日本語）."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib_fontja  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"


def paths_fig():
    p = pd.read_csv(OUT / "fxre_paths.csv", index_col=0)
    lines = [("公表係数", "公表係数（論文）", "#333333", "-"),
             ("推定A（物価の式だけ）", "物価の式を2011〜21年で推定", "#4C9BE8", "-"),
             ("推定B（物価の式だけ）", "物価の式を2011〜25年で推定", "#D9534F", "-"),
             ("推定B", "全8本を2011〜25年で推定（参考）", "#999999", "--")]
    vars_ = [("GDP", "実質GDP"), ("PCP", "家計消費デフレーター"), ("CGPI", "国内企業物価"),
             ("XGS", "実質輸出"), ("MGS", "実質輸入")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, (v, title) in zip(axes.flat, vars_):
        for key, lab, col, ls in lines:
            ax.plot(p.index, p[f"既定|{key}|{v}"], color=col, ls=ls, lw=2, label=lab)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("ショックからの四半期")
        ax.set_ylabel("基準解からの乖離（%）")
        ax.set_xticks(range(1, 13))
        ax.grid(alpha=0.3)
    axes.flat[-1].axis("off")
    h, lab = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(h, lab, loc="center", fontsize=12, frameon=False)
    fig.suptitle("円10%減価の効果：公表係数と、最近のデータで推定し直した係数（基準解 2022〜24年）", fontsize=15)
    fig.tight_layout()
    fig.savefig(OUT / "fx_reestimate_paths.png", dpi=150)


def coef_fig():
    c = pd.read_csv(OUT / "fxre_coef.csv")
    pick = [("式68 PNFMGSAT", "長期", "非燃料輸入物価\n（長期・円建て海外価格）"),
            ("式68 PNFMGSAT", "短期", "非燃料輸入物価\n（短期）"),
            ("式67 PFUELAT", "短期", "燃料輸入物価\n（短期・為替）"),
            ("式65 PXGS", "短期", "輸出物価（円建て）\n（短期・為替）"),
            ("式57 CGPIAT", "短期", "企業物価\n（短期・輸入物価）"),
            ("式56 PCPAT", "長期", "消費デフレーター\n（長期・輸入物価）"),
            ("式9 XGS", "長期", "輸出数量\n（長期・相対価格）")]
    rows = []
    for eq, kind, lab in pick:
        r = c[(c["式"] == eq) & c["項目"].str.startswith(kind)].iloc[0]
        rows.append((lab, r["公表"], r["A"], r["B"], r["C"]))
    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(rows))
    w = 0.2
    for i, (lab, col) in enumerate([("公表係数（論文）", "#333333"), ("2011〜21年", "#4C9BE8"),
                                     ("2011〜25年", "#D9534F"), ("2016〜25年", "#F0AD4E")]):
        vals = [r[1 + i] for r in rows]
        ax.bar(x + (i - 1.5) * w, vals, w, color=col, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows], fontsize=10)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("係数（弾力性）")
    ax.set_ylim(-0.5, 1.6)
    ax.legend(ncol=4, loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("為替に関わる主な係数：公表値と推定し直した値（消費デフレーターの2016〜25年は2.04で枠外）", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "fx_reestimate_coef.png", dpi=150)


def table_fig():
    m = pd.read_csv(OUT / "fxre_mult.csv")
    order = ["公表係数", "推定A（物価の式だけ）", "推定B（物価の式だけ）", "推定A", "推定B", "推定C"]
    names = {"公表係数": "公表係数（論文）", "推定A（物価の式だけ）": "物価5本を2011〜21年で",
             "推定B（物価の式だけ）": "物価5本を2011〜25年で", "推定A": "全8本を2011〜21年で",
             "推定B": "全8本を2011〜25年で", "推定C": "全8本を2016〜25年で"}
    cols = [("GDP", "実質GDP"), ("XGS", "輸出"), ("MGS", "輸入"), ("PCP", "消費デフレーター"),
            ("CGPI", "企業物価"), ("PMGS", "輸入デフレーター")]
    cell, rlab = [], []
    for mode in ("既定", "全ECM有効"):
        for k in order:
            r = m[(m["モード"] == mode) & (m["係数"] == k)].iloc[0]
            cell.append([f"{r[f'{v}_3']:+.2f}" for v, _ in cols])
            rlab.append(f"{'［既定］' if mode == '既定' else '［全ECM］'} {names[k]}")
    fig, ax = plt.subplots(figsize=(13, 5.6))
    ax.axis("off")
    t = ax.table(cellText=cell, rowLabels=rlab, colLabels=[c[1] for c in cols], loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(11)
    t.scale(1, 1.6)
    for i in range(len(cell)):
        if "物価5本を2011〜25" in rlab[i]:
            for j in range(-1, len(cols)):
                t[i + 1, j].set_facecolor("#FCE4E4")
    ax.set_title("円10%減価・3年目の効果（基準解からの乖離%、基準解 2022〜24年）\n"
                 "［既定］=公表乗数に合わせた再現の既定（誤差修正項の多くを固定）、［全ECM］=誤差修正項をすべて動かす",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fx_reestimate_table.png", dpi=150)


if __name__ == "__main__":
    paths_fig()
    coef_fig()
    table_fig()
