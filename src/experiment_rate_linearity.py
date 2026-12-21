"""短期金利ショックの線形性: 乗数表（+1%pt）を0.25倍してよいか.

論文のシナリオ(7)（短期金利 +1%pt）と同じ形で、短期金利 RCD を基準解から h%pt だけ恒久的に動かして解く。
h = +0.1, +0.25, +0.5, +1, +1.6, +2, −0.25。誤差修正項は既定（消費・個人企業所得・消費デフレーターの3本のみ有効）。
RCD は外から固定するので、式113 の下限（0.001）はかからない。長期金利 RGB の下限（式115、0.001）は利下げでかかりうる。

主な結果は h ごとの「1%ptあたりの乖離」（value / h）で比べる。比例していれば h によらず同じ値になる。

使い方:
  python src/experiment_rate_linearity.py                                   # 論文と同じ版・2018Q1〜2020Q4
  ESRI_VINTAGE=2024 python src/experiment_rate_linearity.py --start 2022Q1 --end 2024Q4

出力: output/experiment_rate_linearity{版}{期間}.csv
      列: h, variable, year, quarter（0は年平均）, value（基準解との差。PT_VARS は%pt、他は%）, per_pt（value / h）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ecm as ECMOD  # noqa: E402
import model as M  # noqa: E402
import simulate as S  # noqa: E402
import vintage as VT  # noqa: E402

SHOCKS = [0.1, 0.25, 0.5, 1.0, 1.6, 2.0, -0.25]
VARS = ["GDP", "CP", "IFP", "IHP", "PCP", "PGDP", "FXS", "PSHARE", "RGB", "YWV", "YDV", "YIEV", "YICV", "CUX", "CPV"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default=S.PAPER_START)
    ap.add_argument("--end", default=S.PAPER_END)
    args = ap.parse_args()

    S.START, S.END = args.start, args.end
    S.SOLVE_START = str(pd.Period(args.start, "Q") - 2)

    data = pd.read_csv(VT.processed("model_data.csv"), index_col="period")
    data.index = pd.PeriodIndex(data.index, freq="Q")
    need_end = pd.Period(args.end, "Q") + 2   # 消費税率のリード項（simulate.py と同じ）
    if need_end > data.index.max():
        data = data.reindex(pd.period_range(data.index.min(), need_end, freq="Q"))
        data["RTCI"] = data["RTCI"].ffill()

    model = M.Model()
    af = model.add_factors(data, S.SOLVE_START, args.end)
    base = model.solve(data, S.SOLVE_START, args.end, af)
    ecm_over, ecm_cols = ECMOD.frozen_overrides(model, base, S.solve_mask(base.index))
    after = pd.Series((base.index >= pd.Period(args.start, "Q")).astype(float), index=base.index)

    old_vars = S.TABLE_VARS
    S.TABLE_VARS = VARS
    try:
        frames = []
        for h in SHOCKS:
            d = base.copy()
            for k, val in ecm_cols.items():
                d[k] = val
            shock = model.solve(d, S.SOLVE_START, args.end, af,
                                fixed={"RCD": base["RCD"] + h * after}, overrides=ecm_over)
            mu = S.multipliers(shock, base, 7).drop(columns="scenario")
            frames.append(mu.assign(h=h, per_pt=mu["value"] / h))
    finally:
        S.TABLE_VARS = old_vars

    out = pd.concat(frames, ignore_index=True)[["h", "variable", "year", "quarter", "value", "per_pt"]].round(
        {"value": 8, "per_pt": 8})
    paper_window = (args.start, args.end) == (S.PAPER_START, S.PAPER_END)
    suffix = VT.V["suffix"] + ("" if paper_window else f"_{args.start}_{args.end}")
    path = ROOT / "output" / f"experiment_rate_linearity{suffix}.csv"
    out.to_csv(path, index=False, encoding="utf-8-sig")

    y3 = out[(out.year == out.year.max()) & (out.quarter == 4)]
    print(f"{VT.V['label']}、{args.start}〜{args.end}。3年目10-12月期の1%ptあたりの乖離:")
    print(y3.pivot_table(index="variable", columns="h", values="per_pt").round(3).to_string())
    print(f"→ {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
