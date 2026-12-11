"""為替が入る式を最近のデータで推定し直し、円10%減価の乗数を公表係数と比べる.

対象の式（論文と同じ定式化で OLS、すべての係数を推定し直す）
  直接 FXS が入る式: 式9 輸出数量 XGS（相対価格 rpx 経由）, 式65 輸出デフレーター PXGS,
                     式67 燃料輸入デフレーター PFUELAT, 式68 非燃料輸入デフレーター PNFMGSAT
  輸入物価経由:       式11 燃料輸入 FUEL, 式12 非燃料輸入 NFMGS, 式56 家計消費デフレーター PCPAT,
                     式57 国内企業物価 CGPIAT
  （式58・61・120・143〜147 は対象外。式147 FXS 自体はシナリオで外生化する）

推定データ: data/processed/model_data_v2024ext.csv（2024年版の原データで 2025Q4 まで延長した版。2010Q1〜）
推定期間:   A 2011〜2021年（2022年より前）, B 2011〜2025年（最新まで）, C 2016〜2025年（最近10年）
            各式の実際の始点はラグと系列の始まり（FUEL・NFMGS は 2011Q1、CUX は 2013Q1）で決まる。
シミュレーション: 2024年版データ、基準解 2022Q1〜2024Q4、円10%減価（FXS +10%）を恒久的に。
            モード「既定」= 消費・個人企業所得・消費デフレーター以外の誤差修正項を基準解で固定（公表乗数に最も一致する再現の既定）
            モード「全ECM有効」= 推定し直した式の誤差修正項をすべて動かす（理屈どおり）

出力: output/fxre_coef.csv, fxre_coef_full.csv, fxre_mult.csv, fxre_decomp.csv, fxre_paths.csv
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ecm as E  # noqa: E402
import model as M  # noqa: E402
from model import FXS2015, ln  # noqa: E402

OUT = ROOT / "output"
EST_FILE = "model_data_v2024ext.csv"
SIM_FILE, SIM_START, SIM_END = "model_data_v2024.csv", "2022Q1", "2024Q4"
SAMPLES = {"A": ("2011Q1", "2021Q4", "2011〜21年（2022年より前）"),
           "B": ("2011Q1", "2025Q4", "2011〜25年（最新まで）"),
           "C": ("2016Q1", "2025Q4", "2016〜25年（最近10年）")}
FX_SHOCK = 0.10
REPORT = ["GDP", "XGS", "MGS", "FUEL", "NFMGS", "CP", "IFP", "PCP", "CGPI", "PGDP", "PXGS", "PMGS", "PFUELAT",
          "PNFMGSAT", "XGSV", "MGSV"]


def load(fname: str) -> pd.DataFrame:
    d = pd.read_csv(ROOT / "data" / "processed" / fname, index_col="period")
    d.index = pd.PeriodIndex(d.index, freq="Q")
    return d


# ---------------------------------------------------------------------------
# 式の定義: 誤差修正部分（ECM）の説明変数と短期部分の説明変数を getter の関数で書く
# ---------------------------------------------------------------------------
def dl(v, n, k=0):
    return ln(v(n, k)) - ln(v(n, k + 1))


def rpx(v, k):
    return 100 * v("PXGS", k) / ((v("FXS", k) / FXS2015) * v("WD_PX", k))


def rpf(v, k):
    return v("PFUELAT", k) / v("PGDPAT", k)


def rpn(v, k):
    return v("PNFMGSAT", k) / v("PGDPAT", k)


def inv3(v, k):
    return v("IFP", k) + v("IHP", k) + v("IG", k)


Reg = Callable[..., float]


@dataclass
class Spec:
    no: int
    name: str
    ecm: list[tuple[str, Reg]]      # 前期水準など（誤差修正項に入る）
    sr: list[tuple[str, Reg]]       # 短期項
    published: dict[str, float]     # 公表係数（同じ並び。定数は "const"）


SPECS = [
    Spec(9, "XGS",
         [("ln(XGS/WD_YVI)(-1)", lambda v: ln(v("XGS", 1) / v("WD_YVI", 1))),
          ("ln rpx(-1)", lambda v: ln(rpx(v, 1))),
          ("TIME(-1)", lambda v: v("TIME", 1)), ("TIME(-1)^2", lambda v: v("TIME", 1) ** 2)],
         [("dlog WD_YVI", lambda v: dl(v, "WD_YVI")),
          ("MA5 前年比 ln rpx(-1)", lambda v: sum(ln(rpx(v, 1 + j)) - ln(rpx(v, 5 + j)) for j in range(5)) / 5),
          ("D202", lambda v: v("D202"))],
         {"ln(XGS/WD_YVI)(-1)": -0.229111, "ln rpx(-1)": -0.229111 * 0.198561, "TIME(-1)": 0.229111 * 0.008266,
          "TIME(-1)^2": -0.229111 * 4.82e-05, "dlog WD_YVI": 1.297672, "MA5 前年比 ln rpx(-1)": -0.079268,
          "D202": -0.229254, "const": 0.229111 * 6.657787}),
    Spec(65, "PXGS",
         [("ln(PXGS/FXS)(-1)", lambda v: ln(v("PXGS", 1) / v("FXS", 1))),
          ("ln(CGPIAT/FXS)(-1)", lambda v: ln(v("CGPIAT", 1) / v("FXS", 1))),
          ("TIME", lambda v: v("TIME"))],
         [("dlog FXS", lambda v: dl(v, "FXS")), ("dlog WD_PX", lambda v: dl(v, "WD_PX"))],
         {"ln(PXGS/FXS)(-1)": -0.161846, "ln(CGPIAT/FXS)(-1)": 0.161846 * 0.725350, "TIME": -0.161846 * 0.002055,
          "dlog FXS": 0.399314, "dlog WD_PX": 0.231007, "const": -0.161846 * 0.985034}),
    Spec(67, "PFUELAT",
         [("ln PFUELAT(-1)", lambda v: ln(v("PFUELAT", 1))),
          ("ln(POILD·FXS)(-1)", lambda v: ln(v("POILD", 1) * v("FXS", 1)))],
         [("dlog POILD", lambda v: dl(v, "POILD")), ("dlog FXS", lambda v: dl(v, "FXS"))],
         {"ln PFUELAT(-1)": -0.329477, "ln(POILD·FXS)(-1)": 0.329477 * 0.879168, "dlog POILD": 0.667851,
          "dlog FXS": 0.894119, "const": -0.329477 * 7.984062 + 0.000210}),
    Spec(68, "PNFMGSAT",
         [("ln PNFMGSAT(-1)", lambda v: ln(v("PNFMGSAT", 1))),
          ("ln(WD_PI·FXS)(-1)", lambda v: ln(v("WD_PI", 1) * v("FXS", 1))),
          ("TIME(-1)", lambda v: v("TIME", 1)), ("TIME(-1)^2", lambda v: v("TIME", 1) ** 2)],
         [("dlog(WD_PI·FXS)", lambda v: ln(v("WD_PI") * v("FXS")) - ln(v("WD_PI", 1) * v("FXS", 1)))],
         {"ln PNFMGSAT(-1)": -0.360246, "ln(WD_PI·FXS)(-1)": 0.360246 * 0.250637, "TIME(-1)": -0.360246 * 0.010084,
          "TIME(-1)^2": 0.360246 * 2.81e-05, "dlog(WD_PI·FXS)": 0.336684, "const": -0.360246 * 1.496870}),
    Spec(11, "FUEL",
         [("ln(FUEL/GDP)(-1)", lambda v: ln(v("FUEL", 1) / v("GDP", 1))),
          ("ln rpf(-1)", lambda v: ln(rpf(v, 1))), ("TIME(-1)", lambda v: v("TIME", 1))],
         [("dlog GDP", lambda v: dl(v, "GDP"))]
         + [(f"Δln rpf(-{k})", (lambda v, _k=k: ln(rpf(v, _k)) - ln(rpf(v, _k + 1)))) for k in (1, 2, 3, 4)],
         {"ln(FUEL/GDP)(-1)": -0.171986, "ln rpf(-1)": -0.171986 * 0.002409, "TIME(-1)": -0.171986 * 0.001171,
          "dlog GDP": 0.047406, "Δln rpf(-1)": 0.172695, "Δln rpf(-2)": -0.175121, "Δln rpf(-3)": 0.116953,
          "Δln rpf(-4)": -0.036201, "const": -0.171986 * 3.000749}),
    Spec(12, "NFMGS",
         [("ln NFMGS(-1)", lambda v: ln(v("NFMGS", 1))), ("ln INV3(-1)", lambda v: ln(inv3(v, 1))),
          ("ln(CP+CG)(-1)", lambda v: ln(v("CP", 1) + v("CG", 1))), ("ln rpn(-1)", lambda v: ln(rpn(v, 1))),
          ("TIME(-1)", lambda v: v("TIME", 1))],
         [("Δln INV3", lambda v: ln(inv3(v, 0)) - ln(inv3(v, 1))), ("dlog CP", lambda v: dl(v, "CP")),
          ("dlog CP(-1)", lambda v: dl(v, "CP", 1)), ("Δln rpn(-2)", lambda v: ln(rpn(v, 2)) - ln(rpn(v, 3)))],
         {"ln NFMGS(-1)": -0.000380, "ln INV3(-1)": 0.000380 * 0.448526, "ln(CP+CG)(-1)": 0.000380 * 2.054694,
          "ln rpn(-1)": 0.000380 * 0.196224, "TIME(-1)": 0.000380 * 0.006261, "Δln INV3": 0.034363,
          "dlog CP": 0.957629, "dlog CP(-1)": 0.787116, "Δln rpn(-2)": -0.109475, "const": -0.000380 * 21.50892}),
    Spec(56, "PCPAT",
         [("ln(PCPAT/PGDPAT)(-1)", lambda v: ln(v("PCPAT", 1) / v("PGDPAT", 1))),
          ("ln(PMGSAT/PGDPAT)(-1)", lambda v: ln(v("PMGSAT", 1) / v("PGDPAT", 1))),
          ("TIME(-1)", lambda v: v("TIME", 1))],
         [("dlog PGDPAT", lambda v: dl(v, "PGDPAT")), ("dlog PGDPAT(-1)", lambda v: dl(v, "PGDPAT", 1)),
          ("dlog PFUELAT", lambda v: dl(v, "PFUELAT"))],
         {"ln(PCPAT/PGDPAT)(-1)": -0.048746, "ln(PMGSAT/PGDPAT)(-1)": 0.048746 * 0.021043,
          "TIME(-1)": 0.048746 * 0.000646, "dlog PGDPAT": 0.567277, "dlog PGDPAT(-1)": 0.198024,
          "dlog PFUELAT": 0.018442, "const": -0.048746 * 0.092200}),
    Spec(57, "CGPIAT",
         [("ln(CGPIAT/PMGSAT)(-1)", lambda v: ln(v("CGPIAT", 1) / v("PMGSAT", 1))),
          ("ln(PGDPAT/PMGSAT)(-1)", lambda v: ln(v("PGDPAT", 1) / v("PMGSAT", 1))),
          ("TIME(-1)", lambda v: v("TIME", 1))],
         [("dlog PMGSAT", lambda v: dl(v, "PMGSAT")), ("dlog PGDPAT", lambda v: dl(v, "PGDPAT")),
          ("dlog CUX(-1)", lambda v: dl(v, "CUX", 1))],
         {"ln(CGPIAT/PMGSAT)(-1)": -0.033739, "ln(PGDPAT/PMGSAT)(-1)": 0.033739 * 0.650307,
          "TIME(-1)": -0.033739 * 0.000317, "dlog PMGSAT": 0.191675, "dlog PGDPAT": 0.483802,
          "dlog CUX(-1)": 0.019649, "const": 0.033739 * 0.014447 - 0.000488}),
]
SPEC = {s.name: s for s in SPECS}
PRICE_EQS = ("PXGS", "PFUELAT", "PNFMGSAT", "PCPAT", "CGPIAT")  # 数量の式（9・11・12）は公表係数のまま

# 長期の弾力性（為替・相対価格に関するもの）: 名前, 計算
LR = {
    "XGS": ("長期: 輸出の相対価格弾力性", lambda c: -c["ln rpx(-1)"] / c["ln(XGS/WD_YVI)(-1)"]),
    "PXGS": ("長期: 円建て輸出物価の為替弾力性（1−b）",
             lambda c: 1 - (-c["ln(CGPIAT/FXS)(-1)"] / c["ln(PXGS/FXS)(-1)"])),
    "PFUELAT": ("長期: 燃料輸入物価の円建て原油価格弾力性", lambda c: -c["ln(POILD·FXS)(-1)"] / c["ln PFUELAT(-1)"]),
    "PNFMGSAT": ("長期: 非燃料輸入物価の円建て海外価格弾力性", lambda c: -c["ln(WD_PI·FXS)(-1)"] / c["ln PNFMGSAT(-1)"]),
    "FUEL": ("長期: 燃料輸入の相対価格弾力性", lambda c: -c["ln rpf(-1)"] / c["ln(FUEL/GDP)(-1)"]),
    "NFMGS": ("長期: 非燃料輸入の相対価格弾力性", lambda c: -c["ln rpn(-1)"] / c["ln NFMGS(-1)"]),
    "PCPAT": ("長期: 消費デフレーターの輸入物価弾力性", lambda c: -c["ln(PMGSAT/PGDPAT)(-1)"] / c["ln(PCPAT/PGDPAT)(-1)"]),
    "CGPIAT": ("長期: 企業物価の輸入物価弾力性（1−b）",
               lambda c: 1 - (-c["ln(PGDPAT/PMGSAT)(-1)"] / c["ln(CGPIAT/PMGSAT)(-1)"])),
}
SPEED = {s.name: s.ecm[0][0] for s in SPECS}
SR_FX = {"XGS": "MA5 前年比 ln rpx(-1)", "PXGS": "dlog FXS", "PFUELAT": "dlog FXS", "PNFMGSAT": "dlog(WD_PI·FXS)",
         "FUEL": "Δln rpf(-1)", "NFMGS": "Δln rpn(-2)", "PCPAT": "dlog PFUELAT", "CGPIAT": "dlog PMGSAT"}


# ---------------------------------------------------------------------------
# 推定
# ---------------------------------------------------------------------------
def design(d: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    X = {c: d[c].to_numpy(dtype=float) for c in d.columns}
    rows = {}
    for t in range(len(d)):
        def v(nm, k=0, _t=t):
            i = _t - k
            return X[nm][i] if i >= 0 else np.nan
        try:
            r = {"y": ln(v(spec.name)) - ln(v(spec.name, 1))}
            for nm, f in spec.ecm + spec.sr:
                r[nm] = f(v)
        except (ValueError, ZeroDivisionError):
            continue
        rows[d.index[t]] = r
    return pd.DataFrame.from_dict(rows, orient="index").astype(float)


def ols(df: pd.DataFrame, cols: list[str]) -> tuple[pd.Series, pd.Series, float, int]:
    y = df["y"].to_numpy()
    Xm = np.column_stack([np.ones(len(df))] + [df[c].to_numpy() for c in cols])
    b, *_ = np.linalg.lstsq(Xm, y, rcond=None)
    e = y - Xm @ b
    s2 = e @ e / (len(y) - Xm.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(Xm.T @ Xm)))
    r2 = 1 - e @ e / ((y - y.mean()) @ (y - y.mean()))
    names = ["const"] + cols
    return pd.Series(b, names), pd.Series(se, names), r2, len(y)


def estimate(spec: Spec, d: pd.DataFrame, a: str, z: str) -> dict:
    df = design(d, spec).dropna()
    df = df[(df.index >= pd.Period(a, "Q")) & (df.index <= pd.Period(z, "Q"))]
    cols = [nm for nm, _ in spec.ecm + spec.sr if df[nm].abs().max() > 0]  # 期間内に動かないダミーは落とす
    b, se, r2, n = ols(df, cols)
    coef = {nm: b.get(nm, 0.0) for nm, _ in spec.ecm + spec.sr}
    coef["const"] = b["const"]
    return dict(coef=coef, se=se, r2=r2, n=n, start=str(df.index[0]), end=str(df.index[-1]))


def make_eq(spec: Spec, coef: dict) -> tuple[M.Eq, Callable]:
    def term(v, _c=coef):
        return sum(_c[nm] * f(v) for nm, f in spec.ecm)

    def rhs(v, _c=coef):
        return _c["const"] + term(v) + sum(_c[nm] * f(v) for nm, f in spec.sr)

    return M.Eq(spec.no, spec.name, "dlog", rhs), term


# ---------------------------------------------------------------------------
# シミュレーション
# ---------------------------------------------------------------------------
def scenario(data: pd.DataFrame, variant: dict[str, tuple[M.Eq, Callable]], mode: str):
    eqs = M.build_equations()
    eqs = [variant[e.name][0] if e.name in variant else e for e in eqs]
    m = M.Model(eqs)
    af = m.add_factors(data, SIM_START, SIM_END)
    base = m.solve(data, SIM_START, SIM_END, af)
    mask = (base.index >= pd.Period(SIM_START, "Q")) & (base.index <= pd.Period(SIM_END, "Q"))
    live = E.DEFAULT_LIVE if mode == "既定" else frozenset(E.ECM_TERMS) | frozenset(variant)
    over, cols = E.frozen_overrides(m, base, mask, live=live)
    # 差し替えた式の誤差修正項は、その式自身の項で固定し直す
    X = {c: base[c].to_numpy(dtype=float) for c in base.columns}
    for name, (eq, term) in variant.items():
        if name in live:
            over.pop(name, None)
            continue
        vals = np.full(len(base), np.nan)
        for t in np.where(mask)[0]:
            vals[t] = term(lambda nm, k=0, _t=t: X[nm][_t - k])
        col = f"ECMBASE_{name}"
        cols[col] = pd.Series(vals, index=base.index)
        over[name] = M.Eq(eq.no, eq.name, eq.kind, (lambda v, _e=eq, _t=term, _c=col: _e.rhs(v) - _t(v) + v(_c)))
    d = base.copy()
    for k_, v_ in cols.items():
        d[k_] = v_
    on = pd.Series((base.index >= pd.Period(SIM_START, "Q")).astype(float), index=base.index)
    shock = m.solve(d, SIM_START, SIM_END, af, fixed={"FXS": base["FXS"] * (1 + FX_SHOCK * on)}, overrides=over)
    return base, shock


def sim_data() -> pd.DataFrame:
    data = load(SIM_FILE)
    need = pd.Period(SIM_END, "Q") + 2
    if data.index.max() < need:
        data = data.reindex(pd.period_range(data.index.min(), need, freq="Q"))
        data["RTCI"] = data["RTCI"].ffill()
    return data


def annual(base, shock, var):
    dev = (shock.loc[SIM_START:SIM_END, var] / base.loc[SIM_START:SIM_END, var] - 1) * 100
    return dev.groupby(dev.index.year).mean().tolist()


def main() -> None:
    pd.set_option("display.width", 250)
    est = load(EST_FILE)
    fits = {k: {s.name: estimate(s, est, a, z) for s in SPECS} for k, (a, z, _) in SAMPLES.items()}

    # 係数表（主要な係数）
    rows, full = [], []
    for s in SPECS:
        sets = {"公表": s.published} | {k: fits[k][s.name]["coef"] for k in SAMPLES}
        lr_name, lr_f = LR[s.name]
        for item, f in [("誤差修正の速度", lambda c: c[SPEED[s.name]]), (lr_name, lr_f),
                        (f"短期: {SR_FX[s.name]}", lambda c: c[SR_FX[s.name]])]:
            r = {"式": f"式{s.no} {s.name}", "項目": item}
            for k, c in sets.items():
                r[k] = f(c)
            for k in SAMPLES:
                r[f"{k}_t"] = (fits[k][s.name]["coef"][SPEED[s.name]] / fits[k][s.name]["se"][SPEED[s.name]]
                               if item == "誤差修正の速度" else
                               (fits[k][s.name]["coef"][SR_FX[s.name]] / fits[k][s.name]["se"][SR_FX[s.name]]
                                if item.startswith("短期") else np.nan))
            rows.append(r)
        for k in SAMPLES:
            fz = fits[k][s.name]
            for nm in ["const"] + [n for n, _ in s.ecm + s.sr]:
                full.append({"式": s.no, "変数": s.name, "期間": k, "推定期間": f"{fz['start']}〜{fz['end']}",
                             "観測数": fz["n"], "R2": fz["r2"], "項": nm, "係数": fz["coef"][nm],
                             "標準誤差": fz["se"].get(nm, np.nan), "公表": s.published.get(nm, np.nan)})
    coef = pd.DataFrame(rows)
    coef.to_csv(OUT / "fxre_coef.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    pd.DataFrame(full).to_csv(OUT / "fxre_coef_full.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    print(coef.round(4).to_string(index=False))

    data = sim_data()
    variants = {"公表係数": {}} | {
        f"推定{k}": {s.name: make_eq(s, fits[k][s.name]["coef"]) for s in SPECS} for k in SAMPLES} | {
        f"推定{k}（物価の式だけ）": {s.name: make_eq(s, fits[k][s.name]["coef"]) for s in SPECS if s.name in PRICE_EQS}
        for k in ("A", "B")}
    mult, paths = [], {}
    for mode in ("既定", "全ECM有効"):
        for label, var in variants.items():
            b, sh = scenario(data, var, mode)
            r = {"モード": mode, "係数": label}
            for v_ in REPORT:
                for i, x in enumerate(annual(b, sh, v_), 1):
                    r[f"{v_}_{i}"] = x
            mult.append(r)
            for v_ in ("GDP", "PCP", "XGS", "MGS", "CGPI"):
                paths[(mode, label, v_)] = ((sh.loc[SIM_START:SIM_END, v_] / b.loc[SIM_START:SIM_END, v_] - 1) * 100
                                            ).reset_index(drop=True)
            print(mode, label, {k: round(r[f"{k}_3"], 3) for k in ("GDP", "XGS", "MGS", "PCP", "CGPI", "PXGS", "PMGS")})
    mult = pd.DataFrame(mult)
    mult.to_csv(OUT / "fxre_mult.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    p = pd.DataFrame({f"{a}|{b_}|{c}": s for (a, b_, c), s in paths.items()})
    p.index = range(1, len(p) + 1)
    p.to_csv(OUT / "fxre_paths.csv", encoding="utf-8-sig", float_format="%.6f")

    # 1本ずつ差し替え（推定B）: どの式が効いているか
    dec = []
    for mode in ("既定", "全ECM有効"):
        for s in SPECS:
            b, sh = scenario(data, {s.name: make_eq(s, fits["B"][s.name]["coef"])}, mode)
            r = {"モード": mode, "差し替えた式": f"式{s.no} {s.name}"}
            for v_ in ("GDP", "XGS", "MGS", "PCP", "CGPI"):
                for i, x in enumerate(annual(b, sh, v_), 1):
                    r[f"{v_}_{i}"] = x
            dec.append(r)
    dec = pd.DataFrame(dec)
    dec.to_csv(OUT / "fxre_decomp.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    print(dec[["モード", "差し替えた式", "GDP_3", "XGS_3", "MGS_3", "PCP_3", "CGPI_3"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
