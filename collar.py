"""주금공 관점: H-Shield(하락보장 노트 + 청년 상승노트) 이용 vs 미이용.

미이용 = 아무 거래도 하지 않음 (현금흐름 0, 자본비율은 집값 경로만 반영).
이용 = 보장 계정(수수료·옵션료·스프레드·보장금) + 청년 계정(국고 이자 수취·상승분 지급)을
       발생 시점에 기본재산에 반영한 자본비율 경로.
청년 계정 이자는 구조 효과만 보기 위해 현재 국고 3년 3.683% 고정을 기본으로 한다
(발행월 금리를 쓰면 1990년대 고금리 효과가 섞임).
"""
import math

import numpy as np
import pandas as pd

import hshield_backtest as hb

UP_BE = hb.Y3_FIXED * 3 / hb.Y_MULT      # 청년 계정 손익분기 상승률 (≈7.37%)


def window_paths(df, idx, cr, rate="fixed"):
    rows = []
    for _, r in df.iterrows():
        s = pd.Period(r["기준월"], freq="M")
        path = np.array([idx[s + t] for t in range(1, 37)])
        dd = 1 - path / idx[s]
        trig = bool(r["발동"])
        tau = int(r["τ"]) if trig else None
        pm = tau + 1 if trig else None
        q_paid = r["쿠폰분기"]
        y3 = hb.Y3_FIXED if rate == "fixed" else r["y3"]
        hold = r["보유개월"]
        cash = np.zeros(37)                          # t=0..36, 억원, 해당 월 발생
        cash[0] -= hb.FEE + hb.OPT_PREM
        for k in range(1, q_paid + 1):               # 분기 초 선지급
            cash[3 * (k - 1)] -= hb.SPREAD * hb.SIZE / 4
        for t in range(1, int(hold) + 1):
            cash[min(t, 36)] += hb.YOUTH * y3 / 12
        if trig:
            cash[pm] += r["지급액"]
        else:
            cash[36] -= r["청년_상승분"]
        cum = np.cumsum(cash)[1:] / 1e4              # 조원, t=1..36
        cr0 = cr(dd)
        cr1 = cr(dd, cum)
        guar = -(hb.FEE + hb.OPT_PREM) - hb.SPREAD * hb.SIZE * q_paid / 4 + (r["지급액"] if trig else 0)
        youth = hb.YOUTH * y3 * hold / 12 - r["청년_상승분"]
        rows.append(dict(
            기준월=r["기준월"], 발동=trig, 변화3년=r["변화3년"], 최대하락=r["최대하락"],
            보장계정=guar, 청년계정=youth, 순현금=guar + youth,
            CR최저_미이용=cr0.min(), CR최저_이용=cr1.min(),
            CR만기_미이용=cr0[-1], CR만기_이용=cr1[-1],
            위반_미이용=bool((cr0 < 1).any()), 위반_이용=bool((cr1 < 1).any()),
        ))
    return pd.DataFrame(rows)


def state_of(row):
    if row["발동"]:
        return "① 발동 (3년 내 13.5% 이상 하락)"
    if row["최대하락"] >= 0.08 and row["변화3년"] < 0:
        return "② 미발동 · 8~13.5% 하락 경험 (스트레스)"
    if row["변화3년"] < 0:
        return "③ 미발동 · 3년 뒤 하락"
    if row["변화3년"] <= UP_BE:
        return f"④ 0~{UP_BE*100:.1f}% 상승"
    if row["변화3년"] < 0.20:
        return f"⑤ {UP_BE*100:.1f}~20% 상승"
    return "⑥ 20% 이상 상승 (상한)"


def by_state(c):
    c = c.copy()
    c["상태"] = c.apply(state_of, axis=1)
    g = c.groupby("상태")
    out = pd.DataFrame({
        "창 수": g.size(),
        "비중%": g.size() / len(c) * 100,
        "보장 계정(억)": g["보장계정"].mean(),
        "청년 계정(억)": g["청년계정"].mean(),
        "순현금(억)": g["순현금"].mean(),
        "CR최저 미이용%": g["CR최저_미이용"].mean() * 100,
        "CR최저 이용%": g["CR최저_이용"].mean() * 100,
        "CR최저 개선%p": (g["CR최저_이용"].mean() - g["CR최저_미이용"].mean()) * 100,
    }).reset_index()
    return c, out


def spec_compare(c):
    """명세서 7.1(모형) 상태 구분과 역사 빈도 비교 (미발동 경로, 청년 계정)."""
    nt = c[~c["발동"]]
    n = len(c)
    rows = []
    for lab, m, spec_p, spec_v in [
        ("하락", nt["변화3년"] < 0, 24, 331.5),
        ("최대 8% 이상 하락 (13.5% 미만)", nt["최대하락"] >= 0.08, 11, 307.6),
        (f"{UP_BE*100:.1f}% 넘게 상승", nt["변화3년"] > UP_BE, 47, -356.6),
        ("20% 이상 상승", nt["변화3년"] >= 0.20, 15, -568.5),
    ]:
        rows.append([lab, spec_p, m.sum() / n * 100, spec_v, nt.loc[m, "청년계정"].mean()])
    return pd.DataFrame(rows, columns=["3년 뒤 집값 (미발동 경로)", "모형 확률%", "역사 빈도%",
                                       "모형 청년계정(억)", "역사 청년계정(억)"])


def upside_compare(col, lc, scen="기본"):
    """상승 경로: 집값 상승으로 줄어드는 미래손실(경제적 이익) 대비 상품 비용.

    손실곡선(CSV 02)은 하락폭 0~26%만 있으므로, 0~10% 구간에서 ln L은 선형, F는 선형으로 맞춰
    상승 쪽(하락폭 < 0)으로 연장한 추정치다. 이익 = (F − L)(상승) − (F − L)(0).
    """
    c = lc[lc["시나리오"] == scen]
    d = c["KB하락폭(%)"].values / 100
    L = c["미래손실현가L(조)"].values
    F = c["미래보증료현가F(조)"].values
    m = d <= 0.10
    kL, bL = np.polyfit(d[m], np.log(L[m]), 1)
    kF, bF = np.polyfit(d[m], F[m], 1)
    e0 = F[0] - L[0]

    def gain(r):
        dd = -r
        return ((bF + kF * dd) - math.exp(bL + kL * dd) - e0) * 1e4   # 억원

    up = col[(~col["발동"]) & (col["변화3년"] > 0)].copy()
    up["집값이익"] = [gain(r) for r in up["변화3년"]]
    up["청년지급"] = hb.YOUTH * hb.Y3_FIXED * 3 - up["청년계정"]
    bins = [0, UP_BE, 0.20, 10]
    labs = [f"0~{UP_BE*100:.1f}% 상승", f"{UP_BE*100:.1f}~20% 상승", "20% 이상 상승"]
    up["구간"] = pd.cut(up["변화3년"], bins, labels=labs)
    g = up.groupby("구간", observed=True).agg(
        창=("집값이익", "size"), 평균상승=("변화3년", "mean"), 집값이익=("집값이익", "mean"),
        청년지급=("청년지급", "mean"), 상품순현금=("순현금", "mean")).reset_index()
    g["평균상승"] *= 100
    g["남는이익"] = g["집값이익"] + g["상품순현금"]
    g["비용비중"] = -g["상품순현금"] / g["집값이익"] * 100
    g["청년비중"] = g["청년지급"] / g["집값이익"] * 100
    tbl = g.rename(columns={"구간": "3년 집값 변화", "창": "창 수", "평균상승": "평균 상승%",
                            "집값이익": "집값 상승 이익(억)", "청년지급": "청년 상승분 지급(억)",
                            "상품순현금": "상품 순현금(억)", "남는이익": "상품 후 남는 이익(억)",
                            "비용비중": "상품 비용/이익%", "청년비중": "청년 지급/이익%"})
    tbl["창 수"] = tbl["창 수"].astype(str)
    fit_err = abs(math.exp(bL + kL * 0.05) - L[np.isclose(d, 0.05)][0]) / L[np.isclose(d, 0.05)][0] * 100
    info = dict(fit_err=fit_err, all_cost=(-up["순현금"].sum()) / up["집값이익"].sum() * 100,
                keep=100 - (-up["순현금"].sum()) / up["집값이익"].sum() * 100, n=len(up))
    return tbl, g, info


def theory_line(r):
    """미발동 시 이론 순현금 (고정금리): 보장 계정 −599억 + 청년 계정."""
    youth = hb.YOUTH * hb.Y3_FIXED * 3 - hb.YOUTH * min(max(hb.Y_MULT * r, 0), hb.Y_CAP)
    guar = -(hb.FEE + hb.OPT_PREM) - hb.SPREAD * hb.SIZE * 3
    return guar + youth
