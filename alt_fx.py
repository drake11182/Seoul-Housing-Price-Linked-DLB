"""환율 하한 옵션 대안 비교 (명세서 v2.1 6장 가격 방식 준용).

모든 대안은 달러 원금 X = 0.375조 / FX(s)를 그대로 쓰고, 보장 지급 구조만 바꾼다.
옵션료: Garman-Kohlhagen 달러 풋 × 보정계수(현행 ATM 독립 7.5억에 맞춤) + 딜러 마진 0.5억.
"""
import math

import numpy as np
import pandas as pd

import hshield_backtest as hb

RD, RF = 0.03683, 0.0412       # 원화(국고3년), 달러(TB3M)
T_PAY = 2.19                   # 평균 지급 시점 (명세서 6장)
VOL = 0.066                    # 2010년 이후 변동성 (명세서 기본)
ANCHOR = 7.5 * hb.SIZE / 3750   # 현행 ATM 독립 가격 (0.375조당 7.5억)
MARGIN = 0.5 * hb.SIZE / 3750
GATE = 1.10                    # 발행 게이트: FX(s) / 12개월 평균 > 1.10이면 발행 보류
CAP = 0.10                     # 풋 스프레드: 딜러 보전 한도 = 규모의 10%


def ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def gk_put(m, vol=VOL, T=T_PAY):
    """S=1, K=m(행사가/현물) 달러 풋 가치 (현물 대비 비율)."""
    if m <= 0:
        return 0.0
    d1 = (math.log(1 / m) + (RD - RF + vol ** 2 / 2) * T) / (vol * math.sqrt(T))
    d2 = d1 - vol * math.sqrt(T)
    return m * math.exp(-RD * T) * ncdf(-d2) - math.exp(-RF * T) * ncdf(-d1)


K_CAL = ANCHOR / (hb.SIZE * gk_put(1.0))   # 발동확률·시점 분포를 흡수하는 보정계수


def premium(m_hi, m_lo=None):
    v = gk_put(m_hi) - (gk_put(m_lo) if m_lo else 0.0)
    return K_CAL * hb.SIZE * v + MARGIN


ALTS = [
    ("A0", "현행: 행사가 = 발행월 환율"),
    ("A1", "행사가 = 발행 전 6개월 평균"),
    ("A2", "행사가 = 발행 전 12개월 평균"),
    ("A7", "행사가 = min(발행월, 12개월 평균)"),
    ("A3", "풋 스프레드 (딜러 보전 한도 10%)"),
    ("A4", "발행 게이트 (환율 급등월 발행 보류)"),
    ("A5", "옵션 없음 (무헤지)"),
    ("A6", "고정 선물환 (지급액 = 규모 고정)"),
]


def run(df, idx, fx, cr):
    rows = []
    for _, r in df.iterrows():
        s = pd.Period(r["기준월"], freq="M")
        fx0 = fx[s]
        X = hb.SIZE / fx0
        avg6 = fx[s - 5: s].mean()
        avg12 = fx[s - 11: s].mean()
        gated = fx0 / avg12 > GATE
        trig = bool(r["발동"])
        conv = X * r["지급환율"] if trig else 0.0
        if trig:
            path = np.array([idx[s + t] for t in range(1, 37)])
            dd = 1 - path / idx[s]
            pm = int(r["τ"]) + 1
        for code, _ in ALTS:
            issued = not (code == "A4" and gated)
            if code in ("A0", "A4"):
                K = fx0; prem = premium(1.0); floor = hb.SIZE
                pay = max(floor, conv)
            elif code in ("A1", "A2", "A7"):
                K = {"A1": avg6, "A2": avg12, "A7": min(fx0, avg12)}[code]
                prem = premium(K / fx0); floor = X * K
                pay = max(floor, conv)
            elif code == "A3":
                K = fx0; prem = premium(1.0, 1 - CAP); floor = hb.SIZE * (1 - CAP)
                pay = conv + min(max(0.0, hb.SIZE - conv), CAP * hb.SIZE)
            elif code == "A5":
                prem = 0.0; floor = 0.0; pay = conv
            else:  # A6 고정 선물환: 지급액 0.375조 고정, 환차익은 딜러 몫
                prem = 0.0; floor = hb.SIZE; pay = hb.SIZE
            if not trig:
                pay = 0.0
            dealer = prem - (pay - conv) if trig else prem
            if trig:
                prow = np.array([pay / 1e4 if t >= pm else 0 for t in range(1, 37)])
                crmin = cr(dd, prow).min()
            else:
                crmin = np.nan
            guar = -(hb.FEE + prem) - (-r["주금공_스프레드"]) + pay
            if not issued:
                prem = dealer = guar = pay = 0.0; crmin = r["CR최저_보장없음"] if trig else np.nan
            rows.append(dict(기준월=r["기준월"], 대안=code, 발행=issued, 발동=trig, 하한=floor if issued else 0.0,
                             옵션료=prem, 수령액=pay, 환전액=conv, 딜러=dealer, 주금공_보장=guar,
                             증권사=r["증권사"] if issued else 0.0, CR최저_보장후=crmin,
                             CR최저_보장없음=r["CR최저_보장없음"], 환율비율=fx0 / avg12))
    return pd.DataFrame(rows)


def summarize(a):
    out = []
    for code, name in ALTS:
        d = a[a["대안"] == code]
        t = d[d["발동"]]
        ti = t[t["발행"]]
        out.append(dict(
            대안=f"{code} {name}",
            발행창=int(d["발행"].sum()),
            옵션료_평균=d.loc[d["발행"], "옵션료"].mean(),
            발동시_수령_평균=ti["수령액"].mean(),
            발동시_수령_최저=ti["수령액"].min(),
            하한미달=int((ti["수령액"] < hb.SIZE - 1e-6).sum()),
            보호상실=int((~t["발행"]).sum()),
            CR최저=t["CR최저_보장후"].min() * 100,
            CR위반=int((t["CR최저_보장후"] < 1).sum()),
            딜러_평균=d.loc[d["발행"], "딜러"].mean(),
            딜러_최저=d["딜러"].min(),
            딜러_손실창=int((d["딜러"] < -1e-9).sum()),
            주금공_보장_평균=d.loc[d["발행"], "주금공_보장"].mean(),
            증권사_합계=d["증권사"].sum(),
        ))
    return pd.DataFrame(out)


def today_quotes(fx):
    s = fx.index[-1]
    fx0, a6, a12 = fx[s], fx[s - 5: s].mean(), fx[s - 11: s].mean()
    return pd.DataFrame([
        ["A0 현행 (ATM)", fx0, premium(1.0)],
        ["A1 6개월 평균", a6, premium(a6 / fx0)],
        ["A2 12개월 평균", a12, premium(a12 / fx0)],
        ["A7 min(발행월, 12개월 평균)", min(fx0, a12), premium(min(fx0, a12) / fx0)],
        ["A3 풋 스프레드 10%", fx0, premium(1.0, 1 - CAP)],
    ], columns=["대안", "행사가(원)", "옵션료(억)"]), fx0, fx0 / a12
