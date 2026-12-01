"""
제안서 9장 시나리오별 3년 손익(결정적 계산)과 과거 발행 구간 확인. v3 구조 기준.
금액 단위: 억원. T2 연 기대손실은 ab.py 결과(ab.json)를 읽는다(반올림하지 않음).

주금공 손익은 두 덩어리로 나눈다.
- 고유계정: T2 스프레드 지출, 청년 노트 이자 수입, 청년 상승분 지급, T1 출연(발동 시 −2,300억)
- 주연보: T1 출연 수령(+2,300억), T2 보장금 수령(+4,100억) → 기본재산 증가, 법정 부족분 감소
공사 전체로 보면 T1은 계정 간 이전이라 0이다.
법정 부족분은 assumptions.py의 분모·잔액·손실곡선 기준, 손실 즉시 인식.
"""
import csv, json, math
import numpy as np
from paths import KB_CSV, out_path
import assumptions as A
from loss_curve import curve

ab = json.load(open(out_path("ab.json"), encoding="utf-8"))
EL = ab["w"]["EL_yr_A"]
dec, hp = curve()
BUF = A.buffer()
T2_EOK = A.PA + A.PD                 # 4,100억 (ILS 3,000 + 파생 1,100)
T1_EOK = A.T1_PAY * 1e4              # 2,300억
YOUTH_INT = A.YOUTH * A.YOUTH_RATE   # 연 90억

rows = list(csv.DictReader(open(KB_CSV, encoding="utf-8")))
s = np.array([float(r["national"]) for r in rows]); m = [int(r["month"]) for r in rows]


def first_month(d, K, n):
    h = d >= K
    c = h if n == 1 else (h[1:] & h[:-1])
    return int(c.argmax() + n) if c.any() else None


def hist_window(start):
    i = m.index(start)
    seg = s[i + 1:i + 37] / s[i]
    d = 1 - seg
    return dict(final=float(seg[-1] - 1), max_dd=float(d.max()),
                t1_month=first_month(d, A.T1_TRIGGER, A.T1_CONFIRM), t2_month=first_month(d, A.TRIGGER, A.CONFIRM))


def scenario(name, final, max_dd=0.0, t1_month=None, t2_month=None, mult=A.MULTS[0]):
    sp = mult * EL
    spread_yr = T2_EOK * sp
    loss = float(np.interp(max_dd, dec, hp))
    short0 = max(loss - BUF, 0.0)
    got = (A.T1_PAY if t1_month else 0) + (A.PAYOUT if t2_month else 0)
    short1 = max(short0 - got, 0.0)
    if t2_month is None:
        youth = min(max(A.YOUTH_K * final, 0), A.YOUTH_CAP)
        own = dict(spread=-spread_yr * 3, youth_int=YOUTH_INT * 3, youth_up=-A.YOUTH * youth)
        t2_inv = 3 * (A.R0 + sp)
    else:
        q = math.ceil(t2_month / 3)
        youth = 0.0
        own = dict(spread=-spread_yr * q / 4, youth_int=YOUTH_INT * t2_month / 12, youth_up=0.0)
        t2_inv = q * (A.R0 + sp) / 4 - A.LA
    own["t1"] = -T1_EOK if t1_month else 0.0
    fund = dict(t1=T1_EOK if t1_month else 0.0, t2=float(T2_EOK) if t2_month else 0.0)
    hf_total = sum(own.values()) + sum(fund.values())
    return dict(name=name, mult=mult, max_dd=round(max_dd * 100, 1), t1_month=t1_month, t2_month=t2_month,
                own={k: round(v) for k, v in own.items()}, own_total=round(sum(own.values())),
                fund={k: round(v) for k, v in fund.items()}, hf_total=round(hf_total),
                t2_investor_pct=round(t2_inv * 100, 1), youth_pct=round(youth * 100, 2),
                shortfall_no_hedge=round(short0, 2), shortfall=round(short1, 2))


h97, h91, h22 = hist_window(199710), hist_window(199104), hist_window(202206)
SC = [("기본 (연 2%)", 1.02 ** 3 - 1, 0.0, None, None),
      ("호황 (연 5%)", 1.05 ** 3 - 1, 0.0, None, None),
      ("2022년형", h22["final"], h22["max_dd"], h22["t1_month"], h22["t2_month"]),
      ("1997년형", h97["final"], h97["max_dd"], h97["t1_month"], h97["t2_month"]),
      ("1991년형", h91["final"], h91["max_dd"], h91["t1_month"], h91["t2_month"])]
res = dict(history={"199710": h97, "199104": h91, "202206": h22}, el=EL, buffer=BUF,
           scenarios=[scenario(*sc) for sc in SC],
           scenarios_first=[scenario(*sc, mult=A.MULTS[1]) for sc in SC])
for r in res["scenarios"] + res["scenarios_first"]:
    print(r)
print(res["history"])
json.dump(res, open(out_path("scenarios.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
