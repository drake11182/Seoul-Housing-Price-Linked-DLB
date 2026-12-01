"""
제안서 9장 시나리오별 3년 손익(결정적 계산)과 과거 발행 구간 확인.
금액 단위: 억원. 연 기대손실은 ab.py 결과(ab.json)를 그대로 읽는다(반올림하지 않음).
법정 부족분은 assumptions.py의 분모 기준, 손실 즉시 인식.
"""
import csv, json, math
import numpy as np
from paths import KB_CSV, out_path
import assumptions as A

ab = json.load(open(out_path("ab.json"), encoding="utf-8"))
EL_A = ab["w"]["EL_yr_A"]
thr = json.load(open(out_path("threshold.json"), encoding="utf-8"))["rows"]
dec = np.array([r["하락"] for r in thr]) / 100; hp = np.array([r["주택연금"] for r in thr])
BUF = A.buffer()

PA, PB = A.PA, A.PB
PAYOUT = PA * A.LA + PB * A.LB          # 4,000억
YOUTH_INT = A.YOUTH * A.YOUTH_RATE      # 연 약 109억
YOUTH_K, YOUTH_CAP = 1.3, 0.30

rows = list(csv.DictReader(open(KB_CSV, encoding="utf-8")))
s = np.array([float(r["national"]) for r in rows]); m = [int(r["month"]) for r in rows]


def hist_window(start):
    i = m.index(start)
    seg = s[i + 1:i + 37] / s[i]
    d = 1 - seg
    h = d >= A.TRIGGER
    c = h[1:] & h[:-1]
    return dict(final=float(seg[-1] - 1), max_dd=float(d.max()),
                trigger_month=int(c.argmax() + 2) if c.any() else None)


def scenario(name, final, max_dd=0.0, trigger_month=None, mult=A.MULTS[0]):
    sp_a = mult * EL_A; sp_b = sp_a * A.LB
    spread_yr = PA * sp_a + PB * sp_b
    loss = float(np.interp(max_dd, dec, hp))
    short0 = max(loss - BUF, 0.0)
    if trigger_month is None:
        youth = min(max(YOUTH_K * final, 0), YOUTH_CAP)
        parts = dict(spread=-spread_yr * 3, youth_int=YOUTH_INT * 3, youth_up=-A.YOUTH * youth, payout=0.0)
        a = 3 * (A.R0 + sp_a); b = 3 * (A.R0 + sp_b)
        short1 = short0
    else:
        q = math.ceil(trigger_month / 3)
        youth = 0.0
        parts = dict(spread=-spread_yr * q / 4, youth_int=YOUTH_INT * trigger_month / 12, youth_up=0.0, payout=PAYOUT)
        a = q * (A.R0 + sp_a) / 4 - A.LA
        b = q * (A.R0 + sp_b) / 4 - A.LB
        short1 = max(short0 - PAYOUT / 1e4, 0.0)
    hf = sum(parts.values())
    return dict(name=name, mult=mult, hf_eok=round(hf), parts={k: round(v) for k, v in parts.items()},
                class_a=round(a * 100, 1), class_b=round(b * 100, 1), youth_pct=round(youth * 100, 2),
                max_dd=round(max_dd * 100, 1), shortfall_no_hedge=round(short0, 2), shortfall=round(short1, 2))


h97, h91, h22 = hist_window(199710), hist_window(199104), hist_window(202206)
SC = [("기본 (연 2%)", 1.02 ** 3 - 1, 0.0, None),
      ("호황 (연 5%)", 1.05 ** 3 - 1, 0.0, None),
      ("2022년형", h22["final"], h22["max_dd"], None),
      ("1997년형", h97["final"], h97["max_dd"], h97["trigger_month"]),
      ("1991년형", h91["final"], h91["max_dd"], h91["trigger_month"])]
res = dict(history={"199710": h97, "199104": h91, "202206": h22}, el_a=EL_A, buffer=BUF,
           scenarios=[scenario(*sc) for sc in SC],
           scenarios_first=[scenario(*sc, mult=A.MULTS[1]) for sc in SC])
for r in res["scenarios"] + res["scenarios_first"]:
    print(r)
print(res["history"])
json.dump(res, open(out_path("scenarios.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
