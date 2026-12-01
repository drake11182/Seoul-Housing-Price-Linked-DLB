import os
from paths import KB_CSV, out_path, fig_path, HERE
"""
제안서 9장 시나리오별 3년 손익(결정적 계산)과 과거 발행 구간 확인.
금액 단위: 억원. 주금공 금액은 기준 가격(배수 2.5배), 청년 노트 조기상환 반영.
"""
import csv, json, math
import numpy as np

R0 = 0.03                       # 원화 기준금리
EL_A = 0.0236                   # 클래스 A 연 기대손실 (ab.py 기본 모형)
MULT = 2.5
SP_A, SP_B = MULT * EL_A, MULT * EL_A / 2
PA, PB = 3000, 2000             # 원금(억원)
PAYOUT = PA * 1.0 + PB * 0.5    # 4,000억
YOUTH_INT = 3000 * 0.03623      # 연 109억
YOUTH_K, YOUTH_CAP = 1.3, 0.30

rows = list(csv.DictReader(open(KB_CSV)))
s = np.array([float(r["national"]) for r in rows]); m = [int(r["month"]) for r in rows]


def hist_window(start):
    i = m.index(start)
    seg = s[i + 1:i + 37] / s[i]
    d = 1 - seg
    h = d >= 0.12
    c = h[1:] & h[:-1]
    return dict(final=float(seg[-1] - 1), max_dd=float(d.max()),
                trigger_month=int(c.argmax() + 2) if c.any() else None)


def scenario(name, final, trigger_month=None):
    spread_yr = PA * SP_A + PB * SP_B
    if trigger_month is None:
        hf = -spread_yr * 3 + YOUTH_INT * 3 - 3000 * min(max(YOUTH_K * final, 0), YOUTH_CAP)
        a = 3 * (R0 + SP_A); b = 3 * (R0 + SP_B)
        youth = min(max(YOUTH_K * final, 0), YOUTH_CAP)
    else:
        q = math.ceil(trigger_month / 3)
        hf = PAYOUT - spread_yr * q / 4 + YOUTH_INT * trigger_month / 12
        a = q * (R0 + SP_A) / 4 - 1.0
        b = q * (R0 + SP_B) / 4 - 0.5
        youth = 0.0
    return dict(name=name, hf_eok=round(hf), class_a=round(a * 100, 1), class_b=round(b * 100, 1),
                youth_pct=round(youth * 100, 2))


h97, h91, h22 = hist_window(199710), hist_window(199104), hist_window(202206)
res = dict(
    history={"199710": h97, "199104": h91, "202206": h22},
    scenarios=[
        scenario("기본 (연 2%)", 1.02 ** 3 - 1),
        scenario("호황 (연 5%)", 1.05 ** 3 - 1),
        scenario("2022년형", h22["final"]),
        scenario("1997년형", h97["final"], h97["trigger_month"]),
        scenario("1991년형", h91["final"], h91["trigger_month"]),
    ],
)
for r in res["scenarios"]:
    print(r)
print(res["history"])
json.dump(res, open(out_path("scenarios.json"), "w"), ensure_ascii=False, indent=1)
