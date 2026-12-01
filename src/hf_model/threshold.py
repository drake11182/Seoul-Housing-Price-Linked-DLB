import os
from paths import KB_CSV, out_path, fig_path, HERE
"""
집값 하락률 1%p 단위 주금공 추가손실 + 감당 여력 비교
- 사업별 사고율·배수는 기존 시나리오 값(0/-10/-20/-30%) 사이를 선형보간, -30% 넘으면 선형외삽
"""
import numpy as np, json
import hf_el_model as m
import combo as c

KN = [-0.30, -0.20, -0.10, 0.0]
def lerp(table):
    xs = KN; ys = [table[k] for k in xs]
    def f(s):
        if s < xs[0]:  # 외삽
            slope = (ys[1] - ys[0]) / (xs[1] - xs[0]); return ys[0] + slope * (s - xs[0])
        return float(np.interp(s, xs, ys))
    return f

class Interp(dict):
    def __init__(self, base): super().__init__(base); self.f = lerp(base)
    def __missing__(self, k): return self.f(k)

m.JEONSE_LOAN_RATE = Interp({k: m.JEONSE_LOAN_RATE[k] for k in KN})
m.JEONSE_RET_RATE = Interp({k: m.JEONSE_RET_RATE[k] for k in KN})
m.PF_EL_RATE = Interp({k: m.PF_EL_RATE[k] for k in KN})
c.MACRO = Interp({k: c.MACRO[k] for k in KN})

BASE = {
    "MBS": c.mbs_el(0.0), "전세": m.jeonse_loan_el(0.0), "지킴": m.jeonse_ret_el(0.0),
    "PF": m.pf_el(0.0), "주택연금": m.rm_el(0.0)[0],
}

def inc(shock):
    v = {"MBS": c.mbs_el(shock), "전세": m.jeonse_loan_el(shock), "지킴": m.jeonse_ret_el(shock),
         "PF": m.pf_el(shock), "주택연금": m.rm_el(shock)[0]}
    return {k: v[k] - BASE[k] for k in v}

# 감당 여력 (조원)
EARN_3Y = (1.0377 + 0.1502) * 3          # 2025 기금 재정운영결과 + 고유 당기순이익, 3년
CORE_BUF = 5.2 * (0.0869 - 0.06) / 0.0869  # 핵심자본비율 6%까지 여유 (고유계정, MBS 손실 대상)
FUND_NET = 12.4                           # 기금 순자산 (2025e 전망치 기반 추정)

if __name__ == "__main__":
    rows = []
    for p in range(0, 41):
        s = -p / 100
        d = inc(s)
        near = d["MBS"] + d["전세"] + d["지킴"] + d["PF"]
        tot = near + d["주택연금"]
        rows.append(dict(하락=p, **{k: round(v, 3) for k, v in d.items()}, 단기=round(near, 3), 합계=round(tot, 3)))
    print("3년 이익", round(EARN_3Y, 2), "핵심자본 여유", round(CORE_BUF, 2), "기금 순자산", FUND_NET)
    for r in rows:
        if r["하락"] % 2 == 0 or r["하락"] in (5, 12, 15, 25, 35):
            print(r)
    def first(cond):
        for r in rows:
            if cond(r): return r["하락"]
    print("단기손실 > 3년 이익:", first(lambda r: r["단기"] > EARN_3Y))
    print("합계 > 3년 이익:", first(lambda r: r["합계"] > EARN_3Y))
    print("합계 > 3년이익 + 기금순자산 절반:", first(lambda r: r["합계"] > EARN_3Y + FUND_NET / 2))
    print("합계 > 3년이익 + 기금순자산:", first(lambda r: r["합계"] > EARN_3Y + FUND_NET))
    print("MBS > 핵심자본 여유:", first(lambda r: r["MBS"] > CORE_BUF))
    json.dump(dict(rows=rows, earn3y=EARN_3Y, core_buf=CORE_BUF, fund_net=FUND_NET),
              open(out_path("threshold.json"), "w"), ensure_ascii=False, indent=1)
