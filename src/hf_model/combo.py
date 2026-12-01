import os
from paths import KB_CSV, out_path, fig_path, HERE
"""
주금공 칼라 전략: 1번(전국 지수 하락 보장 매수) + 2번 B 트랜치(서울 지수 상승 매도)
- 3년 시계, 단위 조원, 국고채 보유 대비 손익 (할인 생략)
- HF 본업 손익 = -(시나리오 기대손실 - 기준 기대손실)  → 집값 상승 시 플러스
"""
import numpy as np, json
import hf_el_model as m

# --- 상승 시나리오용 가정 추가 (하락 쪽은 기존 모델 그대로) ---
m.JEONSE_LOAN_RATE.update({0.10: 0.0100, 0.20: 0.0095, 0.30: 0.0090})
m.JEONSE_RET_RATE.update({0.10: 0.0060, 0.20: 0.0050, 0.30: 0.0045})
m.PF_EL_RATE.update({0.10: 0.0090, 0.20: 0.0080, 0.30: 0.0070})
MACRO = {-0.30: 4.0, -0.20: 2.6, -0.10: 1.6, 0.0: 1.0, 0.10: 0.9, 0.20: 0.85, 0.30: 0.8}

def mbs_el(shock, n=400_000):
    rng = np.random.default_rng(1)
    ltv = np.clip(rng.normal(0.48, 0.14, n), 0.05, 0.95)
    v = 1 + shock; cltv = ltv / v
    pd = 0.009 * MACRO[shock] * np.where(cltv > 1.0, 3.0, np.where(cltv > 0.85, 1.8, 1.0))
    loss = np.maximum(0.0, ltv - 0.70 * v)
    return m.EXPO["mbs"] * np.sum(pd * loss) / np.sum(ltv)

def hf_el(shock):
    return (mbs_el(shock) + m.jeonse_loan_el(shock) + m.jeonse_ret_el(shock)
            + m.pf_el(shock) + m.rm_el(shock)[0])

BASE = hf_el(0.0)

# --- 1번: 하락 보장 매수 (주택연금 꼬리 12~35%, 전국 KB 지수) ---
PROT_N, PROT_A, PROT_D = 20.0, 0.12, 0.35
# 비용: 1번 자료 트랜치 연 기대손실(변동성 9%) × 배수 2.5, 3년
PROT_COST_3Y = (PROT_N * 0.08 * 0.037 + PROT_N * 0.15 * 0.007) * 2.5 * 3

def prot_pay(nat):
    d = max(-nat, 0.0)
    return PROT_N * min(max(d - PROT_A, 0.0), PROT_D - PROT_A)

# --- 2번: B 트랜치 매도 (서울 지수 0~30% 상승 구간 첫 손실) ---
RF, CB = 0.03623, 0.134
B_SPREAD_3Y_PER1 = (CB - RF) * 3                 # 국고 대비 초과 쿠폰
B_P = PROT_COST_3Y / B_SPREAD_3Y_PER1            # 보장료를 B 초과쿠폰으로 정확히 충당하는 규모

def b_pnl(seoul):
    loss_frac = min(max(seoul, 0.0) / 0.30, 1.0)
    return B_P * (B_SPREAD_3Y_PER1 - loss_frac)

SCEN = [  # (이름, 전국, 서울)
    ("동반 -30%", -0.30, -0.30), ("동반 -20%", -0.20, -0.20), ("동반 -10%", -0.10, -0.10),
    ("보합", 0.0, 0.0),
    ("동반 +10%", 0.10, 0.10), ("동반 +20%", 0.20, 0.20), ("동반 +30%", 0.30, 0.30),
    ("서울+20%·전국-10%", -0.10, 0.20), ("서울+30%·전국 0%", 0.0, 0.30),
]

if __name__ == "__main__":
    rows = []
    for name, nat, seo in SCEN:
        core = -(hf_el(nat) - BASE)
        prot = prot_pay(nat) - PROT_COST_3Y
        b = b_pnl(seo)
        rows.append(dict(시나리오=name, 본업=core, 보장=prot, B=b,
                         헤지없음=core, 보장만=core + prot, 칼라=core + prot + b))
    meta = dict(prot_cost_3y=PROT_COST_3Y, b_principal=B_P, youth_notes=B_P / 0.275, base_el=BASE)
    print(json.dumps(meta, indent=1))
    for r in rows:
        print(f"{r['시나리오']:<16} 본업 {r['본업']:+6.2f} | 보장 {r['보장']:+5.2f} | B {r['B']:+5.2f} || "
              f"헤지없음 {r['헤지없음']:+6.2f}  보장만 {r['보장만']:+6.2f}  칼라 {r['칼라']:+6.2f}")
    json.dump(dict(meta=meta, rows=rows), open(out_path("combo_results.json"), "w"), ensure_ascii=False, indent=1)
