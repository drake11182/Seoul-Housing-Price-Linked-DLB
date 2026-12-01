import os
from paths import KB_CSV, out_path, fig_path, HERE
"""
한국주택금융공사(HF) 집값 하락 시나리오별 기대손실(EL) 추정 모델
- 단위: 조원
- 모든 가정은 PARAMS 에 모아 두었고, 출처가 있는 수치는 주석에 표시
"""
import numpy as np
import json

rng = np.random.default_rng(42)
SCEN = {"기준(0%)": 0.0, "-10%": -0.10, "-20%": -0.20, "-30%": -0.30}

# ---------------------------------------------------------------
# 1) 익스포저 (공개자료)
# ---------------------------------------------------------------
EXPO = {
    "mbs": 129.4,          # MBS 선순위 지급보증 잔액, 2026.3말 (아시아경제)
    "jeonse_loan": 79.1,   # 전세자금보증 잔액 추정 = 2025 사고금액 8,544억 / 사고율 1.08%
    "jeonse_return": 19.1, # 전세지킴보증 잔액 추정 = 2025 사고금액 1,608억 / 사고율 0.84%
    "pf": 3.53,            # PF보증 잔액, 2026 상반기말 (SBS Biz)
    "rm": 14.6,            # 주택연금 보증잔액(실지급 기준), 2026 중반 (아시아경제)
}
CAPITAL = {
    "own_equity": 5.2,     # 고유계정 자기자본, 2026.3말 가결산 (IB토마토/한기평)
    "fund_net": 12.4,      # 기금계정 순자산(자산 13.8 - 부채 1.4, 2025e AUP 전망치 기준 단순계산)
    "fund_annual": 1.04,   # 기금계정 2025 재정운영결과(흑자, 출연금 포함) 10,377억
}

# ---------------------------------------------------------------
# 2) 보금자리론/MBS: 대출 단위 몬테카를로 (3년 시계)
# ---------------------------------------------------------------
def mbs_el(shock, n=400_000):
    rng = np.random.default_rng(1)
    # 현재 LTV(잔액/현재시세) 분포: 취급 LTV 상한 70%(일부 80%), 분할상환·과거 상승 반영 → 평균 48%
    ltv = np.clip(rng.normal(0.48, 0.14, n), 0.05, 0.95)
    bal_w = np.ones(n) / n                       # 잔액가중(균등 가정)
    v_after = (1 + shock)                        # 집값 1 기준
    cltv = ltv / v_after
    # 3년 누적 부도율: 기준 0.9% (90일+ 연체잔액 3,089억 ÷ 약 130조 ≈ 0.24%, 연 0.3% 신규부도 가정)
    macro_mult = {0.0: 1.0, -0.10: 1.6, -0.20: 2.6, -0.30: 4.0}[shock]
    pd = 0.009 * macro_mult * np.where(cltv > 1.0, 3.0, np.where(cltv > 0.85, 1.8, 1.0))
    # 회수: 경매 낙찰 할인 + 비용 + 연체이자 → 시세의 70% 회수 (경매 후 미수채권 사례로 보정)
    recovery = 0.70 * v_after * np.ones(n)
    lgd_amt = np.maximum(0.0, ltv - recovery * 1.0)  # 집값 1 기준 금액
    el_ratio = np.sum(bal_w * pd * lgd_amt / ltv * ltv) / np.sum(bal_w * ltv)
    return EXPO["mbs"] * el_ratio

# ---------------------------------------------------------------
# 3) 전세자금보증 / 전세지킴보증 / PF: 사고율 × LGD (2년 시계 = 전세 계약기간)
# ---------------------------------------------------------------
# 사고율(연): 기준은 최근 실적, 하락 시나리오는 2022~24 하락기(사고율 0.55%→0.99%, 지킴보증 0.26%→1.64%) 반응을 확대 적용
JEONSE_LOAN_RATE = {0.0: 0.0110, -0.10: 0.016, -0.20: 0.025, -0.30: 0.035}
JEONSE_RET_RATE  = {0.0: 0.0080, -0.10: 0.020, -0.20: 0.040, -0.30: 0.065}
PF_EL_RATE       = {0.0: 0.0115, -0.10: 0.03, -0.20: 0.06, -0.30: 0.10}   # 기준 = 2025말 예상손실률 1.15%
LGD_JEONSE_LOAN = 0.92   # 구상채권 회수율 7~9%
LGD_JEONSE_RET  = 0.70   # 대위변제 후 임대인 주택 경·공매로 일부 회수(원금회수율 9%는 진행 중 수치) → 보수적으로 70%

def jeonse_loan_el(shock):
    return EXPO["jeonse_loan"] * JEONSE_LOAN_RATE[shock] * 2 * LGD_JEONSE_LOAN

def jeonse_ret_el(shock):
    return EXPO["jeonse_return"] * JEONSE_RET_RATE[shock] * 2 * LGD_JEONSE_RET

def pf_el(shock):
    return EXPO["pf"] * PF_EL_RATE[shock]

# ---------------------------------------------------------------
# 4) 주택연금: 코호트 몬테카를로 (종료 시까지, 현재가치)
# ---------------------------------------------------------------
def gompertz_q(age):
    # 후순위 생존자(주로 여성) 사망률 근사: 80세 2.5%, 90세 12%
    b = np.log(0.12 / 0.025) / 10
    return np.minimum(1.0, 0.025 * np.exp(b * (age - 80)))

def rm_el(shock, g_after=0.015, n=60_000, years=40):
    rng = np.random.default_rng(2)
    # 가입 경과연수 분포: 최근 가입이 많음(연 8% 성장 가정), 0~19년
    tenure_w = 1.08 ** np.arange(20)[::-1]; tenure_w /= tenure_w.sum()
    tenure = rng.choice(np.arange(20), size=n, p=tenure_w)
    entry_age = np.clip(rng.normal(72, 6, n), 55, 90)
    age = entry_age + tenure
    pay = 0.040          # 연 지급액 / 가입시 주택가격 (72세·4억 → 월 133.8만 ≈ 연 4.0%)
    r = 0.050            # 대출금리(CD+가산) + 연보증료 0.95% ≈ 5%
    g_hist = 0.030       # 가입 후 현재까지 연평균 집값 상승 가정
    # 현재 잔액(가입시 주택가격=1 기준), 현재 시세
    bal = 0.01 * (1 + r) ** tenure + pay * ((1 + r) ** tenure - 1) / r
    val = (1 + g_hist) ** tenure * (1 + shock)
    loss = np.zeros(n); alive = np.ones(n, bool); disc = 0.03
    for t in range(1, years + 1):
        bal = np.where(alive, bal * (1 + r) + pay, bal)
        val = val * (1 + g_after)
        a = age + t
        q = gompertz_q(a) + 0.01            # 사망 + 기타 해지(이사·상환) 1%
        term = alive & (rng.random(n) < q)
        # 사망 종료만 손실 대상(자발적 상환은 손실 없음): 비중 근사
        death_share = gompertz_q(a) / q
        shortfall = np.maximum(0.0, bal - val * 0.95) * death_share
        loss += np.where(term, shortfall / (1 + disc) ** t, 0.0)
        alive &= ~term
    # 현재 잔액 대비 손실 비율로 환산 → 보증잔액 14.6조에 적용
    cur_bal = 0.01 * (1 + r) ** tenure + pay * ((1 + r) ** tenure - 1) / r
    return EXPO["rm"] * loss.sum() / cur_bal.sum(), float(np.average(cur_bal / ((1 + g_hist) ** tenure)))

# ---------------------------------------------------------------
if __name__ == "__main__":
    out = {}
    for name, s in SCEN.items():
        rm, avg_ltv = rm_el(s)
        row = {
            "보금자리론/MBS": mbs_el(s),
            "전세자금보증": jeonse_loan_el(s),
            "전세지킴보증": jeonse_ret_el(s),
            "PF보증": pf_el(s),
            "주택연금": rm,
        }
        row["합계"] = sum(row.values())
        out[name] = row
        out.setdefault("_rm_avg_ltv", avg_ltv)
    out["_capital"] = CAPITAL; out["_expo"] = EXPO
    print(json.dumps(out, ensure_ascii=False, indent=1))
    json.dump(out, open(out_path("results.json"), "w"), ensure_ascii=False, indent=1)
