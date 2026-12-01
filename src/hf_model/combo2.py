import os
from paths import KB_CSV, out_path, fig_path, HERE
"""
칼라 변형 비교: 하락보장 시작점(5/8/12%) × B 연동 지수(서울/전국)
- 하락보장: 전국 KB 지수, 명목 20조, 분리점 35%
- 보장료: 1번 자료 방식(로그정규, 연 1% 기대상승, 변동성 9%, 3년)으로 구간 기대손실 계산 × 배수 2.5
- B: 초과쿠폰이 보장료와 같아지도록 원금을 맞춤
  · 서울 B 초과쿠폰 = 2번 자료 연 13.4% - 국고 3.623%
  · 전국 B 초과쿠폰 = 서울 값 × (전국/서울 B 기대손실 비율, KB 2000~ 3년 구간 실적)
"""
import numpy as np, csv, json
import combo as c

# ---- 1번 방식 보장료 ----
rng = np.random.default_rng(7)
T, MU, SIG = 3, 0.01, 0.09
Z = rng.standard_normal(400_000)
R = np.exp((MU - SIG**2 / 2) * T + SIG * np.sqrt(T) * Z) - 1
DROP = np.maximum(-R, 0)
N, D, MULT = 20.0, 0.35, 2.5

def prot_cost(A):
    return MULT * N * np.mean(np.clip(DROP - A, 0, D - A))

def prot_pay(nat, A):
    return N * min(max(max(-nat, 0) - A, 0), D - A)

# ---- B 초과쿠폰: 서울 vs 전국 ----
rows = list(csv.DictReader(open(KB_CSV)))
mon = [int(r["month"]) for r in rows]
def avg_b_loss(col):
    s = [float(r[col]) for r in rows]
    L = [min(max(s[i + 36] / s[i] - 1, 0) / 0.30, 1) for i in range(len(s) - 36) if mon[i] >= 200001]
    return sum(L) / len(L)
SPREAD_SEOUL = (0.134 - 0.03623) * 3
RATIO = avg_b_loss("national") / avg_b_loss("seoul")
SPREAD = {"서울": SPREAD_SEOUL, "전국": SPREAD_SEOUL * RATIO}

def b_pnl(move, P, idx):
    return P * (SPREAD[idx] - min(max(move, 0) / 0.30, 1))

SCEN = c.SCEN
CORE = {name: -(c.hf_el(nat) - c.BASE) for name, nat, _ in SCEN}

if __name__ == "__main__":
    print("B 기대손실 비율(전국/서울)", round(RATIO, 3), " 3년 초과쿠폰:", {k: round(v, 3) for k, v in SPREAD.items()})
    out = []
    for A in (0.05, 0.08, 0.12):
        cost = prot_cost(A)
        for idx in ("서울", "전국"):
            P = cost / SPREAD[idx]
            res = {}
            for name, nat, seo in SCEN:
                move = seo if idx == "서울" else nat
                res[name] = CORE[name] + prot_pay(nat, A) - cost + b_pnl(move, P, idx)
            vals = list(res.values())
            out.append(dict(시작점=f"{int(A*100)}%", B지수=idx, 보장료3년=cost, B원금=P,
                            청년노트=P / 0.275, 결과=res, 최악=min(vals), 최선=max(vals),
                            폭=max(vals) - min(vals)))
    noh = list(CORE.values())
    print("헤지없음  최악 %.2f 최선 %.2f 폭 %.2f" % (min(noh), max(noh), max(noh) - min(noh)))
    for o in out:
        r = o["결과"]
        print(f"{o['시작점']:>3} B{o['B지수']} | 비용 {o['보장료3년']:.2f} B {o['B원금']:.2f} 청년 {o['청년노트']:.1f} | "
              + " ".join(f"{v:+.2f}" for v in r.values())
              + f" | 최악 {o['최악']:+.2f} 폭 {o['폭']:.2f}")
    print("시나리오 순서:", [s[0] for s in SCEN])
    json.dump(dict(core=CORE, variants=out, ratio=RATIO), open(out_path("combo2_results.json"), "w"), ensure_ascii=False, indent=1)
