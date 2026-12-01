import os
from paths import KB_CSV, out_path, fig_path, HERE
"""
주택연금 계정: 집값 하락 '폭 × 지속기간'별 추가손실(현재가치) vs 내부기준 여유(0.92조)
- hf_el_model.rm_el 과 같은 가입자 구성·금리·사망률 가정, 집값 경로만 바꿈
- 기준 경로: 연 1.5% 상승
- 경로 A '추세 복귀': D년간 기준보다 s% 낮다가 D년 뒤 기준 경로로 회복
- 경로 B '정체 후 재상승': s% 하락 후 D년간 명목 정체, 이후 연 1.5% 재상승(따라잡지 못함)
"""
import numpy as np, csv, json
import hf_el_model as m

G = 0.015
BUFFER = 0.92   # 주연보: 재원 1.82조 - 보증잔액 13.9조/15.4

def rm_loss(path, n=60_000, years=40):
    rng = np.random.default_rng(2)
    tw = 1.08 ** np.arange(20)[::-1]; tw /= tw.sum()
    tenure = rng.choice(np.arange(20), size=n, p=tw)
    age = np.clip(rng.normal(72, 6, n), 55, 90) + tenure
    pay, r, g_hist, disc = 0.040, 0.050, 0.030, 0.03
    bal = 0.01 * (1 + r) ** tenure + pay * ((1 + r) ** tenure - 1) / r
    cur_bal = bal.copy()
    v0 = (1 + g_hist) ** tenure
    loss = np.zeros(n); alive = np.ones(n, bool)
    for t in range(1, years + 1):
        bal = np.where(alive, bal * (1 + r) + pay, bal)
        val = v0 * path(t)
        q_d = m.gompertz_q(age + t); q = q_d + 0.01
        term = alive & (rng.random(n) < q)
        loss += np.where(term, np.maximum(0, bal - val * 0.95) * (q_d / q) / (1 + disc) ** t, 0)
        alive &= ~term
    return m.EXPO["rm"] * loss.sum() / cur_bal.sum()

base = lambda t: (1 + G) ** t
BASE_LOSS = rm_loss(base)

def path_A(s, D):   # 추세 복귀
    return lambda t: (1 + G) ** t * ((1 - s) if t <= D else 1.0)

def path_B(s, D):   # 정체 후 재상승 (따라잡지 못함)
    return lambda t: (1 - s) * (1 if t <= D else (1 + G) ** (t - D))

def inc(p): return rm_loss(p) - BASE_LOSS

if __name__ == "__main__":
    drops = [0.08, 0.10, 0.12, 0.15, 0.20]
    Ds = [1, 2, 3, 5, 7, 10, 15, 40]
    res = {}
    for kind, pf in (("A", path_A), ("B", path_B)):
        for s in drops:
            row = [round(inc(pf(s, D)), 3) for D in Ds]
            res[f"{kind}{int(s*100)}"] = row
            first = next((D for D, v in zip(Ds, row) if v > BUFFER), None)
            print(kind, f"{int(s*100)}%", row, "-> 여유 초과 최소기간:", first)
    print("permanent -8% (static model):", round(inc(lambda t: 0.92 * (1 + G) ** t), 3))
    json.dump(dict(Ds=Ds, res=res, buffer=BUFFER), open(out_path("duration.json"), "w"), ensure_ascii=False, indent=1)
