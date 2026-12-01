import os
from paths import KB_CSV, out_path, fig_path, HERE
"""
주택연금 계정용 하락 보장: 만기 3/5/10년 비교
- 정산: '추세 대비 부족분' d = max(0, 1 - I_T / (I_0 * 1.015^T))   (1.015 = 주택연금 모델의 기대 상승률)
- 보장 구간 A=5% ~ D=30%, 명목 N = 14.6조(주택연금 보증잔액), 지급 = N * min(max(d-A,0), D-A)
- 가격: (1) 모형 = 로그정규 랜덤워크(연 1.5%, 변동성 9%), (2) 역사 = KB 전국 아파트 월간 지수 모든 시작월
- 헤지 효과: 40년 연간 경로 시뮬레이션, 주택연금 추가손실 ≈ Σ w_t · h(gap_t)
    h(s) = 영구적 s 부족 시 추가손실(정적 모델), w_t = 연도별 손실 실현 비중(경로 A 결과로 추정)
"""
import numpy as np, csv, json
import hf_el_model as m

G, SIG, A, D, N, MULT, BUF = 0.015, 0.09, 0.05, 0.30, 14.6, 2.5, 0.92
TS = (3, 5, 10)
pay = lambda d: N * np.clip(d - A, 0, D - A)

# ---------- 1) 모형 가격 ----------
rng = np.random.default_rng(11)
Z = rng.standard_normal(400_000)
model = {}
for T in TS:
    logret = (G - SIG**2 / 2) * T + SIG * np.sqrt(T) * Z
    d = np.maximum(0, 1 - np.exp(logret) / (1 + G) ** T)
    p = pay(d)
    model[T] = dict(P지급=float((d > A).mean()), EL=float(p.mean()), 연보장료=float(MULT * p.mean() / T),
                    P99=float(np.quantile(p, 0.99)))

# ---------- 2) 역사 (KB 전국) ----------
rows = list(csv.DictReader(open(KB_CSV)))
s = np.array([float(r["national"]) for r in rows])
hist = {}
for T in TS:
    k = T * 12
    d = np.maximum(0, 1 - (s[k:] / s[:-k]) / (1 + G) ** T)
    p = pay(d)
    # 장기(15년) 부족분과의 관계: 지급이 있었을 때 15년 뒤에도 추세 대비 부족했나
    k15 = 15 * 12; nn = len(s) - k15
    d15 = 1 - (s[k15:] / s[:nn]) / (1 + G) ** 15
    paid = (d[:nn] > A)
    false_alarm = float((d15[paid] <= 0).mean()) if paid.any() else float("nan")
    hist[T] = dict(구간수=int(len(d)), P지급=float((d > A).mean()), 평균지급=float(p.mean()),
                   최대지급=float(p.max()), 지급후15년내회복비율=false_alarm, 지급횟수_15년비교=int(paid.sum()))

# ---------- 3) 헤지 효과 (모형 세계) ----------
# h(s): 영구 부족분별 추가손실
grid = np.round(np.arange(-0.40, 0.61, 0.05), 2)
base = m.rm_el(0.0)[0]
hvals = np.array([m.rm_el(float(-x))[0] - base for x in grid])   # x>0 = 부족(하락)
h = lambda x: np.interp(x, grid, hvals)
# w_t: 경로 A(8%) 누적 손실 비중 0,3,5,7,10,15,40년 = 0,0,.018,.068,.169,.386,.925 → 연도별 비중
cum_y = np.array([0, 3, 5, 7, 10, 15, 40]); cum_v = np.array([0, 0, .018, .068, .169, .386, .925]) / .925
w = np.diff(np.interp(np.arange(0, 41), cum_y, cum_v))          # t=1..40
rng2 = np.random.default_rng(5)
P = 50_000
eps = rng2.standard_normal((P, 40))
logidx = np.cumsum((G - SIG**2 / 2) + SIG * eps, axis=1)       # 연간 경로
gap = 1 - np.exp(logidx) / (1 + G) ** np.arange(1, 41)          # 추세 대비 부족분
loss = (w[None, :] * h(gap)).sum(axis=1)
hedge = {"헤지 없음": dict(P초과=float((loss > BUF).mean()), P99손실=float(np.quantile(loss, .99)))}
for T in TS:
    payout = pay(np.maximum(0, gap[:, T - 1]))
    cost = model[T]["연보장료"] * T
    net = loss - payout + cost
    corr = float(np.corrcoef(loss, payout)[0, 1])
    hedge[f"{T}년"] = dict(P초과=float((net > BUF).mean()), P99손실=float(np.quantile(net, .99)), 상관=corr, 총보장료=cost)

out = dict(model=model, hist=hist, hedge=hedge)
print(json.dumps(out, ensure_ascii=False, indent=1))
json.dump(out, open(out_path("maturity.json"), "w"), ensure_ascii=False, indent=1)
