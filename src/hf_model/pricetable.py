import os
from paths import KB_CSV, out_path, fig_path, HERE
"""
평균 상승률 가정(연 1% / 2.5% / 4.5%)별 가격표 — KB 전국 아파트
 (1) 1번 자료 3년 트랜치: 첫손실확률, 연 기대손실, 쿠폰 = 국고3년 3.623% + 배수(2~3) x 연EL
 (2) 주택연금용 10년 보장(추세 1.5% 대비 부족분 정산, 명목 14.6조): 연 보장료
 방법: AR(2)(잔차 12개월 블록 부트스트랩) 기본값, 역사적 부트스트랩(평균 조정)으로 범위 확인
"""
import numpy as np, csv, json

RF = 0.03623
TR = {"주니어 5~12%": (0.05, 0.12), "메자닌 12~20%": (0.12, 0.20), "시니어 20~35%": (0.20, 0.35)}
DRIFTS = (0.01, 0.025, 0.045)
s = np.array([float(r["national"]) for r in csv.DictReader(open(KB_CSV))])
x = np.diff(np.log(s))
Y = x[2:]; X = np.column_stack([np.ones_like(Y), x[1:-1], x[:-2]])
(c, p1, p2), *_ = np.linalg.lstsq(X, Y, rcond=None); res = Y - X @ np.array([c, p1, p2])

def ar_paths(drift, months, P=200_000, B=12, seed=3):
    rng = np.random.default_rng(seed); nb = months // B
    st = rng.integers(0, len(res) - B, size=(P, nb))
    eps = np.concatenate([res[a[:, None] + np.arange(B)] for a in st.T], axis=1)
    mu = np.log(1 + drift) / 12; cc = mu * (1 - p1 - p2)
    a1 = np.full(P, mu); a2 = np.full(P, mu); tot = np.zeros(P)
    for t in range(months):
        v = cc + p1 * a1 + p2 * a2 + eps[:, t]; tot += v; a2 = a1; a1 = v
    return tot   # 누적 로그변화

def boot(drift, T):
    k = T * 12; lr = np.log(s[k:] / s[:-k]); return lr - lr.mean() + np.log(1 + drift) * T

def tranche(lr, T):
    d = np.maximum(-(np.exp(lr) - 1), 0); out = {}
    for k, (a, b) in TR.items():
        L = np.clip((d - a) / (b - a), 0, 1)
        out[k] = dict(P=float((d > a).mean()), EL=float(L.mean() / T))
    return out

def rm_hedge(lr, T, A, D, N=14.6, mult=2.5, trend=0.015):
    gap = np.maximum(0, 1 - np.exp(lr) / (1 + trend) ** T)
    p = N * np.clip(gap - A, 0, D - A)
    return dict(P=float((gap > A).mean()), 연보장료=float(mult * p.mean() / T))

out = {}
for g in DRIFTS:
    ar3, bt3 = ar_paths(g, 36), boot(g, 3)
    ar10, bt10 = ar_paths(g, 120, P=100_000, seed=9), boot(g, 10)
    out[g] = dict(tr_ar=tranche(ar3, 3), tr_bt=tranche(bt3, 3),
                  rm_ar={f"{int(A*100)}~{int(D*100)}%": rm_hedge(ar10, 10, A, D) for A, D in ((0.05, .30), (0.15, .35))},
                  rm_bt={f"{int(A*100)}~{int(D*100)}%": rm_hedge(bt10, 10, A, D) for A, D in ((0.05, .30), (0.15, .35))})

for g, o in out.items():
    print(f"\n### 평균 연 {g*100:.1f}%")
    for k in TR:
        a, b = o["tr_ar"][k], o["tr_bt"][k]
        print(f"{k}: 첫손실 {a['P']*100:.1f}% (부트 {b['P']*100:.1f}%) | 연EL {a['EL']*100:.2f}% (부트 {b['EL']*100:.2f}%) | "
              f"쿠폰 {(RF+2*a['EL'])*100:.2f}~{(RF+3*a['EL'])*100:.2f}%  가산 {2*a['EL']*1e4:.0f}~{3*a['EL']*1e4:.0f}bp")
    for k in o["rm_ar"]:
        a, b = o["rm_ar"][k], o["rm_bt"][k]
        print(f"주택연금 10년 {k}: 지급확률 {a['P']*100:.1f}% (부트 {b['P']*100:.1f}%) | 연보장료 {a['연보장료']*1e4:.0f}억 (부트 {b['연보장료']*1e4:.0f}억)")
json.dump({str(k): v for k, v in out.items()}, open(out_path("pricetable.json"), "w"), ensure_ascii=False, indent=1)
