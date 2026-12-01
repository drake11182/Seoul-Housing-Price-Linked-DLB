import os
from paths import KB_CSV, out_path, fig_path, HERE
"""
1번 자료 트랜치(3년, 전국/서울 KB 아파트 지수 하락률 정산)를 네 가지 방법으로 비교
 0) 로그정규(1번 자료 원안): 연 1% 기대상승, 변동성 5%/9%
 1) 역사적 부트스트랩: KB 1986~ 모든 3년 구간 실제 변화율
 2) AR(2) 시뮬레이션: 월간 로그변화에 AR(2) 적합, 잔차 12개월 블록 부트스트랩, 36개월 경로
    - '현재 출발': 최근 2개월 실제 변화율에서 시작 / '중립 출발': 평균에서 시작
    - 평균을 역사값 그대로 / 연 1%로 낮춘 버전
 3) 스트레스: 과거 최악 3년 구간 그대로
각 방법에서 '평균 연 1%로 조정' 버전도 만들어 '분포 모양' 효과와 '평균 상승률' 효과를 분리
"""
import numpy as np, csv, json

TR = {"자기부담 0~5%": (0.00, 0.05), "주니어 5~12%": (0.05, 0.12),
      "메자닌 12~20%": (0.12, 0.20), "시니어 20~35%": (0.20, 0.35)}
T = 3
rows = list(csv.DictReader(open(KB_CSV)))
MON = [r["month"] for r in rows]

def metrics(R):
    d = np.maximum(-R, 0)
    out = {}
    for k, (a, b) in TR.items():
        L = np.clip((d - a) / (b - a), 0, 1)
        out[k] = (float((d > a).mean()), float(L.mean() / T))
    return out

def fmt(mt):
    return " | ".join(f"{k.split()[0]} {p*100:5.1f}% / {el*100:5.2f}%" for k, (p, el) in mt.items())

res = {}
for col in ("national", "seoul"):
    s = np.array([float(r[col]) for r in rows]); x = np.diff(np.log(s))   # 월간 로그변화
    mu_h = x.mean(); mu_1 = np.log(1.01) / 12
    R: dict = {}
    # 0) 로그정규
    rng = np.random.default_rng(1); Z = rng.standard_normal(400_000)
    for sig in (0.05, 0.09):
        R[f"0 로그정규 σ{int(sig*100)}%"] = np.exp((0.01 - sig**2/2)*T + sig*np.sqrt(T)*Z) - 1
    # 1) 부트스트랩
    k = 36
    lr = np.log(s[k:] / s[:-k])
    R["1 부트스트랩(실제)"] = np.exp(lr) - 1
    R["1 부트스트랩(평균 연1%)"] = np.exp(lr - lr.mean() + np.log(1.01) * T) - 1
    # 2) AR(2)
    Y = x[2:]; X = np.column_stack([np.ones_like(Y), x[1:-1], x[:-2]])
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None); c, p1, p2 = beta
    resid = Y - X @ beta
    mean_ar = c / (1 - p1 - p2)
    rng = np.random.default_rng(3); P = 200_000; B = 12
    nb = 36 // B
    starts = rng.integers(0, len(resid) - B, size=(P, nb))
    eps = np.concatenate([resid[s0[:, None] + np.arange(B)] for s0 in starts.T], axis=1)  # P x 36
    def sim(mean, start):
        cc = mean * (1 - p1 - p2)
        a1 = np.full(P, start[0]); a2 = np.full(P, start[1]); tot = np.zeros(P)
        for t in range(36):
            v = cc + p1 * a1 + p2 * a2 + eps[:, t]
            tot += v; a2 = a1; a1 = v
        return np.exp(tot) - 1
    shift = mu_1 - mean_ar
    R["2 AR 중립출발(역사평균)"] = sim(mean_ar, (mean_ar, mean_ar))
    R["2 AR 현재출발(역사평균)"] = sim(mean_ar, (x[-1], x[-2]))
    R["2 AR 중립출발(평균 연1%)"] = sim(mu_1, (mu_1, mu_1))
    R["2 AR 현재출발(평균 연1%)"] = sim(mu_1, (x[-1] + shift, x[-2] + shift))
    # 3) 스트레스 (최악 3년 구간 + 지정 구간)
    def win(a, b):
        i, j = MON.index(a), MON.index(b); return s[j] / s[i] - 1
    worst_i = int(np.argmin(lr));
    stress = {
        "IMF 1997.10→2000.10": win("199710", "200010"),
        "1991~98 중 최악 3년": float(np.min([s[i+36]/s[i]-1 for i in range(MON.index("199104"), MON.index("199511"))])),
        "2022.06→2025.06": win("202206", "202506"),
        f"전체 최악 3년({MON[worst_i]}~)": float(np.exp(lr[worst_i]) - 1),
    }
    res[col] = dict(ar=dict(c=float(c), phi1=float(p1), phi2=float(p2), mean_ann=float(np.exp(mean_ar*12)-1),
                            last=(float(x[-1]), float(x[-2]))),
                    methods={k: metrics(v) for k, v in R.items()},
                    stress={k: v for k, v in stress.items()})
    print(f"\n===== {col}  AR(2): φ1={p1:.3f} φ2={p2:.3f} 평균 연{(np.exp(mean_ar*12)-1)*100:.1f}%  최근 월변화 {x[-1]*100:.2f}%, {x[-2]*100:.2f}%")
    print("방법 | 트랜치별 첫손실확률 / 연기대손실")
    for k, v in R.items():
        print(f"{k:<26}", fmt(metrics(v)))
    print("스트레스:", {k: f"{v*100:.1f}%" for k, v in stress.items()})
json.dump(res, open(out_path("methods.json"), "w"), ensure_ascii=False, indent=1)
