"""v3 구조(T1 고유계정 조건부 출연 + T2 ILS·파생 + 청년 노트)의 핵심 계산.

- 집값 경로: 최근 가중 AR(2) + 12개월 블록 부트스트랩, 30만 경로 (기본: 반감기 10년, 보수: 균등 가중)
- 트리거: T1 9.5% 하락 1개월 확인, T2 12% 하락 2개월 연속 확인 (발행 시점 대비)
- 법정 한도: 손실 여유 = 분모 − 보증잔액 ÷ 30. 주택연금 추가 손실(loss_curve.py, 기본 HF 곡선)이 여유를 넘는 하락률이 위반선
- 구조 대안(assumptions.STRUCTURES)마다 발동 확률·비용·위반 확률을 함께 계산한다
- 위반 판정(팀 결정): 손실 즉시 인식, 매월 판정, 3년 경로의 최대 하락 기준
  보장금은 트리거가 발동한 경로에만 들어온다. 발동하지 않은 경로는 보장 없이 판정한다.

youth_leg.py가 이 파일에서 결과 딕셔너리를 처음 만드는 줄 앞부분(경로 생성기)을 exec로 재사용한다.
그 줄의 모양을 바꾸면 youth_leg.py도 함께 고칠 것.
"""
import os, csv, json
import numpy as np
from paths import KB_CSV, out_path, fig_path, HERE
import assumptions as A

rows = list(csv.DictReader(open(KB_CSV, encoding="utf-8")))
s = np.array([float(r["national"]) for r in rows]); m = np.array([int(r["month"]) for r in rows])
x = np.diff(np.log(s)); mm = m[1:]
DR = 0.02; T = 36; P = 300_000; B = 12; R0 = A.R0
from loss_curve import curve
dec, hp = curve()


def loss_at(d):
    """하락률 d에서 주택연금 추가 손실(조원)."""
    return float(np.interp(d, dec, hp))


def defense(extra=0.0, denom=A.DENOM, limit=A.LIMIT, bal=A.BAL):
    """추가 손실이 (손실 여유 + extra)와 같아지는 하락률 = 법정 한도 방어선.
    잔액을 바꾸면 손실곡선도 잔액에 비례해 키운다."""
    return float(np.interp(A.buffer(denom, bal, limit) + extra, hp * bal / A.BAL, dec))


def paths(hl, seed=7):
    n = len(x); age = np.arange(n)[::-1]
    w = np.ones(n) if hl is None else 0.5 ** (age / hl)
    Y = x[2:]; X = np.column_stack([np.ones_like(Y), x[1:-1], x[:-2]]); W = w[2:]
    b = np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (W * Y)); p1, p2 = b[1], b[2]; res = Y - X @ b
    starts = np.arange(len(res) - B); pw = W[starts + B // 2]; pw = pw / pw.sum()
    rng = np.random.default_rng(seed); st = rng.choice(starts, size=(P, T // B), p=pw)
    eps = np.concatenate([res[a[:, None] + np.arange(B)] for a in st.T], axis=1)
    mu = np.log(1 + DR) / 12; cc = mu * (1 - p1 - p2); a1 = np.full(P, x[-1]); a2 = np.full(P, x[-2]); t = np.zeros(P)
    L = np.zeros((P, T))
    for k in range(T):
        v = cc + p1 * a1 + p2 * a2 + eps[:, k]; t += v; L[:, k] = t; a2 = a1; a1 = v
    return np.exp(L)


def trigger_info(dd, K=A.TRIGGER):
    """발동 여부와 발동 확정 월(1부터, 미발동 99)."""
    h = dd >= K
    c = h[:, 1:] & h[:, :-1]
    trig = c.any(1)
    return trig, np.where(trig, c.argmax(1) + 2, 99)


def breach(mdd, trig, pay, denom=A.DENOM, limit=A.LIMIT, bal=A.BAL):
    """3년 내 법정 한도 위반 확률. 보장금 pay는 발동 경로에만 들어온다."""
    d0, d1 = defense(0, denom, limit, bal), defense(pay, denom, limit, bal)
    hit = ((mdd >= d0) & ~trig) | (trig & (mdd >= d1))
    return dict(line0=d0, line_pay=d1, p0=float((mdd >= d0).mean()), p=float(hit.mean()),
                p_naive=float((mdd >= d1).mean()))   # p_naive: 이전 방식(발동 여부 무시), 비교용


def structure(dd, mdd, layers, buf=None, cdec=None, chp=None):
    """여러 층 구조의 층별 발동 확률·연 기대손실·비용과 위반 확률.

    layers: (트리거, 확인 개월, 지급액 조원[, 부담 주체 "hf"|"own"|"gov"]) 목록.
      - "hf": 시장에 넘기는 층. 주금공이 배수 × 연 기대손실 × 지급액을 스프레드로 낸다.
      - "own"(고유계정)·"gov"(정부): 스프레드 없음. 기대 부담 = 발동 확률 × 지급액 ÷ 3년 (발동 전 현금 없음)
    위반 확률 세 가지:
      p          보장 후 남는 위반: 3년 최대 하락의 손실 > 여유 + 그 경로가 받은 보장금 합계 (시차 무시)
      p_yearend  결산 시점 위반: 12·24·36개월 차 월말에 손실 > 여유 + 그때까지 도착한 보장금
      p_ever     한 번이라도 위반: 매월 같은 조건 (보장금은 확인 후 PAY_LAG개월 뒤 도착)
    """
    buf = A.buffer() if buf is None else buf
    cdec = dec if cdec is None else cdec
    chp = hp if chp is None else chp
    P_, T_ = dd.shape
    paid_total = np.zeros(P_); arrive = []; out = []
    cost = np.zeros(len(A.MULTS)); other = {"own": 0.0, "gov": 0.0}
    for ly in layers:
        K, n, pay = ly[:3]
        payer = ly[3] if len(ly) > 3 else "hf"
        h = dd >= K
        c = h if n == 1 else (h[:, 1:] & h[:, :-1])
        t = c.any(1); tm = np.where(t, c.argmax(1) + n, 99)
        expo = np.where(t, np.minimum(tm, 36) / 12, 3.0).mean(); el = t.mean() / expo
        if payer == "hf":
            layer_cost = [mu * el * pay * 1e4 for mu in A.MULTS]; cost += layer_cost
        else:
            layer_cost = [0.0] * len(A.MULTS); other[payer] += t.mean() * pay * 1e4 / 3
        paid_total += t * pay
        arrive.append((np.where(t, tm + A.PAY_LAG, np.inf), pay))
        out.append(dict(trigger=K, confirm=n, payout=pay, payer=payer, p=float(t.mean()), expo=float(expo), EL=float(el),
                        mt=float(tm[t].mean() / 12) if t.any() else None,
                        byyr=[float(((tm > 12 * i) & (tm <= 12 * (i + 1))).mean()) for i in range(3)],
                        spread=[mu * el for mu in A.MULTS] if payer == "hf" else None, cost=layer_cost))
    L_max = np.interp(mdd, cdec, chp); L_m = np.interp(dd, cdec, chp)
    months = np.arange(1, T_ + 1)
    paid_m = sum((arr[:, None] <= months[None, :]) * pay for arr, pay in arrive)
    br_m = L_m > buf + paid_m
    br0_m = L_m > buf
    unpaid = (br_m & (paid_m < paid_total[:, None] - 1e-12)).sum(1)
    tot = sum(l[2] for l in layers)
    ye = [11, 23, 35]
    return dict(layers=out, cost=cost.tolist(), own_expected_eok=other["own"], gov_expected_eok=other["gov"],
                payout_total=tot, line_full=float(np.interp(buf + tot, chp, cdec)), line0=float(np.interp(buf, chp, cdec)),
                p0=float((L_max > buf).mean()), p=float((L_max > buf + paid_total).mean()),
                p0_yearend=float(br0_m[:, ye].any(1).mean()), p_yearend=float(br_m[:, ye].any(1).mean()),
                p0_ever=float(br0_m.any(1).mean()), p_ever=float(br_m.any(1).mean()),
                unpaid_months=float(unpaid[br_m.any(1)].mean()) if br_m.any() else 0.0)


def sens(dd, mdd, **kw):
    """v3 구조의 민감도: 분모·잔액·배수·손실곡선·층 구성을 바꿔 다시 계산."""
    denom = kw.get("denom", A.DENOM); bal = kw.get("bal", A.BAL); limit = kw.get("limit", A.LIMIT)
    cdec, chp = curve(kw.get("curve", A.LOSS_CURVE))
    chp = chp * bal / A.BAL
    r = structure(dd, mdd, kw.get("layers", A.BASE_LAYERS), A.buffer(denom, bal, limit), cdec, chp)
    keep = ("line0", "line_full", "p0", "p", "p0_yearend", "p_yearend", "p0_ever", "p_ever", "cost", "own_expected_eok")
    return {k: r[k] for k in keep}


out={}
for name, hl in (('w', 120), ('u', None)):
    lv = paths(hl); dd = 1 - lv; mdd = dd.max(1)
    trig, tm = trigger_info(dd)                 # T2
    p = trig.mean(); mt = tm[trig].mean()
    q = np.where(trig, np.ceil(tm / 3), 12)     # 쿠폰 받는 분기 수
    expo = np.where(trig, tm / 12, 3.0).mean()
    final = lv[:, -1] - 1
    res = {'p': p, 'mt': mt / 12, 'expo': expo,
           'byyr': [float(((tm > 12 * i) & (tm <= 12 * (i + 1))).mean()) for i in range(3)],
           'EL_yr_A': p * A.LA / expo,
           'Pmdd': {str(k): float((mdd >= k / 100).mean()) for k in (8, 9.5, 10, 11, 12, 14, 16, 20, 25)},
           'fin_q': [float(np.quantile(final, a)) for a in (.05, .25, .5, .75, .95)]}
    # T2 투자자 손익 (ILS 노트: 발동 시 원금 100% 손실. 파생 상대방도 같은 스프레드)
    for mult in A.MULTS:
        sp = mult * res['EL_yr_A']; c = R0 + sp
        tot = q * c / 4 - trig * A.LA
        res[f'T2_{mult}'] = {'spread': sp, 'coupon': c, 'coupon_usd': A.R_USD + sp, 'notrig': 3 * c,
                             'trig_mean': float(tot[trig].mean()), 'E_tot': float(tot.mean()),
                             'E_ann_excess': float(tot.mean() / expo - R0), 'sd': float(tot.std()),
                             'p_loss': float((tot < 0).mean()), 'worst': float(tot.min())}
    res['cost_eok'] = {str(mult): (A.PA + A.PD) * mult * res['EL_yr_A'] for mult in A.MULTS}
    res['structures'] = {k: dict(name=nm, **structure(dd, mdd, ly)) for k, (nm, ly) in A.STRUCTURES.items()}
    res['sens'] = {
        "분모 1.82조 (이전 대용치)": sens(dd, mdd, denom=1.82),
        "분모 1.92조 (원안 대용치)": sens(dd, mdd, denom=1.92),
        "잔액 15.23조 (2026 상반기)": sens(dd, mdd, bal=15.23),
        "한도 40배 (시행령 개정 시)": sens(dd, mdd, limit=40),
        "손실곡선: 팀원 모형": sens(dd, mdd, curve="proposal"),
        "T1 트리거 9%": sens(dd, mdd, layers=[(0.09, 1, 0.23, "own"), (0.12, 2, 0.41, "hf")]),
        "T1 트리거 10%": sens(dd, mdd, layers=[(0.10, 1, 0.23, "own"), (0.12, 2, 0.41, "hf")]),
    }
    out[name] = res

# 결정적 계산 (하락 폭을 바로 맞았다고 보고, 그 폭까지 발동하는 층은 모두 받았다고 가정)
buf = A.buffer()


def shortfall(d, layers):
    got = sum(l[2] for l in layers if d >= l[0])
    return max(loss_at(d) - buf - got, 0.0)


out['base'] = dict(denom=A.DENOM, bal=A.BAL, curve=A.LOSS_CURVE, multiple_now=A.BAL / A.DENOM, buffer=buf,
                   buffer_limit40=A.buffer(limit=40),
                   line0=defense(0), line_t1=defense(A.T1_PAY), line_t2only=defense(A.PAYOUT),
                   line_full=defense(A.T1_PAY + A.PAYOUT),
                   line_internal=float(np.interp(A.DENOM - A.BAL / A.INTERNAL, hp, dec)),
                   shortfall={str(d): dict(none=shortfall(d, []), v3=shortfall(d, A.BASE_LAYERS),
                                           t2only=shortfall(d, [(0.12, 2, A.PAYOUT)]))
                              for d in (0.10, 0.114, 0.12, 0.14, 0.151, 0.163, 0.18, 0.20)},
                   loss={str(d): loss_at(d) for d in (0.095, 0.10, 0.114, 0.12, 0.151, 0.163)})


def hist_trig(K, n):
    hits = []
    for i in range(len(s) - T):
        d = 1 - s[i + 1:i + T + 1] / s[i]; h = d >= K
        c = h if n == 1 else (h[1:] & h[:-1])
        if c.any(): hits.append(int(m[i]))
    return hits


hist = [(int(m[i]), float((1 - s[i + 1:i + T + 1] / s[i]).max())) for i in range(len(s) - T)]
t1h, t2h = hist_trig(A.T1_TRIGGER, A.T1_CONFIRM), hist_trig(A.TRIGGER, A.CONFIRM)
out['hist'] = {'n': len(hist), 'ntrig': len(t2h), 'starts': t2h, 'ntrig_t1': len(t1h),
               'years_t1': sorted({h // 100 for h in t1h}), 'years_t2': sorted({h // 100 for h in t2h}),
               'breach0': sum(h[1] >= out['base']['line0'] for h in hist),
               'maxdd_top': sorted(hist, key=lambda z: -z[1])[:5]}
json.dump(out, open(out_path("ab.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)

b = out['base']
print(f"[곡선 {b['curve']}] 잔액 {b['bal']}조 / 분모 {b['denom']}조 = {b['multiple_now']:.2f}배, 여유 {b['buffer']:.3f}조")
print(f"위반선 {b['line0']:.2%} | T1만 {b['line_t1']:.2%} | T2만 {b['line_t2only']:.2%} | T1+T2 {b['line_full']:.2%} | 15.4배선 {b['line_internal']:.2%}")
print("부족분(none/v3/t2only):", {k: [round(v, 2) for v in vs.values()] for k, vs in b['shortfall'].items()})
for k in ('w', 'u'):
    r = out[k]
    print(k, 'T2 p', round(r['p'], 4), 'mt', round(r['mt'], 2), 'expo', round(r['expo'], 3), 'byyr', [round(v, 4) for v in r['byyr']],
          'EL', round(r['EL_yr_A'], 4), 'cost', {a: round(v) for a, v in r['cost_eok'].items()})
    for k_, st in r['structures'].items():
        lay = ", ".join(f"{l['trigger']:.1%}/{l['confirm']}m: P {l['p']:.1%}" for l in st['layers'])
        print(f"   [{k_}] 비용 {st['cost'][0]:.0f}~{st['cost'][1]:.0f}억 own {st['own_expected_eok']:.0f} gov {st['gov_expected_eok']:.0f}"
              f" | 남는 {st['p0']:.2%}->{st['p']:.2%} | 결산 {st['p0_yearend']:.2%}->{st['p_yearend']:.2%}"
              f" | 한번 {st['p0_ever']:.2%}->{st['p_ever']:.2%} | 방어선 {st['line_full']:.1%} ({lay})")
    for k_, v in r['sens'].items():
        print(f"   민감도 {k_}: 위반선 {v['line0']:.1%}/{v['line_full']:.1%} | 결산 {v['p0_yearend']:.2%}->{v['p_yearend']:.2%}"
              f" | 남는 {v['p0']:.2%}->{v['p']:.2%} | 비용 {v['cost'][0]:.0f}")
print('과거 T2', out['hist']['ntrig'], '/', out['hist']['n'], out['hist']['years_t2'], '| T1', out['hist']['ntrig_t1'],
      out['hist']['years_t1'], '| 위반선 넘은 구간', out['hist']['breach0'])
