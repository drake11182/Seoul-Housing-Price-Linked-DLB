"""최종 구조(클래스 A·B + 청년 노트)의 핵심 계산.

- 집값 경로: 최근 가중 AR(2) + 12개월 블록 부트스트랩, 30만 경로 (기본: 반감기 10년, 보수: 균등 가중)
- 트리거: 발행 시점 대비 TRIGGER 이상 하락이 CONFIRM개월 연속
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


def structure(dd, mdd, layers):
    """여러 층 구조의 층별 발동 확률·연 기대손실·비용과 위반 확률.

    layers: (트리거, 확인 개월, 지급액 조원[, 부담 주체 "hf"|"gov"]) 목록.
      - "hf" 층: 시장에 넘기는 층. 주금공이 배수 × 연 기대손실 × 지급액을 스프레드로 낸다.
      - "gov" 층: 정부 조건부 출연. 스프레드가 없고 정부 기대 부담 = 발동 확률 × 지급액 ÷ 3년.
    위반 확률 세 가지:
      p        보장 후 남는 위반: 3년 최대 하락의 손실 > 여유 + 그 경로가 받은 보장금 합계 (시차 무시)
      p_ever   한 번이라도 위반: 매월 손실 > 여유 + 그 달까지 도착한 보장금 (확인 후 PAY_LAG개월 뒤 도착)
      p_yearend 결산 시점 위반: 12·24·36개월 차 월말에 위와 같은 조건
    """
    P_, T_ = dd.shape
    paid_total = np.zeros(P_); arrive = []; out = []
    cost = np.zeros(len(A.MULTS)); gov = 0.0
    for ly in layers:
        K, n, pay = ly[:3]; payer = ly[3] if len(ly) > 3 else "hf"
        h = dd >= K
        c = h if n == 1 else (h[:, 1:] & h[:, :-1])
        t = c.any(1); tm = np.where(t, c.argmax(1) + n, 99)
        expo = np.where(t, np.minimum(tm, 36) / 12, 3.0).mean(); el = t.mean() / expo
        if payer == "hf":
            layer_cost = [mu * el * pay * 1e4 for mu in A.MULTS]; cost += layer_cost
        else:
            layer_cost = [0.0] * len(A.MULTS); gov += t.mean() * pay * 1e4 / 3
        paid_total += t * pay; arrive.append((np.where(t, tm + A.PAY_LAG, np.inf), pay))
        out.append(dict(trigger=K, confirm=n, payout=pay, payer=payer, p=float(t.mean()), expo=float(expo), EL=float(el),
                        spread=[mu * el for mu in A.MULTS] if payer == "hf" else None, cost=layer_cost))
    buf = A.buffer()
    L_max = np.interp(mdd, dec, hp)
    months = np.arange(1, T_ + 1)
    paid_m = sum((arr[:, None] <= months[None, :]) * pay for arr, pay in arrive)
    br_m = np.interp(dd, dec, hp) > buf + paid_m          # (경로, 월)
    unpaid = (br_m & (paid_m < paid_total[:, None] - 1e-12)).sum(1)
    tot = sum(l[2] for l in layers)
    return dict(layers=out, cost=cost.tolist(), gov_expected_eok=gov, payout_total=tot,
                line_full=defense(tot), p0=float((L_max > buf).mean()), p=float((L_max > buf + paid_total).mean()),
                p_ever=float(br_m.any(1).mean()), p_yearend=float(br_m[:, [11, 23, 35]].any(1).mean()),
                p0_ever=float((np.interp(dd, dec, hp) > buf).any(1).mean()),
                unpaid_months=float(unpaid[br_m.any(1)].mean()) if br_m.any() else 0.0)

out={}
for name, hl in (('w', 120), ('u', None)):
    lv = paths(hl); dd = 1 - lv
    trig, tm = trigger_info(dd)
    p = trig.mean(); mt = tm[trig].mean()
    q = np.where(trig, np.ceil(tm / 3), 12)   # 쿠폰 받는 분기 수
    expo = np.where(trig, tm / 12, 3.0).mean()
    byyr = [float(((tm > 12 * i) & (tm <= 12 * (i + 1))).mean()) for i in range(3)]
    mdd = dd.max(1)
    final = lv[:, -1] - 1
    up = np.clip(1.3 * final, 0, 0.30)
    res = {'p': p, 'mt': mt / 12, 'expo': expo, 'byyr': byyr, 'EL_yr_A': p * A.LA / expo, 'EL_yr_B': p * A.LB / expo,
           'Pmdd': {k: float((mdd >= k / 100).mean()) for k in (8, 10, 11, 12, 14, 16, 20, 25)},
           'fin_q': [float(np.quantile(final, a)) for a in (.05, .25, .5, .75, .95)],
           'youth_up': float(up.mean()), 'youth_up_pos': float((final > 0).mean()), 'youth_cap': float((1.3 * final >= 0.30).mean()),
           'mdd12_no_trigger': float(((mdd >= A.TRIGGER) & ~trig).mean())}
    for cl, L in (('A', A.LA), ('B', A.LB)):
        el = p * L / expo
        for mult in A.MULTS:
            sp = mult * el; c = R0 + sp
            tot = q * c / 4 - trig * L
            res[f'{cl}_{mult}'] = {'spread': sp, 'coupon': c, 'coupon_usd': A.R_USD + sp, 'notrig': 3 * c,
                                   'trig_mean': float(tot[trig].mean()), 'E_tot': float(tot.mean()),
                                   'E_ann_excess': float(tot.mean() / expo - R0), 'sd': float(tot.std()),
                                   'p_loss': float((tot < 0).mean()), 'worst': float(tot.min())}
    res['cost_eok'] = {str(mult): A.PA * mult * res['EL_yr_A'] + A.PB * mult * res['EL_yr_B'] for mult in A.MULTS}
    # 법정 한도 위반 확률: 기준 분모, 보장 규모별
    res['breach'] = {str(pay): breach(mdd, trig, pay) for pay in (0, A.PAYOUT_MIN, A.PAYOUT)}
    # 부록 민감도: 분모, 시행령 40배
    res['breach_denom'] = {str(d): breach(mdd, trig, A.PAYOUT, denom=d) for d in A.DENOM_SENS}
    res['breach_bal'] = {str(b): breach(mdd, trig, A.PAYOUT, bal=b) for b in A.BAL_SENS}
    res['breach_limit40'] = breach(mdd, trig, A.PAYOUT, limit=40)
    res['structures'] = {k: dict(name=nm, **structure(dd, mdd, ly)) for k, (nm, ly) in A.STRUCTURES.items()}
    # 부록 민감도: 트리거 수준
    alt = {}
    for K in (0.11, 0.115, 0.12):
        t2, m2 = trigger_info(dd, K)
        e2 = np.where(t2, m2 / 12, 3.0).mean(); el2 = t2.mean() / e2
        alt[str(K)] = dict(p=float(t2.mean()), EL_A=float(el2),
                           cost=[A.PA * mu * el2 + A.PB * mu * el2 * A.LB for mu in A.MULTS],
                           breach=breach(mdd, t2, A.PAYOUT))
    res['trigger_alt'] = alt
    out[name] = res

# 기준 수치 (결정적 계산)
buf = A.buffer()
def shortfall(d, pay):
    return max(loss_at(d) - buf - (pay if d >= A.TRIGGER else 0.0), 0.0)
out['base'] = dict(denom=A.DENOM, bal=A.BAL, curve=A.LOSS_CURVE, multiple_now=A.BAL / A.DENOM, buffer=buf, buffer_limit40=A.buffer(limit=40),
                   line0=defense(0), line_min=defense(A.PAYOUT_MIN), line_pay=defense(A.PAYOUT),
                   line_internal=float(np.interp(A.DENOM - A.BAL / A.INTERNAL, hp, dec)),
                   line_denom={str(d): (defense(0, d), defense(A.PAYOUT, d)) for d in A.DENOM_SENS},
                   line_bal={str(b): (defense(0, bal=b), defense(A.PAYOUT, bal=b)) for b in A.BAL_SENS},
                   line_limit40=(defense(0, limit=40), defense(A.PAYOUT, limit=40)),
                   shortfall={str(d): [shortfall(d, 0), shortfall(d, A.PAYOUT_MIN), shortfall(d, A.PAYOUT)]
                              for d in (0.12, 0.14, 0.151, 0.163)},
                   loss_12=loss_at(0.12), loss_16=loss_at(0.16), loss_151=loss_at(0.151))

# 과거 발행 구간
lvl = s; hist = []
for i in range(len(lvl) - T):
    w = lvl[i + 1:i + T + 1] / lvl[i]; d = 1 - w; h = d >= A.TRIGGER; c = h[1:] & h[:-1]
    hist.append((int(m[i]), bool(c.any()), float(d.max()), int(c.argmax() + 2) if c.any() else None))
trigs = [h for h in hist if h[1]]
out['hist'] = {'n': len(hist), 'ntrig': len(trigs), 'starts': [h[0] for h in trigs],
               'maxdd_top': sorted(hist, key=lambda z: -z[2])[:5],
               'breach0': sum(h[2] >= out['base']['line0'] for h in hist)}
pk = np.maximum.accumulate(s); ddh = 1 - s / pk
out['hist']['maxdd_all'] = float(ddh.max()); out['hist']['maxdd_month'] = int(m[ddh.argmax()])
json.dump(out, open(out_path("ab.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)

b = out['base']
print(f"[곡선 {b['curve']}] 잔액 {b['bal']}조 / 분모 {b['denom']}조 = {b['multiple_now']:.2f}배")
print(f"분모 {b['denom']}조 여유 {b['buffer']:.3f}조 | 위반선 {b['line0']:.2%} → 0.2조 {b['line_min']:.2%} → 0.4조 {b['line_pay']:.2%} | 내부 15.4배선 {b['line_internal']:.2%}")
print("부족분(0/0.2/0.4조):", {k: [round(v, 2) for v in vs] for k, vs in b['shortfall'].items()})
for k in ('w', 'u'):
    r = out[k]
    print(k, 'p', round(r['p'], 4), 'mt', round(r['mt'], 2), 'expo', round(r['expo'], 3), 'byyr', [round(v, 4) for v in r['byyr']],
          'EL_A', round(r['EL_yr_A'], 4), 'cost', {a: round(v) for a, v in r['cost_eok'].items()})
    for pay, v in r['breach'].items():
        print(f"   보장 {pay}조: 위반 {v['p0']:.2%} → {v['p']:.2%} (이전 방식 {v['p_naive']:.2%})")
    for d, v in r['breach_denom'].items():
        print(f"   분모 {d}: 위반선 {v['line0']:.2%}/{v['line_pay']:.2%}, {v['p0']:.2%} → {v['p']:.2%}")
    for b_, v in r['breach_bal'].items():
        print(f"   잔액 {b_}: 위반선 {v['line0']:.2%}/{v['line_pay']:.2%}, {v['p0']:.2%} → {v['p']:.2%}")
    v = r['breach_limit40']; print(f"   한도 40배: 위반선 {v['line0']:.2%}/{v['line_pay']:.2%}, {v['p0']:.2%} → {v['p']:.2%}")
    for k_, st in r['structures'].items():
        lay = ", ".join(f"{l['trigger']:.1%}: P {l['p']:.1%} EL {l['EL']:.2%}" for l in st['layers'])
        print(f"   [{k_}] {st['name']}: 주금공 비용 {st['cost'][0]:.0f}~{st['cost'][1]:.0f}억, 정부 기대부담 {st['gov_expected_eok']:.0f}억 | 남는 위반 {st['p0']:.2%} → {st['p']:.2%} | 한 번이라도 {st['p0_ever']:.2%} → {st['p_ever']:.2%} | 결산 시점 {st['p_yearend']:.2%} | 방어선 {st['line_full']:.1%} ({lay})")
    for K, v in r['trigger_alt'].items():
        print(f"   트리거 {float(K):.1%}: 발동 {v['p']:.2%}, EL_A {v['EL_A']:.2%}, 비용 {v['cost'][0]:.0f}~{v['cost'][1]:.0f}억, 위반 {v['breach']['p']:.2%}")
print('과거', out['hist']['ntrig'], '/', out['hist']['n'], '위반선 넘은 구간', out['hist']['breach0'])
