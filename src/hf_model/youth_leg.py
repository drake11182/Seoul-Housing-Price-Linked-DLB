import os
from paths import KB_CSV, out_path, fig_path, HERE
"""
청년 상승노트 관련 지표
- 공정 참여율(조기상환 없음/있음), 조기상환으로 잃는 상승분
- 주금공 청년 쪽 손익(받는 이자 - 만기 상승분), 추세·이자율 민감도
ab.py의 경로 생성기(paths)를 그대로 사용한다.
"""
import json
import numpy as np
from scipy.optimize import brentq

exec(open(os.path.join(HERE, "ab.py"), encoding="utf-8").read().split("out={}")[0])

N_EOK = A.YOUTH          # 청년 노트 0.3조 = 3,000억
K = A.YOUTH_K             # 참여율 1.3
CAP = A.YOUTH_CAP         # 수익 상한 (v3: 20%)
R_FIXED = A.YOUTH_RATE    # 주금공이 받는 이자 (v3: 단기금리 3.0%)
R_FLOAT = A.DEPOSIT_RATE  # 비교: 국고 3년 3.623%
DEP = A.DEPOSIT_RATE      # 청년의 비교 대상 예금


def trigger_info(lv):
    dd = 1 - lv
    h = dd >= A.TRIGGER
    c = h[:, 1:] & h[:, :-1]
    trig = c.any(1)
    tm = np.where(trig, c.argmax(1) + 2, 36)   # 발동 월(1부터), 미발동이면 36
    return trig, tm, lv[:, -1] - 1


def upside(k, f, trig, knock_out=True):
    u = np.clip(k * f, 0, CAP)
    return np.where(trig, 0.0, u) if knock_out else u


res = {}
for name, hl in (("weighted", 120), ("uniform", None)):
    DR = 0.02
    lv = paths(hl)
    trig, tm, f = trigger_info(lv)
    yrs = tm / 12
    int_full = 3 * R_FIXED
    int_ko = (yrs * R_FIXED).mean()
    k_full = brentq(lambda k: upside(k, f, trig, False).mean() - int_full, 0.3, 3)
    k_ko = brentq(lambda k: upside(k, f, trig, True).mean() - int_ko, 0.3, 3)
    r = dict(
        p_trigger=float(trig.mean()),
        p_final_up_given_trigger=float((f[trig] > 0).mean()),
        lost_upside_on_trigger_pct=float(np.clip(K * f, 0, CAP)[trig].mean() * 100),
        fair_k_no_knockout=float(k_full),
        fair_k_knockout=float(k_ko),
        p_up=float((f > 0).mean()),
        p_beat_deposit=float((np.where(trig, 0.0, np.clip(K * f, 0, CAP)) >= (1 + DEP) ** 3 - 1).mean()),
        expected_upside_ko_pct=float(upside(K, f, trig, True).mean() * 100),
        hf_net_3y_eok=float((R_FIXED * tm / 12 * N_EOK - upside(K, f, trig, True) * N_EOK).mean()),
        hf_worst_3y_eok=float(R_FIXED * 3 * N_EOK - CAP * N_EOK),
        p_cap=float((K * f >= CAP).mean()),
        expected_upside_pct=float(np.clip(K * f, 0, CAP).mean() * 100),
        sensitivity=[],
    )
    for dr in (0.01, 0.02, 0.03, 0.04):
        DR = dr
        lv2 = paths(hl)
        t2, m2, f2 = trigger_info(lv2)
        for rate in (R_FIXED, R_FLOAT):
            net = rate * m2 / 12 * N_EOK - upside(K, f2, t2, True) * N_EOK
            r["sensitivity"].append(dict(drift=dr, rate=rate, hf_net_eok=float(net.mean()),
                                         p_loss=float((net < 0).mean()),
                                         median=float(np.median(net)), worst=float(net.min())))
    res[name] = r
    print(name, {k: (round(v, 4) if isinstance(v, float) else "...") for k, v in r.items()})

json.dump(res, open(out_path("youth_leg.json"), "w"), ensure_ascii=False, indent=1)
