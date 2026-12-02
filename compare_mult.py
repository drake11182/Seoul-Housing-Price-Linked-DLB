"""배수·규모 시나리오별 핵심 지표 (파일 저장 없이 계산)."""
import numpy as np
import pandas as pd

import hshield_backtest as hb
import collar as CL

_KEYS = ("SIZE", "FEE", "OPT_PREM", "SPREAD", "MULT")


def _set(mult, size):
    old = {k: getattr(hb, k) for k in _KEYS}
    hb.MULT = mult
    hb.SPREAD = round(mult * hb.EL, 6)
    hb.SIZE = size
    hb.FEE = 0.01 * size
    hb.OPT_PREM = hb.OPT_RATE * size
    return old


def budget_size(mult):
    if mult == 3:
        return 3750.0
    sp = round(mult * hb.EL, 6)
    return round(hb.BUDGET / (sp + 0.01 / 3 + hb.OPT_RATE / 3) / 10) * 10


def post_limit(cr, size):
    """보장금(하한) 지급 후 자본비율 100%를 지키는 최대 하락폭."""
    lo, hi = 0.0, 0.26
    for _ in range(60):
        m = (lo + hi) / 2
        if cr(np.array([m]), np.array([size / 1e4]))[0] >= 1:
            lo = m
        else:
            hi = m
    return lo


def scenario(mult, size, idx, fx, ktb, aa, tb, cr):
    old = _set(mult, size)
    try:
        last = idx.index[-1]
        rows = [hb.run_window(s, idx, fx, ktb, aa, tb, cr) for s in idx.index if s + hb.TERM <= last]
        df = pd.DataFrame(rows)
        col = CL.window_paths(df, idx, cr, rate="fixed")
        t, n = df[df["발동"]], df[~df["발동"]]
        budget = hb.SPREAD * size + hb.FEE / 3 + hb.OPT_PREM / 3
        return {
            "규모 (조원)": size / 1e4,
            "달러 원금 (억 달러, 1,340.6원)": size / 1340.6,
            "스프레드 (%)": hb.SPREAD * 100,
            "투자자 달러 쿠폰 (%)": (hb.USD_BASE_FIXED + hb.SPREAD) * 100,
            "연 보장 예산 (억)": budget,
            "보장 후 한계 하락폭 (%)": post_limit(cr, size) * 100,
            "증권사 3년 평균 (억)": df["증권사"].mean(),
            "　└ 주관 수수료 (억)": hb.FEE,
            "주금공 보장 계정 3년 평균 (억)": df["주금공_보장"].mean(),
            "　└ 미발동 시 3년 지출 (억)": -n["주금공_보장"].mean(),
            "　└ 발동 시 평균 수령 (억)": t["지급액"].mean(),
            "주금공 청년 계정 3년 평균, 고정금리 (억)": col["청년계정"].mean(),
            "주금공 상품 순현금, 연 (억)": col["순현금"].mean() / 3,
            "주금공 100% 위반 (이용, 비용 반영)": int(col["위반_이용"].sum()),
            "주금공 최저 자본비율, 이용 (%)": col["CR최저_이용"].min() * 100,
            "ILS 펀드 미발동 (%)": n["투자자_고정pct"].mean() * 100,
            "ILS 펀드 발동 평균 (%)": t["투자자_고정pct"].mean() * 100,
            "ILS 펀드 전체 평균 (%)": df["투자자_고정pct"].mean() * 100,
            "ILS 펀드 전체 평균 (억원 환산)": df["투자자_고정"].mean(),
            "청년 평균 상승분 (억)": df["청년_상승분"].mean(),
            "옵션 딜러 평균 (억)": df["옵션딜러"].mean(),
            "옵션 딜러 최악 (억)": df["옵션딜러"].min(),
        }
    finally:
        for k, v in old.items():
            setattr(hb, k, v)


def compare(idx, fx, ktb, aa, tb, cr, mult):
    sc = {
        "3배 · 0.375조 (명세서)": scenario(3.0, 3750.0, idx, fx, ktb, aa, tb, cr),
        f"{mult:g}배 · 예산 고정 ({budget_size(mult)/1e4:.3f}조)": scenario(mult, budget_size(mult), idx, fx, ktb, aa, tb, cr),
        f"{mult:g}배 · 규모 유지 (0.375조)": scenario(mult, 3750.0, idx, fx, ktb, aa, tb, cr),
    }
    t = pd.DataFrame(sc)
    t.insert(0, "지표", t.index)
    return t.reset_index(drop=True), sc
