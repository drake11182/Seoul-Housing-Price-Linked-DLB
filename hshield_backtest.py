"""H-Shield v2.1 백테스트: 발행월별 이해관계자 P&L.

명세서 v2.1 9장 판정 규칙 + 백테스트 사양서 v1 4장 정의를 따른다.
단위: 억원(원화), 투자자 수익률은 달러 원금 대비 %.
"""
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent          # 외부자료
BT = ROOT / "백테스트_자료" / "백테스트_자료"
OUT = Path(__file__).resolve().parent
_tag = os.environ.get("HS_TAG", "")
if _tag:
    OUT = OUT / _tag
    OUT.mkdir(exist_ok=True)

# ---------------- 고정 입력 (명세서 v2.1) ----------------
# 배수(HS_MULT)를 바꾸면 명세서 규칙대로 연 200억 예산에 맞춰 규모를 다시 정한다.
#   규모 = 200억 ÷ (스프레드 + 수수료 1%/3 + 옵션료율/3),  옵션료는 명목에 비례(0.375조당 8억)
# HS_SIZE(억원)를 주면 규모를 그 값으로 고정한다.
import os
EL = 0.0164                                  # 연 기대손실 (반감기 10년 모형)
MULT = float(os.environ.get("HS_MULT", "3"))
SPREAD = round(MULT * EL, 6)                 # 3배 → 4.92%
BUDGET = 200.0
OPT_RATE = 8.0 / 3750.0                      # 옵션료 / 명목
if os.environ.get("HS_SIZE"):
    SIZE = float(os.environ["HS_SIZE"])
elif MULT == 3:
    SIZE = 3750.0                            # 명세서 값 (반올림 0.375조)
else:
    SIZE = round(BUDGET / (SPREAD + 0.01 / 3 + OPT_RATE / 3) / 10) * 10
FEE = 0.01 * SIZE      # 주관 수수료 (액면 1%, 일회성)
OPT_PREM = OPT_RATE * SIZE   # 환율 하한 옵션 프리미엄 (3배·0.375조에서 8억)
USD_BASE_FIXED = 0.0412
TRIGGER = 0.135
TERM = 36
YOUTH = 3000.0         # 청년 상승노트 0.3조
Y_MULT, Y_CAP = 1.5, 0.30
Y3_FIXED = 0.03683
CARRY_BASE = 0.003     # 증권사 운용 캐리 기본 0.3%p (명세서 0.2~0.4%p)
CAPITAL = 1.567        # 주연보 기본재산, 조원


def ym_index(s):
    return pd.PeriodIndex(pd.to_datetime(s.astype(str), format="%Y%m"), freq="M")


def load_ecos(name, col):
    df = pd.read_csv(ROOT / name)
    return pd.Series(df.iloc[:, 1].values, index=ym_index(df.iloc[:, 0]), name=col)


def load_inputs():
    kb = pd.read_csv(next(BT.glob("01_*.csv")))
    idx = pd.Series(kb["지수(1986.01=100)"].values, index=ym_index(kb["연월"]))
    fx = load_ecos("ECOS_731Y004_원달러_월평균.csv", "fx")
    ktb = load_ecos("ECOS_721Y001_5020000_국고채3년.csv", "ktb3")
    aa = load_ecos("ECOS_721Y001_7020000_회사채3년AA-.csv", "aa3")
    tb = pd.read_csv(ROOT / "FRED_TB3MS_미국채_3개월_월평균.csv")
    tb = pd.Series(tb["TB3MS"].values,
                   index=pd.PeriodIndex(pd.to_datetime(tb["observation_date"]), freq="M"))
    lc = pd.read_csv(next(BT.glob("02_*.csv")))
    return idx, fx, ktb, aa, tb, lc


def y3_at(s, ktb, aa):
    """발행월 국고채 3년. 1995.05 이전은 회사채 3년 AA−로 대체(표시)."""
    if s in ktb.index:
        return ktb[s] / 100, "국고3년"
    if s in aa.index:
        return aa[s] / 100, "회사채AA−(대체)"
    return aa.iloc[0] / 100, "회사채AA−(1987.01 소급)"


def make_curve(lc, scen="기본"):
    c = lc[lc["시나리오"] == scen].sort_values("KB하락폭(%)")
    x = c["KB하락폭(%)"].values / 100
    L, F = c["미래손실현가L(조)"].values, c["미래보증료현가F(조)"].values

    def cr(dd, pay=0.0):
        d = np.clip(dd, 0, x[-1])
        return (CAPITAL + pay + np.interp(d, x, F)) / np.interp(d, x, L)
    return cr


def run_window(s, idx, fx, ktb, aa, tb, cr):
    base = idx[s]
    path = np.array([idx[s + t] for t in range(1, TERM + 1)])
    dd = 1 - path / base
    hit = np.where(dd >= TRIGGER)[0]
    trig = len(hit) > 0
    tau = int(hit[0]) + 1 if trig else None

    fx0 = fx[s]
    usd = SIZE / fx0                      # 억달러가 아니라 '억원/원' 단위: 달러 원금(억 단위 달러 = usd/1e0)
    y3, y3_src = y3_at(s, ktb, aa)

    # ---- 하락보장 노트 ----
    q = math.ceil(tau / 3) if trig else 12
    pay_month = tau + 1 if trig else None
    fx_pay = fx[s + pay_month] if trig else np.nan
    conv = usd * fx_pay if trig else 0.0          # 달러 원금 환전액(억원)
    payout = max(SIZE, conv) if trig else 0.0     # 하한 보장 지급액
    dealer_pay = max(0.0, SIZE - conv) if trig else 0.0

    # 투자자 쿠폰 (a) 고정 4.12% (b) 실제 TB3MS 분기 평균
    cpn_a = (USD_BASE_FIXED + SPREAD) * q / 4
    tb_q = [np.mean([tb[s + 3 * k + m] for m in (1, 2, 3)]) / 100 for k in range(q)]
    cpn_b = sum(r + SPREAD for r in tb_q) / 4
    inv_a = cpn_a - (1.0 if trig else 0.0)
    inv_b = cpn_b - (1.0 if trig else 0.0)

    spread_paid = SPREAD * SIZE * q / 4
    hf_guar = -(FEE + OPT_PREM) - spread_paid + payout

    # ---- 청년 상승노트 ----
    r3 = path[-1] / base - 1
    hold = (tau + 1) if trig else TERM
    youth_up = 0.0 if trig else max(0.0, min(Y_MULT * r3, Y_CAP))
    youth_pay = youth_up * YOUTH
    ktb_int = YOUTH * y3 * hold / 12
    ktb_int_fixed = YOUTH * Y3_FIXED * hold / 12
    hf_youth = ktb_int - youth_pay
    hf_youth_fixed = ktb_int_fixed - youth_pay
    # 청년 기회비용: 같은 기간 국고채(복리) 보유
    youth_opp = YOUTH * ((1 + y3) ** (hold / 12) - 1)
    youth_excess = youth_pay - youth_opp

    # ---- 증권사 ----
    carry = YOUTH * CARRY_BASE * hold / 12
    aa_s = aa.get(s, np.nan) / 100
    cap_spread = (aa_s - y3) if y3_src == "국고3년" else 0.00681
    carry_cap = YOUTH * max(cap_spread, 0) * hold / 12
    sec = FEE + carry

    # ---- 옵션 딜러 ----
    dealer = OPT_PREM - dealer_pay

    # ---- 자본비율 경로 ----
    pay_floor = np.array([SIZE / 1e4 if (trig and t >= pay_month) else 0 for t in range(1, TERM + 1)])
    pay_act = np.array([payout / 1e4 if (trig and t >= pay_month) else 0 for t in range(1, TERM + 1)])
    cr0, crf, cra = cr(dd), cr(dd, pay_floor), cr(dd, pay_act)
    pre_viol = bool(trig and (cr0[:tau] < 1).any())  # τ+1 지급 전(1..τ) 위반

    return dict(
        기준월=str(s), 발동=trig, τ=tau, 지급월=str(s + pay_month) if trig else "",
        DDτ=dd[tau - 1] if trig else np.nan, DD지급월=dd[pay_month - 1] if trig and pay_month <= TERM else np.nan,
        최대하락=dd.max(), 변화3년=r3, 발행환율=fx0, 지급환율=fx_pay,
        y3=y3, y3출처=y3_src, 쿠폰분기=q,
        지급액=payout, 환전액=conv, 딜러지급=dealer_pay,
        CR최저_보장없음=cr0.min(), CR최저_하한=crf.min(), CR최저_실제=cra.min(),
        위반_보장없음=bool((cr0 < 1).any()), 위반_보장후=bool((cra < 1).any()), 지급전위반=pre_viol,
        투자자_고정pct=inv_a, 투자자_실제pct=inv_b,
        투자자_고정=inv_a * SIZE, 투자자_실제=inv_b * SIZE,
        주금공_보장=hf_guar, 주금공_스프레드=-spread_paid,
        주금공_청년=hf_youth, 주금공_청년_고정금리=hf_youth_fixed,
        주금공_합계=hf_guar + hf_youth,
        청년_상승분=youth_pay, 청년_상승률=youth_up, 청년_기회비용=youth_opp, 청년_초과=youth_excess,
        증권사=sec, 증권사_수수료=FEE, 증권사_캐리=carry, 증권사_캐리상한=carry_cap,
        옵션딜러=dealer, 보유개월=hold,
    )


def main():
    idx, fx, ktb, aa, tb, lc = load_inputs()
    cr = make_curve(lc)
    last = idx.index[-1]
    rows = []
    for s in idx.index:
        if s + TERM > last:
            break
        rows.append(run_window(s, idx, fx, ktb, aa, tb, cr))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "발행월별_결과.csv", index=False, encoding="utf-8-sig")
    # 미완료 창: 현재까지 최대 하락만 기록
    inc = []
    for s in idx.index:
        if s + TERM > last and s < last:
            p = idx[s + 1: last]
            inc.append(dict(기준월=str(s), 경과개월=len(p), 현재까지최대하락=float((1 - p / idx[s]).max())))
    pd.DataFrame(inc).to_csv(OUT / "미완료창.csv", index=False, encoding="utf-8-sig")
    print(len(df), "complete windows;", df["발동"].sum(), "triggered")
    print(df.loc[df["발동"], ["기준월", "τ", "지급월", "DDτ", "DD지급월", "발행환율", "지급환율", "지급액", "딜러지급"]].to_string())
    return df


if __name__ == "__main__":
    main()
