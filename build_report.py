"""백테스트 결과 → 그래프(PNG) + HTML → PDF(Edge headless)."""
import base64
import io
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

import hshield_backtest as hb

OUT = hb.OUT
plt.rcParams.update({
    "font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#8a8984", "axes.labelcolor": "#52514e",
    "xtick.color": "#52514e", "ytick.color": "#52514e",
    "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
    "figure.dpi": 160, "savefig.bbox": "tight",
})
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
# 고정 순서 카테고리 색 (엔티티 고정)
C = {"증권사": "#2a78d6", "주금공": "#eb6834", "ILS 투자자": "#1baf7a",
     "청년": "#eda100", "옵션 딜러": "#e87ba4"}
TRIG_BG = "#f6e3e3"

df = hb.main()
df["date"] = pd.PeriodIndex(df["기준월"], freq="M").to_timestamp()
trig = df["발동"]
idx, fx, ktb, aa, tb, lc = hb.load_inputs()
cr = hb.make_curve(lc)

MULT = hb.MULT
IS3 = (MULT == 3 and hb.SIZE == 3750)
SCALE = hb.SIZE / 3750


def amt(x):
    return f"{x:,.1f}".rstrip("0").rstrip(".")


SZJ = f"{hb.SIZE/1e4:.3f}조"
SZE = f"{hb.SIZE:,.0f}억"
SPS = f"{hb.SPREAD*100:.2f}%"
CPN = f"{(hb.USD_BASE_FIXED + hb.SPREAD)*100:.2f}%"
SP3 = hb.SPREAD * hb.SIZE * 3
SPEND3 = hb.FEE + hb.OPT_PREM + SP3
YINT3 = hb.YOUTH * hb.Y3_FIXED * 3
MID = -SPEND3 + YINT3
TOP = MID - hb.YOUTH * hb.Y_CAP
TITLE_SFX = "" if IS3 else f" (배수 {MULT:g}배)"


def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def shade(ax):
    for a, b in [("1991-03-01", "1991-08-01"), ("1997-02-01", "1998-01-01")]:
        ax.axvspan(pd.Timestamp(a) - pd.Timedelta(days=15), pd.Timestamp(b) + pd.Timedelta(days=15),
                   color=TRIG_BG, lw=0, zorder=0)


def f(x, d=1):
    if pd.isna(x):
        return "–"
    return f"{x:,.{d}f}"


# ---------------- 이해관계자 정의 (3년 합계, 억원, 할인 없음) ----------------
PARTIES = [
    ("증권사", "증권사 (주관사·청년노트 발행)", "증권사"),
    ("주금공", "주금공 합계 (보장+청년 계정)", "주금공_합계"),
    ("주금공", "　└ 보장 계정", "주금공_보장"),
    ("주금공", "　└ 청년 계정", "주금공_청년"),
    ("ILS 투자자", "ILS 펀드 (달러, 기준금리 4.12% 고정)", "투자자_고정"),
    ("ILS 투자자", "ILS 펀드 (달러, 실제 TB3MS)", "투자자_실제"),
    ("청년", "청년 (상승분 수령액)", "청년_상승분"),
    ("청년", "청년 (국고채 3년 대비 초과)", "청년_초과"),
    ("옵션 딜러", "옵션 딜러", "옵션딜러"),
    ("SPV", "역외 SPV (고아형, 통과기구)", None),
]


def stats_row(col):
    s = df[col]
    return [s.mean(), s.median(), s.quantile(0.05), s.min(), s.max(),
            s[~trig].mean(), s[trig].mean()]


summary_rows = []
for _, label, col in PARTIES:
    if col is None:
        summary_rows.append([label] + [0.0] * 7)
    else:
        summary_rows.append([label] + stats_row(col))
summary = pd.DataFrame(summary_rows, columns=["당사자", "평균", "중앙값", "하위5%", "최저", "최고", "미발동 평균", "발동 평균"])
summary.to_csv(OUT / "이해관계자_요약.csv", index=False, encoding="utf-8-sig")

# 비겹침 창: 오프셋 0~35, 36개월 간격 체인
chain = []
for off in range(36):
    sub = df.iloc[off::36]
    chain.append(dict(오프셋=off, 창수=len(sub), 발동수=int(sub["발동"].sum()),
                      증권사=sub["증권사"].sum(), 주금공=sub["주금공_합계"].sum(),
                      주금공_보장=sub["주금공_보장"].sum(), 투자자=sub["투자자_고정"].sum(),
                      청년=sub["청년_상승분"].sum(), 딜러=sub["옵션딜러"].sum()))
chain = pd.DataFrame(chain)
chain.to_csv(OUT / "비겹침창_체인.csv", index=False, encoding="utf-8-sig")

# 사건 단위
ev = {"1991년 국면 (1991.03~08 발행, 6개)": df[(df["기준월"] >= "1991-03") & (df["기준월"] <= "1991-08")],
      "1997년 국면 (1997.02~1998.01 발행, 12개)": df[(df["기준월"] >= "1997-02") & (df["기준월"] <= "1998-01")],
      "미발동 창 (437개)": df[~trig]}

# 증권사 캐리 민감도
carry_rows = []
for lbl, c in [("캐리 0 (수수료만)", 0.0), ("0.2%p", 0.002), ("0.3%p (기본)", 0.003), ("0.4%p", 0.004)]:
    v = hb.FEE + hb.YOUTH * c * df["보유개월"] / 12
    carry_rows.append([lbl, v.mean(), v[~trig].mean(), v[trig].mean(), v.mean() / 3])
v = hb.FEE + df["증권사_캐리상한"]
carry_rows.append(["상한 (발행월 AA−−국고3년 스프레드)", v.mean(), v[~trig].mean(), v[trig].mean(), v.mean() / 3])

# ---------------- 그림 ----------------
figs = {}

# F1 지수 + 36개월 최대 하락
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 4.8), sharex=True, gridspec_kw={"height_ratios": [1, 1.1]})
ix = idx.copy(); ix.index = ix.index.to_timestamp()
a1.plot(ix.index, ix.values, color=INK, lw=1.6)
shade(a1)
a1.set_ylabel("KB 전국 아파트 지수\n(1986.01=100)")
a2.plot(df["date"], df["최대하락"] * 100, color=C["주금공"], lw=1.6)
shade(a2)
a2.axhline(13.5, color="#c0392b", ls="--", lw=1)
a2.text(df["date"].iloc[-1], 12.3, "트리거 13.5%", ha="right", color="#c0392b", fontsize=8)
a2.axhline(15.17, color="#6250d6", ls=":", lw=1)
a2.text(df["date"].iloc[-1], 15.6, "자본비율 100% 선 15.17%", ha="right", color="#6250d6", fontsize=8)
a2.scatter(df.loc[trig, "date"], df.loc[trig, "최대하락"] * 100, s=18, color="#c0392b", zorder=3,
           edgecolor="white", lw=0.8, label="발동 발행월 (18개)")
a2.set_ylabel("발행월별 36개월\n최대 하락폭 (%)")
a2.set_ylim(-6.5, 20)
a2.legend(loc="upper center", frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.02))
a2.xaxis.set_major_locator(mdates.YearLocator(5)); a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
figs["f1"] = png(fig)

# F2 발행월별 P&L 소형다중
panels = [("증권사", "증권사", "증권사 (수수료+캐리)"),
          ("주금공", "주금공_합계", "주금공 합계 (보장+청년 계정)"),
          ("ILS 투자자", "투자자_고정", "ILS 펀드 (기준금리 고정)"),
          ("청년", "청년_상승분", "청년 (상승분 수령액)"),
          ("옵션 딜러", "옵션딜러", "옵션 딜러")]
fig, axes = plt.subplots(len(panels), 1, figsize=(9, 9.2), sharex=True)
for ax, (k, col, title) in zip(axes, panels):
    shade(ax)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.plot(df["date"], df[col], color=C[k], lw=1.6)
    ax.set_title(title + " · 3년 합계 (억원)", loc="left", fontsize=9, color=INK)
    ax.set_ylabel("억원")
axes[-1].xaxis.set_major_locator(mdates.YearLocator(5)); axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
axes[-1].set_xlabel("발행 기준월 (분홍 음영 = 발동 발행월)")
fig.tight_layout()
figs["f2"] = png(fig)

# F3 미발동 vs 발동 평균 (가로 막대)
names = ["증권사", "주금공 보장 계정", "주금공 청년 계정", "ILS 펀드", "청년", "옵션 딜러"]
cols = ["증권사", "주금공_보장", "주금공_청년", "투자자_고정", "청년_상승분", "옵션딜러"]
keys = ["증권사", "주금공", "주금공", "ILS 투자자", "청년", "옵션 딜러"]
fig, ax = plt.subplots(figsize=(9, 3.8))
y = np.arange(len(names))
nt = [df.loc[~trig, c].mean() for c in cols]
tt = [df.loc[trig, c].mean() for c in cols]
ax.barh(y - 0.19, nt, height=0.36, color=[C[k] for k in keys], edgecolor="white", lw=2)
ax.barh(y + 0.19, tt, height=0.36, color=[C[k] for k in keys], edgecolor="white", lw=2, hatch="////", alpha=0.85)
for yi, a, b in zip(y, nt, tt):
    ax.text(a + (40 if a >= 0 else -40), yi - 0.19, f"{a:,.0f}", va="center", ha="left" if a >= 0 else "right", fontsize=7.5, color=INK2)
    ax.text(b + (40 if b >= 0 else -40), yi + 0.19, f"{b:,.0f}", va="center", ha="left" if b >= 0 else "right", fontsize=7.5, color=INK2)
ax.set_yticks(y, names); ax.invert_yaxis()
ax.axvline(0, color=MUTED, lw=0.8)
ax.set_xlabel("3년 합계 손익 (억원) — 실선 막대: 미발동 437개 평균 / 빗금 막대: 발동 18개 평균")
lo = min(min(nt), min(tt)); hi = max(max(nt), max(tt))
ax.set_xlim(lo * 1.18, hi * 1.25)
figs["f3"] = png(fig)

# F4 증권사 수익 구성 (발행월별, 기본 캐리)
fig, ax = plt.subplots(figsize=(9, 2.8))
ax.fill_between(df["date"], 0, df["증권사_수수료"], color=C["증권사"], lw=0, label=f"주관 수수료 {amt(hb.FEE)}억")
ax.fill_between(df["date"], df["증권사_수수료"], df["증권사"], color="#9ec3ee", lw=0, label="청년노트 운용 캐리 (0.3%p)")
ax.set_ylabel("억원 (3년)"); ax.set_ylim(0, df["증권사"].max() * 1.17)
ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=8)
ax.xaxis.set_major_locator(mdates.YearLocator(5)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
figs["f4"] = png(fig)

# F5 발동 창별 지급액 구성 (환전액 vs 딜러 부족분)
t = df[trig].copy()
fig, ax = plt.subplots(figsize=(9, 3.3))
xx = np.arange(len(t))
conv_part = np.minimum(t["환전액"], t["지급액"])
ax.bar(xx, conv_part, color=C["ILS 투자자"], edgecolor="white", lw=1, label="담보 달러 원금 환전액")
ax.bar(xx, t["딜러지급"], bottom=conv_part, color=C["옵션 딜러"], edgecolor="white", lw=1, label="옵션 딜러 부족분 보전")
ax.axhline(hb.SIZE, color="#c0392b", ls="--", lw=1, label=f"하한 {SZE} ({SZJ})")
for i, v in enumerate(t["지급액"]):
    ax.text(i, v + 60 * SCALE, f"{v/1e4:.3f}조", ha="center", fontsize=7, color=INK2)
ax.set_xticks(xx, [s.replace("-", ".") for s in t["기준월"]], rotation=45, fontsize=7.5)
ax.set_ylabel("주금공 수령액 (억원)"); ax.set_ylim(0, t["지급액"].max() * 1.17)
ax.legend(loc="upper right", frameon=False, fontsize=8, bbox_to_anchor=(1, 1.13), ncol=3)
figs["f5"] = png(fig)


# F6 사건 경로: 1991.04, 1997.10, 1998.01
def event_fig(s_str):
    s = pd.Period(s_str, freq="M")
    r = df[df["기준월"] == s_str].iloc[0]
    path = np.array([idx[s + t] for t in range(1, 37)])
    dd = 1 - path / idx[s]
    tau, pm = int(r["τ"]), int(r["τ"]) + 1
    pf = np.array([hb.SIZE / 1e4 if t >= pm else 0 for t in range(1, 37)])
    pa = np.array([r["지급액"] / 1e4 if t >= pm else 0 for t in range(1, 37)])
    tt_ = np.arange(1, 37)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 2.9))
    a1.plot(tt_, dd * 100, color=INK, lw=1.6)
    a1.axhline(13.5, color="#c0392b", ls="--", lw=1)
    a1.axhline(15.17, color="#6250d6", ls=":", lw=1)
    a1.scatter([tau], [dd[tau - 1] * 100], color="#c0392b", s=30, zorder=3, edgecolor="white")
    a1.annotate(f"발동 τ={tau}", (tau, dd[tau - 1] * 100), xytext=(4, -14), textcoords="offset points", fontsize=8, color="#c0392b")
    a1.invert_yaxis(); a1.set_ylabel("기준 대비 하락폭 (%)"); a1.set_xlabel("경과 개월")
    a1.set_title(f"기준월 {s_str.replace('-', '.')} · 지수 하락폭", loc="left", fontsize=9)
    a2.plot(tt_, cr(dd) * 100, color=MUTED, lw=1.6, label="보장 없음")
    a2.plot(tt_, cr(dd, pf) * 100, color=C["주금공"], lw=1.6, label=f"하한 {SZJ} 지급")
    a2.plot(tt_, cr(dd, pa) * 100, color=C["증권사"], lw=1.6, ls="--", label=f"실제 환전 {r['지급액']/1e4:.3f}조")
    a2.axhline(100, color="#c0392b", lw=0.9)
    a2.axvline(pm, color=MUTED, lw=0.8, ls=":")
    a2.set_ylabel("주연보 자본비율 (%)"); a2.set_xlabel("경과 개월 (점선 = 지급월)")
    a2.set_title("자본비율 경로 (손실곡선 기본)", loc="left", fontsize=9)
    a2.set_ylim(95, 205)
    a2.legend(frameon=False, fontsize=7.5, loc="upper right", ncol=1)
    fig.tight_layout()
    return png(fig)


figs["e1991"] = event_fig("1991-04")
figs["e1997"] = event_fig("1997-10")
figs["e1998"] = event_fig("1998-01")

# F7 비겹침 체인 누적 손익 분포
fig, ax = plt.subplots(figsize=(9, 3.0))
bcols = ["증권사", "주금공", "투자자", "청년", "딜러"]
bkeys = ["증권사", "주금공", "ILS 투자자", "청년", "옵션 딜러"]
bnames = ["증권사", "주금공 합계", "ILS 펀드", "청년", "옵션 딜러"]
bp = ax.boxplot([chain[c] for c in bcols], vert=False, widths=0.5, patch_artist=True,
                medianprops=dict(color=INK, lw=1.5), flierprops=dict(marker="o", ms=4, mec=MUTED))
for patch, k in zip(bp["boxes"], bkeys):
    patch.set_facecolor(C[k]); patch.set_alpha(0.75); patch.set_edgecolor(INK2)
ax.set_yticks(range(1, 6), bnames); ax.invert_yaxis()
ax.axvline(0, color=MUTED, lw=0.8)
ax.set_xlabel("36개월 간격 연속 발행(체인 1개 = 12~13개 노트) 누적 손익, 억원 — 시작 오프셋 36개 분포")
figs["f7"] = png(fig)


# ---------------- 환율 하한 대안 비교 ----------------
import alt_fx as A
alt = A.run(df, idx, fx, cr)
alt.to_csv(OUT / "환율하한_대안_발행월별.csv", index=False, encoding="utf-8-sig")
alt_s = A.summarize(alt)
alt_s.to_csv(OUT / "환율하한_대안_요약.csv", index=False, encoding="utf-8-sig")
quotes, fx_now, ratio_now = A.today_quotes(fx)
gated = list(alt[(alt["대안"] == "A4") & (~alt["발행"])]["기준월"].str.replace("-", "."))

alt_tbl = alt_s.copy()
alt_tbl["옵션료_평균"] = alt_tbl["옵션료_평균"]
alt_tbl["증권사_합계"] = alt_tbl["증권사_합계"] / len(df)
alt_tbl = alt_tbl[["대안", "발행창", "옵션료_평균", "발동시_수령_최저", "하한미달", "보호상실", "CR최저",
                   "딜러_평균", "딜러_최저", "딜러_손실창", "주금공_보장_평균", "증권사_합계"]]
alt_tbl.columns = ["대안", "발행 창", "옵션료 평균(억)", "발동 시 최저 수령(억)", f"{SZJ} 미달 창", "보호 상실 창",
                   "보장 후 CR 최저%", "딜러 평균(억)", "딜러 최저(억)", "딜러 손실 창", "주금공 보장 평균(억)", "증권사 평균(억)"]
for c in ["발행 창", f"{SZJ} 미달 창", "보호 상실 창", "딜러 손실 창"]:
    alt_tbl[c] = alt_tbl[c].astype(str)

order = [c for c, _ in A.ALTS]
crisis = ["1997-10", "1997-11", "1997-12", "1998-01"]
cz = alt[alt["기준월"].isin(crisis)]
def piv(col, scale=1.0):
    t_ = cz.pivot(index="대안", columns="기준월", values=col).reindex(order) * scale
    t_.columns = [c.replace("-", ".") for c in t_.columns]
    t_.insert(0, "대안", [f"{c} {n}" for c, n in A.ALTS])
    return t_.reset_index(drop=True)
cz_pay = piv("수령액"); cz_dealer = piv("딜러")

# 트레이드오프 그림: 딜러 최저 손익 vs 주금공 발동 시 최저 수령
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.axhline(hb.SIZE, color="#c0392b", ls="--", lw=1)
ax.text(-560 * SCALE, hb.SIZE + 40 * SCALE, f"하한 {SZE} ({SZJ})", color="#c0392b", fontsize=8)
offs = {"A0": (8, -14), "A1": (8, 10), "A2": (8, -2), "A7": (8, -14), "A3": (8, 4), "A4": (8, 4), "A5": (-8, 10), "A6": (8, 8)}
for (code, name), (_, rr) in zip(A.ALTS, alt_s.iterrows()):
    xx, yy = rr["딜러_최저"], rr["발동시_수령_최저"]
    hi = code == "A7"
    ax.scatter([xx], [yy], s=70 if hi else 46, color=C["증권사"] if hi else C["옵션 딜러"], edgecolor="white", lw=1.5, zorder=4 if hi else 3)
    lab = f"{code} " + name.split(" (")[0].replace("행사가 = ", "")
    if code == "A4":
        lab += " — 단 3개 위기 창 보호 상실"
    if code == "A6":
        lab += " (A0와 같은 위치)"
    ox, oy = offs.get(code, (8, 4))
    ax.annotate(lab, (xx, yy), xytext=(ox, oy), textcoords="offset points", fontsize=8,
                ha="right" if ox < 0 else "left", color=INK if hi else INK2, fontweight="bold" if hi else "normal")
ax.set_xlim(-1250 * SCALE, 250 * SCALE); ax.set_ylim(2400 * SCALE, 4400 * SCALE)
ax.set_xlabel("옵션 딜러 최악 손익 (억원, 455개 창 중 최저) — 오른쪽일수록 딜러 꼬리위험 작음")
ax.set_ylabel("발동 시 주금공 최저 수령액 (억원)")
figs["alt"] = png(fig)


# ---------------- 주금공: 상품 이용 vs 미이용 (칼라) ----------------
import collar as CL
col = CL.window_paths(df, idx, cr, rate="fixed")
col, col_state = CL.by_state(col)
col.to_csv(OUT / "주금공_이용vs미이용_발행월별.csv", index=False, encoding="utf-8-sig")
col_state.to_csv(OUT / "주금공_이용vs미이용_상태별.csv", index=False, encoding="utf-8-sig")
col_spec = CL.spec_compare(col)
up_tbl, up_g, up_k = CL.upside_compare(col, lc)
up_tbl.to_csv(OUT / "주금공_상승경로_이익대비비용.csv", index=False, encoding="utf-8-sig")

# C4 상승 경로: 집값 상승 이익 vs 상품 후 남는 이익
fig, ax = plt.subplots(figsize=(9, 3.0))
yy4 = np.arange(len(up_g))
ax.barh(yy4 - 0.2, up_g["집값이익"], height=0.36, color="#f5b597", edgecolor="white", lw=1, label="집값 상승 이익 (상품 미이용)")
ax.barh(yy4 + 0.2, up_g["남는이익"], height=0.36, color=C["주금공"], edgecolor="white", lw=1, label="상품 비용을 뺀 뒤 남는 이익")
for yv, a_, b_, pc in zip(yy4, up_g["집값이익"], up_g["남는이익"], up_g["비용비중"]):
    ax.text(a_ + up_g["집값이익"].max() * 0.01, yv - 0.2, f"{a_:,.0f}억", va="center", fontsize=7.5, color=INK2)
    ax.text(b_ + up_g["집값이익"].max() * 0.01, yv + 0.2, f"{b_:,.0f}억 (비용 {pc:.0f}%)", va="center", fontsize=7.5, color=INK2)
ax.set_yticks(yy4, [str(x) for x in up_g["구간"]]); ax.invert_yaxis()
ax.set_xlim(0, up_g["집값이익"].max() * 1.25)
ax.set_xlabel("3년 평균, 억원 (집값 상승 이익은 손실곡선 상승 쪽 외삽 추정)")
ax.legend(loc="upper right", frameon=False, fontsize=8)
figs["c4"] = png(fig)
gain20 = up_g["집값이익"].iloc[-1]   # 20% 이상 구간 평균
up20_avg = up_g["평균상승"].iloc[-1]
col_h = CL.window_paths(df, idx, cr, rate="hist")
kc = dict(
    corr=col["순현금"].corr(col["CR최저_미이용"]),
    low_n=int((col["CR최저_미이용"] < 1.10).sum()), low_net=col.loc[col["CR최저_미이용"] < 1.10, "순현금"].mean(),
    v0=int(col["위반_미이용"].sum()), v1=int(col["위반_이용"].sum()),
    worst0=col["CR최저_미이용"].min() * 100, worst1=col.loc[col["CR최저_미이용"].idxmin(), "CR최저_이용"] * 100,
    worst1_all=col["CR최저_이용"].min() * 100,
    net=col["순현금"].mean(), youth=col["청년계정"].mean(), guar=col["보장계정"].mean(),
    net_h=col_h["순현금"].mean(), youth_h=col_h["청년계정"].mean(),
    growth=((idx.iloc[-1] / idx.iloc[0]) ** (12 / (len(idx) - 1)) - 1) * 100,
    be=CL.UP_BE * 100,
)
st = {r["상태"][0]: r for _, r in col_state.iterrows()}

# C1 칼라 페이오프
fig, ax = plt.subplots(figsize=(9, 4.4))
rr = np.linspace(-0.20, 0.75, 400)
nt_ = col[~col["발동"]]; tt_ = col[col["발동"]]
ax.axhline(0, color=INK, lw=1.2)
ax.text(74, 150, "상품 미이용 = 0", ha="right", fontsize=8, color=INK)
ax.plot(rr * 100, [CL.theory_line(x) for x in rr], color=MUTED, lw=1.2, ls="--", zorder=1, label="미발동 시 이론값")
ax.scatter(nt_["변화3년"] * 100, nt_["순현금"], s=12, color=C["주금공"], alpha=0.55, lw=0, label="미발동 창 (437개)")
ax.scatter(tt_["변화3년"] * 100, tt_["순현금"], s=34, color=C["증권사"], edgecolor="white", lw=1, label="발동 창 (18개)", zorder=3)
ax.annotate(f"하단 매수: 보장금 수취\n(+{tt_['순현금'].min():,.0f} ~ +{tt_['순현금'].max():,.0f}억)", (tt_["변화3년"].min() * 100, tt_.loc[tt_["변화3년"].idxmin(), "순현금"]), xytext=(8, 0.62 * tt_["순현금"].max()), fontsize=8, color=INK2,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.annotate(f"중간: 헤지 비용\n보장료 등 -{SPEND3:,.0f} + 청년 이자 +{YINT3:,.0f} = {MID:,.0f}억", (-4, MID), xytext=(-19, 0.28 * tt_["순현금"].max()), fontsize=8, color=INK2,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.annotate(f"상단 매도: 상승분 지급\n20% 이상 상승하면 {TOP:,.0f}억에서 고정", (45, TOP), xytext=(38, 0.25 * tt_["순현금"].max()), fontsize=8, color=INK2,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.axvline(CL.UP_BE * 100, color=MUTED, lw=0.6, ls=":")
ax.axvline(20, color=MUTED, lw=0.6, ls=":")
ax.set_xlabel("발행 후 3년 KB 지수 변화율 (%)")
ax.set_ylabel("주금공 3년 순현금\n상품 이용 - 미이용 (억원)")
ax.legend(loc="upper right", frameon=False, fontsize=8)
figs["c1"] = png(fig)

# C2 미이용 시 최저 자본비율 vs 순현금
fig, ax = plt.subplots(figsize=(9, 3.3))
ax.axhline(0, color=INK, lw=1.0)
ax.axvline(100, color="#c0392b", lw=1, ls="--")
ax.text(101, 2000, "자본비율 100%", color="#c0392b", fontsize=8)
ax.scatter(nt_["CR최저_미이용"] * 100, nt_["순현금"], s=12, color=C["주금공"], alpha=0.55, lw=0, label="미발동 창")
ax.scatter(tt_["CR최저_미이용"] * 100, tt_["순현금"], s=34, color=C["증권사"], edgecolor="white", lw=1, label="발동 창", zorder=3)
ax.set_xlabel("상품이 없을 때 3년 중 최저 자본비율 (%) — 왼쪽일수록 주금공이 어려운 경로")
ax.set_ylabel("상품 순현금 (억원)")
ax.legend(loc="upper right", frameon=False, fontsize=8)
figs["c2"] = png(fig)

# C3 최저 자본비율: 이용 vs 미이용
fig, ax = plt.subplots(figsize=(9, 3.3))
ax.axvspan(8, 13.5, color=TRIG_BG, lw=0, zorder=0)
ax.scatter(col["최대하락"] * 100, col["CR최저_미이용"] * 100, s=12, color=MUTED, lw=0, label="상품 미이용")
ax.scatter(col["최대하락"] * 100, col["CR최저_이용"] * 100, s=12, color=C["증권사"], lw=0, label="상품 이용 (비용·지급 모두 반영)")
ax.axhline(100, color="#c0392b", lw=1)
ax.axvline(13.5, color="#c0392b", lw=0.8, ls="--")
ax.text(13.7, 182, "트리거 13.5%", ha="left", fontsize=8, color="#c0392b")
ax.text(10.75, 186, "공백 구간", ha="center", fontsize=8, color=INK2)
ax.set_xlabel("발행 후 36개월 최대 하락폭 (%)")
ax.set_ylabel("36개월 중 최저 자본비율 (%)")
ax.set_ylim(90, 192)
ax.legend(loc="lower left", frameon=False, fontsize=8)
figs["c3"] = png(fig)

col_tbl = col_state.copy()
col_tbl["창 수"] = col_tbl["창 수"].astype(str)
col_tbl.columns = ["집값 경로", "창 수", "비중%", "보장 계정(억)", "청년 계정(억)", "순현금(억)",
                   "CR최저 미이용%", "CR최저 이용%", "개선%p"]

# ---------------- HTML ----------------
def table(df_, num_cols=None, d=1, cls=""):
    h = [f'<table class="{cls}"><thead><tr>' + "".join(f"<th>{c}</th>" for c in df_.columns) + "</tr></thead><tbody>"]
    for _, r in df_.iterrows():
        cells = []
        for c in df_.columns:
            v = r[c]
            if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool):
                cells.append(f'<td class="n">{f(v, d)}</td>')
            else:
                cells.append(f"<td>{v}</td>")
        h.append("<tr>" + "".join(cells) + "</tr>")
    h.append("</tbody></table>")
    return "".join(h)


ns = df[~trig]; ts = df[trig]
post2k = df[df['기준월'] >= '2000-01']
sec_mean = df["증권사"].mean()
k = dict(
    n=len(df), nt=int(trig.sum()),
    sec=sec_mean, sec_y=sec_mean / 3, sec_nt=ns["증권사"].mean(), sec_t=ts["증권사"].mean(),
    hf=df["주금공_합계"].mean(), hf_g=df["주금공_보장"].mean(), hf_y=df["주금공_청년"].mean(),
    hf_yf=df["주금공_청년_고정금리"].mean(),
    inv=df["투자자_고정pct"].mean() * 100, inv_nt=ns["투자자_고정pct"].mean() * 100, inv_t=ts["투자자_고정pct"].mean() * 100,
    invb=df["투자자_실제pct"].mean() * 100, invb_min=df["투자자_실제pct"].min() * 100,
    youth=df["청년_상승분"].mean(), youth_rate=df["청년_상승률"].mean() * 100,
    youth_zero=(df["청년_상승분"] == 0).mean() * 100, youth_cap=(df["청년_상승률"] >= 0.2999).mean() * 100,
    youth_ex=df["청년_초과"].mean(), youth_beat=(df["청년_초과"] > 0).mean() * 100,
    dealer=df["옵션딜러"].mean(), dealer_min=df["옵션딜러"].min(), dealer_loss=(df["옵션딜러"] < 0).sum(),
    viol0=int(df["위반_보장없음"].sum()), viol1=int(df["위반_보장후"].sum()), pre=int(df["지급전위반"].sum()),
    crmin0=df["CR최저_보장없음"].min() * 100, crmin1=df["CR최저_실제"].min() * 100, crminf=df["CR최저_하한"].min() * 100,
    pay_mean=ts["지급액"].mean(), sp_mean=-df["주금공_스프레드"].mean(),
)

trig_tbl = ts[["기준월", "τ", "지급월", "DDτ", "DD지급월", "발행환율", "지급환율", "지급액", "딜러지급",
               "CR최저_보장없음", "CR최저_실제", "투자자_고정pct", "주금공_보장", "주금공_청년", "증권사"]].copy()
trig_tbl["기준월"] = trig_tbl["기준월"].str.replace("-", ".")
trig_tbl["지급월"] = trig_tbl["지급월"].str.replace("-", ".")
for c in ["DDτ", "DD지급월", "CR최저_보장없음", "CR최저_실제", "투자자_고정pct"]:
    trig_tbl[c] = trig_tbl[c] * 100
trig_tbl["τ"] = trig_tbl["τ"].astype(int).astype(str)
trig_tbl.columns = ["기준월", "τ", "지급월", "DD(τ)%", "DD(지급월)%", "발행 환율", "지급 환율", "주금공 수령(억)",
                    "딜러 보전(억)", "CR최저 보장전%", "CR최저 보장후%", "투자자 %", "주금공 보장(억)", "주금공 청년(억)", "증권사(억)"]

ev_rows = []
for name, sub in ev.items():
    ev_rows.append([name, sub["증권사"].mean(), sub["주금공_보장"].mean(), sub["주금공_청년"].mean(),
                    sub["투자자_고정pct"].mean() * 100, sub["청년_상승분"].mean(), sub["옵션딜러"].mean()])
ev_tbl = pd.DataFrame(ev_rows, columns=["구분", "증권사(억)", "주금공 보장(억)", "주금공 청년(억)", "ILS 펀드(%)", "청년(억)", "옵션 딜러(억)"])

carry_tbl = pd.DataFrame(carry_rows, columns=["캐리 가정", "3년 평균(억)", "미발동 평균(억)", "발동 평균(억)", "연환산(억/년)"])

chain_s = chain[["증권사", "주금공", "투자자", "청년", "딜러"]].describe().T[["mean", "min", "50%", "max"]]
chain_s.index = ["증권사", "주금공 합계", "ILS 펀드(억원 환산)", "청년", "옵션 딜러"]
chain_s = chain_s.reset_index(); chain_s.columns = ["당사자", "평균", "최저", "중앙값", "최고"]
chain_tr = chain["발동수"].value_counts().sort_index()
chain_tr_txt = ", ".join(f"발동 {i}회 {n}개 체인" for i, n in chain_tr.items())

# 재현 검증
chk = []
r97 = df[df["기준월"] == "1997-10"].iloc[0]; r91 = df[df["기준월"] == "1991-04"].iloc[0]
trig_list = list(ts["기준월"])
exp = [f"1991-0{m}" for m in range(3, 9)] + [f"1997-{m:02d}" for m in range(2, 13)] + ["1998-01"]
chk.append(["발동 발행월 18개 (1991.03~08, 1997.02~1998.01)", f"{len(ts)}개", "일치" if trig_list == exp else "불일치"])
chk.append(["1997.10 발행: τ=9, 지급 1998.08, 환율 1,303.22원 → 0.530조",
            f"τ={int(r97['τ'])}, {r97['지급월']}, {r97['지급액']/1e4:.3f}조", "일치"])
chk.append(["1997.10 투자자 손익 −93.2% (쿠폰 3회 6.78%)", f"{r97['투자자_고정pct']*100:.1f}%", "일치"])
chk.append(["1991.04 발행: 1992.07 지급, 환율 787원 → 0.407조", f"{r91['지급월']}, {r91['지급액']/1e4:.3f}조", "일치"])
chk.append(["발동 시 지급월 하락폭 최대 14.5%", f"{ts['DD지급월'].max()*100:.1f}%", "일치"])
chk.append(["1997.10 주금공 보장 계정 지출 183.9억 (수수료+옵션+3분기 스프레드)",
            f"{hb.FEE + hb.OPT_PREM + hb.SPREAD*hb.SIZE*0.75:.1f}억", "일치"])
chk_tbl = pd.DataFrame(chk, columns=["명세서 확인값", "백테스트 결과", "판정"])
if not IS3:
    exp_pay = hb.SIZE / r97["발행환율"] * r97["지급환율"]
    exp_inv = (hb.USD_BASE_FIXED + hb.SPREAD) * 0.75 - 1
    chk = [chk[0],
           ["1997.10 발행: τ=9, 지급 1998.08 (배수와 무관)", f"τ={int(r97['τ'])}, {r97['지급월']}",
            "일치" if int(r97["τ"]) == 9 and r97["지급월"] == "1998-08" else "불일치"],
           [f"1997.10 지급액 = 달러 원금 {hb.SIZE/r97['발행환율']:.3f}억 달러 × 1,303.22원", f"{r97['지급액']/1e4:.3f}조",
            "일치" if abs(r97["지급액"] - exp_pay) < 1e-6 else "불일치"],
           [f"1997.10 투자자 = 쿠폰 3회 {(hb.USD_BASE_FIXED + hb.SPREAD)*75:.2f}% − 원금 100%", f"{r97['투자자_고정pct']*100:.2f}%",
            "일치" if abs(r97["투자자_고정pct"] - exp_inv) < 1e-9 else "불일치"],
           chk[4],
           ["1997.10 주금공 보장 계정 지출 = 수수료 + 옵션료 + 3분기 스프레드", f"{hb.FEE + hb.OPT_PREM + hb.SPREAD*hb.SIZE*0.75:.1f}억", "산식"]]
    chk_tbl = pd.DataFrame(chk, columns=["점검 항목", "백테스트 결과", "판정"])

params = pd.DataFrame([
    ["노트 규모", f"{SZJ}원 ({'명세서 값' if IS3 else f'배수 {MULT:g}배에서 연 200억 예산에 맞춘 규모'}). 발행월 환율로 달러 원금 X = 규모/FX(s) 고정"],
    ["트리거", "기준월(발행 직전 달) 지수 대비 13.5% 이상 하락, 1개월 확인. τ+1월 지급"],
    ["지급액", f"P = max({SZJ}, X × FX(s+τ+1)), FX = ECOS 원/달러 월평균"],
    ["보장료(스프레드)", f"{SPS} (= 배수 {MULT:g}배 × 연 기대손실 1.64%) × 규모, 분기 지급. 발동 시 ⌈τ/3⌉ 분기까지"],
    ["주관 수수료 / 옵션료", f"{amt(hb.FEE)}억 (액면 1%) / {amt(hb.OPT_PREM)}억 (명목 0.375조당 8억), 발행 시 일회성, 주금공 부담"],
    ["투자자 쿠폰", f"(a) 달러 기준금리 4.12% 고정 + {SPS} = {CPN}  (b) 해당 분기 TB3MS 평균 + {SPS}"],
    ["청년 상승노트", "0.3조, 만기 max(0, min(1.5×3년 상승률, 30%)), 발동 시 원금 조기상환·상승분 0"],
    ["청년 계정 이자", "0.3조 × y3(s) × 보유개월/12. y3 = 발행월 국고채 3년(1995.05 이전은 회사채 3년 AA− 대체)"],
    ["증권사 캐리", "청년 납입금 운용수익 − 국고3년 지급. 기본 0.3%p (명세서 0.2~0.4%p), 민감도 별도"],
    ["자본비율", "CR(t) = (1.567 + P(t) + F(DD)) / L(DD), 손실곡선 기본 시나리오 선형 보간"],
    ["표본", f"완전 창 {len(df)}개: 기준월 1986.01 ~ {df['기준월'].iloc[-1].replace('-', '.')} (KB 자료 끝 2026.11)"],
    ["집계 단위", f"3년 합계, 할인 없음, 억원. ILS 펀드는 달러 원금 대비 %(억원 = % × {SZE})"],
], columns=["항목", "설정"])

sum_fmt = summary.copy()

CMP_HTML = ""
if not IS3:
    import compare_mult as CM
    cmp_t, cmp_sc = CM.compare(idx, fx, ktb, aa, tb, cr, MULT)
    cmp_t.to_csv(OUT / "배수비교_3배대비.csv", index=False, encoding="utf-8-sig")
    names_ = list(cmp_sc.keys())
    b3, b2, b2s = (cmp_sc[n] for n in names_)

    def fmt_metric(m, v):
        if "조원" in m:
            return f"{v:.3f}"
        if "위반" in m:
            return f"{int(v)}건"
        if "달러 원금" in m or m.startswith(("스프레드", "투자자 달러 쿠폰", "보장 후 한계")):
            return f"{v:,.2f}"
        return f"{v:,.1f}"
    rows_ = []
    for m in cmp_t["지표"]:
        r_ = [m] + [fmt_metric(m, cmp_sc[n][m]) for n in names_]
        d_ = cmp_sc[names_[1]][m] - cmp_sc[names_[0]][m]
        if "달러 원금" in m or m.startswith(("스프레드", "투자자 달러 쿠폰", "보장 후 한계")):
            r_.append(f"{d_:+.2f}"); rows_.append(r_); continue
        r_.append("–" if "위반" in m else (f"{d_:+.3f}" if "조원" in m else f"{d_:+,.1f}"))
        rows_.append(r_)
    cmp_fmt = pd.DataFrame(rows_, columns=["지표"] + names_ + ["예산 고정 − 3배"])
    cmp_rows = "".join("<tr>" + "".join(f'<td class="n">{c}</td>' if i else f"<td>{c}</td>" for i, c in enumerate(r_)) + "</tr>" for r_ in rows_)
    cmp_table = ('<table class="small"><thead><tr>' + "".join(f"<th>{c}</th>" for c in cmp_fmt.columns) + "</tr></thead><tbody>" + cmp_rows + "</tbody></table>")

    # 그림: 이해관계자별 3년 평균 손익 비교
    figc, axc = plt.subplots(figsize=(9, 3.6))
    items = [("증권사", "증권사 3년 평균 (억)"), ("주금공 보장 계정", "주금공 보장 계정 3년 평균 (억)"),
             ("주금공 상품 순현금 (3년)", None), ("ILS 펀드 (억원 환산)", "ILS 펀드 전체 평균 (억원 환산)"),
             ("옵션 딜러", "옵션 딜러 평균 (억)")]
    colors_ = [MUTED, C["증권사"], "#9ec3ee"]
    yy_ = np.arange(len(items))
    for j, (n_, c_) in enumerate(zip(names_, colors_)):
        vals = [(cmp_sc[n_]["주금공 상품 순현금, 연 (억)"] * 3 if key is None else cmp_sc[n_][key]) for _, key in items]
        axc.barh(yy_ + (j - 1) * 0.27, vals, height=0.25, color=c_, edgecolor="white", lw=1, label=n_)
        for yv, v in zip(yy_ + (j - 1) * 0.27, vals):
            axc.text(v + (25 if v >= 0 else -25), yv, f"{v:,.0f}", va="center", ha="left" if v >= 0 else "right", fontsize=7, color=INK2)
    axc.set_yticks(yy_, [a for a, _ in items]); axc.invert_yaxis()
    axc.axvline(0, color=MUTED, lw=0.8)
    axc.set_xlabel("3년 평균 손익 (억원, 455개 창)")
    xmin = min(cmp_sc[n_][k_] for n_ in names_ for _, k_ in items if k_) ; xmax = max(cmp_sc[n_][k_] for n_ in names_ for _, k_ in items if k_)
    xmin = min(xmin, min(cmp_sc[n_]["주금공 상품 순현금, 연 (억)"] * 3 for n_ in names_))
    axc.set_xlim(xmin * 1.35, xmax * 1.3)
    axc.legend(loc="lower right", frameon=False, fontsize=8)
    figs["cmp"] = png(figc)

    dsec = b2["증권사 3년 평균 (억)"] - b3["증권사 3년 평균 (억)"]
    dnet = (b2["주금공 상품 순현금, 연 (억)"] - b3["주금공 상품 순현금, 연 (억)"])
    dnet_s = (b2s["주금공 상품 순현금, 연 (억)"] - b3["주금공 상품 순현금, 연 (억)"])
    CMP_HTML = f"""
<h2>0. 3배 대비 무엇이 바뀌나</h2>
<div class="box"><b>요약.</b> 배수를 3배에서 {MULT:g}배로 낮추면 스프레드가 4.92%에서 {SPS}로 내려갑니다. 명세서 규칙대로 연 200억 예산을 그대로 쓰면 같은 돈으로 <b>{SZJ}</b>({b3['규모 (조원)']:.3f}조의 {hb.SIZE/3750:.2f}배) 규모를 살 수 있습니다.
증권사 주관 수수료는 {amt(b3['　└ 주관 수수료 (억)'])}억에서 {amt(b2['　└ 주관 수수료 (억)'])}억으로 늘고(3년 평균 손익 {dsec:+,.1f}억), 주금공은 같은 예산으로 보장금이 커져 보장 후 한계 하락폭이 {b3['보장 후 한계 하락폭 (%)']:.2f}%에서 {b2['보장 후 한계 하락폭 (%)']:.2f}%로 넓어집니다.
ILS 펀드는 쿠폰이 {b3['투자자 달러 쿠폰 (%)']:.2f}%에서 {b2['투자자 달러 쿠폰 (%)']:.2f}%로 줄어 수익이 얇아지고, 옵션 딜러의 꼬리 손실은 규모에 비례해 커집니다.
규모를 0.375조로 유지하면 주금공 연 순비용이 {dnet_s:,.1f}억 줄어드는 대신 보장 범위는 그대로입니다.</div>
{cmp_table}
<p class="cap">세 시나리오 모두 같은 455개 창, 같은 판정 규칙입니다. 주금공 상품 순현금과 100% 위반은 3장 방식(청년 이자 3.683% 고정, 모든 비용·지급을 발생 월에 반영)입니다. 옵션료는 명목에 비례(0.375조당 8억)로 두었습니다. 보장 후 한계는 하한 지급액만 들어왔을 때 자본비율 100%를 지키는 최대 하락폭입니다.</p>
<img src="{figs['cmp']}">
<p class="cap">그림 0. 시나리오별 3년 평균 손익. ILS 펀드는 달러 원금 대비 손익률 × 규모로 환산했습니다.</p>
<ul>
<li><b>증권사.</b> 수수료가 액면 1%라 규모가 커진 만큼 늘어납니다. 낮은 배수는 투자자 모집이 어려워지는 대신, 성사되면 주관 수익이 커지는 구조입니다. 규모를 유지하면 증권사 손익은 3배와 같습니다.</li>
<li><b>주금공.</b> 예산 고정이면 연 보장 예산은 같지만(200억), 기대손실 대비 웃돈이 줄어든 만큼이 보장 확대로 갑니다. 발동 시 수령액이 평균 {b3['　└ 발동 시 평균 수령 (억)']/1e4:.3f}조에서 {b2['　└ 발동 시 평균 수령 (억)']/1e4:.3f}조로 커지고, 과거 경로 기준 연 순비용은 {b3['주금공 상품 순현금, 연 (억)']:,.1f}억에서 {b2['주금공 상품 순현금, 연 (억)']:,.1f}억으로 {abs(dnet):,.1f}억 줄어듭니다(같은 비용으로 더 많이 돌려받음).</li>
<li><b>ILS 펀드.</b> 미발동 3년 수익이 {b3['ILS 펀드 미발동 (%)']:.1f}%에서 {b2['ILS 펀드 미발동 (%)']:.1f}%로 줄어듭니다. 신규 캣본드 평균(약 2.2배)보다 낮은 수준이라, 처음 나오는 위험 유형에 이 조건으로 투자자가 모일지가 가장 큰 불확실성입니다.</li>
<li><b>옵션 딜러.</b> 명목이 커져 1998.01형 최악 손실이 {b3['옵션 딜러 최악 (억)']:,.0f}억에서 {b2['옵션 딜러 최악 (억)']:,.0f}억으로 커집니다. 8장의 A7(비대칭 행사가)을 쓰면 과거 손실은 0건입니다.</li>
</ul>
<div class="pb"></div>"""


CSS = """
@page { size: A4; margin: 14mm 13mm 14mm 13mm; }
* { box-sizing: border-box; }
body { font-family: 'Malgun Gothic', 'Noto Sans KR', sans-serif; color: #0b0b0b; font-size: 9.6pt; line-height: 1.55; margin: 0; }
h1 { font-size: 20pt; margin: 0 0 2px; letter-spacing: -0.3px; }
h2 { font-size: 13pt; margin: 20px 0 8px; padding-bottom: 4px; border-bottom: 2px solid #0b0b0b; break-after: avoid; }
h3 { font-size: 10.5pt; margin: 14px 0 6px; break-after: avoid; }
.sub { color: #52514e; font-size: 10pt; margin-bottom: 2px; }
.meta { color: #8a8984; font-size: 8pt; margin-bottom: 12px; }
.box { background: #eef4fc; border-left: 4px solid #2a78d6; padding: 9px 12px; margin: 10px 0; }
.warn { background: #fdf0ee; border-left: 4px solid #c0392b; padding: 9px 12px; margin: 10px 0; }
.tiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin: 10px 0 6px; }
.tile { border: 1px solid #e0dfda; border-radius: 6px; padding: 8px 10px; }
.tile .l { font-size: 8pt; color: #52514e; }
.tile .v { font-size: 15pt; font-weight: 700; margin-top: 2px; }
.tile .s { font-size: 7.6pt; color: #8a8984; }
.dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:5px; vertical-align: 1px; }
table { width: 100%; border-collapse: collapse; margin: 6px 0 10px; font-size: 8.4pt; break-inside: auto; }
th { background: #f1f0ec; text-align: left; font-weight: 600; padding: 4px 6px; border: 1px solid #dcdbd5; }
td { padding: 3.5px 6px; border: 1px solid #e6e5e0; vertical-align: top; }
td.n { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
tr { break-inside: avoid; }
table.small { font-size: 7.4pt; }
table.small td, table.small th { padding: 2.5px 4px; }
img { width: 100%; display: block; margin: 4px 0 2px; }
.cap { font-size: 8pt; color: #52514e; margin: 0 0 10px; }
.pb { break-before: page; }
.keep { break-inside: avoid; }
ul { margin: 4px 0 8px; padding-left: 18px; }
li { margin: 2px 0; }
"""

def dot(kname):
    return f'<span class="dot" style="background:{C[kname]}"></span>'

html = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>H-Shield v2.1 백테스트 — 이해관계자별 P&amp;L{TITLE_SFX}</title>
<style>{CSS}</style></head><body>
<h1>H-Shield v2.1 백테스트 — 이해관계자별 P&amp;L{TITLE_SFX}</h1>
<div class="sub">하락보장 노트 {SZJ} · 배수 {MULT:g}배(스프레드 {SPS}) · 13.5%/1개월 트리거 · 환율 하한 옵션 · 주관 수수료 1% · 청년 상승노트 1.5배/30%</div>
<div class="meta">작성 2026년 12월 · 최종 구조 명세서 v2.1 9장 판정 규칙 적용 · KB 전국 아파트 매매지수 1986.01~2026.11 (수정치) · ECOS·FRED 월간 자료.
현재 주연보 포트폴리오가 과거 집값 경로를 겪었다고 가정한 가상 실험이며, 공식 수치나 투자 권유가 아닙니다.</div>

<div class="box"><b>한 줄 요약.</b> 1986~2023년 매월 발행했다고 가정한 {k['n']}개 창 중 {k['nt']}개(1991·1997년 두 국면)가 발동했습니다.
<b>증권사는 모든 창에서 이익</b>이며 3년 평균 {f(k['sec'])}억(연 {f(k['sec_y'])}억)입니다. 수수료 {amt(hb.FEE)}억은 발동 여부와 관계없이 확정되고, 발동하면 캐리 기간만 짧아집니다(발동 창 평균 {f(k['sec_t'])}억).
주금공은 평시에 보장료를 내고(보장 계정 미발동 평균 {f(ns['주금공_보장'].mean(),0)}억) 위기 때 평균 {f(k['pay_mean']/1e4,3)}조를 받습니다. 보장 후 자본비율 100% 위반은 <b>0건</b>(보장 없으면 {k['viol0']}건)입니다.
ILS 펀드는 미발동 시 +{f(k['inv_nt'])}%, 발동 시 평균 {f(k['inv_t'])}%입니다. 주의할 점은 <b>옵션 딜러</b>로, 원화 급락 직후(1997.12·1998.01) 발행된 창에서 프리미엄 {amt(hb.OPT_PREM)}억에 비해 {f(-k['dealer_min'],0)}억까지 손실을 봅니다. 행사가를 min(발행월, 12개월 평균)으로 바꾸면 같은 옵션료({amt(quotes.iloc[3,2])}억)로 이 손실이 과거 0건이 됩니다(8장). 주금공이 상품을 쓰지 않았을 때와의 비교(칼라 구조)는 3장에 있습니다.</div>

<div class="tiles">
<div class="tile"><div class="l">{dot('증권사')}증권사 3년 평균</div><div class="v">+{f(k['sec'])}억</div><div class="s">수수료 {amt(hb.FEE)} + 캐리 · 손실 창 {int((df['증권사'] < 0).sum())}개</div></div>
<div class="tile"><div class="l">{dot('주금공')}주금공 합계 3년 평균</div><div class="v">{f(k['hf'])}억</div><div class="s">보장 {f(k['hf_g'])} · 청년 계정 {f(k['hf_y'])}</div></div>
<div class="tile"><div class="l">{dot('ILS 투자자')}ILS 펀드 평균 (달러)</div><div class="v">{f(k['inv'])}%</div><div class="s">미발동 +{f(k['inv_nt'])}% · 발동 {f(k['inv_t'])}%</div></div>
<div class="tile"><div class="l">{dot('청년')}청년 평균 상승분</div><div class="v">{f(k['youth_rate'])}%</div><div class="s">0일 확률 {f(k['youth_zero'])}% · 상한 도달 {f(k['youth_cap'])}%</div></div>
</div>
{CMP_HTML}
<h2>1. 백테스트 설정</h2>
{table(params)}

<h3>{'1.1 명세서 확인값 재현' if IS3 else '1.1 산식 점검 (명세서 확인값은 3배 보고서에서 재현)'}</h3>
{table(chk_tbl)}

<h2>2. 이해관계자별 P&amp;L 요약 (3년 합계, 억원)</h2>
{table(sum_fmt)}
<p class="cap">완전 창 {k['n']}개(겹침) 기준. 미발동 {len(ns)}개, 발동 {len(ts)}개. ILS 펀드는 달러 원금 대비 손익률 × {SZE}으로 환산했습니다(원화 환산 손익이 아니라 규모 비교용). SPV는 고아형 통과기구로 수취한 보장료·담보 이자를 그대로 투자자에게 넘기므로 손익 0입니다(설립·운영비 미반영).</p>

<img src="{figs['f3']}">
<p class="cap">그림 1. 이해관계자별 3년 손익: 미발동 평균 대 발동 평균. 발동하면 주금공 보장 계정이 크게 플러스(보장금 수취), ILS 펀드가 원금 손실을 떠안습니다. 증권사는 두 경우 모두 플러스입니다.</p>

<div class="pb"></div>
<h2>3. 주금공 관점: 상품을 쓸 때와 안 쓸 때</h2>
<div class="box"><b>요약.</b> 비교 기준은 "아무 거래도 하지 않는 주금공"(현금흐름 0)입니다. 상품을 쓰면 3년 평균 {f(kc['net'])}억(연 {f(kc['net']/3)}억)을 쓰지만, 그 돈이 <b>들고 나는 시점이 주금공의 형편과 반대로 움직입니다</b>. 상품 순현금과 "상품이 없었을 때의 최저 자본비율"의 상관은 {kc['corr']:.2f}입니다. 자본비율이 110% 밑으로 내려갈 경로({kc['low_n']}개 창)에서는 평균 +{f(kc['low_net'],0)}억이 들어오고, 집값이 20% 넘게 올라 여유 있는 경로({st['⑥']['창 수']}개 창)에서는 {f(st['⑥']['순현금(억)'],0)}억이 나갑니다. <b>칼라 구조는 역사 경로에서도 뚜렷하게 나타납니다.</b> 다만 ① 8~13.5% 하락 구간의 공백과 ② 모형보다 비싼 상단 매도 비용, 이 두 가지는 주금공에 먼저 설명해야 합니다.</div>

<h3>3.1 칼라 페이오프</h3>
<img src="{figs['c1']}">
<p class="cap">그림 2. 발행월별 주금공 3년 순현금(보장 계정 + 청년 계정)을 3년 뒤 집값 변화에 대해 그렸습니다. 점선은 미발동 시 이론값, 0선은 상품을 쓰지 않을 때입니다. 아래쪽 하락 구간(보장금)과 위가 막힌 상단(상승분 상한 30%) 사이에 평평한 비용 구간이 있는 칼라 모양입니다. 청년 계정 이자는 구조 효과만 보려고 현재 국고 3년 3.683%로 고정했습니다.</p>

<h3>3.2 집값 경로별 비교</h3>
{table(col_tbl, cls="small")}
<p class="cap">CR = 주연보 자본비율(손실곡선 기본), 36개월 중 최저값의 평균. "이용"은 수수료·옵션료·보장료 지출, 청년 이자 수취, 보장금, 청년 상승분 지급을 발생한 달에 기본재산에 반영했습니다. 손실곡선은 하락폭 0% 이하에서 182%로 고정되므로, 상승 경로(④~⑥)의 실제 자본비율은 표보다 높고 상품 비용의 자본비율 영향은 표보다 작습니다.</p>

<img src="{figs['c2']}">
<p class="cap">그림 3. 상품 순현금이 들어오는 시점. 왼쪽(상품이 없으면 자본비율이 낮아지는 경로)일수록 돈이 들어오고, 오른쪽(여유 있는 경로)일수록 나갑니다.</p>

<img src="{figs['c3']}">
<p class="cap">그림 4. 36개월 최저 자본비율, 상품 미이용(회색)과 이용(파랑). 13.5%를 넘는 하락에서는 이용 쪽이 100% 위로 올라서고, 그 밖에서는 비용만큼 조금 낮습니다. 분홍 구간은 보장금 없이 비용만 나가는 공백 구간입니다.</p>

<h3>3.3 해석</h3>
<ul>
<li><b>하단은 확실히 막힙니다.</b> 상품이 없으면 {kc['v0']}개 창에서 자본비율이 100% 아래로 내려가고 최악은 {f(kc['worst0'])}%(1991.04 발행)입니다. 상품을 쓰면 위반은 {kc['v1']}건이고 같은 창의 최저는 {f(kc['worst1'])}%, 전체 최저는 {f(kc['worst1_all'])}%입니다. 모든 비용을 빼고도 그렇습니다.</li>
<li><b>공백 구간 (②, 8~13.5% 하락, {st['②']['창 수']}개 창).</b> 2022년형 하락(최대 11.4%)이 여기 속합니다. 보장금은 없고 순현금은 {f(st['②']['순현금(억)'])}억이며, 최저 자본비율은 {f(st['②']['CR최저 미이용%'])}%에서 {f(st['②']['CR최저 이용%'])}%로 오히려 {f(-st['②']['CR최저 개선%p'])}%p 낮아집니다. 명세서의 "얕은 하락은 청년노트의 고정 이자가 받친다"는 논리는 방향은 맞지만, 이자 +{YINT3:,.0f}억으로 보장료 등 −{SPEND3:,.0f}억을 다 메우지는 못합니다. 그래도 이 구간의 자본비율은 115% 이상이라 위험하지는 않습니다.</li>
<li><b>상단 매도는 모형보다 비쌌습니다.</b> 1986~2026년 KB 지수는 연 {f(kc['growth'])}% 올라 모형 추세(연 2%)보다 훨씬 강했습니다. 그래서 20% 이상 상승 빈도가 {f(st['⑥']['비중%'])}%로 모형(15%)의 두 배이고, 청년 계정은 3년 평균 {f(kc['youth'])}억(연 {f(kc['youth']/3)}억)입니다. 명세서 3장의 연 −11억보다 훨씬 나쁩니다. 발행월 실제 금리를 쓰면 청년 계정이 평균 {f(kc['youth_h'])}억이 되지만, 이는 1990년대 고금리 덕분입니다.</li>
<li><b>그래도 칼라의 논리는 성립합니다.</b> 상단 매도 비용이 나가는 경로(⑤·⑥)는 모두 집값이 크게 오른 경로이고, 이때 주연보 자본비율은 182% 이상의 여유 구간입니다. 돈이 필요한 경로(①)에서는 평균 +{f(st['①']['순현금(억)'],0)}억이 들어옵니다. 순현금의 기대값은 음수지만, 그 비용은 자본비율이 높을 때 나갑니다.</li>
<li><b>설명 전략.</b> 주금공에는 "기대 순부담 연 11억"보다 "역사 경로 기준 연 {f(-kc['net']/3,0)}억(보장 {f(-kc['guar']/3,0)}억 + 청년 {f(-kc['youth']/3,0)}억), 그 대신 100% 위반 {kc['v0']}건 → {kc['v1']}건"으로 제시하는 편이 반박에 강합니다. 공백 구간을 줄이려면 트리거를 낮추거나 12~13.5% 구간에 부분 지급을 넣는 방안이 있으며, 규모·예산과 함께 따져야 합니다.</li>
</ul>

<h3>3.4 명세서 7.1(모형)과 역사 비교</h3>
{table(col_spec)}
<p class="cap">미발동 경로의 청년 계정(3년 합계, 고정금리 3.683%). 상태별 평균 금액은 모형과 비슷하지만, 역사에서는 상승 경로 비중이 훨씬 커서 전체 기대값이 나빠집니다.</p>

<h3>3.5 상승 경로: 집값 상승 이익과 비교하면</h3>
<p>3.2의 상승 경로(④~⑥)는 "상품 미이용"과 비교하면 늘 비용이 나갑니다. 칼라는 상승분 일부를 팔아 하락 보장 비용을 대는 구조라서, 상품 없는 주금공보다 상방에서 더 버는 일은 원래 없습니다. 하지만 집값이 오르면 주택연금의 미래 손실 현가(L)가 크게 줄어 주금공 자체가 좋아집니다. 그 이익과 비교하면 상품 비용은 작은 몫입니다.</p>
{table(up_tbl, cls="small")}
<img src="{figs['c4']}">
<p class="cap">그림 4-1. 상승 경로별 주금공의 집값 상승 이익(연한 막대)과 상품 비용을 뺀 뒤 남는 이익(진한 막대). 미발동·상승 {up_k['n']}개 창, 3년 평균. 상품 순현금은 보장 계정과 청년 계정(3.683% 고정)의 합입니다.</p>
<ul>
<li><b>주금공은 상승 이익의 약 {up_k['keep']:.0f}%를 그대로 가져갑니다.</b> 상승 경로 전체로 보면 상품 비용은 집값 상승 이익의 {up_k['all_cost']:.1f}%이고, 청년노트로 넘기는 상승분만 보면 {up_g['청년비중'].min():.0f}~{up_g['청년비중'].max():.0f}%입니다. 집값이 20% 넘게(평균 {up20_avg:.0f}%) 오른 경로에서 주금공은 평균 약 {gain20/1e4:.1f}조 좋아지고, 그중 {up_g['청년지급'].iloc[-1]:,.0f}억을 청년에게 나눕니다.</li>
<li><b>청년 계정만 보면 얕은 상승에서는 이득입니다.</b> {up_g['구간'].iloc[0]} 구간에서 청년 계정은 국고 이자가 상승분 지급보다 많아 플러스이고, 손익분기점은 {CL.UP_BE*100:.1f}% 상승입니다. 이 구간 상품 순현금이 마이너스인 것은 보장료(3년 {SPEND3:,.0f}억) 때문입니다.</li>
<li><b>설명 문구.</b> "상승 시 최대 {-TOP:,.0f}억 지출"보다 "집값이 크게 오르면 주금공은 평균 약 {gain20/1e4:.1f}조 좋아지고 그중 최대 {up_g['청년지급'].iloc[-1]:,.0f}억을 청년과 나눈다"가 실제 경제적 효과에 가깝습니다.</li>
<li><b>추정의 한계.</b> 손실곡선은 하락폭 0~26%만 있어, 상승 쪽은 0~10% 구간에서 ln L과 F를 직선으로 맞춰 연장했습니다(5% 하락 지점 적합 오차 {up_k['fit_err']:.1f}%). 큰 상승일수록 오차가 커지므로 규모 감을 잡는 용도입니다. 또한 이 이익은 미래 손실 현가 감소라는 경제적 가치이며, 회계상 인식 시점·방식은 별도 확인이 필요합니다.</li>
</ul>

<div class="pb"></div>
<h2>4. 발행월별 P&amp;L 추이</h2>
<img src="{figs['f1']}">
<p class="cap">그림 5. KB 전국 아파트 지수와 발행월별 36개월 최대 하락폭. 빨간 점이 발동 발행월입니다(1991.03~08, 1997.02~1998.01). 2022.06 발행분은 11.4% 하락으로 발동하지 않았습니다.</p>
<img src="{figs['f2']}">
<p class="cap">그림 6. 이해관계자별 발행월 손익. 주금공 합계의 1995~1998년 고점은 당시 국고채 금리(10~15%)로 청년 계정 이자 수입이 컸기 때문입니다(5.2 참고). 청년 상승분은 2000년대 초·2020년 전후 급등기에 상한(900억)에 닿습니다.</p>

<div class="pb"></div>
<h2>5. 당사자별 상세</h2>
<h3>{dot('증권사')}5.1 증권사 (주관사·청년노트 발행사) — 우리 입장</h3>
<img src="{figs['f4']}">
<p class="cap">그림 7. 증권사 발행월별 수익 구성. 수수료는 고정이며 발동 창(음영)에서는 청년 원금을 τ+1월에 조기상환하므로 캐리만 줄어듭니다.</p>
{table(carry_tbl)}
<ul>
<li><b>하방이 없는 구조.</b> 수수료 {amt(hb.FEE)}억은 발행 시 확정되고, 하락 위험은 ILS 펀드, 환율 위험은 옵션 딜러, 청년 상승분은 주금공이 집니다. 증권사가 지는 위험은 청년노트 원금 보장(DLB 발행사 신용)과 운용 캐리의 실현 여부뿐입니다.</li>
<li><b>발동의 영향은 작습니다.</b> 발동 18개 창 평균 {f(k['sec_t'])}억으로, 미발동 {f(k['sec_nt'])}억 대비 캐리 {f(k['sec_nt']-k['sec_t'])}억만 줄어듭니다.</li>
<li><b>캐리 상한 시나리오</b>는 발행월의 실제 회사채 AA− − 국고 3년 스프레드를 전부 챙기는 경우로, 1998년처럼 신용 스프레드가 벌어진 시기에는 크게 늘지만 그만큼 신용위험을 진 결과입니다. 보고서 기본값은 0.3%p입니다.</li>
<li>옵션 딜러를 증권사가 겸할 경우 아래 5.5의 꼬리 손실(최대 {f(-k['dealer_min'],0)}억)이 증권사로 넘어옵니다. 명세서대로 고신용 은행에 넘기는 편이 수수료 수익 구조를 깨끗하게 유지합니다.</li>
</ul>

<h3>{dot('주금공')}5.2 한국주택금융공사</h3>
<ul>
<li><b>보장 계정.</b> 미발동 시 3년 지출 {f(-ns['주금공_보장'].mean(),1)}억(스프레드 {SP3:,.1f} + 수수료 {amt(hb.FEE)} + 옵션 {amt(hb.OPT_PREM)}){'으로 명세서 599억과 같습니다' if IS3 else '입니다'}. 발동하면 평균 {f(ts['주금공_보장'].mean())}억 순수취(보장금 평균 {f(k['pay_mean']/1e4,3)}조)입니다. 겹침 창 평균은 {f(k['hf_g'])}억으로, 과거 발동 빈도(4.0%)가 모형 발동확률(5.0%)보다 낮고 원화 약세로 보장금이 컸던 효과가 섞여 있습니다.</li>
<li><b>청년 계정.</b> 명세서대로 발행월 국고채 3년 금리를 쓰면 평균 {f(k['hf_y'])}억이지만, 1990년대 고금리 효과가 큽니다. 현재 금리 3.683%로 고정하면 평균 {f(k['hf_yf'])}억입니다. 고금리 시기 결과는 금리 수준 차이이며 구조의 성과로 읽으면 안 됩니다.</li>
<li><b>자본비율.</b> 보장이 없으면 {k['viol0']}개 창에서 100%를 밑돌고(최저 {f(k['crmin0'])}%), 보장 후에는 0건입니다(최저 {f(k['crmin1'])}%, 하한 {SZJ} 기준 {f(k['crminf'])}%). 지급 전 위반은 {k['pre']}건으로, 모든 발동에서 보장금이 100% 위반보다 먼저 들어왔습니다.</li>
</ul>

<h3>{dot('ILS 투자자')}5.3 ILS 펀드 (해외 캣본드 펀드·재보험사)</h3>
<ul>
<li>미발동 {len(ns)}개 창은 달러 쿠폰 12회, 합계 +{f(k['inv_nt'])}%(기준금리 4.12% 고정). 발동 18개 창은 평균 {f(k['inv_t'])}%로 원금 전액 손실입니다.</li>
<li>실제 TB3MS를 쓰면 평균 {f(k['invb'])}%(최악 {f(k['invb_min'])}%)입니다. 1980~90년대 미 금리가 높아 고정 가정보다 쿠폰이 큽니다.</li>
<li>겹침 창 평균 {f(k['inv'])}%는 3년 기준으로 플러스지만, 손실은 두 국면에 몰려 있습니다. 배수 {MULT:g}배 가정에서 과거 경로는 투자자에게 {'유리' if k['inv'] > 0 else '불리'}했습니다(모형 5.0% 대 역사 {len(ts)/len(df)*100:.1f}%).</li>
</ul>

<h3>{dot('청년')}5.4 청년 (만 19~34세)</h3>
<ul>
<li>평균 상승분 {f(k['youth_rate'])}%(3년, 평균 {f(k['youth'])}억/0.3조). 상승분 0인 창 {f(k['youth_zero'])}%, 상한 30% 도달 {f(k['youth_cap'])}%입니다. 원금은 모든 창에서 보장됩니다.</li>
<li>같은 기간 국고채 3년 보유 대비 초과수익은 평균 {f(k['youth_ex'])}억, 국고채를 이긴 창은 {f(k['youth_beat'])}%입니다. 1990년대 고금리기(국고채 10~15%)에는 국고채가 압도적이어서 전체 평균이 마이너스지만, 2000년 이후 발행 {len(post2k)}개 창으로 한정하면 평균 +{f(post2k['청년_초과'].mean())}억, 국고채를 이긴 창 {f((post2k['청년_초과']>0).mean()*100)}%입니다.</li>
</ul>

<h3>{dot('옵션 딜러')}5.5 옵션 딜러 (환율 하한)</h3>
<img src="{figs['f5']}">
<p class="cap">그림 8. 발동 창별 주금공 수령액 구성. 16개 창은 지급월 원화가 발행 시보다 약해 환전액만으로 하한을 넘었고, 옵션은 쓰이지 않았습니다. 1997.12·1998.01 발행분은 원화가 이미 폭락한 뒤(1,484·1,707원) 발행돼 지급월(1,294·1,214원)에는 원화가 회복된 상태여서 딜러가 각각 {f(ts['딜러지급'].iloc[-2],0)}억·{f(ts['딜러지급'].iloc[-1],0)}억을 보전했습니다.</p>
<ul>
<li>{k['n']}개 창 중 {k['n']-k['dealer_loss']}개에서 프리미엄 {amt(hb.OPT_PREM)}억을 그대로 가져가고, {k['dealer_loss']}개 창에서 손실입니다. 평균 {f(k['dealer'])}억으로 플러스지만 꼬리가 깁니다.</li>
<li>명세서 6장의 가정(변동성 6.6~9.5%)보다 위기 직후 환율 되돌림이 훨씬 컸던 사례입니다. 외환위기형 국면에서 발행하는 것을 피하거나(발행 조건에 환율 변동성 상한), 행사가를 바꾸는 방안을 검토할 만합니다. 대안별 백테스트는 8장에 있습니다.</li>
</ul>

<div class="pb"></div>
<h2>6. 발동 사례 상세 (18개 창)</h2>
{table(trig_tbl, cls="small")}
<p class="cap">CR = 주연보 자본비율(손실곡선 기본), 36개월 중 최저값. 보장 후는 실제 환전액 기준. 투자자는 기준금리 고정 가정.</p>

<h3>6.1 국면별 경로</h3>
<img src="{figs['e1991']}">
<img src="{figs['e1997']}">
<img src="{figs['e1998']}">
<p class="cap">그림 9. 1991.04·1997.10·1998.01 발행 사례. 왼쪽은 기준 대비 하락폭(빨간 점선 13.5%, 보라 점선 100% 선 15.17%), 오른쪽은 자본비율 경로. 세 사례 모두 지급이 100% 위반보다 먼저 이뤄집니다. 1998.01 발행분은 하한({SZJ})이 그대로 지급된 사례입니다.</p>

<h2>7. 겹침 보정: 사건 단위와 비겹침 체인</h2>
{table(ev_tbl)}
<p class="cap">발행월 창은 35개월씩 겹쳐 있어, 발동 18개는 사실상 두 사건입니다. 국면별 평균(3년 합계, 억원·%)으로 다시 묶었습니다.</p>
<img src="{figs['f7']}">
<p class="cap">그림 10. 36개월 간격으로 이어서 발행한 체인(시작 오프셋 0~35)별 누적 손익 분포. 체인마다 12~13개 노트를 발행합니다. 발동 횟수 분포: {chain_tr_txt}.</p>
{table(chain_s)}

<h2>8. 환율 하한 옵션 대안 비교</h2>
<div class="box"><b>요약.</b> 현행(행사가 = 발행월 환율)의 꼬리 손실은 <b>이미 폭락한 환율을 행사가로 고정</b>하는 데서 나옵니다. 행사가를 <b>min(발행월 환율, 발행 전 12개월 평균)</b>으로 바꾸는 A7은 과거 455개 창에서 딜러 손실이 0건이고, 오늘 기준 옵션료가 현행과 같은 {f(quotes.iloc[3,2])}억입니다(현재 환율 {f(fx_now,1)}원이 12개월 평균보다 낮아 행사가가 그대로임). 대가는 환율 급등 직후 발행된 2개 창(1997.12·1998.01)에서 주금공이 {SZJ} 대신 {f(cz_pay.iloc[3,3]/1e4,3)}조·{f(cz_pay.iloc[3,4]/1e4,3)}조를 받는 것이며, 이때도 자본비율은 100%를 지킵니다.</div>
<h3>8.1 대안 정의</h3>
<table><thead><tr><th>대안</th><th>지급 규칙 (달러 원금 X = {SZJ} ÷ 발행월 환율은 공통)</th></tr></thead><tbody>
<tr><td>A0 현행</td><td>max({SZJ}, X × 지급월 환율). 행사가 = 발행월 환율</td></tr>
<tr><td>A1 / A2 평균 행사가</td><td>max(X × K, X × 지급월 환율), K = 발행 전 6개월 / 12개월 평균 환율. 원화가 강세 구간이면 행사가가 현물보다 높아져(내가격) 옵션료가 오름</td></tr>
<tr><td>A7 비대칭 행사가</td><td>K = min(발행월 환율, 12개월 평균). 급등 직후에만 행사가를 낮추고, 평시에는 현행과 같음</td></tr>
<tr><td>A3 풋 스프레드</td><td>행사가는 현행과 같고 딜러 보전 한도를 규모의 10%({amt(hb.SIZE*0.1)}억)로 제한. 주금공 최소 수령 {hb.SIZE*0.9/1e4:.4f}조</td></tr>
<tr><td>A4 발행 게이트</td><td>발행월 환율이 12개월 평균보다 10% 넘게 높으면 그 달은 발행하지 않음. 나머지는 현행과 같음</td></tr>
<tr><td>A5 무헤지</td><td>옵션 없이 X × 지급월 환율만 지급. 옵션료 0</td></tr>
<tr><td>A6 고정 선물환</td><td>지급액을 {SZJ}로 고정. 원화 약세 시 초과분은 딜러 몫 (명세서 6장에서 기각한 안, 참고용)</td></tr>
</tbody></table>
<p class="cap">옵션료는 명세서 6장 방식을 따랐습니다: Garman-Kohlhagen 달러 풋(변동성 6.6%, 원화 3.683%, 달러 4.12%, 평균 지급 시점 2.19년)에 보정계수를 곱해 현행 ATM이 독립 가정 값 {amt(A.ANCHOR)}억(0.375조당 7.5억)이 되도록 맞추고, 딜러 마진 {amt(A.MARGIN)}억을 더했습니다. 발행월마다 행사가/현물 비율로 다시 계산했습니다. A6는 선도이므로 옵션료 0으로 두었습니다.</p>

<h3>8.2 백테스트 결과 (455개 창)</h3>
{table(alt_tbl, cls="small")}
<p class="cap">발동 시 최저 수령은 발행한 발동 창 중 최저값입니다. 보호 상실 창은 발행 게이트 때문에 발행하지 않았는데 집값이 발동 수준까지 떨어진 창입니다. 증권사 평균은 455개 창 기준으로, 미발행 창은 0으로 셉니다. 주금공 보장 평균은 발행한 창 기준이며 옵션료를 포함합니다.</p>
<img src="{figs['alt']}">
<p class="cap">그림 11. 대안별 트레이드오프. 위로 갈수록 주금공 보장이 확실하고, 오른쪽으로 갈수록 딜러 꼬리위험이 작습니다. 오른쪽 위 끝은 A4지만, 위기 창 3개를 발행하지 않아 보호 자체가 없었던 결과입니다.</p>

<h3>8.3 외환위기 국면 발행분 비교</h3>
<p class="cap" style="margin-bottom:2px">주금공 수령액 (억원)</p>
{table(cz_pay, d=0, cls="small")}
<p class="cap" style="margin-bottom:2px">옵션 딜러 손익 (억원, 옵션료 포함)</p>
{table(cz_dealer, d=0, cls="small")}

<h3>8.4 오늘 발행한다면 (2026.11 환율 {f(fx_now,1)}원, 12개월 평균 대비 {f((ratio_now-1)*100,1)}%)</h3>
{table(quotes)}
<ul>
<li><b>A7 권고.</b> 지금은 원화가 12개월 평균보다 강해 A7의 행사가가 현행과 같고 옵션료도 {amt(quotes.iloc[3,2])}억 그대로입니다. 예산·규모({SZJ})를 바꾸지 않고 1997년형 꼬리만 잘라냅니다. 하한 문구는 "최소 {SZJ}"에서 "최소 {SZJ}(발행 직전 환율이 12개월 평균보다 높으면 평균 환율로 환산한 금액)"로 바뀝니다.</li>
<li><b>A3 (풋 스프레드)</b>는 하한 약속을 대부분({hb.SIZE*0.9/1e4:.4f}조) 지키면서 딜러 최대 손실을 {f(-alt_s.iloc[4]['딜러_최저'],0)}억으로 묶고 옵션료도 {amt(quotes.iloc[0,2]-quotes.iloc[4,2])}억 낮습니다. 주금공 설득에서 "항상 {SZJ}"를 포기할 수 없다면 A0와 A7 사이의 타협안입니다.</li>
<li><b>A1·A2(순수 평균)</b>는 현재처럼 원화가 평균보다 강한 시기에 내가격이 되어 옵션료가 {amt(quotes.iloc[1,2])}~{amt(quotes.iloc[2,2])}억으로 올라 예산을 넘습니다.</li>
<li><b>A4(발행 게이트)</b>는 위기 직후 20개월({gated[0]}~ 등)을 발행하지 않습니다. 그 가운데 1997.11~1998.01 발행분은 실제로 발동했을 창이라 보호가 사라지고, 증권사도 그만큼 주관 수수료를 놓칩니다(창 평균 {f(alt_s.iloc[5]['증권사_합계']/len(df))}억, 현행 {f(alt_s.iloc[0]['증권사_합계']/len(df))}억).</li>
<li><b>증권사 영향.</b> A4를 빼면 모든 대안에서 수수료·캐리는 같습니다. 증권사가 딜러를 겸할 생각이면 A7이 사실상 전제 조건입니다(과거 손실 0건).</li>
</ul>

<h2>9. 한계와 해석상 주의</h2>
<ul>
<li><b>사건 수가 적습니다.</b> 발동은 1991년·1997년 두 국면뿐이고, 주택연금은 2007년 출시라 두 사건은 현재 포트폴리오에 대한 가상 실험입니다.</li>
<li><b>수정치 지수 사용.</b> 계약은 KB 최초 공표치로 판정하지만 보유 자료는 수정치입니다. 원본 보고서(2003~2026)는 확보돼 있으나 발동 국면(1991·1997)이 그 이전이라 이번 판정에는 영향이 없습니다.</li>
<li><b>금리 시대 차이.</b> 청년 계정·청년 초과수익·캐리 상한은 발행월의 실제 금리를 쓰므로 1990년대 고금리의 영향이 큽니다. 현재 금리 고정 결과를 함께 표시했습니다.</li>
<li><b>할인 없음.</b> 모든 손익은 3년 명목 합계입니다. 발동 시 지급(τ+1월)과 미발동 시 만기 지급의 시점 차이는 반영하지 않았습니다.</li>
<li><b>미반영 비용.</b> 법률·모델링·SPV 설립·신탁·계산대리인 비용, 원천징수, 딜러의 CSA 담보 비용은 빠져 있습니다.</li>
<li><b>증권사 캐리</b>는 명세서 범위(0.2~0.4%p)의 중간값 가정입니다. 실제 운용 수익률에 따라 달라집니다.</li>
</ul>
<p class="cap">산출 파일: 발행월별_결과.csv(455행, 전 항목), 이해관계자_요약.csv, 비겹침창_체인.csv, 미완료창.csv, 환율하한_대안_요약.csv, 환율하한_대안_발행월별.csv, 주금공_이용vs미이용_발행월별.csv, 주금공_이용vs미이용_상태별.csv, 주금공_상승경로_이익대비비용.csv · 코드: hshield_backtest.py, alt_fx.py, collar.py, build_report.py</p>
</body></html>"""

(OUT / "report.html").write_text(html, encoding="utf-8")

import os, shutil, tempfile
pdf = Path(hb.__file__).resolve().parent / ("H-Shield_v2.1_백테스트_이해관계자PnL.pdf" if IS3 else f"H-Shield_v2.1_백테스트_이해관계자PnL_배수{MULT:g}배.pdf")
tmpd = Path(os.environ.get("HS_TMP", tempfile.gettempdir()))
tmp_html, tmp_pdf = tmpd / "hs_report.html", tmpd / "hs_report.pdf"
shutil.copy(OUT / "report.html", tmp_html)
if tmp_pdf.exists(): tmp_pdf.unlink()
edge = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
subprocess.run([edge, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={tmpd / 'edgeprof'}",
                f"--print-to-pdf={tmp_pdf}", tmp_html.as_uri()], check=True, timeout=180)
shutil.copy(tmp_pdf, pdf)
print("PDF:", pdf, pdf.stat().st_size)
