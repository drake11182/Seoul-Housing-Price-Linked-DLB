import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hf_model"))
from paths import KB_CSV, out_path, fig_path
import assumptions as A
import json, csv, numpy as np
from style import plt, C1, C2, C3

ab = json.load(open(out_path("ab.json"), encoding="utf-8")); base = ab["base"]
L0, LP = base["line0"] * 100, base["line_full"] * 100
TRIG, T1 = A.TRIGGER * 100, A.T1_TRIGGER * 100

# 1) 과거 발행 구간별 3년 최대 하락률 (그림 2)
rows = list(csv.DictReader(open(KB_CSV, encoding="utf-8"))); s = np.array([float(r["national"]) for r in rows]); m = [int(r["month"]) for r in rows]
T = 36; xs = []; dd = []
for i in range(len(s) - T):
    seg = s[i + 1:i + T + 1] / s[i]; xs.append(m[i] // 100 + (m[i] % 100 - 1) / 12); dd.append((1 - seg.min()) * 100)
for i in range(len(s) - T, len(s) - 1):   # 최근 발행분(3년 미경과)
    seg = s[i + 1:] / s[i]; xs.append(m[i] // 100 + (m[i] % 100 - 1) / 12); dd.append((1 - seg.min()) * 100)
xs = np.array(xs); dd = np.array(dd); full = len(s) - T
fig, ax = plt.subplots(figsize=(7.4, 2.9))
ax.fill_between(xs[:full], 0, dd[:full], color=C1, alpha=.25, lw=0); ax.plot(xs[:full], dd[:full], color=C1, lw=1.2, label="해당 월에 발행했다면 3년 안의 최대 하락률")
ax.plot(xs[full - 1:], dd[full - 1:], color=C1, lw=1.2, ls=":", label="최근 발행분 (3년이 아직 안 지남)")
ax.axhline(TRIG, color=C2, lw=1.3); ax.text(1986.3, TRIG + .4, f"T2 트리거 {TRIG:.0f}%", color=C2, fontsize=8.5)
ax.axhline(T1, color="#7a4fa0", lw=1.1); ax.text(1986.3, T1 - 1.1, f"T1 트리거 {T1:.1f}%", color="#7a4fa0", fontsize=8.5)
ax.axhline(L0, color="#b8860b", lw=1, ls="--"); ax.text(2000.5, L0 + .3, f"30배 위반선 {L0:.1f}% (보장 없음, 경제적 손실 기준)", color="#b8860b", fontsize=8)
ax.axhline(LP, color=C3, lw=1, ls="--"); ax.text(2000.5, LP + .4, f"T1+T2 0.64조 수령 시 방어선 {LP:.1f}%", color=C3, fontsize=8)
for yr, lab, yy in ((1991.2, "1991~93\n최대 16.3%", 16.6), (1997.7, "1997~98 외환위기\n최대 15.1%", 15.3), (2022.4, "2022~25\n최대 11.4% (T1만 발동)", 11.6)):
    ax.annotate(lab, (yr, yy), xytext=(yr + 2.2, yy + 1.6) if yr < 2000 else (yr - 13.5, 13.0), fontsize=7.8, arrowprops=dict(arrowstyle="-", color="#555", lw=.6))
ax.set_xlim(1986, 2027); ax.set_ylabel("3년 내 최대 하락률 (%)")
ax.set_ylim(0, 21); ax.legend(frameon=False, fontsize=7.8, loc="upper right"); fig.tight_layout(); fig.savefig(fig_path("ab_hist.png"), dpi=200)

# 2) 법정 부족분 (그림 3)
from loss_curve import curve
dec, hp = curve(); dec = dec * 100
H = A.buffer(); xg = np.linspace(0, 20, 401); loss = np.interp(xg, dec, hp)
sf0 = np.maximum(loss - H, 0)
paid = np.where(xg >= T1, A.T1_PAY, 0) + np.where(xg >= TRIG, A.PAYOUT, 0)
sf4 = np.maximum(loss - H - paid, 0)
fig, ax = plt.subplots(figsize=(7.4, 2.7))
ax.plot(xg, sf0, color=C2, lw=1.8, label="보장 없음")
ax.plot(xg, sf4, color=C1, lw=1.8, label=f"v3: T1 {A.T1_PAY:.2f}조({T1:.1f}%) + T2 {A.PAYOUT:.2f}조({TRIG:.0f}%)")
ax.fill_between(xg, sf4, sf0, color=C1, alpha=.12, lw=0)
for xv, lab in ((T1, "T1"), (TRIG, "T2")):
    ax.axvline(xv, color="#999", lw=.6, ls=":"); ax.text(xv + .08, 1.52, lab, fontsize=7.5, color="#555")
for d in (15.1, 16.3):
    a = np.interp(d, xg, sf0); b = np.interp(d, xg, sf4); ax.plot([d, d], [b, a], color="#555", lw=.7, ls=":")
    ax.text(d - .12, a + .05, f"{d}% 하락: 부족 {a:.2f}조 → {b:.2f}조", fontsize=7.8, ha="right", va="bottom", bbox=dict(fc="white", ec="none", pad=.5))
ax.set_xlabel("3년 내 전국 아파트 최대 하락률 (%)"); ax.set_ylabel("법정 30배 대비 부족분 (조원)")
ax.set_xlim(6, 20); ax.set_ylim(-.02, 1.65); ax.legend(frameon=False, fontsize=8, loc="upper left"); fig.tight_layout(); fig.savefig(fig_path("ab_short.png"), dpi=200)
print('short', {d: (round(float(np.interp(d, xg, sf0)), 3), round(float(np.interp(d, xg, sf4)), 3)) for d in (11.4, 12, 13, 14, LP, 15.1, 16, 16.3, 18, 20)})

# 3) 청년 노트 수익 (그림 4)
CAPP = A.YOUTH_CAP * 100
r = np.linspace(-20, 40, 601); pay = np.clip(A.YOUTH_K * r, 0, CAPP); dep = ((1 + A.DEPOSIT_RATE) ** 3 - 1) * 100
fig, ax = plt.subplots(figsize=(7.4, 2.6))
ax.plot(r, pay, color=C1, lw=2, label=f"청년 노트 (상승분 × {A.YOUTH_K}배, 상한 {CAPP:.0f}%)")
ax.axhline(dep, color=C2, lw=1.3, ls="--", label=f"3년 원금보장 예금 (연 {A.DEPOSIT_RATE*100:.1f}%, 3년 {dep:.1f}%)")
be = dep / A.YOUTH_K; ax.axvline(be, color="#555", lw=.7, ls=":"); ax.text(be + .6, 3, f"손익분기: 3년 +{be:.1f}%\n(연 약 {((1+be/100)**(1/3)-1)*100:.1f}%)", fontsize=7.8)
ax.axhline(0, color="#333", lw=.6)
ax.set_xlabel("3년간 KB 전국 아파트 지수 변화율 (%)"); ax.set_ylabel("3년 수익률 (%)"); ax.set_ylim(-3, 25)
ax.legend(frameon=False, fontsize=8, loc="upper left"); fig.tight_layout(); fig.savefig(fig_path("ab_youth.png"), dpi=200)
print('dep', dep, 'be', be)
