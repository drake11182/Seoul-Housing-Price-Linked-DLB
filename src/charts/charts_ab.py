import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hf_model"))
from paths import KB_CSV, out_path, fig_path, HERE
import json, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in ("NotoSansCJK-Regular.ttc","NotoSansCJK-Bold.ttc"):
    try: fm.fontManager.addfont(f"/usr/share/fonts/opentype/noto/{f}")  # 한글 글꼴 (없으면 시스템 글꼴 사용)
    except Exception: pass
plt.rcParams.update({"font.family":"Noto Sans CJK JP","axes.unicode_minus":False,"font.size":9.5,
  "axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":0.25,"grid.linewidth":0.6})
C1,C2,C3,CG="#1f4e79","#c0504d","#7f9f3f","#8c8c8c"
rows=list(csv.DictReader(open(KB_CSV))); s=np.array([float(r["national"]) for r in rows]); m=[int(r["month"]) for r in rows]
T=36; xs=[];dd=[]
for i in range(len(s)-T):
    seg=s[i+1:i+T+1]/s[i]; xs.append(m[i]//100+(m[i]%100-1)/12); dd.append((1-seg.min())*100)
# also partial windows for recent starts
for i in range(len(s)-T,len(s)-1):
    seg=s[i+1:]/s[i]; xs.append(m[i]//100+(m[i]%100-1)/12); dd.append((1-seg.min())*100)
xs=np.array(xs); dd=np.array(dd); full=len(s)-T
fig,ax=plt.subplots(figsize=(7.4,2.9))
ax.fill_between(xs[:full],0,dd[:full],color=C1,alpha=.25,lw=0); ax.plot(xs[:full],dd[:full],color=C1,lw=1.2,label="해당 월에 발행했다면 3년 안의 최대 하락률")
ax.plot(xs[full-1:],dd[full-1:],color=C1,lw=1.2,ls=":",label="최근 발행분 (3년이 아직 안 지남)")
ax.axhline(12,color=C2,lw=1.3); ax.text(1986.3,12.4,"트리거 12%",color=C2,fontsize=8.5)
ax.axhline(14.46,color=C3,lw=1,ls="--"); ax.text(2000.5,14.9,"0.4조 지급 시 법정 30배 방어선 14.5%",color=C3,fontsize=8)
for yr,lab,yy in ((1991.2,"1991~93\n최대 16.3%",16.6),(1997.7,"1997~98 외환위기\n최대 15.1%",15.3),(2022.4,"2022~25\n최대 11.4% (미발동)",11.6)):
    ax.annotate(lab,(yr,yy),xytext=(yr+(2.2 if yr<2000 else -9.5),yy+1.2),fontsize=7.8,arrowprops=dict(arrowstyle="-",color="#555",lw=.6))
ax.set_ylim(0,19.5); ax.set_xlim(1986,2027); ax.set_ylabel("3년 내 최대 하락률 (%)")
ax.legend(frameon=False,fontsize=7.8,loc="upper right"); fig.tight_layout(); fig.savefig(fig_path("ab_hist.png"),dpi=200)

# 2) shortfall chart
thr=json.load(open(out_path("threshold.json")))['rows']
dec=np.array([r['하락'] for r in thr]); hp=np.array([r['주택연금'] for r in thr])
H=np.interp(11.74,dec,hp); xg=np.linspace(0,20,401); loss=np.interp(xg,dec,hp)
sf0=np.maximum(loss-H,0); sf4=np.maximum(loss-H-np.where(xg>=12,0.4,0),0)
fig,ax=plt.subplots(figsize=(7.4,2.7))
ax.plot(xg,sf0,color=C2,lw=1.8,label="보장 없음")
ax.plot(xg,sf4,color=C1,lw=1.8,label="보장 0.4조 (12%에서 지급)")
ax.fill_between(xg,sf4,sf0,color=C1,alpha=.12,lw=0)
for d in (15.1,16.3):
    a=np.interp(d,xg,sf0); b=np.interp(d,xg,sf4); ax.plot([d,d],[b,a],color="#555",lw=.7,ls=":")
    ax.text(d-.12,a+.05,f"{d}% 하락: 부족 {a:.2f}조 → {b:.2f}조",fontsize=7.8,ha="right",va="bottom",bbox=dict(fc="white",ec="none",pad=.5))
ax.set_xlabel("3년 내 전국 아파트 최대 하락률 (%)"); ax.set_ylabel("법정 30배 대비 부족분 (조원)")
ax.set_xlim(8,20); ax.set_ylim(-.02,1.35); ax.legend(frameon=False,fontsize=8,loc="upper left"); fig.tight_layout(); fig.savefig(fig_path("ab_short.png"),dpi=200)
print('short',{d:(round(float(np.interp(d,xg,sf0)),3),round(float(np.interp(d,xg,sf4)),3)) for d in (12,13,14,14.46,15.1,16,16.3,18,20)})

# 3) youth payoff
r=np.linspace(-20,40,601); pay=np.clip(1.3*r,0,30); dep=(1.03623**3-1)*100
fig,ax=plt.subplots(figsize=(7.4,2.6))
ax.plot(r,pay,color=C1,lw=2,label="청년 노트 (상승분 × 1.3배, 상한 30%)")
ax.axhline(dep,color=C2,lw=1.3,ls="--",label=f"3년 원금보장 예금 (연 3.6%, 3년 {dep:.1f}%)")
be=dep/1.3; ax.axvline(be,color="#555",lw=.7,ls=":"); ax.text(be+.5,23,f"손익분기: 3년 +{be:.1f}%\n(연 약 {((1+be/100)**(1/3)-1)*100:.1f}%)",fontsize=7.8)
ax.axhline(0,color="#333",lw=.6)
ax.set_xlabel("3년간 KB 전국 아파트 지수 변화율 (%)"); ax.set_ylabel("3년 수익률 (%)"); ax.set_ylim(-3,33)
ax.legend(frameon=False,fontsize=8,loc="upper left"); fig.tight_layout(); fig.savefig(fig_path("ab_youth.png"),dpi=200)
print('dep',dep,'be',be)
