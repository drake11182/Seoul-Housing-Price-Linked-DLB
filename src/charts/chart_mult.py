import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hf_model"))
from paths import KB_CSV, out_path, fig_path, HERE
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in ("NotoSansCJK-Regular.ttc","NotoSansCJK-Bold.ttc"):
    try: fm.fontManager.addfont(f"/usr/share/fonts/opentype/noto/{f}")  # 한글 글꼴 (없으면 시스템 글꼴 사용)
    except Exception: pass
plt.rcParams.update({"font.family":"Noto Sans CJK JP","axes.unicode_minus":False,"font.size":9.5,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.25})
el=np.linspace(0.3,6,300); m=(1+2*el)/el
fig,ax=plt.subplots(figsize=(7.4,2.9))
ax.plot(el,m,color="#1f4e79",lw=2,label="예시 식: 스프레드 = 1%p + 2 × 기대손실")
pts=[("Acorn Re 2026-1",0.78,2.56,(-20,-14)),("King Max Re 2023",0.81,6.2,(6,3)),("King Max Re II 2026-1",1.68,1.64,(-30,-13)),("Baltic PCC 2026-1",2.52,2.18,(30,16)),("유통 캣본드 평균 (2026년 3분기)",2.61,1.9,(30,-14))]
for n,x,y,o in pts:
    ax.scatter(x,y,color="#8c8c8c",s=22,zorder=3); ax.annotate(n,(x,y),xytext=o,textcoords="offset points",fontsize=7.5,color="#555",arrowprops=dict(arrowstyle="-",color="#aaa",lw=.5))
for n,x,c in (("클래스 B",1.18,"#b8860b"),("클래스 A",2.36,"#9e2a2a")):
    y=(1+2*x)/x; ax.scatter(x,y,color=c,s=55,zorder=4,marker="D"); ax.annotate(f"{n}\n{y:.2f}배",(x,y),xytext=(-8,22),textcoords="offset points",fontsize=8.5,color=c,fontweight="bold")
ax.set_xlabel("연 기대손실 (%)"); ax.set_ylabel("배수 (스프레드 ÷ 기대손실)"); ax.set_ylim(0,7); ax.set_xlim(0,6)
ax.legend(frameon=False,fontsize=8,loc="upper right"); fig.tight_layout(); fig.savefig(fig_path("mult.png"),dpi=200)
