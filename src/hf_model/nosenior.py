import os
from paths import KB_CSV, out_path, fig_path, HERE
import numpy as np, json, sys
sys.argv=['x']
exec(open(os.path.join(HERE, "pricetable.py")).read().split('out = {}')[0])   # reuse ar_paths, boot, s
TREND=0.015
def dist(lr,T,gap):
    I=np.exp(lr)
    return np.maximum(0,1-I/(1+TREND)**T) if gap else np.maximum(0,1-I)
DES={8:[(0.08,0.15),(0.15,0.35)],12:[(0.12,0.20),(0.20,0.35)]}
ALT={8:[(0.08,0.15),(0.15,0.25)],12:[(0.12,0.18),(0.18,0.25)]}
CFG={3:dict(N=20.0,gap=False),10:dict(N=14.6,gap=True)}
out={}
for T,c in CFG.items():
    m=T*12
    for g in (0.01,0.025,0.045):
        ar=ar_paths(g,m,P=200_000 if T==3 else 100_000,seed=3 if T==3 else 9)
        sims={'ar':ar}
        if g==0.025: sims['bt']=boot(g,T)
        for meth,lr in sims.items():
            d=dist(lr,T,c['gap'])
            for name,des in (('main',DES),('alt',ALT)):
                for A,trs in des.items():
                    rows=[]; cost=0
                    for a,b in trs:
                        L=np.clip((d-a)/(b-a),0,1); el=L.mean()/T; prin=c['N']*(b-a)
                        rows.append(dict(rng=f"{int(a*100)}~{int(b*100)}%",P=float((d>a).mean()),EL=float(el),prin=prin,spr=2.5*el,cost=2.5*el*prin))
                        cost+=2.5*el*prin
                    top=trs[-1][1]
                    ret=float(np.minimum(d,A/100).mean()*c['N']/T); tail=float((d>top).mean())
                    out[f"{T}|{g}|{meth}|{name}|{A}"]=dict(rows=rows,cost=cost,ret_el=ret,P_top=tail,P_A=float((d>A/100).mean()))
# historical stress: worst windows
k3=36; d3=np.maximum(0,1-s[k3:]/s[:-k3]); k10=120; d10=np.maximum(0,1-s[k10:]/s[:-k10]/1.015**10)
print('worst 3y decline',d3.max(),'worst 10y gap',d10.max())
json.dump(out,open(out_path("nosenior.json"), "w"),ensure_ascii=False,indent=1)
for k,v in out.items():
    if '|alt|' in k and '0.025|ar' not in k: continue
    print(k, f"cost {v['cost']*1e4:.0f}억/yr  P_A {v['P_A']:.1%}  P>top {v['P_top']:.2%}  HF자기부담EL {v['ret_el']*1e4:.0f}억/yr")
    for r in v['rows']: print('   ',r['rng'],f"P {r['P']:.1%} EL {r['EL']:.3%} spr {r['spr']*1e4:.0f}bp prin {r['prin']:.2f}조 cost {r['cost']*1e4:.0f}억")
