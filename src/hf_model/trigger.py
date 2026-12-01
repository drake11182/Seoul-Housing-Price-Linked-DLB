import os
from paths import KB_CSV, out_path, fig_path, HERE
import numpy as np, csv, json
exec(open(os.path.join(HERE, "pricetable.py")).read().split('def ar_paths')[0])
def ar_full(drift, months, P, B=12, seed=5):
    rng=np.random.default_rng(seed); nb=-(-months//B)
    st=rng.integers(0,len(res)-B,size=(P,nb))
    eps=np.concatenate([res[a[:,None]+np.arange(B)] for a in st.T],axis=1)[:,:months]
    mu=np.log(1+drift)/12; cc=mu*(1-p1-p2); a1=np.full(P,mu); a2=a1.copy(); cum=np.zeros((P,months)); t=np.zeros(P)
    for k in range(months):
        v=cc+p1*a1+p2*a2+eps[:,k]; t+=v; cum[:,k]=t; a2=a1; a1=v
    return cum
RF=0.03623; M=2.5
cases={'3y':dict(T=3,N=20.0,A=0.12,Ks=[0.15,0.16,0.18],gap=False),
       '10y':dict(T=10,N=14.6,A=0.08,Ks=[0.15,0.20,0.23],gap=True)}
out={}
for name,c in cases.items():
    m=c['T']*12; tt=np.arange(1,m+1)/12
    for g in (0.01,0.025,0.045):
        cum=ar_full(g,m,P=100_000 if c['T']==3 else 60_000)
        I=np.exp(cum); d=1-I/((1.015)**tt if c['gap'] else 1)
        # historical raw paths (no drift adj) for check
        for K in c['Ks']:
            hit=(d>=K); ever=hit.any(1); first=np.where(ever,hit.argmax(1),m)
            P=ever.mean(); S=c['N']*(K-c['A'])
            life=np.minimum(first+1,m)/12  # years alive
            el=P/c['T']; spr=M*el; cost=spr*S  # 조/yr
            # at-maturity prob for comparison
            Pm=(d[:,-1]>=K).mean()
            out[f"{name}|{g}|{K}"]=dict(P=float(P),Pmat=float(Pm),S=S,el=el,spr=spr,cost=cost,youth=cost/RF,avg_hit_yr=float(np.mean(life[ever])) if ever.any() else None)
# historical windows (actual KB national), drift as-is
hist={}
for name,c in cases.items():
    m=c['T']*12; tt=np.arange(1,m+1)/12
    for K in c['Ks']:
        n=0;h=0
        for i in range(len(s)-m):
            path=s[i+1:i+m+1]/s[i]; d=1-path/((1.015)**tt if c['gap'] else 1)
            n+=1; h+= (d>=K).any()
        hist[f"{name}|{K}"]=(int(h),int(n))
json.dump(dict(out=out,hist={k:list(v) for k,v in hist.items()}),open(out_path("trigger.json"), "w"),indent=1)
for k,v in out.items(): print(k,f"P {v['P']:.1%} (만기기준 {v['Pmat']:.1%}) S {v['S']:.2f}조 spr {v['spr']*100:.2f}%p 쿠폰 {(RF+v['spr'])*100:.2f}% HF비용 {v['cost']*1e4:.0f}억/yr 청년 {v['youth']:.2f}조 평균발동 {v['avg_hit_yr']}")
print(hist)
