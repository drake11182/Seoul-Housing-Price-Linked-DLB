import os
from paths import KB_CSV, out_path, fig_path, HERE
import numpy as np, csv, json
rows=list(csv.DictReader(open(KB_CSV)))
s=np.array([float(r["national"]) for r in rows]); m=np.array([int(r["month"]) for r in rows])
x=np.diff(np.log(s)); mm=m[1:]
DR=0.02; T=36; P=200_000; B=12
def run(hl):
    n=len(x); age=np.arange(n)[::-1]            # months before latest
    w=np.ones(n) if hl is None else 0.5**(age/hl)
    Y=x[2:];X=np.column_stack([np.ones_like(Y),x[1:-1],x[:-2]]);W=w[2:]
    b=np.linalg.solve(X.T@(X*W[:,None]),X.T@(W*Y)); p1,p2=b[1],b[2]; res=Y-X@b; rw=W
    starts=np.arange(len(res)-B); pw=rw[starts+B//2]; pw=pw/pw.sum()
    pre2000=pw[mm[2:][starts]<200001].sum()
    rng=np.random.default_rng(21)
    st=rng.choice(starts,size=(P,T//B),p=pw)
    eps=np.concatenate([res[a[:,None]+np.arange(B)] for a in st.T],axis=1)
    mu=np.log(1+DR)/12; cc=mu*(1-p1-p2); a1=np.full(P,x[-1]); a2=np.full(P,x[-2]); t=np.zeros(P); mn=np.zeros(P)
    for k in range(T):
        v=cc+p1*a1+p2*a2+eps[:,k]; t+=v; mn=np.minimum(mn,t); a2=a1; a1=v
    d=1-np.exp(mn)
    Pk={K:float((d>=K).mean()) for K in (0.12,0.14,0.16,0.18,0.20,0.22,0.25)}
    wsd=np.sqrt(np.average(res**2,weights=rw))*np.sqrt(12)
    return dict(p=(round(p1,3),round(p2,3)),pre2000=float(pre2000),sd3=float(t.std()),resid_ann=float(wsd),P=Pk,med=float(np.median(np.exp(t))-1))
designs={'A':[(0.16,0.8)],'C':[(0.16,0.8),(0.22,1.6)],'D':[(0.14,0.4),(0.16,0.4),(0.20,0.8)]}
out={}
for hl in (None,240,120,60):
    r=run(hl); out[str(hl)]=r
    cost={k:(sum(2.5*r['P'][K]/3*pay for K,pay in v), sum(max(2.5*r['P'][K]/3,0.02)*pay for K,pay in v)) for k,v in designs.items()}
    r['cost']=cost
    print('반감기',hl,'pre2000 비중',f"{r['pre2000']:.0%}",'phi',r['p'],'3y sd',f"{r['sd3']:.1%}",'median3y',f"{r['med']:.1%}")
    print('   P',' '.join(f"{int(k*100)}%:{v:.2%}" for k,v in r['P'].items()))
    print('   cost',{k:(round(a*1e4),round(b*1e4)) for k,(a,b) in cost.items()})
json.dump(out,open(out_path("weighted.json"), "w"),ensure_ascii=False,indent=1)
