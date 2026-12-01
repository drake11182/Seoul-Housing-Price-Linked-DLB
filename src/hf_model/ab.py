import os
from paths import KB_CSV, out_path, fig_path, HERE
import numpy as np, csv, json
rows=list(csv.DictReader(open(KB_CSV)))
s=np.array([float(r["national"]) for r in rows]); m=np.array([int(r["month"]) for r in rows])
x=np.diff(np.log(s)); mm=m[1:]
DR=0.02; T=36; P=300_000; B=12; R0=0.03
thr=json.load(open(out_path("threshold.json")))['rows']
dec=np.array([r['하락'] for r in thr])/100; hp=np.array([r['주택연금'] for r in thr])
H=np.interp(0.1174,dec,hp)
def defense(pay): return float(np.interp(H+pay,hp,dec))
def paths(hl,seed=7):
    n=len(x); age=np.arange(n)[::-1]
    w=np.ones(n) if hl is None else 0.5**(age/hl)
    Y=x[2:];X=np.column_stack([np.ones_like(Y),x[1:-1],x[:-2]]);W=w[2:]
    b=np.linalg.solve(X.T@(X*W[:,None]),X.T@(W*Y)); p1,p2=b[1],b[2]; res=Y-X@b
    starts=np.arange(len(res)-B); pw=W[starts+B//2]; pw=pw/pw.sum()
    rng=np.random.default_rng(seed); st=rng.choice(starts,size=(P,T//B),p=pw)
    eps=np.concatenate([res[a[:,None]+np.arange(B)] for a in st.T],axis=1)
    mu=np.log(1+DR)/12; cc=mu*(1-p1-p2); a1=np.full(P,x[-1]); a2=np.full(P,x[-2]); t=np.zeros(P)
    L=np.zeros((P,T))
    for k in range(T):
        v=cc+p1*a1+p2*a2+eps[:,k]; t+=v; L[:,k]=t; a2=a1; a1=v
    return np.exp(L)
out={}
for name,hl in (('w',120),('u',None)):
    lv=paths(hl); dd=1-lv
    hit=(dd>=0.12)
    conf=hit[:,1:]&hit[:,:-1]
    trig=conf.any(1); tm=np.where(trig,conf.argmax(1)+2,99)  # month index (1-based) of confirmation
    p=trig.mean(); mt=tm[trig].mean()
    q=np.where(trig,np.ceil(tm/3),12)   # quarters of coupon
    expo=np.where(trig,tm/12,3.0).mean()
    byyr=[float(((tm>12*(i))&(tm<=12*(i+1))).mean()) for i in range(3)]
    mdd=dd.max(1)
    final=lv[:,-1]-1
    up=np.clip(1.3*final,0,0.30)
    res={'p':p,'mt':mt/12,'expo':expo,'byyr':byyr,'EL_yr_A':p*1.0/expo,'EL_yr_B':p*0.5/expo,
         'Pmdd':{k:float((mdd>=k/100).mean()) for k in (8,10,11.74,12,14,16,20,25)},
         'fin_q':[float(np.quantile(final,a)) for a in (.05,.25,.5,.75,.95)],
         'youth_up':float(up.mean()),'youth_up_pos':float((final>0).mean()),'youth_cap':float((1.3*final>=0.30).mean())}
    # class returns
    for cl,L in (('A',1.0),('B',0.5)):
        el=p*L/expo
        for mult in (2.5,3.45):
            sp=mult*el; c=R0+sp
            tot=q*c/4 - trig*L
            # IRR-ish annualised: approx by total/years
            res[f'{cl}_{mult}']={'spread':sp,'coupon':c,'notrig':3*c,'trig_mean':float(tot[trig].mean()),
               'E_tot':float(tot.mean()),'E_ann_excess':float(tot.mean()/expo - R0),'sd':float(tot.std()),
               'p_loss':float((tot<0).mean()),'worst':float(tot.min())}
    # breach probability by payout
    res['breach']={str(pay):(defense(pay),float((mdd>=defense(pay)).mean())) for pay in (0,0.2,0.25,0.3,0.4,0.5,0.55)}
    out[name]=res
# historical windows
lvl=s; hist=[]
for i in range(len(lvl)-T):
    w=lvl[i+1:i+T+1]/lvl[i]; d=1-w; h=d>=0.12; c=h[1:]&h[:-1]
    hist.append((int(m[i]),bool(c.any()),float(d.max()), int(c.argmax()+2) if c.any() else None))
trigs=[h for h in hist if h[1]]
out['hist']={'n':len(hist),'ntrig':len(trigs),'starts':[h[0] for h in trigs],'maxdd_top':sorted(hist,key=lambda z:-z[2])[:5]}
# peak-to-trough episodes
pk=np.maximum.accumulate(s); ddh=1-s/pk
out['hist']['maxdd_all']=float(ddh.max()); out['hist']['maxdd_month']=int(m[ddh.argmax()])
json.dump(out,open(out_path("ab.json"), "w"),ensure_ascii=False,indent=1,default=float)
for k in ('w','u'):
    r=out[k]; print(k,'p',round(r['p'],4),'mt',round(r['mt'],2),'expo',round(r['expo'],3),'byyr',[round(v,4) for v in r['byyr']],'ELA',round(r['EL_yr_A'],4))
    print('  Pmdd',{a:round(b,4) for a,b in r['Pmdd'].items()}); print('  fin_q',[round(v,3) for v in r['fin_q']],'youth',round(r['youth_up'],4),round(r['youth_up_pos'],3),round(r['youth_cap'],3))
    for c in ('A_2.5','A_3.45','B_2.5','B_3.45'):
        print('  ',c,{a:round(b,4) for a,b in r[c].items()})
    print('  breach',{a:(round(b[0],4),round(b[1],4)) for a,b in r['breach'].items()})
print(out['hist']['ntrig'],out['hist']['n'],out['hist']['starts'][:60]); print(out['hist']['maxdd_top'],out['hist']['maxdd_all'],out['hist']['maxdd_month'])
