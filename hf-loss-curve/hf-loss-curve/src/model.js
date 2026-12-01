'use strict';
/**
 * 주택연금 손실·보증료 현가 모형
 *
 * 현재 유지 중인 주택연금 계약 집단에 대해
 *   L: 미래 손실의 현재가치 (계약 종료 시 대출잔액 - 주택가격 x 95% 의 기댓값)
 *   F: 미래 연보증료 수입의 현재가치
 * 를 계산하고, 주택연금 자본비율 CR = (기본재산 + F) / L 을 구한다. 단위: 조원.
 *
 * 입력 근거는 README.md 참고.
 */

const erf=(x)=>{const t=1/(1+0.3275911*Math.abs(x)); const y=1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*Math.exp(-x*x); return x>=0?y:-y;};
const Ncdf=(x)=>0.5*(1+erf(x/Math.SQRT2));
const gb=Math.log(4.8)/10;
const qG=(x,mult=1)=>Math.min(1, mult*0.025*Math.exp(gb*(x-80)));
const COH={"2007":515,"2008":695,"2009":1124,"2010":2016,"2011":2936,"2012":5013,"2013":5296,"2014":5039,"2015":6486,"2016":10309,"2017":10386,"2018":10237,"2019":10982,"2020":10172,"2021":10805,"2022":14580,"2023":14885,"2024":14670,"2025":13925};
const H0V={"2017":3.05,"2018":3.1,"2019":3.28,"2020":3.75,"2021":5.18,"2022":5.49,"2023":5,"2024":5,"2025":5};
const ageW={}; let sw=0; for(let a=55;a<=90;a++){ageW[a]=Math.exp(-0.5*((a-72)/6)**2); sw+=ageW[a];} for(const a in ageW) ageW[a]/=sw;
const lossPut=(K,Fw,sig,t)=>{ // E[max(0,K-0.95H)], H lognormal mean Fw
  const Fh=0.95*Fw; if(sig<=0||t<=0) return Math.max(0,K-Fh);
  const s=sig*Math.sqrt(t); const d1=(Math.log(Fh/K)+0.5*s*s)/s, d2=d1-s; return K*Ncdf(-d2)-Fh*Ncdf(-d1);};
function runV5(o){
  const P={d:0, gHist:0.03, gFut:0.02, accBase:0.0388, disc:0.04, sig:0.05, couple:0.5, spouseMult:0.7, spouseGap:3, mMult:1,
           tauHist:0.03, a:3.28, b:0.176, vmin:0.5, resp:'A', feeOld:0.005, feeNew:0.0075, initFee:0.065, ...o};
  const g=P.gFut*100, sd = ((1-P.d)*(1+P.gFut)-1)*100;
  const baseV=Math.max(P.vmin,P.a+P.b*g)/100, shockV=Math.max(P.vmin,P.a+P.b*sd)/100;
  const dip = {none:0, A:1, B:2, C:3, D:5}[P.resp];
  const tauAt=(t)=> (P.d>0 && t<=dip) ? shockV : baseV;
  let SB=0,SL=0,SF=0,SN=0;
  for (const y in COH){ const k=2025-y+0.5, H0=(H0V[y]||3.0);
    for(let a=55;a<=90;a++){
      const fee= y<2015? P.feeOld:P.feeNew, r=P.accBase+fee, pay=0.04*Math.exp(0.045*(a-72))*H0;
      let B=P.initFee*H0, S1=1,S2=1, x=a; const kk=Math.floor(k);
      for(let j=0;j<kk;j++){ B=B*(1+r)+pay*(1+r/2); S1*=1-qG(x,P.mMult); S2*=1-qG(x-P.spouseGap,P.spouseMult*P.mMult); x++; }
      B=B*(1+r*0.5)+pay*0.5;
      const Sc=((1-P.couple)*S1+P.couple*(1-(1-S1)*(1-S2)))*Math.pow(1-P.tauHist,k);
      const w=COH[y]*ageW[a]*Sc; if(w<=0) continue;
      const pBoth = P.couple*S1*S2/((1-P.couple)*S1+P.couple*(1-(1-S1)*(1-S2)));
      const Hnow=H0*Math.pow(1+P.gHist,k)*(1-P.d);
      let Bt=B, s1=1, s2=1, inf=1, L=0, F=0, age=a+kk, prevAlive=1, Hf=Hnow;
      for(let t=1; age<111; t++, age++){
        const vt=Math.pow(1+P.disc,-(t-0.5));
        F+=fee*Bt*inf*prevAlive*vt;
        const Bend=Bt*(1+r)+pay*(1+r/2);
        s1*=1-qG(age,P.mMult); s2*=1-qG(age-P.spouseGap,P.spouseMult*P.mMult);
        const alive=(1-pBoth)*s1+pBoth*(1-(1-s1)*(1-s2));
        Hf*=1+P.gFut;
        L+=inf*(prevAlive-alive)*lossPut(Bend,Hf,P.sig,t)*vt;
        inf*=1-tauAt(t); prevAlive=alive; Bt=Bend; if(alive<1e-6) break;
      }
      SB+=w*B; SL+=w*L; SF+=w*F; SN+=w;
    }}
  const bal=14.0894; const L=SL/SB*bal, F=SF/SB*bal; return {L,F,CR:(1.567+F)/L, ENW:1.567+F-L};
}

module.exports = { runV5, qG, lossPut, COH, H0V, ageW };
