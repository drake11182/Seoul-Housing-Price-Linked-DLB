'use strict';
/**
 * 트리거 시차 시뮬레이션 (월별 KB 지수 경로)
 *
 * 제안서 집값 모형과 같은 AR(2) 월간 로그변화율 모형으로 경로를 만들고,
 * 트리거 확인기간(1개월/2개월)과 지급 시차가 법정 30배(경제적 손실 기준) 위반에 미치는 영향을 계산한다.
 *   - 한 번이라도 위반: 3년 중 어느 달이든 (미지급 상태에서 하락률 >= 위반선) 또는 (지급 후 하락률 >= 방어선)
 *   - 결산 시점 위반: 발행 후 12·24·36개월 차 월말에 위와 같은 조건
 *   - 위반 시 미지급 개월: 위반이 생긴 경로에서 보장금 도착 전 위반 상태였던 개월 수 평균
 * 잔차는 정규분포(제안서는 12개월 블록 부트스트랩)라서 SIGMA_MULT로 발동확률을 제안서 값에 맞춘다.
 *
 * 실행: node src/trigger_timing_sim.js  ->  콘솔 출력 + output/trigger_timing.csv
 */
const fs = require('fs');
const path = require('path');

const CONFIG = {
  N: 150000,
  MONTHS: 40,
  SEED: 20261201,
  TREND: 0.02,
  MODELS: {
    // 제안서 산출방법 2장 계수. SIGMA_MULT: 12% 트리거·2개월 확인 발동확률을 6.96% / 11.0%에 맞춘 보정값
    기본: { phi1: 0.927, phi2: -0.129, sigma: 0.0042, SIGMA_MULT: 0.97 },
    보수: { phi1: 0.842, phi2: -0.117, sigma: 0.0066, SIGMA_MULT: 0.92 },
  },
  PAY_LAG_MONTHS: 0.5,
  DESIGNS: [
    { name: '보장·출연 없음', line: 0.103, defense: null, trig: null, k: 0 },
    { name: '출연 0.23조만', line: 0.121, defense: null, trig: null, k: 0 },
    { name: '출연 + T2 11.5% 2개월 확인', line: 0.121, defense: 0.151, trig: 0.115, k: 2 },
    { name: '출연 + T2 11.5% 1개월 확인', line: 0.121, defense: 0.151, trig: 0.115, k: 1 },
    { name: '출연 + T2 11.0% 2개월 확인', line: 0.121, defense: 0.151, trig: 0.110, k: 2 },
    { name: '출연 + T2 11.0% 1개월 확인', line: 0.121, defense: 0.151, trig: 0.110, k: 1 },
    { name: '출연 + T2 10.5% 1개월 확인', line: 0.121, defense: 0.151, trig: 0.105, k: 1 },
  ],
};

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function simulate({ N, MONTHS, SEED, TREND }, m) {
  const rand = mulberry32(SEED);
  const randn = () => { let u = 0, v = 0; while (u === 0) u = rand(); while (v === 0) v = rand(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
  const mu = Math.log(1 + TREND) / 12;
  const c = mu * (1 - m.phi1 - m.phi2);
  const sig = m.sigma * m.SIGMA_MULT;
  const dd = new Float64Array(N * MONTHS);
  for (let n = 0; n < N; n++) {
    let x1 = mu, x2 = mu, cum = 0;
    for (let t = 0; t < MONTHS; t++) {
      const x = c + m.phi1 * x1 + m.phi2 * x2 + sig * randn();
      cum += x; dd[n * MONTHS + t] = 1 - Math.exp(cum); x2 = x1; x1 = x;
    }
  }
  return dd;
}

function triggerProb(dd, { N, MONTHS }, trig, k, horizon = 36) {
  let cnt = 0;
  for (let n = 0; n < N; n++) {
    let run = 0;
    for (let t = 0; t < horizon + (k - 1); t++) {
      if (dd[n * MONTHS + t] >= trig) { run++; if (run >= k && t - (k - 1) < horizon) { cnt++; break; } } else run = 0;
    }
  }
  return cnt / N;
}

function evaluate(dd, cfg, d) {
  const { N, MONTHS, PAY_LAG_MONTHS } = cfg;
  let ever = 0, yearEnd = 0, unpaidSum = 0, fired = 0;
  for (let n = 0; n < N; n++) {
    let run = 0, tau = null, br = false, ye = false, unpaid = 0;
    for (let t = 1; t <= 36; t++) {
      const x = dd[n * MONTHS + t - 1];
      if (d.trig !== null && tau === null) { if (x >= d.trig) { run++; if (run >= d.k) tau = t; } else run = 0; }
      const paid = tau !== null && tau + PAY_LAG_MONTHS <= t;
      const breach = paid ? x >= d.defense : x >= d.line;
      if (breach) { br = true; if (!paid) unpaid++; }
      if ((t === 12 || t === 24 || t === 36) && breach) ye = true;
    }
    if (tau !== null) fired++;
    if (br) { ever++; unpaidSum += unpaid; }
    if (ye) yearEnd++;
  }
  return { fired: fired / N, ever: ever / N, yearEnd: yearEnd / N, unpaidMonths: ever ? unpaidSum / ever : 0 };
}

if (require.main === module) {
  const out = [];
  for (const [name, m] of Object.entries(CONFIG.MODELS)) {
    const dd = simulate(CONFIG, m);
    console.log('[' + name + ' 모형] 검증: 12% 트리거 2개월 확인 발동확률 = ' + (triggerProb(dd, CONFIG, 0.12, 2) * 100).toFixed(2) + '%');
    for (const d of CONFIG.DESIGNS) {
      const r = evaluate(dd, CONFIG, d);
      out.push({ model: name, design: d.name, ...r });
      console.log('  ' + d.name + ' | 발동 ' + (r.fired * 100).toFixed(1) + '% | 한 번이라도 위반 ' + (r.ever * 100).toFixed(2) + '% | 결산 시점 위반 ' + (r.yearEnd * 100).toFixed(2) + '% | 위반 시 미지급 ' + r.unpaidMonths.toFixed(1) + '개월');
    }
  }
  const outDir = path.join(__dirname, '..', 'output');
  fs.mkdirSync(outDir, { recursive: true });
  const csv = '\ufeffmodel,design,fired_pct,ever_breach_pct,yearend_breach_pct,unpaid_months\n' +
    out.map((r) => [r.model, r.design, (r.fired * 100).toFixed(2), (r.ever * 100).toFixed(2), (r.yearEnd * 100).toFixed(2), r.unpaidMonths.toFixed(2)].join(',')).join('\n') + '\n';
  fs.writeFileSync(path.join(outDir, 'trigger_timing.csv'), csv);
  console.log('저장: output/trigger_timing.csv');
}

module.exports = { CONFIG, simulate, triggerProb, evaluate };
