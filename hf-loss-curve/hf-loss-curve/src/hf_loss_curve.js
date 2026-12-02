'use strict';
/**
 * HF 기준 손실곡선 (장기 상승률 역산 방식)
 *
 * 1) 장기 주택가격 상승률 g를 바꿔 자본비율 (B + F) / L 이 HF 공시값(182%)이 되는 g를 찾는다.
 * 2) 그 g에서 "지금 집값이 d% 하락"하는 충격을 주고 L, F를 다시 계산해 하락폭별 추가 손실 곡선을 만든다.
 * 3) 법정 30배(경제적 손실 기준) 위반선과 자본비율 100% 선을 구한다.
 *
 * 실행: node src/hf_loss_curve.js  →  콘솔 출력 + output/hf_loss_curve.csv
 */
const fs = require('fs');
const path = require('path');
const { runV5 } = require('./model');

// ---- 설정 ----
const CONFIG = {
  B: 1.567,          // 주연보 기본재산 (조원, 2025년 말 공시)
  BAL: 14.0894,      // 연금지급잔액 (조원, 2025년 말 공시)
  TARGET_CR: 1.82,   // HF 주택연금 자본비율 182% (2025년 말)
  RESP: 'B',         // 하락기 해지 감소 지속기간: none / A(1년) / B(2년) / C(3년)
  G_RANGE: [0.02, 0.035],
  DROPS: [0, 2, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15, 15.1, 16, 16.3, 17, 18, 19, 20, 20.4, 22, 24],
};

function calibrateGrowth({ TARGET_CR, G_RANGE }) {
  let [lo, hi] = G_RANGE;
  for (let i = 0; i < 25; i++) {
    const m = (lo + hi) / 2;
    if (runV5({ gFut: m }).CR < TARGET_CR) lo = m; else hi = m;
  }
  return (lo + hi) / 2;
}

function buildCurve(cfg) {
  const G = calibrateGrowth(cfg);
  const base = runV5({ gFut: G });
  const H30 = cfg.B - cfg.BAL / 30; // 법정 30배까지 여유
  const rows = cfg.DROPS.map((x) => {
    const r = x === 0 ? base : runV5({ gFut: G, d: x / 100, resp: cfg.RESP });
    const dL = r.L - base.L;
    const dF = r.F - base.F;
    return { drop: x, dL, dF, ENW: cfg.B + r.F - r.L, CR: r.CR, short30: Math.max(0, dL - H30) };
  });
  const cross = (f, target) => {
    for (let i = 0; i < rows.length - 1; i++) {
      const a = rows[i], b = rows[i + 1], ya = f(a), yb = f(b);
      if ((ya - target) * (yb - target) <= 0 && ya !== yb) return a.drop + ((target - ya) / (yb - ya)) * (b.drop - a.drop);
    }
    return NaN;
  };
  return { G, base, H30, rows, line30: cross((r) => r.dL, H30), line100: cross((r) => r.CR, 1.0) };
}

if (require.main === module) {
  const res = buildCurve(CONFIG);
  console.log('역산한 장기 상승률 g = ' + (res.G * 100).toFixed(2) + '% | L = ' + res.base.L.toFixed(3) + '조 | F = ' + res.base.F.toFixed(3) + '조 | 자본비율 = ' + (res.base.CR * 100).toFixed(1) + '%');
  console.log('하락폭 | 추가손실 dL | 보증료 증가 dF | ENW | 자본비율 | 30배 부족분');
  for (const r of res.rows) console.log([r.drop + '%', r.dL.toFixed(3), r.dF.toFixed(3), r.ENW.toFixed(3), (r.CR * 100).toFixed(1) + '%', r.short30.toFixed(3)].join(' | '));
  console.log('법정 30배 위반선(경제적 손실 기준): ' + res.line30.toFixed(2) + '% (여유 ' + res.H30.toFixed(3) + '조)');
  console.log('자본비율 100% 선: ' + res.line100.toFixed(2) + '%');
  const outDir = path.join(__dirname, '..', 'output');
  fs.mkdirSync(outDir, { recursive: true });
  const csv = '\ufeffdrop_pct,dL_jo,dF_jo,ENW_jo,CR_pct,shortfall30_jo\n' +
    res.rows.map((r) => [r.drop, r.dL.toFixed(4), r.dF.toFixed(4), r.ENW.toFixed(4), (r.CR * 100).toFixed(2), r.short30.toFixed(4)].join(',')).join('\n') + '\n';
  fs.writeFileSync(path.join(outDir, 'hf_loss_curve.csv'), csv);
  console.log('저장: output/hf_loss_curve.csv');
}

module.exports = { CONFIG, calibrateGrowth, buildCurve };
