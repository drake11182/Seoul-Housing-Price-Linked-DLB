"""주택연금 손실곡선: 하락률(소수) → 추가 손실(조원, 보증잔액 assumptions.BAL 기준).

- "hf": HF 기준 손실곡선. hf-loss-curve/hf-loss-curve/src/hf_loss_curve.js(Node)가 만든
        output/hf_loss_curve.csv의 dL_jo 열(잔액 14.09조 기준). 손실·보증료 현가 모형을 HF 공시
        자본비율 182%(2025말)에 맞춰 장기 상승률(g≈2.65%)을 역산한 뒤 하락 충격을 준 값.
        JS 쪽 가정을 바꾸면 `npm run curve`로 CSV를 다시 만든 뒤 run_all.sh를 돌린다.
        24% 넘으면 마지막 구간 기울기로 40%까지 직선 연장(근사).
- "proposal": 팀원 손실 모형(hf_el_model.rm_el, threshold.json)을 잔액 비례로 환산.
"""
import csv, json
import numpy as np
from paths import ROOT, out_path
import os
import assumptions as A

HF_CSV = os.path.join(ROOT, "hf-loss-curve", "hf-loss-curve", "output", "hf_loss_curve.csv")
HF_BAL = 14.09      # HF 곡선이 기준으로 한 잔액
PROP_BAL = 14.6     # 제안서 곡선이 기준으로 한 잔액


def _hf():
    rows = list(csv.DictReader(open(HF_CSV, encoding="utf-8-sig")))
    d = np.array([float(r["drop_pct"]) for r in rows]) / 100
    l = np.array([float(r["dL_jo"]) for r in rows])
    slope = (l[-1] - l[-2]) / (d[-1] - d[-2])          # 40%까지 마지막 구간 기울기로 직선 연장
    l_end = l[-1] + slope * (0.40 - d[-1])
    d = np.append(d, 0.40); l = np.append(l, l_end)
    return d, l * A.BAL / HF_BAL


def _proposal():
    thr = json.load(open(out_path("threshold.json"), encoding="utf-8"))["rows"]
    d = np.array([r["하락"] for r in thr]) / 100; l = np.array([r["주택연금"] for r in thr])
    return d, l * A.BAL / PROP_BAL


def curve(name=None):
    name = name or A.LOSS_CURVE
    return {"hf": _hf, "proposal": _proposal}[name]()
