#!/usr/bin/env bash
# 모든 계산과 그림을 순서대로 다시 만든다. 결과: data/processed/*.json, docs/figures/*.png
set -e
cd "$(dirname "$0")/src/hf_model"
for f in hf_el_model combo combo2 threshold duration maturity methods pricetable nosenior trigger weighted ab youth_leg scenarios; do
  echo "== $f"; python3 "$f.py" > /dev/null
done
cd ../charts
for f in charts_ab chart_mult; do echo "== $f"; python3 "$f.py" > /dev/null; done
echo "done"
