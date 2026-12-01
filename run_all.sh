#!/usr/bin/env bash
# 모든 계산과 그림을 순서대로 다시 만든다. 결과: data/processed/*.json, docs/figures/*.png
# 기준 가정은 src/hf_model/assumptions.py 한 곳에서 바꾼다.
set -e
export PYTHONUTF8=1   # Windows에서도 결과 파일을 UTF-8로 읽고 쓰게 한다
PY=${PYTHON:-}
if [ -z "$PY" ]; then
  for c in python3 python; do
    if "$c" -c "import numpy" >/dev/null 2>&1; then PY=$c; break; fi
  done
fi
cd "$(dirname "$0")/src/hf_model"
for f in hf_el_model combo combo2 threshold duration maturity methods pricetable nosenior trigger weighted ab youth_leg scenarios; do
  echo "== $f"; "$PY" "$f.py" > /dev/null
done
cd ../charts
for f in charts_ab chart_mult; do echo "== $f"; "$PY" "$f.py" > /dev/null; done
echo "done"
