# H-Shield 2027-1: 주택가격 하락보장 2층 구조 + 청년 상승노트

한국주택금융공사(HF) 주택연금 보증계정(주연보)의 집값 하락 위험을 덜어 주는 구조화 상품 제안.
한양대 금융공학회 HYFE 파생팀 + 취업영어커뮤니케이션 최종 발표용.

> 모든 확률·비용은 공개 자료 기반 모형 추정치이며 주금공 공식 수치가 아닙니다.

## 지금 기준 (v3, 2026-12-02)

- **법정 한도**: 연금지급잔액 14.09조 ÷ 기본재산 1.567조 = 9.0배 (HF 「2026 통합보고서」 p.111), 한도 30배
- **손실곡선**: HF 기준 곡선 (자본비율 182%에서 장기 상승률 역산, `hf-loss-curve/`)
- **구조**: T1 고유계정 조건부 출연 (9.5% 하락·1개월, 0.23조) + T2 시장 보장 (12% 하락·2개월, ILS 노트 0.3조 + 지수 파생 0.11조)
- **청년 노트**: 상승률 × 1.3, 상한 20%, 원금 보장, T2 발동 시 조기상환
- **제안서**: [`docs/proposal/proposal_v3.html`](docs/proposal/proposal_v3.html) · 같은 폴더의 PDF

## 폴더

| 위치 | 내용 |
|---|---|
| `src/hf_model/` | Python 계산 코드. 기준 가정은 `assumptions.py` 한 곳 |
| `src/charts/` | 제안서 그림 |
| `hf-loss-curve/` | HF 기준 손실곡선과 트리거 시차 시뮬레이션 (Node.js) |
| `data/raw/` | KB 월간 아파트 지수 (1986.1~2026.10, 한국은행 ECOS) |
| `data/processed/` | 계산 결과 (JSON) |
| `docs/proposal/` | 제안서 v3 (HTML·PDF). 이전 판은 `archive/` |
| `docs/figures/` | 그림 |
| `docs/model_notes.md` | 코드 설명, 가정, 변경 내역 |
| `docs/handover.md` | 초기 인수인계서 (H-DLB 단계) |

## 실행

```bash
pip install -r requirements.txt
bash run_all.sh                         # Python 계산·그림 전체 (Windows는 Git Bash)
cd hf-loss-curve && npm run curve       # 손실곡선 다시 만들 때만 (Node.js 16+)
```

`hf-loss-curve`의 가정을 바꿨다면 `npm run curve`로 `output/hf_loss_curve.csv`를 다시 만든 뒤 `run_all.sh`를 돌립니다.
