"""저장소 기준 경로. 모든 스크립트는 이 모듈로 입력·출력 위치를 찾는다."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
KB_CSV = os.path.join(ROOT, "data", "raw", "kb_apt.csv")
OUT_DIR = os.path.join(ROOT, "data", "processed")
FIG_DIR = os.path.join(ROOT, "docs", "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def out_path(name):
    return os.path.join(OUT_DIR, name)


def fig_path(name):
    return os.path.join(FIG_DIR, name)
