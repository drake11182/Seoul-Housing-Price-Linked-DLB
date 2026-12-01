"""그림 공통 스타일. 한글 글꼴은 리눅스(Noto CJK)·Windows(Noto Sans KR, 맑은 고딕) 순서로 찾는다."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
          "C:/Windows/Fonts/NotoSansKR-Regular.ttf", "C:/Windows/Fonts/NotoSansKR-Bold.ttf", "C:/Windows/Fonts/malgun.ttf"):
    try: fm.fontManager.addfont(f)
    except Exception: pass
_names = {f.name for f in fm.fontManager.ttflist}
FONT = next((n for n in ("Noto Sans CJK JP", "Noto Sans KR", "Malgun Gothic") if n in _names), "DejaVu Sans")
plt.rcParams.update({"font.family": FONT, "axes.unicode_minus": False, "font.size": 9.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "grid.linewidth": 0.6})
C1, C2, C3, CG = "#1f4e79", "#c0504d", "#7f9f3f", "#8c8c8c"
