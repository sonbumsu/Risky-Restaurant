"""
plot_scoreboard.py — scoreboard.csv 순위표를 막대그래프로 그린다. → figures/04_scoreboard_bar.png
  - Valid(2024년) 결과만 그린다. Test 줄은 모델을 고를 때 쓰지 않았으므로 뺀다.
  - 모델은 파랑, 기준선(무작위·사람 규칙)은 회색으로 칠해 한눈에 구분되게 한다.
"""
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.family"] = "AppleGothic"  # 맥에서 한글이 깨지지 않게
plt.rcParams["axes.unicode_minus"] = False

GOAL = 0.5  # 목표 Precision@10

board = pd.read_csv("scoreboard.csv")
board = board[board["구분"] != "최종 Test"]                      # Valid 결과만
board = board.sort_values("Valid Precision@10", ascending=True)  # 아래에서 위로 갈수록 높게

colors = ["#1757ac" if k == "모델" else "#b0b0b0" for k in board["구분"]]

fig, ax = plt.subplots(figsize=(8, 4.5))
y = range(len(board))
ax.barh(y, board["Valid Precision@10"], color=colors, height=0.6)

# 막대 끝에 점수 적기
for i, v in enumerate(board["Valid Precision@10"]):
    ax.text(v + 0.006, i, f"{v:.3f}", va="center", fontsize=9, color="#191919")

# 목표선
ax.axvline(GOAL, color="#666666", linestyle="--", linewidth=1)
ax.text(GOAL - 0.006, len(board) - 0.4, "목표 0.5", ha="right", va="center", fontsize=9, color="#666666")

ax.set_yticks(list(y), board["선수"])
ax.set_xlim(0, 0.55)
ax.set_xlabel("Valid Precision@10 (하루 상위 10곳 중 실제 Fail 비율의 평균)")
ax.set_title("④ 모델과 기준선의 Valid 점수 (2024년, 245일)", loc="left", fontsize=12)

# 범례: 색이 무엇을 뜻하는지
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#1757ac", label="모델"), Patch(color="#b0b0b0", label="기준선")],
          loc="lower right", frameon=False)

ax.grid(axis="x", color="#eeeeee")
ax.set_axisbelow(True)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig("figures/04_scoreboard_bar.png", dpi=150)
print("저장: figures/04_scoreboard_bar.png")
