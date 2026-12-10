"""
eda.py — Train 데이터만으로 탐색 그래프 2개를 그린다. (Valid·Test 는 보지 않는다)
"""
import os

import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.family"] = "AppleGothic"     # 맥에서 한글이 깨지지 않게
plt.rcParams["axes.unicode_minus"] = False      # 마이너스 기호 깨짐 방지

BLUE = "#257de0"     # 막대·선 색 (한 가지 색만 사용)
GRAY = "#666666"     # 기준선·보조 글자 색
os.makedirs("figures", exist_ok=True)

train = pd.read_csv("data/train.csv", parse_dates=["inspection_date"], low_memory=False)
overall = train["label"].mean()  # Train 전체 Fail 비율


def tidy(ax):
    """그래프 테두리·격자를 옅게 해서 데이터가 눈에 띄게 한다."""
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=GRAY)


# ── 그래프 ①: 연도별 Fail 비율 ────────────────────────────
yearly = train.groupby(train["inspection_date"].dt.year)["label"].agg(["mean", "size"])

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(yearly.index, yearly["mean"], color=BLUE, linewidth=2, marker="o", markersize=6)
ax.axhline(overall, color=GRAY, linestyle="--", linewidth=1)
ax.text(2013.6, overall + 0.002, f"Train 전체 평균 {overall:.1%}", color=GRAY, fontsize=9)
ax.set_ylim(yearly["mean"].min() - 0.01, yearly["mean"].max() + 0.012)  # 위쪽 숫자가 제목과 겹치지 않게
for year in [yearly.index.min(), yearly["mean"].idxmax(), yearly["mean"].idxmin(), yearly.index.max()]:
    ax.annotate(f"{yearly.loc[year, 'mean']:.1%}", (year, yearly.loc[year, "mean"]),
                textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
ax.set_title("① 연도별 Fail 비율 (Train, 2010–2023)", loc="left", fontsize=12)
ax.set_ylabel("Fail 비율")
ax.set_xticks(yearly.index)
ax.tick_params(axis="x", rotation=45)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.grid(axis="y", color="#eeeeee")
tidy(ax)
fig.tight_layout()
fig.savefig("figures/01_yearly_fail_rate.png", dpi=150)

# ── 그래프 ②: 점검 종류별 Fail 비율 (많이 나오는 8종류) ──────
top = train["inspection_type"].value_counts().head(8).index
by_type = (train[train["inspection_type"].isin(top)]
           .groupby("inspection_type")["label"].agg(["mean", "size"])
           .sort_values("mean"))

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh(by_type.index, by_type["mean"], color=BLUE, height=0.6)
ax.axvline(overall, color=GRAY, linestyle="--", linewidth=1)
ax.set_ylim(-0.6, len(by_type) + 0.1)  # 맨 위에 평균선 글자 자리를 남긴다
ax.text(overall + 0.005, len(by_type) - 0.4, f"전체 평균 {overall:.1%}", color=GRAY, fontsize=9)
for i, (rate, n) in enumerate(zip(by_type["mean"], by_type["size"])):
    ax.text(rate + 0.005, i, f"{rate:.1%}  (n={n:,})", va="center", fontsize=9)
ax.set_title("② 점검 종류별 Fail 비율 (Train, 건수 상위 8종류)", loc="left", fontsize=12, pad=12)
ax.set_xlabel("Fail 비율")
ax.set_xlim(0, by_type["mean"].max() * 1.35)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
tidy(ax)
fig.tight_layout()
fig.savefig("figures/02_fail_rate_by_inspection_type.png", dpi=150)

print(yearly.round(3))
print(by_type.round(3))
