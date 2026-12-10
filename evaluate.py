"""
evaluate.py — 최종 후보(랜덤 포레스트)를 Valid 에서 평가한다.
  ① 임계값 0.30 에서 혼동행렬
  ② 예산 K=10 안의 성적: 날마다 상위 10곳 중 실제 Fail 수, 무작위·사람 규칙 대비 몇 배

Test 는 여기서 읽지 않는다. ('최종 판정' 때 따로 실행)
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline

from models import RANDOM_STATE, X_tr, X_va, human_rule_score, top10_mask, va_dates, y_tr, y_va
from prep import build_preprocessor

THRESHOLD = 0.30  # 하루 평균 약 13곳을 고르는 기준 (tune.py 임계값 표 참고)

final = Pipeline([
    ("pre", build_preprocessor()),
    ("model", RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                                     n_jobs=-1, random_state=RANDOM_STATE)),
]).fit(X_tr, y_tr)
score = final.predict_proba(X_va)[:, 1]

# ── ① 혼동행렬 (임계값 0.30) ──
pred = (score >= THRESHOLD).astype(int)
tn, fp, fn, tp = confusion_matrix(y_va, pred).ravel()
print(f"혼동행렬 (임계값 {THRESHOLD})")
print(f"  맞힌 Fail(TP) {tp:,}   헛다리(FP) {fp:,}")
print(f"  놓친 Fail(FN) {fn:,}   맞힌 Pass(TN) {tn:,}")
print(f"  정밀도 {tp / (tp + fp):.3f}  재현율 {tp / (tp + fn):.3f}  하루 평균 {pred.sum() / va_dates.nunique():.1f}곳")

# ── ①-1 혼동행렬 그림 → figures/05_confusion_matrix.png ──
#    칸이 진할수록 건수가 많다. 칸마다 이름(TP 등)과 건수를 적는다.
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "AppleGothic"  # 맥에서 한글이 깨지지 않게
cells = np.array([[tp, fn], [fp, tn]])        # 행: 실제 Fail / 실제 Pass, 열: Fail 예측 / Pass 예측
names = np.array([["TP (맞힘)", "FN (놓침)"], ["FP (헛다리)", "TN (맞힘)"]])
fig, ax = plt.subplots(figsize=(5.5, 4.5))
ax.imshow(cells, cmap="Blues", vmin=0, vmax=cells.max() * 1.15)
for r in range(2):
    for c in range(2):
        dark = cells[r, c] > cells.max() * 0.55  # 진한 칸에는 흰 글씨
        ax.text(c, r, f"{names[r, c]}\n{cells[r, c]:,}건", ha="center", va="center",
                fontsize=11, color="white" if dark else "#191919")
ax.set_xticks([0, 1], ["Fail로 예측", "Pass로 예측"])
ax.set_yticks([0, 1], ["실제 Fail", "실제 Pass"])
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title(f"⑤ 혼동행렬 (Valid 2024년, 임계값 {THRESHOLD:.2f})\n정밀도 {tp / (tp + fp):.3f} · 재현율 {tp / (tp + fn):.3f}",
             loc="left", fontsize=12)
fig.tight_layout()
fig.savefig("figures/05_confusion_matrix.png", dpi=150)
print("  저장: figures/05_confusion_matrix.png")

# ── ② 예산 K=10: 날마다 상위 10곳 중 실제 Fail 몇 곳? ──
rng = np.random.default_rng(RANDOM_STATE)
y = np.asarray(y_va)
d = np.asarray(va_dates)


def fails_per_day(s):
    m = top10_mask(s, va_dates)
    return pd.Series(y[m]).groupby(d[m]).sum().mean(), pd.Series(y[m]).groupby(d[m]).size().mean()


rf_hit, n_pick = fails_per_day(score)
rand_hit, _ = fails_per_day(rng.random(len(y)))
rule_hit, _ = fails_per_day(human_rule_score(X_va, rng))
print(f"\n예산 K=10 (하루 평균 고른 수 {n_pick:.2f}곳, 245일)")
print(f"  랜덤 포레스트  하루 평균 Fail {rf_hit:.2f}곳")
print(f"  무작위        하루 평균 Fail {rand_hit:.2f}곳  → 모델이 {rf_hit / rand_hit:.2f}배")
print(f"  사람 규칙     하루 평균 Fail {rule_hit:.2f}곳  → 모델이 {rf_hit / rule_hit:.2f}배")
print(f"  Valid 전체 Fail 비율 {y.mean():.3f} 기준 기대값 {n_pick * y.mean():.2f}곳 → 모델이 {rf_hit / (n_pick * y.mean()):.2f}배")
