"""
tune.py — 과적합 확인, 임계값 옮기기, 모델이 본 열 확인.
  ① 랜덤 포레스트의 나무 깊이(max_depth) 하나만 바꿔 Train·Valid 점수 비교 → figures/03_overfit_max_depth.png
  ② 최종 후보: models.py 의 1위 랜덤 포레스트 (200그루, 잎당 최소 20개)
     ※ Valid 최고점만 보고 고르면 Train·Valid 차이가 가장 큰 '깊이 제한 없음'이 뽑혀서, 그렇게 하지 않았다.
  ③ 임계값을 옮기며 정밀도·재현율 보기
  ④ 특성 중요도 + 순열 중요도로 어떤 열을 많이 봤는지 확인
     (SHAP 은 나무가 커서 몇 시간이 걸려 이번엔 쓰지 않았다)
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_score, recall_score
from sklearn.pipeline import Pipeline

from models import X_tr, X_va, precision_at_10, record, va_dates, y_tr, y_va  # 같은 데이터·같은 채점
from prep import CAT_COLS, NUM_COLS, build_preprocessor

RANDOM_STATE = 42
plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False
tr_dates = pd.read_csv("data/train.csv", usecols=["inspection_date"])["inspection_date"]


def make_rf(depth):
    """깊이만 바꾸고 나머지는 모두 같게 둔 랜덤 포레스트."""
    return Pipeline([
        ("pre", build_preprocessor()),
        ("model", RandomForestClassifier(n_estimators=100, max_depth=depth, min_samples_leaf=1,
                                         n_jobs=-1, random_state=RANDOM_STATE)),
    ])


# ── ① 과적합: 깊이를 바꿔 가며 Train·Valid 점수 ─────────────────
depths = [2, 4, 6, 8, 10, 12, 16, 20, None]  # None = 제한 없음 (끝까지 자람)
rows = []
for d in depths:
    t = time.time()
    pipe = make_rf(d).fit(X_tr, y_tr)
    p_tr = precision_at_10(y_tr, pipe.predict_proba(X_tr)[:, 1], tr_dates)
    p_va = precision_at_10(y_va, pipe.predict_proba(X_va)[:, 1], va_dates)
    rows.append({"깊이": "제한없음" if d is None else str(d), "Train": p_tr, "Valid": p_va})
    print(f"깊이 {str(d):>4s}  Train {p_tr:.3f}  Valid {p_va:.3f}  차이 {p_tr - p_va:+.3f}  ({time.time() - t:.0f}초)")
res = pd.DataFrame(rows)
best = res.loc[res["Valid"].idxmax()]

fig, ax = plt.subplots(figsize=(8, 4.5))
x = range(len(res))
ax.plot(x, res["Train"], color="#9dc8f7", linewidth=2, marker="o", markersize=6, label="Train")
ax.plot(x, res["Valid"], color="#1757ac", linewidth=2, marker="o", markersize=6, label="Valid")
ax.text(len(res) - 1 + 0.15, res["Train"].iloc[-1], "Train", va="center", color="#191919", fontsize=10)
ax.text(len(res) - 1 + 0.15, res["Valid"].iloc[-1], "Valid", va="center", color="#191919", fontsize=10)
bi = int(res["Valid"].idxmax())
gap = res["Train"].iloc[-1] - res["Valid"].iloc[-1]
ax.annotate(f"차이 {gap:.2f}\n(Train만 외움)", (len(res) - 1, res["Valid"].iloc[-1] + 0.08),
            textcoords="offset points", xytext=(-15, 0), ha="center", va="center", fontsize=9, color="#666666")
ax.annotate(f"차이 {res['Train'].iloc[0] - res['Valid'].iloc[0]:.2f}", (0, (res["Train"].iloc[0] + res["Valid"].iloc[0]) / 2),
            textcoords="offset points", xytext=(28, 0), ha="center", va="center", fontsize=9, color="#666666")
ax.set_xticks(list(x), res["깊이"])
ax.set_xlabel("나무 깊이 (max_depth)")
ax.set_ylabel("Precision@10")
ax.set_title("③ 랜덤 포레스트 깊이에 따른 Train·Valid 점수", loc="left", fontsize=12)
ax.legend(loc="upper left", frameon=False)
ax.grid(axis="y", color="#eeeeee")
ax.set_xlim(-0.3, len(res) - 0.3)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig("figures/03_overfit_max_depth.png", dpi=150)

# ── ② 최종 후보: models.py 1위 랜덤 포레스트와 똑같은 설정 ───────────
final = Pipeline([
    ("pre", build_preprocessor()),
    ("model", RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                                     n_jobs=-1, random_state=RANDOM_STATE)),
]).fit(X_tr, y_tr)
score_va = final.predict_proba(X_va)[:, 1]
p_tr = precision_at_10(y_tr, final.predict_proba(X_tr)[:, 1], tr_dates)
p_va = precision_at_10(y_va, score_va, va_dates)
print(f"\n최종 후보  Train {p_tr:.3f}  Valid {p_va:.3f}  차이 {p_tr - p_va:+.3f}")

# ── ③ 임계값 옮기기: '확률이 몇 이상이면 Fail 로 볼까' ──────────
print("\n임계값  정밀도  재현율  고른 점검 수(하루 평균)")
n_days = va_dates.nunique()
for th in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60]:
    pred = (score_va >= th).astype(int)
    if pred.sum() == 0:
        print(f"  {th:.2f}   (고른 점검 없음)")
        continue
    print(f"  {th:.2f}   {precision_score(y_va, pred):.3f}   {recall_score(y_va, pred):.3f}   "
          f"{pred.sum():>6,}건 ({pred.sum() / n_days:.1f}건/일)")

# ── ④-1 특성 중요도: 나무가 가지를 나눌 때 어떤 열을 많이 썼나 (Train 기준) ──
#    원핫으로 쪼개진 열(예: inspection_type_complaint)을 원래 열 이름으로 다시 합친다.
pre, rf = final.named_steps["pre"], final.named_steps["model"]
names = pre.get_feature_names_out()
orig = [next(c for c in NUM_COLS + CAT_COLS if n.split("__", 1)[1].startswith(c)) for n in names]
fi = pd.Series(rf.feature_importances_, index=names)
print("\n특성 중요도 (원래 열 기준 합)")
for c, v in fi.groupby(orig).sum().sort_values(ascending=False).items():
    print(f"  {c:15s} {v:.1%}")
print("특성 중요도 상위 8개 세부 특징")
for n, v in fi.sort_values(ascending=False).head(8).items():
    print(f"  {n:45s} {v:.1%}")

# ── ④-2 순열 중요도: Valid 에서 열 하나를 마구 섞으면 AUC 가 얼마나 떨어지나 ──
#    많이 떨어질수록 모델이 그 열에 많이 기댄다는 뜻. 원래 열 6개 단위로 섞는다.
perm = permutation_importance(final, X_va, y_va, scoring="roc_auc", n_repeats=5,
                              random_state=RANDOM_STATE, n_jobs=1)
print("\n순열 중요도 (Valid AUC 가 떨어진 양, 평균 ± 표준편차)")
for i in np.argsort(-perm.importances_mean):
    print(f"  {X_va.columns[i]:15s} {perm.importances_mean[i]:+.4f} ± {perm.importances_std[i]:.4f}")
