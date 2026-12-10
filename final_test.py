"""
final_test.py — 최종 판정: Test 를 딱 한 번 채점한다.
  - 모델·설정·임계값은 Valid 로 이미 정한 그대로 쓴다. (Test 를 보고 바꾸지 않는다)
  - 학습은 Valid 평가 때와 똑같이 Train 으로만 한다.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline

from models import RANDOM_STATE, SCOREBOARD, X_tr, human_rule_score, top10_mask, y_tr
from prep import CAT_COLS, NUM_COLS, build_preprocessor

THRESHOLD = 0.30

# ── Test 읽기: 프로젝트 규칙상 '최종 판정' 때 한 번만 ──
# (prep.load_split 은 test 를 막아 두었으므로, 같은 손질을 여기서 그대로 한다)
test = pd.read_csv("data/test.csv", low_memory=False)
X_te = test[NUM_COLS + CAT_COLS].copy()
X_te["zip"] = X_te["zip"].map(lambda z: str(int(z)) if pd.notna(z) else np.nan).astype(object)
y_te = test["label"].to_numpy()
te_dates = test["inspection_date"]
print(f"Test {len(test):,}행, {te_dates.min()[:10]} ~ {te_dates.max()[:10]}, "
      f"{te_dates.nunique()}일, Fail 비율 {y_te.mean():.3f}")

final = Pipeline([
    ("pre", build_preprocessor()),
    ("model", RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                                     n_jobs=-1, random_state=RANDOM_STATE)),
]).fit(X_tr, y_tr)
score = final.predict_proba(X_te)[:, 1]

d = np.asarray(te_dates)
rng = np.random.default_rng(RANDOM_STATE)


def day_stats(s):
    """날마다 상위 10곳: (Precision@10, 하루 평균 Fail 수, 하루 평균 고른 수, 고름 표시)"""
    m = top10_mask(s, te_dates)
    g = pd.Series(y_te[m]).groupby(d[m])
    return g.mean().mean(), g.sum().mean(), g.size().mean(), m


p10, hit, n_pick, mask = day_stats(score)
r_p10, r_hit, _, _ = day_stats(rng.random(len(y_te)))
h_p10, h_hit, _, _ = day_stats(human_rule_score(X_te, rng))

print(f"\nPrecision@10  모델 {p10:.3f} | 사람 규칙 {h_p10:.3f} | 무작위 {r_p10:.3f}")
print(f"하루 상위 10곳 중 Fail (하루 평균 {n_pick:.2f}곳 고름)")
print(f"  모델 {hit:.2f}곳 | 사람 규칙 {h_hit:.2f}곳 | 무작위 {r_hit:.2f}곳 | 기대값 {n_pick * y_te.mean():.2f}곳")
print(f"  모델 / 무작위 {hit / r_hit:.2f}배, 모델 / 기대값 {hit / (n_pick * y_te.mean()):.2f}배, "
      f"모델 / 사람 규칙 {hit / h_hit:.2f}배")
print(f"AUC {roc_auc_score(y_te, score):.3f}")

pred = (score >= THRESHOLD).astype(int)
tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
print(f"\n혼동행렬 (임계값 {THRESHOLD})  TP {tp:,}  FP {fp:,}  FN {fn:,}  TN {tn:,}")
print(f"  정밀도 {tp / (tp + fp):.3f}  재현율 {tp / (tp + fn):.3f}  하루 평균 {pred.sum() / te_dates.nunique():.1f}곳")

# Test 점검 종류 구성이 Valid 와 다른지 (차이의 이유를 찾기 위해)
va = pd.read_csv("data/valid.csv", usecols=["inspection_type", "label"])
comp = pd.DataFrame({
    "Valid 비중": va["inspection_type"].value_counts(normalize=True),
    "Test 비중": test["inspection_type"].value_counts(normalize=True),
    "Valid Fail": va.groupby("inspection_type")["label"].mean(),
    "Test Fail": test.groupby("inspection_type")["label"].mean(),
}).sort_values("Valid 비중", ascending=False).head(8).round(3)
print("\n점검 종류별 비중·Fail 비율 (Valid vs Test)")
print(comp.to_string())
print("\nTest 연도별 Fail 비율:", test.groupby(te_dates.str[:4])["label"].mean().round(3).to_dict())

# ── scoreboard.csv 에 한 줄 (Test 값은 'Valid' 열 자리에 넣고 메모에 표시) ──
picked = mask.astype(int)
row = {"선수": "랜덤 포레스트 [Test 최종 판정]", "구분": "최종 Test",
       "Valid Precision@10": round(p10, 4),
       "정밀도": round(precision_score(y_te, picked), 4),
       "재현율": round(recall_score(y_te, picked), 4),
       "F1": round(f1_score(y_te, picked), 4),
       "Valid AUC": round(roc_auc_score(y_te, score), 4),
       "학습시간(초)": np.nan,
       "메모": "※ 이 줄은 Valid 가 아니라 Test(2025-01~) 값. 한 번만 채점"}
board = pd.read_csv(SCOREBOARD)
board = board[board["선수"] != row["선수"]]
pd.concat([board, pd.DataFrame([row])], ignore_index=True).to_csv(SCOREBOARD, index=False)
