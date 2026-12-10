"""
models.py — 기준선 2개와 모델 5개를 Train 으로 배우고, Valid 로 채점해서 scoreboard.csv 에 적는다.

1순위 지표 Precision@10:
  점검한 날마다 그날 목록에서 점수 높은 10곳을 고르고 → 그중 진짜 Fail 비율 → 모든 날의 평균

정밀도·재현율·F1 도 같은 방식으로 잰다:
  "그날 상위 10곳에 뽑힘" = "Fail 이라고 예측함" 으로 보고 계산한다.
  이렇게 하면 확률이 없는 무작위·사람 규칙도 모델과 똑같은 기준으로 비교할 수 있다.
"""
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from prep import build_preprocessor, load_split

RANDOM_STATE = 42
SCOREBOARD = "scoreboard.csv"

X_tr, y_tr = load_split("train")
X_va, y_va = load_split("valid")
# 날짜별로 10곳을 고르려면 Valid 의 점검 날짜가 필요하다 (입력으로는 쓰지 않음)
va_dates = pd.read_csv("data/valid.csv", usecols=["inspection_date"])["inspection_date"]


def top10_mask(score, dates, k=10):
    """날마다 점수 상위 k 곳이면 True. (k 개보다 적은 날은 전부 True)"""
    df = pd.DataFrame({"s": np.asarray(score), "d": np.asarray(dates)})
    picked = df.sort_values("s", ascending=False, kind="mergesort").groupby("d").head(k).index
    mask = np.zeros(len(df), dtype=bool)
    mask[picked] = True
    return mask


def precision_at_10(y_true, score, dates, k=10):
    """날마다 점수 상위 k 곳의 Fail 비율을 구해 평균 낸다."""
    y = np.asarray(y_true)
    mask = top10_mask(score, dates, k)
    return pd.Series(y[mask]).groupby(np.asarray(dates)[mask]).mean().mean()


def record(name, kind, score, seconds, memo=""):
    """순위표에 한 줄 적는다. 같은 이름이 이미 있으면 새 결과로 바꾼다."""
    picked = top10_mask(score, va_dates).astype(int)  # 상위 10곳 = Fail 로 예측
    row = {
        "선수": name,
        "구분": kind,
        "Valid Precision@10": round(precision_at_10(y_va, score, va_dates), 4),
        "정밀도": round(precision_score(y_va, picked), 4),
        "재현율": round(recall_score(y_va, picked), 4),
        "F1": round(f1_score(y_va, picked), 4),
        "Valid AUC": round(roc_auc_score(y_va, score), 4),
        "학습시간(초)": round(seconds, 1),
        "메모": memo,
    }
    board = pd.read_csv(SCOREBOARD) if os.path.exists(SCOREBOARD) else pd.DataFrame()
    if len(board):
        board = board[board["선수"] != name]
    board = pd.concat([board, pd.DataFrame([row])], ignore_index=True)
    board = board.sort_values("Valid Precision@10", ascending=False)  # 1순위 지표로 줄 세우기
    board = board[list(row)]  # 열 순서를 맞춘다
    board.to_csv(SCOREBOARD, index=False)
    print(f"{name:12s} P@10 {row['Valid Precision@10']:.4f}  정밀도 {row['정밀도']:.4f}  "
          f"재현율 {row['재현율']:.4f}  F1 {row['F1']:.4f}  AUC {row['Valid AUC']:.4f}  ({seconds:.1f}초)")


def human_rule_score(X, rng):
    """사람 규칙 점수: license·complaint·식중독의심 +2, Risk 1 +1, 같으면 무작위."""
    rule = (X["inspection_type"].isin(["license", "complaint", "suspected food poisoning"]) * 2
            + (X["risk"] == "Risk 1 (High)") * 1)
    return rule + rng.random(len(X)) * 0.1  # 점수가 같을 때 무작위로 고르기 위한 아주 작은 값


if __name__ == "__main__":
    # 다른 파일에서 import 할 때는 아래가 실행되지 않는다 (모델을 다시 학습하지 않음)
    import lightgbm as lgb
    import xgboost as xgb
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    rng = np.random.default_rng(RANDOM_STATE)

    # ── 기준선 ① 무작위: 아무렇게나 고르면 몇 점인가 ──
    record("무작위", "기준선", rng.random(len(X_va)), 0, "아무렇게나 10곳 고르기")

    # ── 기준선 ② 사람 규칙 (ai_log.md 에 먼저 적어 둔 규칙) ──
    t = time.time()
    record("사람 규칙", "기준선", human_rule_score(X_va, rng), time.time() - t,
           "license·complaint·식중독의심 +2, Risk 1 +1")

    # ── 모델들: 모두 '전처리 Pipeline + 모델' 한 덩어리 → fit 은 Train 에만 ──
    models = {
        "로지스틱 회귀": (Pipeline([("pre", build_preprocessor()),
                                  ("scale", StandardScaler()),  # 위도·경도와 0/1 열의 크기를 맞춤
                                  ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))]),
                        "기본 설정"),
        "결정트리": (Pipeline([("pre", build_preprocessor()),
                             ("model", DecisionTreeClassifier(max_depth=8, min_samples_leaf=50,
                                                              random_state=RANDOM_STATE))]),
                   "깊이 8, 잎당 최소 50개"),
        "랜덤 포레스트": (Pipeline([("pre", build_preprocessor()),
                                  ("model", RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                                                                   n_jobs=-1, random_state=RANDOM_STATE))]),
                        "나무 200그루, 잎당 최소 20개"),
        "XGBoost": (Pipeline([("pre", build_preprocessor()),
                              ("model", xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6,
                                                          random_state=RANDOM_STATE, n_jobs=-1))]),
                    "300번, 학습률 0.05, 깊이 6"),
        "LightGBM": (Pipeline([("pre", build_preprocessor()),
                               ("model", lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05,
                                                            random_state=RANDOM_STATE, verbose=-1))]),
                     "300번, 학습률 0.05"),
    }

    for name, (pipe, memo) in models.items():
        t = time.time()
        pipe.fit(X_tr, y_tr)                       # Train 으로만 배운다
        score = pipe.predict_proba(X_va)[:, 1]     # Valid 각 점검이 Fail 일 확률
        record(name, "모델", score, time.time() - t, memo)

    print("\n=== 순위표 ===")
    print(pd.read_csv(SCOREBOARD).to_string(index=False))
