"""
prep.py — 결측치(빈칸)·이상치 처리를 하나의 Pipeline 으로 묶는다.

핵심 규칙: 기준값(중앙값, 자르는 경계, 자주 나오는 범주 목록)은 Train 에서만 구한다.
  - pipe.fit(X_train)       → 여기서만 기준값을 '배운다'
  - pipe.transform(X_valid) → 배운 기준값을 그대로 '적용만' 한다
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

RANDOM_STATE = 42  # 이 단계엔 무작위 요소가 없지만, 프로젝트 규칙대로 고정해 둔다.

# ── 어떤 열을 입력(X)으로 쓰는가 ─────────────────────────────
NUM_COLS = ["latitude", "longitude"]                              # 숫자 열
CAT_COLS = ["risk", "facility_type", "inspection_type", "zip"]    # 글자(범주) 열
TARGET = "label"                                                  # 정답: Fail=1

# 입력에서 뺀 열과 그 이유 (검사할 때 보라고 적어 둠)
DROPPED = {
    "results": "정답(label)을 만든 원래 열. 넣으면 정답을 그대로 알려 주는 셈",
    "violations": "점검이 끝난 뒤에 적히는 위반 내용. 미리 알 수 없는 정보(누수)",
    "inspection_id": "점검 번호일 뿐, 의미 없음",
    "license_": "식당 번호일 뿐, 크기에 의미 없음 (나중에 과거 이력을 묶는 열쇠로만 사용)",
    "dba_name": "가게 이름. 범주가 너무 많음",
    "aka_name": "가게 별명. 범주가 너무 많음",
    "address": "주소 글자. 위치는 위도·경도로 대신함",
    "city": "거의 전부 chicago",
    "state": "거의 전부 il",
    "location": "위도·경도를 합쳐 놓은 글자. 중복",
    "inspection_date": "나누는 기준으로만 사용",
}


def load_split(name):
    """train / valid 를 읽어 (X, y) 로 돌려준다. test 는 일부러 막아 둔다."""
    if name == "test":
        raise ValueError("test.csv 는 '최종 판정' 전까지 읽지 않는다 (프로젝트 규칙)")
    df = pd.read_csv(f"data/{name}.csv", low_memory=False)
    X = df[NUM_COLS + CAT_COLS].copy()
    # zip 은 숫자처럼 생겼지만 '지역 이름표'라서 글자로 바꾼다. (60601.0 → "60601")
    # 행 하나만 보고 바꾸는 규칙이므로 기준값이 필요 없다.
    X["zip"] = X["zip"].map(lambda z: str(int(z)) if pd.notna(z) else np.nan).astype(object)
    return X, df[TARGET]


class QuantileClipper(BaseEstimator, TransformerMixin):
    """이상치 처리: Train 의 아래 0.1%, 위 0.1% 지점을 경계로 배우고, 그 밖의 값은 경계로 자른다."""

    def __init__(self, low=0.001, high=0.999):
        self.low = low
        self.high = high

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lower_ = np.nanquantile(X, self.low, axis=0)   # Train 에서 배운 아래 경계
        self.upper_ = np.nanquantile(X, self.high, axis=0)  # Train 에서 배운 위 경계
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def build_preprocessor():
    """전처리 Pipeline 을 만든다. (아직 아무것도 배우지 않은 빈 상태)"""
    num_pipe = Pipeline([
        ("빈칸채우기", SimpleImputer(strategy="median")),  # 빈칸 → Train 중앙값
        ("이상치자르기", QuantileClipper(0.001, 0.999)),   # 범위 밖 → Train 경계값
    ])
    cat_pipe = Pipeline([
        ("빈칸채우기", SimpleImputer(strategy="constant", fill_value="missing")),
        # Train 에서 50번 미만 나온 범주와, Train 에 없던 새 범주는 모두 '기타(infrequent)' 한 칸으로
        ("원핫", OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist",
                              sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUM_COLS),
        ("cat", cat_pipe, CAT_COLS),
    ])


if __name__ == "__main__":
    X_train, y_train = load_split("train")
    X_valid, y_valid = load_split("valid")

    pre = build_preprocessor()
    Xt_train = pre.fit_transform(X_train)  # ← 기준값은 오직 여기서만 배운다
    Xt_valid = pre.transform(X_valid)      # ← 배운 값으로 적용만

    print("입력 열:", NUM_COLS + CAT_COLS)
    print("뺀 열:", list(DROPPED))
    print(f"변환 후 크기  Train {Xt_train.shape}, Valid {Xt_valid.shape}")
    print("변환 후 빈칸 수  Train", int(np.isnan(Xt_train).sum()), "/ Valid", int(np.isnan(Xt_valid).sum()))

    # ── 검사: 배운 기준값이 Train 에서 직접 계산한 값과 같은가? ──
    num = pre.named_transformers_["num"]
    imp, clip = num.named_steps["빈칸채우기"], num.named_steps["이상치자르기"]
    print("\n[숫자 열 기준값]  Pipeline이 배운 값 | Train 직접 계산 | (참고) Valid 직접 계산")
    for i, c in enumerate(NUM_COLS):
        print(f"  {c} 중앙값   {imp.statistics_[i]:.5f} | {X_train[c].median():.5f} | {X_valid[c].median():.5f}")
        print(f"  {c} 아래경계 {clip.lower_[i]:.5f} | {X_train[c].quantile(0.001):.5f} | {X_valid[c].quantile(0.001):.5f}")
        print(f"  {c} 위경계   {clip.upper_[i]:.5f} | {X_train[c].quantile(0.999):.5f} | {X_valid[c].quantile(0.999):.5f}")

    enc = pre.named_transformers_["cat"].named_steps["원핫"]
    print("\n[범주 열] Train에서 살아남은 범주 수 / '기타'로 묶인 범주 수")
    for c, cats, inf in zip(CAT_COLS, enc.categories_, enc.infrequent_categories_):
        n_inf = 0 if inf is None else len(inf)
        unseen = set(X_valid[c].dropna()) - set(cats)
        print(f"  {c}: {len(cats) - n_inf}개 유지, {n_inf}개 → 기타  "
              f"(Valid에만 있는 새 범주 {len(unseen)}개도 → 기타)")
    print("\n총 입력 특징 수:", len(pre.get_feature_names_out()))
