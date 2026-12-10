"""
check_leakage.py — 두 가지를 검사한다. (test.csv 는 읽지 않는다)
  A. 전처리 기준값이 Train 에서만 나왔는가?
  B. 정답을 미리 알려 주는 열(누수)이 입력에 섞이지 않았는가?
"""
import copy

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from prep import CAT_COLS, DROPPED, NUM_COLS, build_preprocessor, load_split

train = pd.read_csv("data/train.csv", low_memory=False)
valid = pd.read_csv("data/valid.csv", low_memory=False)
X_tr, y_tr = load_split("train")
X_va, y_va = load_split("valid")

ok = lambda b: "통과" if b else "※ 문제"

print("=" * 60)
print("A. 기준값이 Train 에서만 나왔는가")
print("=" * 60)

# A1. 날짜가 겹치지 않는가 (Train 의 마지막 날 < Valid 의 첫날)
tr_max, va_min = train["inspection_date"].max(), valid["inspection_date"].min()
print(f"A1 날짜 순서  Train 끝 {tr_max} < Valid 시작 {va_min}: {ok(tr_max < va_min)}")

# A2. 같은 점검이 두 곳에 동시에 들어가지 않았는가
both = set(train["inspection_id"]) & set(valid["inspection_id"])
print(f"A2 겹치는 점검 번호 {len(both)}개: {ok(len(both) == 0)}")

# A3. Train 만으로 맞춘 Pipeline 과, Valid 까지 섞어서 맞춘 Pipeline 의 기준값 비교
#     → 두 값이 다르면, 우리 Pipeline 이 Valid 를 보지 않았다는 증거
pre = build_preprocessor().fit(X_tr)
mixed = build_preprocessor().fit(pd.concat([X_tr, X_va]))
num, num_mix = pre.named_transformers_["num"], mixed.named_transformers_["num"]
print("A3 숫자 기준값   [Train만으로 배운 값 | Train 직접 계산 | Train+Valid로 배웠다면]")
for i, c in enumerate(NUM_COLS):
    for label, step, attr, q in [("중앙값", "빈칸채우기", "statistics_", 0.5),
                                 ("아래경계", "이상치자르기", "lower_", 0.001),
                                 ("위경계", "이상치자르기", "upper_", 0.999)]:
        got = getattr(num.named_steps[step], attr)[i]
        direct = X_tr[c].quantile(q)
        mix = getattr(num_mix.named_steps[step], attr)[i]
        print(f"   {c:9s} {label:4s} {got:.6f} | {direct:.6f} | {mix:.6f}  "
              f"{ok(np.isclose(got, direct))}")

# A4. 범주 목록: '자주 나오는 범주'를 Train 건수로만 골랐는가
enc = pre.named_transformers_["cat"].named_steps["원핫"]
for c, cats, inf in zip(CAT_COLS, enc.categories_, enc.infrequent_categories_):
    kept = set(cats) - set(inf if inf is not None else [])
    tr_counts = X_tr[c].fillna("missing").value_counts()
    expected = set(tr_counts[tr_counts >= 50].index)
    only_valid = set(cats) - set(X_tr[c].fillna("missing"))
    print(f"A4 {c:15s} 유지 범주 = Train에서 50번 이상 나온 범주: {ok(kept == expected)}, "
          f"Valid에만 있는 범주가 목록에 섞임 {len(only_valid)}개: {ok(len(only_valid) == 0)}")

# A5. Valid 에 적용(transform)해도 배운 값이 바뀌지 않는가
before = copy.deepcopy(pre)
pre.transform(X_va)
same = all(np.array_equal(a, b) for a, b in [
    (before.named_transformers_["num"].named_steps["빈칸채우기"].statistics_, num.named_steps["빈칸채우기"].statistics_),
    (before.named_transformers_["num"].named_steps["이상치자르기"].lower_, num.named_steps["이상치자르기"].lower_),
    (before.named_transformers_["num"].named_steps["이상치자르기"].upper_, num.named_steps["이상치자르기"].upper_),
])
print(f"A5 Valid에 적용한 뒤에도 기준값 그대로: {ok(same)}")

print()
print("=" * 60)
print("B. 정답을 미리 알려 주는 열이 없는가")
print("=" * 60)

# B1. 금지 열이 입력에 없는가
forbidden = {"results", "violations", "label"}
inputs = set(NUM_COLS + CAT_COLS)
print(f"B1 입력 열 {sorted(inputs)}")
print(f"   results / violations / label 이 입력에 있음: {sorted(inputs & forbidden) or '없음'} → "
      f"{ok(not inputs & forbidden)}")
out_names = pre.get_feature_names_out()
bad = [n for n in out_names if any(w in n for w in ["result", "violation", "label"])]
print(f"   변환 후 특징 이름 {len(out_names)}개 중 금지 단어 포함: {bad or '없음'} → {ok(not bad)}")

# B2. 열 하나만으로 Valid 를 얼마나 잘 맞히나 (AUC)
#     Train 에서 '그 값일 때 Fail 비율'을 구해 Valid 에 붙인 뒤 점수로 쓴다.
#     AUC 0.5 = 동전 던지기, 1.0 = 완벽. 열 하나가 0.9 이상이면 누수를 의심한다.
print("B2 열 하나만으로 Valid 맞히기 (AUC, 0.9 이상이면 의심)")
overall = y_tr.mean()
for c in CAT_COLS + NUM_COLS:
    key_tr, key_va = X_tr[c], X_va[c]
    if c in NUM_COLS:  # 숫자는 Train 기준 10칸으로 나눠서 칸마다 Fail 비율
        edges = np.unique(np.nanquantile(key_tr, np.linspace(0, 1, 11)))
        key_tr, key_va = pd.cut(key_tr, edges, include_lowest=True), pd.cut(key_va, edges, include_lowest=True)
    rate = y_tr.groupby(key_tr.astype(str)).mean()
    score = key_va.astype(str).map(rate).fillna(overall)
    auc = roc_auc_score(y_va, score)
    print(f"   {c:15s} AUC {auc:.3f}  {ok(auc < 0.9)}")

# B3. 값 이름 안에 결과를 뜻하는 단어가 있는가 (예: 'fail', 'pass', 'closed')
print("B3 범주 값 이름에 결과를 뜻하는 단어")
words = ["fail", "pass", "closed", "close", "violation", "out of business", "no entry", "not ready"]
for c in CAT_COLS:
    vals = pd.concat([X_tr[c], X_va[c]]).dropna().astype(str)
    hits = vals[vals.str.contains("|".join(words))].value_counts()
    print(f"   {c:15s} {'없음' if hits.empty else dict(hits)}")

# B4. 재점검(re-inspection) 이 '이전 점검 결과'를 담고 있는지: 그 직전 점검이 실제로 Fail 이었나
#     (직전 결과는 이번 점검 '전에' 정해진 정보라 누수가 아니지만, 사실인지 확인해 둔다)
raw = pd.read_csv("data/raw.csv", usecols=["inspection_id", "license_", "inspection_date", "results"])
raw = raw[raw["inspection_date"] < "2025-01-01"].sort_values(["license_", "inspection_date", "inspection_id"])
raw["prev_result"] = raw.groupby("license_")["results"].shift(1)
re_ids = train.loc[train["inspection_type"].str.contains("re-inspection", na=False), "inspection_id"]
prev = raw.set_index("inspection_id").loc[re_ids, "prev_result"].value_counts(normalize=True).head(4)
print("B4 Train 재점검의 '직전 점검 결과' 분포:", {k: f"{v:.0%}" for k, v in prev.items()})

# B5. risk 가 점검 결과에 따라 바뀌는 값인지: 같은 식당인데 점검마다 risk 가 다른 경우
multi = train.groupby("license_")["risk"].nunique()
print(f"B5 risk 가 점검마다 바뀐 식당 비율: {(multi > 1).mean():.1%} (식당 {len(multi):,}곳 중)")
