"""
split.py — 원본(data/raw.csv)을 Train / Valid / Test 세 덩어리로 나눈다.

여기서는 '행을 고르고 나누는 일'만 한다.
평균·중앙값 같은 기준값은 절대 여기서 구하지 않는다. (그건 prep.py 의 Pipeline 이 Train 에서만 구한다)
"""
import pandas as pd

RAW_PATH = "data/raw.csv"

# 나누는 날짜. 바꾸고 싶으면 여기 두 줄만 고치면 된다.
VALID_START = "2024-01-01"  # 이 날부터 Valid
TEST_START = "2025-01-01"   # 이 날부터 Test

# 1) 원본 읽기
raw = pd.read_csv(RAW_PATH, low_memory=False)
print("원본 행 수:", len(raw))

# 2) 똑같은 점검 번호가 두 번 들어간 행은 하나만 남긴다 (같은 점검을 두 번 세지 않도록)
before = len(raw)
raw = raw.drop_duplicates(subset="inspection_id")
print("중복 점검 번호 제거:", before - len(raw), "행")

# 3) 점검을 '실제로 한' 건만 남긴다.
#    Out of Business(폐업), No Entry(못 들어감) 등은 합격/불합격 판정이 없으므로 뺀다.
keep = ["Pass", "Fail", "Pass w/ Conditions"]
df = raw[raw["results"].isin(keep)].copy()
print("판정이 있는 점검만:", len(df), "행")

# 4) 정답 열 만들기: Fail 이면 1, 아니면 0
df["label"] = (df["results"] == "Fail").astype(int)

# 5) 날짜를 진짜 날짜형으로 바꾸고, 날짜 순서로 정렬
df["inspection_date"] = pd.to_datetime(df["inspection_date"])
df = df.sort_values(["inspection_date", "inspection_id"]).reset_index(drop=True)

# 6) 글자 모양만 통일 (대소문자·앞뒤 공백). 이건 행 하나만 보고 바꾸는 규칙이라
#    다른 데이터의 값을 몰래 보는 일이 없다 → 나누기 전에 해도 안전하다.
for col in ["facility_type", "inspection_type", "city", "state"]:
    df[col] = df[col].str.strip().str.lower()

# 6-1) 점검 '종류' 이름에 결과처럼 보이는 말(폐업, 못 들어감, 준비 안 됨, 폐쇄)이 들어간 행은 뺀다.
#      방문한 뒤에야 알 수 있는 정보일 수 있어서(누수 의심) 안전하게 제거한다.
#      행 하나만 보고 정하는 규칙이라 나누기 전에 해도 다른 데이터를 몰래 보지 않는다.
SUSPECT = "out of business|no entry|not ready|close"
suspect = df["inspection_type"].str.contains(SUSPECT, na=False)
print("결과처럼 보이는 점검 종류 제거:", int(suspect.sum()), "행")
df = df[~suspect]

# 7) 날짜 기준으로 나누기 (섞지 않는다! 과거로 배우고 미래를 맞히는 상황을 흉내)
train = df[df["inspection_date"] < VALID_START]
valid = df[(df["inspection_date"] >= VALID_START) & (df["inspection_date"] < TEST_START)]
test = df[df["inspection_date"] >= TEST_START]

train.to_csv("data/train.csv", index=False)
valid.to_csv("data/valid.csv", index=False)
test.to_csv("data/test.csv", index=False)  # 저장만 한다. '최종 판정' 전까지 아무도 읽지 않는다.

# 8) 요약 출력 — Test 는 행 수만 센다 (내용·정답 비율은 보지 않는다)
for name, part in [("Train", train), ("Valid", valid)]:
    print(f"{name}: {len(part):,}행, {part['inspection_date'].min().date()} ~ "
          f"{part['inspection_date'].max().date()}, Fail 비율 {part['label'].mean():.3f}")
print(f"Test : {len(test):,}행 (내용은 보지 않음)")
