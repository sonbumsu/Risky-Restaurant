# 위험 식당 찾기

시카고 위생 점검관이 하루 10곳만 점검할 수 있을 때, **오늘 점검에서 Fail 할 식당을 먼저 골라낼 수 있을까?**

- 1순위 지표: **Precision@10**. 점검한 날마다 모델이 고른 상위 10곳 중 실제 Fail 비율을 구하고, 모든 날의 평균을 낸다.
- 목표: Precision@10 ≥ 0.5, 그리고 사람 규칙보다 높을 것
- 최종 모델: 랜덤 포레스트 (나무 200그루, 잎당 최소 20개)

| | Precision@10 |
|---|---|
| 무작위 (Valid) | 0.205 |
| 사람 규칙 (Valid) | 0.292 |
| 랜덤 포레스트 (Valid 2024) | 0.338 |
| 랜덤 포레스트 (Test 2025~) | 0.309 |

---

## 1. 준비

### 1-1. 파이썬과 라이브러리
Python 3.12에서 만들었다.

```bash
python -m venv .venv
source .venv/bin/activate          # 윈도우: .venv\Scripts\activate
pip install pandas==3.0.5 numpy==2.4.6 scikit-learn==1.9.0 matplotlib==3.11.1 \
            lightgbm==4.7.0 xgboost==3.2.0
```

### 1-2. 데이터 받기
- 출처: City of Chicago 데이터 포털 「Food Inspections」 (데이터셋 ID `4ijn-s7e5`)
- 파일이 364MB라서 저장소에 넣지 않았다. 아래 주소에서 CSV로 받아 `data/raw.csv`로 저장한다.

```bash
mkdir -p data figures
curl -o data/raw.csv "https://data.cityofchicago.org/resource/4ijn-s7e5.csv?\$limit=500000"
```

> ⚠️ **숫자를 똑같이 맞추려면 내가 쓴 `raw.csv`를 직접 받아야 한다.**
> 이 데이터는 매일 새 점검이 추가된다. 보고서 숫자는 **2026-12-08에 받은 319,413행**으로 계산했다.
> 지금 다시 받으면 2025년 이후(Test) 행이 늘어서 Test 점수가 달라질 수 있다.
> 교차 재현 때는 내가 공유한 `raw.csv`를 쓴다. (공유 링크: ✍️)

---

## 2. 실행 순서

이 폴더에서 아래 순서대로 실행한다. 모든 파일은 `random_state=42`로 고정되어 있어서 실행할 때마다 같은 숫자가 나온다.

| 순서 | 명령 | 하는 일 | 만들어지는 것 | 걸린 시간 (M 시리즈 맥) |
|---|---|---|---|---|
| 1 | `python split.py` | 판정(Pass / Fail / Pass w/ Conditions)이 있는 점검만 남기고, 날짜로 Train / Valid / Test를 나눈다 | `data/train.csv`, `valid.csv`, `test.csv` | 수십 초 |
| 2 | `python prep.py` | 전처리 Pipeline을 확인한다 (기준값은 Train에서만 구함) | 화면 출력 | 몇 초 |
| 3 | `python eda.py` | 탐색 그래프 2개를 그린다 | `figures/01_*.png`, `figures/02_*.png` | 몇 초 |
| 4 | `python check_leakage.py` | 기준값이 Train에서만 나왔는지, 정답을 미리 알려 주는 열이 없는지 검사한다 | 화면 출력 (통과 / 문제) | 몇 초 |
| 5 | `python models.py` | 기준선 2개와 모델 5개를 학습해 순위표를 만든다 | `scoreboard.csv` | 약 1분 |
| 5-1 | `python plot_scoreboard.py` | 순위표를 막대그래프로 그린다 | `figures/04_scoreboard_bar.png` | 몇 초 |
| 6 | `python tune.py` | 깊이별 과적합 그래프, 임계값 표, 특성 중요도를 만든다 | `figures/03_overfit_max_depth.png`, 화면 출력 | 수 분 |
| 7 | `python evaluate.py` | 최종 모델의 혼동행렬(임계값 0.30)과 하루 10곳 성적을 본다 | `figures/05_confusion_matrix.png`, 화면 출력 | 약 30초 |
| 8 | `python final_test.py` | **Test를 한 번만** 채점한다 | `scoreboard.csv`에 Test 줄 추가 | 약 30초 |

> ⚠️ `final_test.py`는 최종 판정용이다. 모델을 고르거나 고칠 때는 1~7번만 쓴다.

---

## 3. 나누는 방법과 전처리

| 묶음 | 기간 | 행 수 | Fail 비율 |
|---|---|---|---|
| Train | 2010-01 ~ 2023-12 | 228,958 | 22.6% |
| Valid | 2024년 | 15,995 | 21.8% |
| Test | 2025-01 이후 | 28,821 | (최종 판정 때만 봄) |

- **정답 (`label`)**: Fail이면 1, Pass와 Pass w/ Conditions는 0
- **입력 열 6개**: `inspection_type`, `risk`, `facility_type`, `zip`, `latitude`, `longitude`
- **뺀 것**: 점검이 끝나야 생기는 `violations`, `results`. 그리고 점검 종류 이름이 결과처럼 보이는 374행 (예: out of business, no entry)
- **전처리** (`prep.py`, Pipeline으로 묶음):
  - 범주형 열은 빈칸을 "missing"으로 채우고, 드문 값은 "기타"로 묶는다.
  - 위도·경도는 빈칸을 Train 중앙값으로 채우고, Train 0.1~99.9% 범위 밖 값은 경계값으로 자른다.

---

## 4. 파일 안내

```
위험_식당_찾기/
├── README.md          ← 지금 이 파일
├── CLAUDE.md          ← AI와 작업할 때 지킨 규칙
├── ai_log.md          ← AI에게 한 요청 기록, 예상과 실제 결과
├── data_check.md      ← 1차시 데이터 확인 결과
├── scoreboard.csv     ← 모델 순위표
├── split.py  prep.py  eda.py  check_leakage.py
├── models.py  plot_scoreboard.py  tune.py  evaluate.py  final_test.py
├── data/              ← 저장소에 없음. 1-2를 보고 직접 받기
└── figures/           ← 그림 5개 (탐색 2, 순위표, 과적합, 혼동행렬)
```

---

## 5. 재현할 때 알아 둘 점

- **한글 글꼴**: `eda.py`, `tune.py`, `plot_scoreboard.py`, `evaluate.py`는 맥 글꼴 `AppleGothic`을 쓴다. 윈도우에서 한글이 깨지면 그 줄을 `"Malgun Gothic"`으로 바꾼다. 숫자에는 영향이 없다.
- **`scoreboard.csv`**: `models.py`를 다시 실행하면 같은 이름의 줄을 새 결과로 바꾼다. 줄이 계속 늘어나지는 않는다.
- **숫자가 다르게 나오면**: 먼저 `raw.csv`가 319,413행인지 확인한다. 그다음 라이브러리 버전을 1-1과 비교한다.
