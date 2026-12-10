# 데이터 확인 결과 (2026-12-07)

- 데이터셋: 시카고 식당 위생 점검 (Food Inspections, `4ijn-s7e5`)
- 조회 주소: `https://data.cityofchicago.org/resource/4ijn-s7e5.json`
  - v3 주소(`/api/v3/views/4ijn-s7e5/query.json`)는 응답이 없어 같은 데이터셋의 SODA 주소로 서버에서 집계만 받았다.
- 아직 데이터를 파일로 내려받지 않았다.

## 1. 데이터 크기

| 항목 | 값 |
|---|---|
| 전체 행 수 (점검 1건 = 1행) | **319,374** |
| 서로 다른 식당 수 (`license_`) | 49,446 |
| 기간 | 2010-01-04 ~ 2026-12-04 |

## 2. 열 (17개)

| 종류 | 열 |
|---|---|
| 식별 | `inspection_id`, `dba_name`, `aka_name`, `license_` |
| 식당 정보 | `facility_type`, `risk` |
| 위치 | `address`, `city`, `state`, `zip`, `latitude`, `longitude`, `location` |
| 점검 정보 | `inspection_date`, `inspection_type` |
| 결과 | `results`, `violations` |

`violations`에는 위반 항목 글이 들어 있다. 점검을 마친 뒤에야 생기는 정보라서 입력값으로 쓰면 정답을 미리 보는 셈(데이터 누수)이 된다. 다만 지난 점검의 위반 수처럼 과거 기록으로 바꾸면 쓸 수 있다.

## 3. `results` 분포

| results | 건수 | 비율 |
|---|---|---|
| Pass | 165,408 | 51.8% |
| Fail | 61,474 | 19.2% |
| Pass w/ Conditions | 47,245 | 14.8% |
| Out of Business | 26,081 | 8.2% |
| No Entry | 14,395 | 4.5% |
| Not Ready | 4,675 | 1.5% |
| Business Not Located | 96 | 0.0% |

### `risk` 분포

| risk | 건수 |
|---|---|
| Risk 1 (High) | 237,916 (74.5%) |
| Risk 2 (Medium) | 56,573 |
| Risk 3 (Low) | 24,706 |
| All | 91 |
| 비어 있음 | 88 |

## 4. 정답 비율

"Out of Business", "No Entry", "Not Ready"처럼 점검 자체가 안 된 건은 빼고, Pass / Fail / Pass w/ Conditions 274,127건만 기준으로 계산했다.

| 정답 정의 | 전체 | 위험 등급 1만 | 2025년 이후 |
|---|---|---|---|
| Fail만 = 1 | **22.4%** | 21.8% | 21.2% |
| Fail + Pass w/ Conditions = 1 | 39.7% | 39.5% | 35.5% |

## 5. 프로젝트에 중요한 점

- **사람 규칙의 약점**: 위험 등급 1이 전체의 74%나 돼서 하루 10곳을 고르는 기준이 되기 어렵다. 위반율(21.8%)도 전체 평균(22.4%)과 거의 같다.
- **목표가 높은 편**: 아무렇게나 10곳을 골라도 2곳 정도(약 0.22)는 맞힌다. Precision@10 ≥ 0.5는 그 두 배가 넘는 목표라서 과거 위반 이력 같은 특징이 중요해질 것 같다.
- **먼저 정할 것**
  1. 정답을 "Fail만"으로 할지, "Fail + Pass w/ Conditions"까지로 할지
  2. 시간 순서가 있는 데이터이므로 Train/Test를 나눌 날짜
