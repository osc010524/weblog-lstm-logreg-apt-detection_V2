# 🔍 Web Log 기반 LSTM + Logistic Regression APT 탐지 모델 (V2)
````markdown
# Web Log-Based APT Detection (LR + LSTM Pipeline)

## Overview

본 프로젝트는 IDS/WAF 로그 데이터를 기반으로 **APT 공격을 탐지하기 위한 2단계 분류 파이프라인**을 구현한다.  
Transformer 기반 임베딩과 머신러닝/딥러닝 모델을 결합하여 다음과 같은 구조로 동작한다.

```text
payload
 → Transformer (CLS embedding)
 → Logistic Regression (method 분류)
 → [CLS + method + source + time]
 → LSTM (attack / normal 분류)
````

---

## Key Features

* Transformer 기반 로그 표현 학습 (CLS embedding)
* IDS/WAF 라벨 통합 및 정제
* Logistic Regression 기반 공격 유형(method) 분류
* LSTM 기반 시계열 공격 탐지
* 시간 간격(Time Delta) 특성 반영
* 실험 재현 가능한 end-to-end 파이프라인

---

## Dataset

* IDS + WAF 로그 병합 데이터 사용
* 주요 컬럼:

| 컬럼명          | 설명                |
| ------------ | ----------------- |
| payload      | HTTP 요청 내용        |
| method       | 공격 탐지명 (정제 대상)    |
| label_attack | attack / normal   |
| event_time   | 이벤트 발생 시간         |
| **source**   | 로그 출처 (IDS / WAF) |

---

## Method Label Normalization

기존 데이터는 IDS 룰과 WAF 탐지명이 혼재되어 있어 모델 학습이 어려웠다.
이를 해결하기 위해 모든 라벨을 상위 공격 유형 기준으로 통합하였다.

### 최종 method 클래스

* SQL Injection Detection
* Cross-Site Scripting (XSS) Detection
* Scanner, Proxy, and Spam Bot Detection
* Abnormal HTTP Request Detection
* Character Encoding Restriction Detection
* HTTP Method Restriction Violation Detection
* Comment Cloaking Detection

---

## Stage1: Method Classification (Logistic Regression)

### 입력

```text
payload → Transformer CLS embedding (768-dim)
```

### 출력

```text
pred_method (7 classes)
```

### 성능

```text
Accuracy  : 0.9735
Macro-F1  : 0.8240
```

---

## Stage2: Attack Detection (LSTM)

Stage1의 결과를 활용하여 시퀀스 기반 분류 수행

### 입력 Feature

```text
[CLS + onehot(pred_method) + onehot(__source__) + scaled_log_time]
```

### Feature Dimension

| Feature          | Dimension |
| ---------------- | --------- |
| CLS              | 768       |
| Method (one-hot) | 7         |
| Source (one-hot) | 2         |
| Time             | 1         |
| **Total**        | **778**   |

### Sequence Configuration

```text
Sequence Length : 10
Stride          : 1
```

### 데이터 크기

```text
Train: (556, 10, 778)
Val  : (180, 10, 778)
```

---

## Stage2 Performance

```text
Accuracy  : 0.9000
Macro-F1  : 0.8330
```

### Class-wise Performance

| Class  | Precision | Recall | F1     |
| ------ | --------- | ------ | ------ |
| attack | 0.9452    | 0.9324 | 0.9388 |
| normal | 0.7059    | 0.7500 | 0.7273 |

---

## Project Structure

```text
.
├── data/
│   └── merged_IDS_WAF_raw_same_del.en.xlsx   # 전처리 완료 데이터셋
│
├── scripts/
│   ├── preprocessing.py                      # method 라벨 정제 및 통합
│   ├── train_lr.py                           # Stage1: Logistic Regression (method 분류)
│   ├── train_lstm.py                         # Stage2: LSTM (attack / normal 분류)
│   └── feature_builder.py                    # CLS + method + source + time feature 생성
│
├── 0428/
│   └── model_artifacts_lstm/                 # 학습 결과 아티팩트
│       ├── lstm_label_attack.pt              # LSTM 모델
│       ├── label_encoder.joblib              # label encoder
│       ├── time_scaler.joblib                # time feature scaler
│       ├── method_encoder.joblib             # method one-hot encoder
│       └── cluster_to_method.csv             # method 매핑 정보
│
├── requirements.txt                          # 의존성 패키지
├── README.md                                 # 프로젝트 설명
└── .gitignore
```

---

## How to Run

### 1. 환경 설정

```bash
pip install -r requirements.txt
```

### 2. 데이터 전처리

```bash
python preprocessing.py
```

### 3. Stage1 (LR)

```bash
python train_lr.py
```

### 4. Stage2 (LSTM)

```bash
python train_lstm.py
```

---

## Saved Artifacts

```text
0428/model_artifacts_lstm
```

* LSTM 모델
* Label Encoder
* Time Scaler
* 기타 전처리 객체

---

## Limitations

* 일부 method 클래스는 데이터 수가 매우 적음 (support < 5)
* normal 클래스 성능이 상대적으로 낮음
* IDS 룰 기반 라벨 특성상 완전한 일반화에는 한계 존재

---

## Future Work

* class imbalance 개선 (Weighted Loss, Sampling)
* rare class 처리 전략 개선
* Transformer fine-tuning 적용
* 실시간 로그 처리 파이프라인 구축
* SIEM (Splunk 등) 연동

---

## Conclusion

본 프로젝트는 웹 로그 기반 APT 탐지를 위해
**Transformer + Logistic Regression + LSTM** 구조를 활용한 하이브리드 모델을 구현하였다.

라벨 통합을 통해 method 분류 성능을 크게 향상시켰으며,
시계열 정보를 반영한 LSTM을 통해 최종적으로 **Macro-F1 0.8330**을 달성하였다.

```
```
