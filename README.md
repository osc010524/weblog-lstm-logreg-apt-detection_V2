# 🔍 Web Log 기반 LSTM + Logistic Regression APT 탐지 모델 (V2)

## 📌 Overview

본 프로젝트는 웹 로그(Web Log)를 기반으로 지능형 지속 공격(Advanced Persistent Threat, APT)을 탐지하기 위한 머신러닝 기반 탐지 시스템이다.

BERT 임베딩을 활용한 특징 추출과 Logistic Regression, LSTM을 결합한 하이브리드 모델 구조를 통해 공격 유형(method)과 공격 여부(label_attack)를 단계적으로 분류한다.

DataSet : https://ctas.krcert.or.kr/index

---

## 🧠 Pipeline Architecture

```
Payload (Web Log)
        ↓
BERT CLS Embedding
        ↓
[Stage 1]
Logistic Regression → Method Prediction
        ↓
One-Hot Encoding (Method + Source)
        ↓
[Stage 2]
LSTM / Logistic Regression → Attack Classification
        ↓
Attack / Normal
```

![Pipeline](ICT3.drawio.png)

---

## ⚙️ Key Features

* 🔹 BERT (KLUE-BERT) 기반 Payload 임베딩
* 🔹 2-Stage 분류 구조

  * Stage1: 공격 유형(method) 분류
  * Stage2: 공격 여부(label_attack) 분류
* 🔹 `__source__` Feature 활용 (WAF / IDS 등 로그 출처 반영)
* 🔹 One-Hot Encoding + Sequence Modeling 결합
* 🔹 데이터 누수 방지를 위한 중복 제거 (MD5 기반)
* 🔹 Stratified Split (Train:Val:Test = 6:2:2)

---

## 📂 Project Structure

```
.
├── data_preprocessing/
│   ├── excel_clean_dedup_split_622.py
│   └── method_label_mapping_kr2en.py
│
├── models/
│   ├── bert_cls_lr_model.py
│   └── bert_cls_lr_lstm_method_source_labelattack.py
│
├── pipeline/
│   └── train_pipeline.py
│
├── artifacts/        # (ignore)
├── data/             # (ignore)
│
└── README.md
```

---

## 📊 Dataset

* DataSet : https://ctas.krcert.or.kr/index
* Source: IDS / WAF 로그 통합 데이터
* 주요 컬럼:

  * `payload`: HTTP 요청 문자열
  * `method`: 공격 유형 (SQL Injection, Scanner 등)
  * `label_attack`: 공격 여부 (Attack / Normal)
  * `__source__`: 로그 출처 (WAF / IDS)

---

## 🧪 Data Preprocessing

* NaN 처리:

  * `payload`, `method`, `label_attack` → 제거
  * `__source__` → `UNKNOWN_SOURCE` 대체
* 중복 제거:

  ```
  hash = MD5(__source__ + payload)
  ```
* Stratified Split:

  ```
  label_attack + method 기준
  ```

---

## 📈 Model Performance (Example)

| Metric   | Score  |
| -------- | ------ |
| Accuracy | ~0.999 |
| Macro F1 | ~0.999 |

> 일부 클래스는 데이터 불균형으로 인해 성능 저하 가능

---

## 🚀 How to Run

### 1. 환경 설정

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. 데이터 전처리

```bash
python data_preprocessing/excel_clean_dedup_split_622.py
```

### 3. 학습 실행

```bash
python models/bert_cls_lr_lstm_method_source_labelattack.py
```

---

## 📌 Key Insights

* 단순 텍스트 기반 탐지를 넘어 **로그 출처(**source**)까지 반영**하면 성능이 향상됨
* Method 분류를 중간 단계로 두는 것이 공격 탐지 정확도 향상에 기여
* LSTM을 통한 시퀀스 학습은 시간적 패턴 탐지에 효과적

---

## ⚠️ Notes

* 데이터 및 모델 파일은 `.gitignore`에 의해 업로드되지 않음
* GPU 사용 권장 (BERT embedding 단계)
* 클래스 불균형 문제 존재

---

## 👨‍💻 Author

* 오세창 (Information Security)
* BOB 13기 취약점 분석 트랙

---

## 📜 License

This project is for research and educational purposes only.
