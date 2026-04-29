# -*- coding: utf-8 -*-

import pandas as pd
from sklearn.model_selection import train_test_split
import hashlib
from pathlib import Path

# =========================
# 하드코딩 경로
# =========================
INPUT_PATH = Path("mnt/data/merged_IDS_WAF_raw_same_del.en.xlsx")

OUT_DIR = Path("mnt/data")
TRAIN_PATH = OUT_DIR / "merged_IDS_WAF_raw_same_del_train.xlsx"
VAL_PATH   = OUT_DIR / "merged_IDS_WAF_raw_same_del_val.xlsx"
TEST_PATH  = OUT_DIR / "merged_IDS_WAF_raw_same_del_test.xlsx"

SEED = 42

# =========================
# 필수 컬럼
# =========================
REQUIRED_COLS = [
    "payload",
    "method",
    "label_attack",
    "__source__"
]

# =========================
# 데이터 로드
# =========================
print("[1] 엑셀 파일 로드 중...")
df = pd.read_excel(INPUT_PATH)

print(f"원본 데이터 수: {len(df)}")
print(f"원본 컬럼: {list(df.columns)}")

# =========================
# 필수 컬럼 체크
# =========================
print("\n[2] 필수 컬럼 검사 중...")

for col in REQUIRED_COLS:
    if col not in df.columns:
        raise ValueError(f"누락 컬럼: {col}")

print("필수 컬럼 모두 존재")

# =========================
# NaN 현황 출력
# =========================
print("\n[3] NaN 현황")
print(df[REQUIRED_COLS].isna().sum())

before_clean = len(df)

# =========================
# 제거 기준
# =========================
# payload      : 모델 입력이므로 비어 있으면 제거
# label_attack : 정답 라벨이므로 비어 있으면 제거
# method       : Stage1 정답이므로 비어 있으면 제거
# __source__   : source feature이므로 비어 있으면 UNKNOWN_SOURCE로 대체

print("\n[4] NaN 정제 기준 적용")

# 공백 문자열도 NaN처럼 처리
for col in REQUIRED_COLS:
    df[col] = df[col].replace(r"^\s*$", pd.NA, regex=True)

# 제거 대상: payload, method, label_attack
remove_cols = ["payload", "method", "label_attack"]

remove_mask = df[remove_cols].isna().any(axis=1)
removed_nan_df = df[remove_mask].copy()

print(f"NaN 때문에 제거될 행 수: {len(removed_nan_df)}")
print("제거 기준 컬럼별 NaN 수:")
print(df[remove_cols].isna().sum())

df = df[~remove_mask].copy()

# __source__는 제거하지 않고 대체
source_nan_count = df["__source__"].isna().sum()
df["__source__"] = df["__source__"].fillna("UNKNOWN_SOURCE")

print(f"__source__ NaN 대체 수: {source_nan_count}")

after_nan_clean = len(df)
print(f"NaN 정제 후 데이터 수: {after_nan_clean}")
print(f"NaN 정제로 제거된 수: {before_clean - after_nan_clean}")

# =========================
# 타입 통일
# =========================
print("\n[5] 문자열 타입 변환")

for col in REQUIRED_COLS:
    df[col] = df[col].astype(str)

# 앞뒤 공백 제거
for col in REQUIRED_COLS:
    df[col] = df[col].str.strip()

# =========================
# 중복 제거
# =========================
print("\n[6] 중복 제거 하지 않음")

# print("\n[6] 중복 제거")

# before_dedup = len(df)

# combined = df["__source__"] + "__" + df["payload"]
# df["__hash__"] = [
#     hashlib.md5(x.encode("utf-8")).hexdigest()
#     for x in combined
# ]

# dup_count = df["__hash__"].duplicated().sum()
# print(f"중복 행 수: {dup_count}")

# df = df.drop_duplicates("__hash__").reset_index(drop=True)

# after_dedup = len(df)
# print(f"중복 제거 후 데이터 수: {after_dedup}")
# print(f"중복 제거로 제거된 수: {before_dedup - after_dedup}")

# =========================
# 클래스 분포 출력
# =========================
print("\n[7] 전체 클래스 분포")
print("\nlabel_attack 분포:")
print(df["label_attack"].value_counts())

print("\nmethod 분포:")
print(df["method"].value_counts())

print("\n__source__ 분포:")
print(df["__source__"].value_counts())

# =========================
# Stratify Key 생성
# =========================
print("\n[8] stratify key 생성")

df["stratify_key"] = df["label_attack"] + "_" + df["method"]

key_counts = df["stratify_key"].value_counts()
rare_keys = key_counts[key_counts < 3]

if len(rare_keys) > 0:
    print("\n주의: 3개 미만 stratify_key 존재")
    print("해당 클래스는 6:2:2 stratify 분할에서 오류가 날 수 있음")
    print(rare_keys)

    print("\n희소 stratify_key는 label_attack 기준으로 fallback합니다.")
    stratify_col = "label_attack"
else:
    stratify_col = "stratify_key"

print(f"사용 stratify 기준: {stratify_col}")

# =========================
# 6:2:2 분할
# =========================
print("\n[9] Train / Val / Test = 6:2:2 분할")

train_df, temp_df = train_test_split(
    df,
    test_size=0.4,
    random_state=SEED,
    stratify=df[stratify_col]
)

temp_stratify = temp_df[stratify_col]

temp_counts = temp_stratify.value_counts()
if (temp_counts < 2).any():
    print("temp 내부 희소 클래스 존재 → 2차 분할은 label_attack 기준으로 fallback")
    second_stratify_col = "label_attack"
else:
    second_stratify_col = stratify_col

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=SEED,
    stratify=temp_df[second_stratify_col]
)

# =========================
# 보조 컬럼 제거
# =========================
drop_cols = ["__hash__", "stratify_key"]

train_df = train_df.drop(columns=drop_cols, errors="ignore")
val_df   = val_df.drop(columns=drop_cols, errors="ignore")
test_df  = test_df.drop(columns=drop_cols, errors="ignore")

# =========================
# 저장
# =========================
print("\n[10] 저장 중...")

train_df.to_excel(TRAIN_PATH, index=False)
val_df.to_excel(VAL_PATH, index=False)
test_df.to_excel(TEST_PATH, index=False)

# =========================
# 결과 출력
# =========================
total = len(train_df) + len(val_df) + len(test_df)

print("\n분할 완료")
print(f"Train: {len(train_df)} rows ({len(train_df) / total:.2%})")
print(f"Val  : {len(val_df)} rows ({len(val_df) / total:.2%})")
print(f"Test : {len(test_df)} rows ({len(test_df) / total:.2%})")

print("\n저장 경로")
print(f"Train: {TRAIN_PATH}")
print(f"Val  : {VAL_PATH}")
print(f"Test : {TEST_PATH}")

print("\nTrain label_attack 분포")
print(train_df["label_attack"].value_counts())

print("\nVal label_attack 분포")
print(val_df["label_attack"].value_counts())

print("\nTest label_attack 분포")
print(test_df["label_attack"].value_counts())