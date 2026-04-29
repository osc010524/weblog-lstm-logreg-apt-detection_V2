## 페이로드 중복 제거 버전

import pandas as pd
from pathlib import Path

# ====== 1️⃣ 파일 경로 설정 ======
waf_path = Path("mnt/data/3-15-WAF-LBL.xlsx")
ids_path = Path("mnt/data/3-15-IDS-LBL.xlsx")
merged_path = Path("mnt/data/merged_IDS_WAF_raw_same_del.xlsx")

# ====== 2️⃣ 파일 읽기 ======
print("Loading Excel files...")
df_waf = pd.read_excel(waf_path)
df_ids = pd.read_excel(ids_path)

# ====== 3️⃣ 출처 구분 컬럼 추가 ======
df_waf["__source__"] = "WAF"
df_ids["__source__"] = "IDS"

# ====== 4️⃣ 소스별 중복 제거 ======
# 기본 키 후보: payload가 있으면 payload 기준, 없으면 전체 컬럼 기준
# 필요 시 ["payload", "request", "message"] 등 확장 가능
KEY_CANDIDATES = [
        "payload",
        "method",
        "label_attack",
        "__source__",
        "event_time"
    ]

def drop_dups_per_source(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    df = df.copy()
    before = len(df)
    # 중복 기준 결정
    subset_cols = [c for c in KEY_CANDIDATES if c in df.columns]
    if not subset_cols:
        # payload가 없으면 전체 컬럼 기준(출처 컬럼 제외)
        subset_cols = [c for c in df.columns if c != "__source__"]
    # 중복 제거
    df = df.drop_duplicates(subset=subset_cols, keep="first").reset_index(drop=True)
    after = len(df)
    print(f"[{source_name}] 중복 제거: {before} -> {after} (기준: {subset_cols})")
    return df

df_waf = drop_dups_per_source(df_waf, "WAF")
df_ids = drop_dups_per_source(df_ids, "IDS")

# ====== 5️⃣ 병합 (컬럼 자동 정렬) ======
df_merged = pd.concat([df_waf, df_ids], ignore_index=True, sort=False)

# ====== 6️⃣ (선택) 병합 후에도 소스 내 중복이 섞여 있다면 한 번 더 안전하게 제거
#  - 동일 src 내 payload 중복 제거 (payload 없으면 전체 행 기준)
subset_cols = ["__source__"] + ([c for c in KEY_CANDIDATES if c in df_merged.columns] or [c for c in df_merged.columns if c != "__source__"])
before_all = len(df_merged)
df_merged = df_merged.drop_duplicates(subset=subset_cols, keep="first").reset_index(drop=True)
after_all = len(df_merged)
print(f"[MERGED] 소스+키 기준 재중복 제거: {before_all} -> {after_all} (기준: {subset_cols})")

# ====== 7️⃣ 저장 ======
df_merged.to_excel(merged_path, index=False)

print(f"✅ 병합 완료! 저장 경로: {merged_path}")
print(f"총 행 수: {len(df_merged):,}, 총 컬럼 수: {len(df_merged.columns)}")
print("출처별 샘플 수:")
print(df_merged['__source__'].value_counts())

# 미리보기
print(df_merged.head(5))
