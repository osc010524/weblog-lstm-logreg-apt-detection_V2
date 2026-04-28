import pandas as pd
from pathlib import Path

# =========================
# 경로
# =========================
INPUT_PATH  = Path("mnt/data/merged_IDS_WAF_raw_same_del.xlsx")   # 입력 파일
OUTPUT_PATH = Path("mnt/data/merged_IDS_WAF_raw_same_del.en.xlsx")  # 출력 파일

# =========================
# method 번역 매핑
# =========================
METHOD_MAP = {
    "HTTP 메소드 제한 탐지": "HTTP Method Restriction Violation Detection",
    "HTTP 비정상 요청 탐지": "Abnormal HTTP Request Detection",
    "SQL 인젝션": "SQL Injection Detection",
    "문자셋 제한 탐지": "Character Encoding Restriction Detection",
    "스캐너/프록시/스팸봇 탐지": "Scanner, Proxy, and Spam Bot Detection",
    "코멘트 클로킹": "Comment Cloaking Detection"
}

# =========================
# 파일 로드
# =========================
def load_file(path: Path):
    if path.suffix.lower() in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    else:
        return pd.read_csv(path, encoding="utf-8-sig")

df = load_file(INPUT_PATH)

print("원본 method 분포:")
print(df["method"].value_counts())

# =========================
# method 변환
# =========================
df["method"] = df["method"].map(METHOD_MAP).fillna(df["method"])

# =========================
# 변환 확인
# =========================
print("\n변환 후 method 분포:")
print(df["method"].value_counts())

# =========================
# 저장
# =========================
if OUTPUT_PATH.suffix.lower() in [".xlsx", ".xls"]:
    df.to_excel(OUTPUT_PATH, index=False)
else:
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

print("\n✅ method 번역 완료")
print(f"저장 위치: {OUTPUT_PATH}")