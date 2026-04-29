import pandas as pd

# 파일 경로
file_path = "mnt/data/merged_IDS_WAF_raw_same_del.en.xlsx"

# 엑셀 로드
df = pd.read_excel(file_path)

# method 컬럼 유니크 값 출력
methods = df["method"].dropna().unique()

print("=== method 종류 ===")
for m in methods:
    print(m)

print("\n총 개수:", len(methods))


import pandas as pd

file_path = "mnt/data/merged_IDS_WAF_raw_same_del.en.xlsx"
df = pd.read_excel(file_path)

print("=== method 종류 + 개수 ===")
print(df["method"].value_counts())