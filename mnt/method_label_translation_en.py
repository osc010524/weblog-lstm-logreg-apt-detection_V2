import pandas as pd
from pathlib import Path

# =========================
# 경로
# =========================
INPUT_PATH  = Path("mnt/data/merged_IDS_WAF_raw_same_del.xlsx")
OUTPUT_PATH = Path("mnt/data/merged_IDS_WAF_raw_same_del.en.xlsx")

# =========================
# 1차: 한국어 method → 영어 method 번역 매핑
# =========================
METHOD_MAP = {
    "HTTP 메소드 제한 탐지": "HTTP Method Restriction Violation Detection",
    "HTTP 비정상 요청 탐지": "Abnormal HTTP Request Detection",
    "SQL 인젝션": "SQL Injection Detection",
    "문자셋 제한 탐지": "Character Encoding Restriction Detection",
    "스캐너/프록시/스팸봇 탐지": "Scanner, Proxy, and Spam Bot Detection",
    "코멘트 클로킹": "Comment Cloaking Detection",
    "크로스 사이트 스크립트": "Cross-Site Scripting (XSS) Detection",
}

# =========================
# 2차: 세부 IDS/WAF 라벨 → 통합 method 라벨
# =========================
METHOD_UNIFY_MAP = {
    # =========================
    # SQL Injection
    # =========================
    "ET WEB_SERVER Possible SQL Injection Attempt SELECT FROM": "SQL Injection Detection",
    "ET WEB_SERVER SQL Injection Select Sleep Time Delay": "SQL Injection Detection",
    "ET WEB_SERVER Possible SQL Injection Attempt UNION SELECT": "SQL Injection Detection",
    "ET WEB_SERVER MYSQL SELECT CONCAT SQL Injection Attempt": "SQL Injection Detection",
    "SQL Injection Detection": "SQL Injection Detection",

    # =========================
    # Scanner / Bot / Recon
    # =========================
    "ET SCAN Nmap Scripting Engine User-Agent Detected (Nmap Scripting Engine)": "Scanner, Proxy, and Spam Bot Detection",
    "ET SCAN Suspicious inbound to mySQL port 3306": "Scanner, Proxy, and Spam Bot Detection",
    "ET SCAN Suspicious inbound to MSSQL port 1433": "Scanner, Proxy, and Spam Bot Detection",
    "ET SCAN Suspicious inbound to Oracle SQL port 1521": "Scanner, Proxy, and Spam Bot Detection",
    "ET SCAN Suspicious inbound to PostgreSQL port 5432": "Scanner, Proxy, and Spam Bot Detection",
    "ET SCAN Suspicious inbound to mSQL port 4333": "Scanner, Proxy, and Spam Bot Detection",
    "ET SCAN NMAP OS Detection Probe": "Scanner, Proxy, and Spam Bot Detection",
    "ET SCAN Potential FTP Brute-Force attempt response": "Scanner, Proxy, and Spam Bot Detection",
    "ET SCAN Potential SSH Scan": "Scanner, Proxy, and Spam Bot Detection",
    "ET SCAN Potential VNC Scan 5800-5820": "Scanner, Proxy, and Spam Bot Detection",
    "ET SCAN Potential VNC Scan 5900-5920": "Scanner, Proxy, and Spam Bot Detection",
    "GPL FTP LIST directory traversal attempt": "Scanner, Proxy, and Spam Bot Detection",
    "ET POLICY curl User-Agent Outbound": "Scanner, Proxy, and Spam Bot Detection",
    "ET P2P MS WUDO Peer Sync": "Scanner, Proxy, and Spam Bot Detection",
    "ET POLICY Windows Update P2P Activity": "Scanner, Proxy, and Spam Bot Detection",
    "ET POLICY GNU/Linux YUM User-Agent Outbound likely related to package management": "Scanner, Proxy, and Spam Bot Detection",
    "Scanner, Proxy, and Spam Bot Detection": "Scanner, Proxy, and Spam Bot Detection",

    # =========================
    # Cross-Site Scripting (XSS)
    # =========================
    "Cross-Site Scripting (XSS) Detection": "Cross-Site Scripting (XSS) Detection",
    "ET WEB_SERVER Script tag in URI Possible Cross Site Scripting Attempt": "Cross-Site Scripting (XSS) Detection",

    # =========================
    # Abnormal HTTP / Exploit
    # =========================
    "ET EXPLOIT Apache log4j RCE Attempt - lower/upper TCP Bypass (CVE-2021-44228)": "Abnormal HTTP Request Detection",
    "ET HUNTING Possible Apache log4j RCE Attempt - Any Protocol upper Bypass (CVE-2021-44228)": "Abnormal HTTP Request Detection",
    "ET HUNTING Possible Apache log4j RCE Attempt - Any Protocol lower Bypass (CVE-2021-44228)": "Abnormal HTTP Request Detection",
    "Abnormal HTTP Request Detection": "Abnormal HTTP Request Detection",

    # =========================
    # Character Encoding
    # =========================
    "Character Encoding Restriction Detection": "Character Encoding Restriction Detection",

    # =========================
    # HTTP Method
    # =========================
    "HTTP Method Restriction Violation Detection": "HTTP Method Restriction Violation Detection",

    # =========================
    # Comment Cloaking
    # =========================
    "Comment Cloaking Detection": "Comment Cloaking Detection",
}

# =========================
# 파일 로드
# =========================
def load_file(path: Path):
    if path.suffix.lower() in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    return pd.read_csv(path, encoding="utf-8-sig")

df = load_file(INPUT_PATH)

print("원본 method 분포:")
print(df["method"].value_counts())

# =========================
# method 변환
# 1) 한국어 → 영어
# 2) 세부 라벨 → 통합 라벨
# =========================
df["method"] = df["method"].map(METHOD_MAP).fillna(df["method"])
df["method"] = df["method"].map(METHOD_UNIFY_MAP).fillna(df["method"])

# =========================
# 누락 라벨 확인
# =========================
known_labels = set(METHOD_MAP.keys()) | set(METHOD_MAP.values()) | set(METHOD_UNIFY_MAP.keys()) | set(METHOD_UNIFY_MAP.values())
unknown_labels = sorted(set(df["method"].dropna().unique()) - set(METHOD_UNIFY_MAP.values()))

print("\n변환 후 method 분포:")
print(df["method"].value_counts())

if unknown_labels:
    print("\n⚠️ 통합되지 않은 라벨:")
    for label in unknown_labels:
        print(label)
else:
    print("\n✅ 모든 method 라벨이 통합 라벨로 정리됨")

# =========================
# 저장
# =========================
if OUTPUT_PATH.suffix.lower() in [".xlsx", ".xls"]:
    df.to_excel(OUTPUT_PATH, index=False)
else:
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

print("\n✅ method 번역 및 통합 완료")
print(f"저장 위치: {OUTPUT_PATH}")