# -*- coding: utf-8 -*-
"""
학습/검증 전용 (사전 분할된 8:2 CSV 사용)

payload -> BERT(CLS) 임베딩

Stage1:
    CLS -> LR -> method

Stage2:
    [CLS + onehot(pred_method) + onehot(__source__)] -> LR -> label_attack
"""

import os, json, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# =========================
# 하드코딩 파라미터
# =========================
TRAIN_PATH = Path("mnt/data/merged_IDS_WAF_raw_same_del_train.xlsx")
VAL_PATH   = Path("mnt/data/merged_IDS_WAF_raw_same_del_val.xlsx")

ARTS_DIR   = Path("0428/model_artifacts")
CACHE_EMB  = Path("0428/cache_payload_cls_embeds_trainval.npz")

MODEL_NAME = "klue/bert-base"
MAX_LEN    = 128
BATCH      = 64
SEED       = 42

os.makedirs(ARTS_DIR, exist_ok=True)
np.random.seed(SEED)

# =========================
# 라이브러리
# =========================
import torch
from transformers import AutoTokenizer, AutoModel

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, f1_score
from joblib import dump

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# OneHotEncoder 호환 함수
# =========================
def make_onehot_encoder():
    """
    sklearn 버전에 따라 sparse / sparse_output 파라미터명이 다르므로 호환 처리
    """
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

# =========================
# 데이터 로드
# =========================
def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)

    required = ["payload", "method", "label_attack", "__source__"]

    for c in required:
        if c not in df.columns:
            raise ValueError(f"누락 컬럼: {c} | 파일: {path}")

    df["payload"] = df["payload"].astype(str)
    df["method"] = df["method"].astype(str)
    df["label_attack"] = df["label_attack"].astype(str)
    df["__source__"] = df["__source__"].astype(str)

    return df

print("학습/검증 파일 로드 중...")
train_df = load_dataset(TRAIN_PATH)
val_df   = load_dataset(VAL_PATH)

train_df["__split__"] = "train"
val_df["__split__"]   = "val"

all_df = pd.concat([train_df, val_df], axis=0, ignore_index=True)

# =========================
# BERT CLS 임베딩
# =========================
@torch.no_grad()
def compute_cls_embeddings(texts, tokenizer, model):
    model.eval().to(DEVICE)

    cls_list = []

    for i in tqdm(range(0, len(texts), BATCH), desc="BERT 임베딩 계산"):
        batch = texts[i:i+BATCH]

        enc = tokenizer(
            batch,
            padding="max_length",
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt"
        )

        input_ids = enc["input_ids"].to(DEVICE)
        attention_mask = enc["attention_mask"].to(DEVICE)

        out = model(input_ids=input_ids, attention_mask=attention_mask)

        cls = out.last_hidden_state[:, 0, :].detach().cpu().numpy()
        cls_list.append(cls)

    return np.concatenate(cls_list, axis=0)

def get_or_build_embeddings(df: pd.DataFrame) -> np.ndarray:
    if CACHE_EMB.exists():
        try:
            cache = np.load(CACHE_EMB)

            if int(cache["n"]) == len(df):
                print("임베딩 캐시 로드")
                return cache["emb"]

        except Exception:
            pass

    print("임베딩 새로 계산")

    tok = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    mdl = AutoModel.from_pretrained(MODEL_NAME)

    emb = compute_cls_embeddings(df["payload"].tolist(), tok, mdl)

    np.savez_compressed(CACHE_EMB, emb=emb, n=len(df))

    return emb

emb_all = get_or_build_embeddings(all_df)
assert emb_all.shape[0] == len(all_df)

# =========================
# Train / Val 분리
# =========================
mask_train = all_df["__split__"].values == "train"
mask_val   = all_df["__split__"].values == "val"

Xtr = emb_all[mask_train]
Xva = emb_all[mask_val]

ytr_method = all_df.loc[mask_train, "method"].values
yva_method = all_df.loc[mask_val,   "method"].values

ytr_la = all_df.loc[mask_train, "label_attack"].values
yva_la = all_df.loc[mask_val,   "label_attack"].values

src_tr = all_df.loc[mask_train, "__source__"].values
src_va = all_df.loc[mask_val,   "__source__"].values

# =========================
# 유틸
# =========================
def evaluate(y_true, y_pred, title=""):
    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, average="macro")

    print("=" * 80)
    print(f"[{title}] Accuracy={acc:.4f} | Macro-F1={mf1:.4f}")
    print("-" * 80)
    print(classification_report(y_true, y_pred, digits=4))

    return acc, mf1

def train_lr(X, y):
    classes = np.unique(y)

    cw = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y
    )

    cw_dict = {c: w for c, w in zip(classes, cw)}

    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("clf", LogisticRegression(
            max_iter=5000,
            class_weight=cw_dict,
            n_jobs=-1,
            solver="lbfgs"
        ))
    ])

    pipe.fit(X, y)

    return pipe

# =========================
# Stage 1: method 분류
# =========================
print("\nStage1: method 분류 (LR)")

method_clf = train_lr(Xtr, ytr_method)

pred_va_method = method_clf.predict(Xva)

evaluate(yva_method, pred_va_method, "Stage1(method)-VAL")

# =========================
# Stage 2: label_attack 분류
# =========================
print("\nStage2: label_attack 분류 (CLS + 예측 method + __source__)")

# method one-hot
enc_method = make_onehot_encoder()

M_tr = enc_method.fit_transform(ytr_method.reshape(-1, 1))        # train은 GOLD method 사용
M_va = enc_method.transform(pred_va_method.reshape(-1, 1))        # val은 Stage1 예측 method 사용

# source one-hot
enc_source = make_onehot_encoder()

S_tr = enc_source.fit_transform(src_tr.reshape(-1, 1))            # train 기준 fit
S_va = enc_source.transform(src_va.reshape(-1, 1))                # val은 transform만 수행

# 최종 Stage2 feature
Xtr2 = np.hstack([Xtr, M_tr, S_tr])
Xva2 = np.hstack([Xva, M_va, S_va])

print(f"CLS dim       : {Xtr.shape[1]}")
print(f"Method OH dim : {M_tr.shape[1]}")
print(f"Source OH dim : {S_tr.shape[1]}")
print(f"Stage2 dim    : {Xtr2.shape[1]}")

la_clf = train_lr(Xtr2, ytr_la)

pred_va_la = la_clf.predict(Xva2)

evaluate(yva_la, pred_va_la, "Stage2(label_attack)-VAL")

# =========================
# 모델 저장
# =========================
print("\n아티팩트 저장 중...")

dump(method_clf, ARTS_DIR / "stage1_method_lr.joblib")
dump(la_clf,    ARTS_DIR / "stage2_label_attack_lr.joblib")

dump(enc_method, ARTS_DIR / "stage2_method_onehot_encoder.joblib")
dump(enc_source, ARTS_DIR / "stage2_source_onehot_encoder.joblib")

meta = {
    "train_rows": int(mask_train.sum()),
    "val_rows": int(mask_val.sum()),
    "pipeline": [
        "BERT(CLS)",
        "Stage1: LR -> method",
        "Stage2: [CLS + onehot(pred_method) + onehot(__source__)] -> LR -> label_attack"
    ],
    "model_name": MODEL_NAME,
    "params": {
        "MAX_LEN": MAX_LEN,
        "BATCH": BATCH,
        "SEED": SEED,
        "DEVICE": DEVICE
    },
    "feature_dims": {
        "cls_dim": int(Xtr.shape[1]),
        "method_onehot_dim": int(M_tr.shape[1]),
        "source_onehot_dim": int(S_tr.shape[1]),
        "stage2_total_dim": int(Xtr2.shape[1])
    },
    "columns": {
        "text": "payload",
        "stage1_target": "method",
        "stage2_target": "label_attack",
        "source_feature": "__source__"
    },
    "cache": str(CACHE_EMB),
    "artifacts": {
        "stage1_method_lr": str(ARTS_DIR / "stage1_method_lr.joblib"),
        "stage2_label_attack_lr": str(ARTS_DIR / "stage2_label_attack_lr.joblib"),
        "method_encoder": str(ARTS_DIR / "stage2_method_onehot_encoder.joblib"),
        "source_encoder": str(ARTS_DIR / "stage2_source_onehot_encoder.joblib")
    }
}

with open(ARTS_DIR / "train_val_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print("\n✅ 학습/검증 완료.")
print(f"아티팩트 저장 위치: {ARTS_DIR}")