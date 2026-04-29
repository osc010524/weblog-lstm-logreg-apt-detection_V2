# -*- coding: utf-8 -*-
"""
학습/검증 전용

payload -> BERT(CLS) 임베딩

Stage1:
    CLS -> Logistic Regression -> method

Stage2:
    [CLS + onehot(pred_method) + onehot(__source__) + scaled_log_time]
        -> Sequence Window
        -> LSTM
        -> label_attack
"""

import os
import json
import warnings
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

ARTS_DIR   = Path("0428/model_artifacts_lstm")
CACHE_EMB  = Path("0428/cache_payload_cls_embeds_trainval.npz")

MODEL_NAME = "klue/bert-base"
MAX_LEN    = 128
BATCH      = 64
SEED       = 42

SEQ_LEN    = 10
SEQ_STRIDE = 1

LSTM_HIDDEN_DIM = 128
LSTM_NUM_LAYERS = 2
LSTM_DROPOUT    = 0.2

EPOCHS     = 10
LR         = 1e-3
TRAIN_BATCH_SIZE = 256

os.makedirs(ARTS_DIR, exist_ok=True)
np.random.seed(SEED)

# =========================
# 라이브러리
# =========================
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from transformers import AutoTokenizer, AutoModel

from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, f1_score
from joblib import dump

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# =========================
# OneHotEncoder 호환
# =========================
def make_onehot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

# =========================
# 데이터 로드
# =========================
def load_dataset(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, low_memory=False, encoding="utf-8-sig")

    required = [
        "payload",
        "method",
        "label_attack",
        "__source__",
        "event_time"
    ]

    for c in required:
        if c not in df.columns:
            raise ValueError(f"누락 컬럼: {c} | 파일: {path}")

    df["payload"] = df["payload"].fillna("").astype(str)
    df["method"] = df["method"].fillna("").astype(str)
    df["label_attack"] = df["label_attack"].fillna("").astype(str)
    df["__source__"] = df["__source__"].fillna("UNKNOWN_SOURCE").astype(str)

    df["event_time"] = pd.to_datetime(df["event_time"], errors="coerce")

    before = len(df)
    df = df.dropna(subset=["event_time"]).reset_index(drop=True)
    after = len(df)

    if before != after:
        print(f"{path} | event_time 변환 실패 제거: {before - after}개")

    return df

print("학습/검증 파일 로드 중...")
train_df = load_dataset(TRAIN_PATH)
val_df   = load_dataset(VAL_PATH)

train_df["__split__"] = "train"
val_df["__split__"]   = "val"

all_df = pd.concat([train_df, val_df], axis=0, ignore_index=True)

# 시간 순서 정렬
all_df = all_df.sort_values(["__split__", "event_time"]).reset_index(drop=True)

# =========================
# BERT CLS 임베딩
# =========================
@torch.no_grad()
def compute_cls_embeddings(texts, tokenizer, model):
    model.eval().to(DEVICE)

    cls_list = []

    for i in tqdm(range(0, len(texts), BATCH), desc="BERT 임베딩 계산"):
        batch = texts[i:i + BATCH]

        enc = tokenizer(
            batch,
            padding="max_length",
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt"
        )

        input_ids = enc["input_ids"].to(DEVICE)
        attention_mask = enc["attention_mask"].to(DEVICE)

        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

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

time_tr = all_df.loc[mask_train, "event_time"].values
time_va = all_df.loc[mask_val,   "event_time"].values

# =========================
# 시간 특성 생성
# =========================
def build_time_feature(train_times, val_times):
    train_times = pd.to_datetime(train_times)
    val_times = pd.to_datetime(val_times)

    base_time = train_times.min()

    tr_sec = (train_times - base_time).total_seconds().to_numpy().reshape(-1, 1)
    va_sec = (val_times - base_time).total_seconds().to_numpy().reshape(-1, 1)

    tr_sec = np.maximum(tr_sec, 0)
    va_sec = np.maximum(va_sec, 0)

    tr_log = np.log1p(tr_sec)
    va_log = np.log1p(va_sec)

    scaler = StandardScaler()
    T_tr = scaler.fit_transform(tr_log)
    T_va = scaler.transform(va_log)

    return T_tr, T_va, scaler, base_time

# =========================
# 평가 함수
# =========================
def evaluate(y_true, y_pred, title=""):
    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, average="macro")

    print("=" * 80)
    print(f"[{title}] Accuracy={acc:.4f} | Macro-F1={mf1:.4f}")
    print("-" * 80)
    print(classification_report(y_true, y_pred, digits=4))

    return acc, mf1

# =========================
# Stage1 LR 학습 함수
# =========================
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
# Stage1: method 분류
# =========================
print("\nStage1: method 분류 (LR)")

method_clf = train_lr(Xtr, ytr_method)

pred_va_method = method_clf.predict(Xva)

evaluate(yva_method, pred_va_method, "Stage1(method)-VAL")

# =========================
# Stage2 Feature 생성
# =========================
print("\nStage2 Feature 생성")
print("입력: CLS + onehot(pred_method) + onehot(__source__) + scaled_log_time")

# method one-hot
enc_method = make_onehot_encoder()

M_tr = enc_method.fit_transform(ytr_method.reshape(-1, 1))       # train은 GOLD method
M_va = enc_method.transform(pred_va_method.reshape(-1, 1))       # val은 Stage1 예측 method

# source one-hot
enc_source = make_onehot_encoder()

S_tr = enc_source.fit_transform(src_tr.reshape(-1, 1))
S_va = enc_source.transform(src_va.reshape(-1, 1))

# time feature
T_tr, T_va, time_scaler, base_time = build_time_feature(time_tr, time_va)

# 최종 step feature
Xtr_step = np.hstack([Xtr, M_tr, S_tr, T_tr])
Xva_step = np.hstack([Xva, M_va, S_va, T_va])

print(f"CLS dim       : {Xtr.shape[1]}")
print(f"Method OH dim : {M_tr.shape[1]}")
print(f"Source OH dim : {S_tr.shape[1]}")
print(f"Time dim      : {T_tr.shape[1]}")
print(f"Step dim      : {Xtr_step.shape[1]}")
print(f"Base time     : {base_time}")

# =========================
# label_attack 라벨 인코딩
# =========================
label_enc = LabelEncoder()
ytr_la_enc = label_enc.fit_transform(ytr_la)
yva_la_enc = label_enc.transform(yva_la)

num_classes = len(label_enc.classes_)

print("\nlabel_attack classes:")
for i, c in enumerate(label_enc.classes_):
    print(f"{i}: {c}")

# =========================
# Sequence 생성
# =========================
def build_sequences(X, y, seq_len=10, stride=1):
    X_seq = []
    y_seq = []

    for start in range(0, len(X) - seq_len + 1, stride):
        end = start + seq_len
        X_seq.append(X[start:end])
        y_seq.append(y[end - 1])

    return np.asarray(X_seq, dtype=np.float32), np.asarray(y_seq, dtype=np.int64)

Xtr_seq, ytr_seq = build_sequences(
    Xtr_step,
    ytr_la_enc,
    seq_len=SEQ_LEN,
    stride=SEQ_STRIDE
)

Xva_seq, yva_seq = build_sequences(
    Xva_step,
    yva_la_enc,
    seq_len=SEQ_LEN,
    stride=SEQ_STRIDE
)

print("\nSequence shape")
print(f"Train X: {Xtr_seq.shape} | y: {ytr_seq.shape}")
print(f"Val   X: {Xva_seq.shape} | y: {yva_seq.shape}")

# =========================
# Dataset / DataLoader
# =========================
class SequenceDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_loader = DataLoader(
    SequenceDataset(Xtr_seq, ytr_seq),
    batch_size=TRAIN_BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    SequenceDataset(Xva_seq, yva_seq),
    batch_size=TRAIN_BATCH_SIZE,
    shuffle=False
)

# =========================
# LSTM 모델
# =========================
class LSTMClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, num_classes, dropout=0.2):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        logits = self.fc(last)
        return logits

input_dim = Xtr_seq.shape[2]

model = LSTMClassifier(
    input_dim=input_dim,
    hidden_dim=LSTM_HIDDEN_DIM,
    num_layers=LSTM_NUM_LAYERS,
    num_classes=num_classes,
    dropout=LSTM_DROPOUT
).to(DEVICE)

# class weight
classes = np.unique(ytr_seq)
cw = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=ytr_seq
)

class_weights = torch.tensor(cw, dtype=torch.float32).to(DEVICE)

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# =========================
# LSTM 학습 / 평가 루프
# =========================
def run_epoch(model, loader, train=True):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    all_preds = []
    all_labels = []

    for xb, yb in loader:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)

        if train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(train):
            logits = model(xb)
            loss = criterion(logits, yb)

            if train:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * xb.size(0)

        preds = torch.argmax(logits, dim=1)

        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(yb.detach().cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    mf1 = f1_score(all_labels, all_preds, average="macro")

    return avg_loss, acc, mf1, np.array(all_labels), np.array(all_preds)

print("\nStage2: LSTM 학습 시작")

best_val_f1 = -1.0
best_model_path = ARTS_DIR / "stage2_label_attack_lstm.pt"

for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc, tr_f1, _, _ = run_epoch(model, train_loader, train=True)
    va_loss, va_acc, va_f1, _, _ = run_epoch(model, val_loader, train=False)

    print(
        f"[Epoch {epoch:02d}] "
        f"Train Loss={tr_loss:.4f} Acc={tr_acc:.4f} Macro-F1={tr_f1:.4f} | "
        f"Val Loss={va_loss:.4f} Acc={va_acc:.4f} Macro-F1={va_f1:.4f}"
    )

    if va_f1 > best_val_f1:
        best_val_f1 = va_f1
        torch.save(model.state_dict(), best_model_path)

# =========================
# Best 모델 로드 후 최종 평가
# =========================
model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))

_, _, _, y_true_enc, y_pred_enc = run_epoch(model, val_loader, train=False)

y_true = label_enc.inverse_transform(y_true_enc)
y_pred = label_enc.inverse_transform(y_pred_enc)

evaluate(y_true, y_pred, "Stage2(label_attack)-LSTM-VAL")

# =========================
# 아티팩트 저장
# =========================
print("\n아티팩트 저장 중...")

dump(method_clf, ARTS_DIR / "stage1_method_lr.joblib")
dump(enc_method, ARTS_DIR / "stage2_method_onehot_encoder.joblib")
dump(enc_source, ARTS_DIR / "stage2_source_onehot_encoder.joblib")
dump(time_scaler, ARTS_DIR / "stage2_time_scaler.joblib")
dump(label_enc, ARTS_DIR / "stage2_label_attack_label_encoder.joblib")

meta = {
    "train_rows": int(mask_train.sum()),
    "val_rows": int(mask_val.sum()),
    "train_sequences": int(len(Xtr_seq)),
    "val_sequences": int(len(Xva_seq)),
    "pipeline": [
        "BERT(CLS)",
        "Stage1: LR -> method",
        "Stage2: [CLS + onehot(pred_method) + onehot(__source__) + scaled_log_time] -> Sequence Window -> LSTM -> label_attack"
    ],
    "model_name": MODEL_NAME,
    "params": {
        "MAX_LEN": MAX_LEN,
        "BATCH": BATCH,
        "SEED": SEED,
        "DEVICE": DEVICE,
        "SEQ_LEN": SEQ_LEN,
        "SEQ_STRIDE": SEQ_STRIDE,
        "LSTM_HIDDEN_DIM": LSTM_HIDDEN_DIM,
        "LSTM_NUM_LAYERS": LSTM_NUM_LAYERS,
        "LSTM_DROPOUT": LSTM_DROPOUT,
        "EPOCHS": EPOCHS,
        "LR": LR,
        "TRAIN_BATCH_SIZE": TRAIN_BATCH_SIZE
    },
    "feature_dims": {
        "cls_dim": int(Xtr.shape[1]),
        "method_onehot_dim": int(M_tr.shape[1]),
        "source_onehot_dim": int(S_tr.shape[1]),
        "time_dim": int(T_tr.shape[1]),
        "step_total_dim": int(Xtr_step.shape[1]),
        "lstm_input_dim": int(input_dim)
    },
    "columns": {
        "text": "payload",
        "stage1_target": "method",
        "stage2_target": "label_attack",
        "source_feature": "__source__",
        "time_feature": "event_time"
    },
    "time_feature_processing": {
        "base_time": str(base_time),
        "seconds_since_base": True,
        "log1p": True,
        "standard_scaler_fit_on": "train"
    },
    "cache": str(CACHE_EMB),
    "artifacts": {
        "stage1_method_lr": str(ARTS_DIR / "stage1_method_lr.joblib"),
        "stage2_lstm": str(best_model_path),
        "method_encoder": str(ARTS_DIR / "stage2_method_onehot_encoder.joblib"),
        "source_encoder": str(ARTS_DIR / "stage2_source_onehot_encoder.joblib"),
        "time_scaler": str(ARTS_DIR / "stage2_time_scaler.joblib"),
        "label_encoder": str(ARTS_DIR / "stage2_label_attack_label_encoder.joblib")
    }
}

with open(ARTS_DIR / "train_val_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print("\n✅ 학습/검증 완료.")
print(f"아티팩트 저장 위치: {ARTS_DIR}")
print(f"Best Val Macro-F1: {best_val_f1:.4f}")