import os
import re
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from langdetect import detect, DetectorFactory
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    MarianTokenizer,
    MarianMTModel,
)

DetectorFactory.seed = 42

TARGET_N = 5000
EXISTING_CSV = "data/tinder_reviews_analyzed.csv"
RAW_CSV = "data/tinder_google_play_reviews-selected-columns.csv"

MODEL_NMT = "Helsinki-NLP/opus-mt-en-id"
MODEL_CLS = "Mapzoll/indoroberta-emotion-6class-id"
NEUTRAL_THRESHOLD = 0.55
MIN_NEUTRAL_PROB = 0.25

TINDER_GLOSSARY_FIX = [
    (r"\bpertandingan\b", "kecocokan"),
    (r"\bkorek api\b", "kecocokan"),
    (r"\brekening\b", "akun"),
    (r"\bemas merah muda\b", "Tinder Gold"),
    (r"\btinder emas\b", "Tinder Gold"),
    (r"\bduduk banteng\b", "omong kosong"),
    (r"\bpenipuan dan leleh\b", "penipuan dan akun palsu"),
    (r"\bmelarang akun\b", "memblokir akun"),
    (r"\bdilarang\b", "diblokir"),
    (r"\blarangan\b", "pemblokiran"),
    (r"\bmenggesek\b", "swipe"),
    (r"\bgesekan\b", "swipe"),
    (r"\bdukungan pelanggan\b", "layanan pelanggan"),
    (r"\btanpa alasan tepat\b", "tanpa alasan jelas"),
]

EMOTION_TO_SENTIMENT = {
    "happy": "Positive",
    "love": "Positive",
    "anger": "Negative",
    "fear": "Negative",
    "sadness": "Negative",
    "neutral": "Neutral",
}

def is_clean_english(text: str) -> bool:
    if not isinstance(text, str):
        return False
    s = re.sub(r"\s+", " ", text).strip()
    if len(s) < 8 or re.search(r"[\u0400-\u04FF\u0600-\u06FF\u0900-\u097F\u4E00-\u9FFF]", s):
        return False
    if len(re.findall(r"[A-Za-z]", s)) < 5:
        return False
    try:
        return detect(s) == "en"
    except Exception:
        return False

def fix_tinder_translation(text_id: str) -> str:
    fixed = str(text_id)
    for pattern, replacement in TINDER_GLOSSARY_FIX:
        fixed = re.sub(pattern, replacement, fixed, flags=re.IGNORECASE)
    return re.sub(r"([.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), fixed)

# 1. Muat data yang sudah ada dari notebook/CSV & kurasi English-only
df_existing = pd.read_csv(EXISTING_CSV) if os.path.exists(EXISTING_CSV) else pd.DataFrame()
if not df_existing.empty and "text_en" in df_existing.columns:
    df_existing = df_existing[df_existing["text_en"].apply(is_clean_english)].copy()
    df_existing["text"] = df_existing["text"].astype(str).apply(fix_tinder_translation)
    df_existing["_norm_en"] = df_existing["text_en"].astype(str).str.lower().str.strip()
    df_existing = df_existing.drop_duplicates(subset=["_norm_en"]).reset_index(drop=True)

current_n = len(df_existing)
needed_n = max(0, TARGET_N - current_n)
print(f"Data existing English-only: {current_n:,} | Kekurangan ke 5.000: {needed_n:,}")

# 2. Ambil kekurangan baris dari raw Kaggle (khusus English-only & belum ada di existing)
if needed_n > 0:
    df_raw = pd.read_csv(RAW_CSV, low_memory=False)
    raw_text_col = next(c for c in ["content", "text", "review", "ulasan"] if c in df_raw.columns)
    df_raw["_clean_en"] = (
    df_raw[raw_text_col]
    .fillna("")
    .map(lambda x: re.sub(r"\s+", " ", "" if pd.isna(x) else str(x)).strip())
)
    df_raw["_norm_en"] = df_raw["_clean_en"].str.lower()

    seen_en = set(df_existing["_norm_en"]) if not df_existing.empty else set()
    df_raw = df_raw[~df_raw["_norm_en"].isin(seen_en)].drop_duplicates(subset=["_norm_en"])
    df_shuffled = df_raw.sample(frac=1.0, random_state=42).reset_index(drop=True)

    picked_idx = []
    for idx, row in tqdm(df_shuffled.iterrows(), total=len(df_shuffled), desc="Kurasi tambahan EN-only"):
        if is_clean_english(row["_clean_en"]):
            picked_idx.append(idx)
            if len(picked_idx) >= needed_n:
                break

    df_add = df_shuffled.loc[picked_idx].copy().reset_index(drop=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Translasi EN -> ID untuk data tambahan saja
    tok_nmt = MarianTokenizer.from_pretrained(MODEL_NMT)
    mod_nmt = MarianMTModel.from_pretrained(MODEL_NMT).to(device).eval()
    en_add = df_add["_clean_en"].tolist()
    id_add = []
    for i in tqdm(range(0, len(en_add), 32), desc="Translate data tambahan"):
        enc = tok_nmt(en_add[i:i+32], return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        with torch.no_grad():
            gen = mod_nmt.generate(**enc, max_new_tokens=256)
        id_add.extend([fix_tinder_translation(t) for t in tok_nmt.batch_decode(gen, skip_special_tokens=True)])
    del mod_nmt, tok_nmt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Klasifikasi 6 emosi IndoRoBERTa untuk data tambahan saja
    tok_cls = AutoTokenizer.from_pretrained(MODEL_CLS)
    mod_cls = AutoModelForSequenceClassification.from_pretrained(MODEL_CLS).to(device).eval()
    id2label = mod_cls.config.id2label
    neutral_idx = next(k for k, v in id2label.items() if v.lower() == "neutral")

    emos, scores, sents = [], [], []
    for i in tqdm(range(0, len(id_add), 32), desc="Prediksi emosi data tambahan"):
        enc = tok_cls(id_add[i:i+32], return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        with torch.no_grad():
            probs = torch.softmax(mod_cls(**enc).logits, dim=-1).cpu().numpy()
        for p in probs:
            top_idx = int(np.argmax(p))
            top_lbl = id2label[top_idx].lower()
            top_prob = float(p[top_idx])
            neutral_prob = float(p[neutral_idx])
            if top_lbl != "neutral" and top_prob < NEUTRAL_THRESHOLD and neutral_prob >= MIN_NEUTRAL_PROB:
                lbl, sc = "neutral", neutral_prob
            else:
                lbl, sc = top_lbl, top_prob
            emos.append(lbl)
            scores.append(round(sc, 4))
            sents.append(EMOTION_TO_SENTIMENT.get(lbl, "Neutral"))

date_col = next(
    (c for c in ["at", "timestamp", "date", "created_at", "reviewCreatedVersion"] if c in df_add.columns),
    None,
)
raw_dates = df_add[date_col] if date_col else pd.Series([""] * len(df_add))
parsed_dt = pd.to_datetime(raw_dates, errors="coerce", utc=True).dt.tz_localize(None)

df_add_final = pd.DataFrame({
    "id": [f"tinder_add_{i+1:04d}" for i in range(len(df_add))],
    "username": df_add["userName"] if "userName" in df_add.columns else "A Google user",
    "score": pd.to_numeric(df_add["score"], errors="coerce").fillna(0).astype(int) if "score" in df_add.columns else 0,
    "text_en": en_add,
    "text": id_add,
    "timestamp": raw_dates.astype(str),
    "tanggal": parsed_dt.dt.strftime("%Y-%m-%d").fillna("-"),
    "emotion": emos,
    "emotion_score": scores,
    "sentiment": sents,
    "source_keyword": "Tinder Play Store Review (Curated EN-ID 5k)",
    "_norm_en": df_add["_norm_en"],
})
    df_final = pd.concat([df_existing, df_add_final], ignore_index=True).head(TARGET_N)
else:
    df_final = df_existing.head(TARGET_N).copy()

if "_norm_en" in df_final.columns:
    df_final = df_final.drop(columns=["_norm_en"])
if "timestamp" in df_final.columns:
    df_final["tanggal"] = pd.to_datetime(df_final["timestamp"], errors="coerce", utc=True).dt.tz_localize(None).dt.strftime("%Y-%m-%d").fillna("-")

for path in [
    "data/tinder_reviews_analyzed.csv",
    "streamlit-empathetic-chatbot/tinder_reviews_analyzed.csv",
]:
    if os.path.exists(os.path.dirname(path)):
        df_final.to_csv(path, index=False)
        print(f"Tersimpan: {path}")

print("Total data akhir:", len(df_final))
print(df_final["emotion"].value_counts())