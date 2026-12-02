import os
import re
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from langdetect import detect, DetectorFactory
from transformers import AutoTokenizer, AutoModelForSequenceClassification

DetectorFactory.seed = 42

MODEL_SOURCE = "Mapzoll/indoroberta-emotion-6class-id"
NEUTRAL_THRESHOLD = 0.55
MIN_NEUTRAL_PROB = 0.25
BATCH_SIZE = 32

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
]

EMOTION_TO_SENTIMENT = {
    "happy": "Positive",
    "love": "Positive",
    "anger": "Negative",
    "fear": "Negative",
    "sadness": "Negative",
    "neutral": "Neutral",
}

def is_english(text: str) -> bool:
    s = str(text).strip()
    if len(s) < 3:
        return False
    # Buang aksara non-Latin (Rusia, Hindi, Arab, CJK, dll.)
    if re.search(r"[\u0400-\u04FF\u0600-\u06FF\u0900-\u097F\u4E00-\u9FFF]", s):
        return False
    try:
        return detect(s) == "en"
    except Exception:
        return False

def fix_tinder_translation(text_id: str) -> str:
    fixed = str(text_id)
    for pattern, replacement in TINDER_GLOSSARY_FIX:
        fixed = re.sub(pattern, replacement, fixed, flags=re.IGNORECASE)
    return fixed

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Memuat model dari cache lokal ({device})...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_SOURCE)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_SOURCE)
model.to(device)
model.eval()

id2label = model.config.id2label
neutral_idx = next(k for k, v in id2label.items() if v.lower() == "neutral")

def predict_batch(texts, threshold=NEUTRAL_THRESHOLD, min_neutral_prob=MIN_NEUTRAL_PROB):
    all_emotions, all_scores, all_sentiments = [], [], []
    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Menganalisis ulang ulasan"):
        batch_texts = [str(t) for t in texts[i:i + BATCH_SIZE]]
        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        ).to(device)

        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()

        for p in probs:
            top_idx = int(np.argmax(p))
            top_lbl = id2label[top_idx].lower()
            top_prob = float(p[top_idx])
            neutral_prob = float(p[neutral_idx])

            if top_lbl != "neutral" and top_prob < threshold and neutral_prob >= min_neutral_prob:
                final_lbl = "neutral"
                final_score = neutral_prob
            else:
                final_lbl = top_lbl
                final_score = top_prob

            all_emotions.append(final_lbl)
            all_scores.append(round(final_score, 4))
            all_sentiments.append(EMOTION_TO_SENTIMENT.get(final_lbl, "Neutral"))

    return all_emotions, all_scores, all_sentiments

INPUT_CSV = "data/tinder_reviews_analyzed.csv"
df = pd.read_csv(INPUT_CSV)

# 1. Deteksi otomatis kolom teks terjemahan
text_col = next(c for c in ["text", "clean_text", "content", "review"] if c in df.columns)

# 2. Filter hanya ulasan berbahasa Inggris (buang Hindi, Rusia, Polandia, Portugis, dll.)
if "text_en" in df.columns:
    before = len(df)
    df = df[df["text_en"].apply(is_english)].reset_index(drop=True)
    print(f"Filter English-only: {before:,} -> {len(df):,} baris (dibuang {before - len(df)} non-Inggris)")

# 3. Perbaiki terjemahan konteks aplikasi Tinder
df[text_col] = df[text_col].apply(fix_tinder_translation)
print(f"Memproses {len(df):,} baris dari kolom '{text_col}'...")

# 4. Prediksi ulang 6 kelas emosi + Dual-Check Neutral Fallback
emotions, scores, sentiments = predict_batch(df[text_col].tolist())
df["emotion"] = emotions
df["emotion_score"] = scores
df["sentiment"] = sentiments

# 5. Simpan ke kedua salinan CSV sekaligus agar folder data/ & Streamlit sinkron
for path in [
    "data/tinder_reviews_analyzed.csv",
    "streamlit-empathetic-chatbot/tinder_reviews_analyzed.csv",
]:
    if os.path.exists(os.path.dirname(path)):
        df.to_csv(path, index=False)
        print(f"Tersimpan: {path}")

print("\nDistribusi Emosi Baru:")
print(df["emotion"].value_counts())
print("\nDistribusi Sentimen Baru:")
print(df["sentiment"].value_counts())