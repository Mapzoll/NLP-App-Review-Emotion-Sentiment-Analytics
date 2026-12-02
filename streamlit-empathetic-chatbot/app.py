import os
import re
import random
import requests
import pandas as pd
import altair as alt
import streamlit as st
import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    MarianTokenizer,
    MarianMTModel,
)
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
CANDIDATE_PATHS = [
    APP_DIR / "tinder_reviews_analyzed.csv",
    APP_DIR.parent / "data" / "tinder_reviews_analyzed.csv",
    APP_DIR / "data" / "tinder_reviews_analyzed.csv",
]
csv_path = next((p for p in CANDIDATE_PATHS if p.exists() and p.stat().st_size > 0), None)

# 1. KONFIGURASI HALAMAN & ENVIRONMENT
load_dotenv()

st.set_page_config(
    page_title="Cross-Lingual App Review Analytics | Tinder Play Store",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_CLS = "Mapzoll/indoroberta-emotion-6class-id"
MODEL_NMT = "Helsinki-NLP/opus-mt-en-id"
NEUTRAL_THRESHOLD = 0.55
MIN_NEUTRAL_PROB = 0.25
MODE_EN = "Inggris (Auto-Translate EN -> ID -> IndoRoBERTa)"
MODE_ID = "Langsung Indonesia (IndoRoBERTa)"

SENTIMENT_MAP = {
    "happy": "Positive",
    "joy": "Positive",
    "love": "Positive",
    "neutral": "Neutral",
    "anger": "Negative",
    "fear": "Negative",
    "sadness": "Negative",
    "sad": "Negative",
}

EMOTION_COLORS = {
    "anger": "#E74C3C",
    "sadness": "#3498DB",
    "fear": "#9B59B6",
    "neutral": "#95A5A6",
    "happy": "#2ECC71",
    "love": "#E91E63",
}

SENTIMENT_COLORS = {
    "Positive": "#2ECC71",
    "Neutral": "#95A5A6",
    "Negative": "#E74C3C",
}

STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan", "pada",
    "adalah", "saya", "aku", "anda", "kamu", "mereka", "kita", "kami", "tidak",
    "tak", "bukan", "bisa", "dapat", "akan", "sudah", "telah", "ada", "juga",
    "atau", "tapi", "tetapi", "namun", "karena", "jika", "kalau", "seperti",
    "hanya", "saja", "lebih", "sangat", "sekali", "banyak", "semua", "setiap",
    "aplikasi", "tinder", "nya", "pun", "jadi", "oleh", "dalam", "saat", "ketika",
    "harus", "masih", "belum", "lagi", "apa", "siapa", "bagaimana", "kenapa",
    "mengapa", "bahwa", "sebagai", "tersebut", "lain", "selalu", "pernah",
    "buat", "membuat", "mendapatkan", "mendapat", "punya", "memiliki", "orang",
}

SAMPLE_REVIEWS_EN = [
    "They banned my account for no reason right after I paid for Tinder Gold! Customer support refuses to reply and stole my money.",
    "Too many fake profiles and crypto scammers on this app lately. I am genuinely worried about my personal data and safety.",
    "I have been using this app for six months and barely got a single match. It really hurts my confidence and feels depressing.",
    "Great user interface and super smooth swiping experience! Met several fun and interesting people around my city this weekend.",
    "I met the love of my life on Tinder two years ago and we just got engaged last month. Forever grateful for this app!",
    "The app works like the previous version. Distance filter and profile verification settings are available in the main menu.",
]

SAMPLE_REVIEWS_ID = [
    "Akun saya diblokir sepihak tanpa alasan jelas padahal baru saja bayar langganan Tinder Gold! Layanan pelanggan tidak membalas sama sekali, benar-benar merugikan.",
    "Sekarang terlalu banyak akun palsu dan penipu berkedok investasi di aplikasi ini. Saya jadi takut data pribadi dan keamanan saya disalahgunakan.",
    "Sudah enam bulan memakai aplikasi ini tetapi hampir tidak pernah dapat kecocokan. Rasanya cukup mengecewakan dan bikin kurang percaya diri.",
    "Tampilan aplikasinya sangat rapi dan lancar saat digunakan! Akhir pekan ini saya senang sekali bisa berkenalan dengan beberapa orang baru yang seru.",
    "Saya bertemu pasangan hidup saya di Tinder dua tahun lalu dan bulan kemarin kami resmi bertunangan. Sangat bersyukur dan jatuh cinta dengan pengalaman ini.",
    "Aplikasi berjalan cukup standar seperti versi sebelumnya, fitur pengaturan jarak dan verifikasi profil tersedia di menu utama.",
]

# 2. LOADER MODEL & DATASET (CACHED)
@st.cache_resource(show_spinner="Memuat model Fine-Tuned IndoRoBERTa (6 Kelas Emosi)...")
def load_classifier():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CLS)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_CLS)
    model.eval()
    return tokenizer, model

@st.cache_resource(show_spinner="Memuat model Translasi EN -> ID (Helsinki-NLP/opus-mt-en-id)...")
def load_translator():
    tokenizer = MarianTokenizer.from_pretrained(MODEL_NMT)
    model = MarianMTModel.from_pretrained(MODEL_NMT)
    model.eval()
    return tokenizer, model

def resolve_default_dataset_path() -> str | None:
    app_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(app_dir)
    candidates = [
        os.path.join(app_dir, "tinder_reviews_analyzed.csv"),
        os.path.join(project_root, "data", "tinder_reviews_analyzed.csv"),
        os.path.join(app_dir, "data", "tinder_reviews_analyzed.csv"),
        "tinder_reviews_analyzed.csv",
        os.path.join("data", "tinder_reviews_analyzed.csv"),
        os.path.join("..", "data", "tinder_reviews_analyzed.csv"),
    ]
    for path in candidates:
        if os.path.exists(path) and os.path.getsize(path) > 0:
            return os.path.abspath(path)
    return None

def resolve_raw_dataset_path() -> str | None:
    candidates = [
        os.path.join("..", "data", "tinder_google_play_reviews-selected-columns.csv"),
        os.path.join("data", "tinder_google_play_reviews-selected-columns.csv"),
        "tinder_google_play_reviews-selected-columns.csv",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None

@st.cache_data(show_spinner="Menghitung statistik raw data Kaggle...")
def load_raw_dataset_stats(path: str) -> dict:
    df_raw_meta = pd.read_csv(path, usecols=["score", "at"], low_memory=False)
    total_rows = len(df_raw_meta)

    scores = pd.to_numeric(df_raw_meta["score"], errors="coerce").dropna()
    overall_rating = float(scores.mean()) if not scores.empty else 0.0

    dates = pd.to_datetime(df_raw_meta["at"], errors="coerce").dropna()
    if not dates.empty:
        date_range = f"{dates.min().strftime('%Y-%m-%d')} s/d {dates.max().strftime('%Y-%m-%d')}"
    else:
        date_range = "Tidak tersedia"

    return {
        "total_rows": total_rows,
        "overall_rating": overall_rating,
        "date_range": date_range,
    }

def resolve_default_dataset_path() -> str | None:
    candidates = [
        "tinder_reviews_analyzed.csv",
        os.path.join("..", "data", "tinder_reviews_analyzed.csv"),
        os.path.join("data", "tinder_reviews_analyzed.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None

@st.cache_data(show_spinner="Memuat dataset ulasan Tinder...")
def load_csv_data(path: str, mtime: float | None = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    return normalize_dataframe(df)

def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "text" not in df.columns and "content" in df.columns:
        df["text"] = df["content"].astype(str)
    if "text_en" not in df.columns:
        df["text_en"] = df["text"].astype(str)
    if "username" not in df.columns:
        df["username"] = df.get("userName", "A Google user")
    if "score" in df.columns:
        df["score"] = pd.to_numeric(df["score"], errors="coerce").fillna(0).astype(int)
    else:
        df["score"] = 0

    # Normalisasi kolom tanggal (mendukung kolom 'tanggal', 'timestamp', atau 'at')
    existing_tgl = df["tanggal"].astype(str).str.strip() if "tanggal" in df.columns else None

    raw_ts = None
    if "timestamp" in df.columns:
        raw_ts = df["timestamp"]
    elif "at" in df.columns:
        raw_ts = df["at"]

    if raw_ts is not None:
        parsed_dt = pd.to_datetime(raw_ts, errors="coerce", utc=True).dt.tz_localize(None)
    else:
        parsed_dt = pd.Series(pd.NaT, index=df.index)

    if existing_tgl is not None:
        valid_mask = ~existing_tgl.isin(["", "-", "nan", "None", "NaT"])
        parsed_from_tgl = pd.to_datetime(existing_tgl.where(valid_mask), errors="coerce")
        parsed_dt = parsed_dt.fillna(parsed_from_tgl)

    df["timestamp_dt"] = parsed_dt
    df["tanggal"] = parsed_dt.dt.strftime("%Y-%m-%d").fillna("-")
    df["tahun"] = parsed_dt.dt.year
    return df

# 3. FUNGSI INFERENSI NLP (TRANSLATE-TEST, INDO-ROBERTA, TF-IDF, DEEPSEEK)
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

def fix_tinder_translation(text_id: str) -> str:
    fixed = str(text_id)
    for pattern, replacement in TINDER_GLOSSARY_FIX:
        fixed = re.sub(pattern, replacement, fixed, flags=re.IGNORECASE)
    # Rapikan huruf pertama setelah tanda baca akhir kalimat (. ! ?)
    fixed = re.sub(
        r"([.!?]\s+)([a-z])",
        lambda m: m.group(1) + m.group(2).upper(),
        fixed,
    )
    return fixed

def translate_en_to_id(texts: list[str]) -> list[str]:
    tokenizer_nmt, model_nmt = load_translator()
    inputs = tokenizer_nmt(
        texts, return_tensors="pt", padding=True, truncation=True, max_length=None
    )
    with torch.no_grad():
        tokens = model_nmt.generate(**inputs, max_new_tokens=256, max_length=None)
    decoded = tokenizer_nmt.batch_decode(tokens, skip_special_tokens=True)
    return [fix_tinder_translation(t) for t in decoded]

def predict_emotions_batch(texts: list[str], batch_size: int = 32) -> tuple[list[str], list[float], list[str]]:
    tokenizer_cls, model_cls = load_classifier()
    neutral_idx = next(
        (k for k, v in model_cls.config.id2label.items() if v.lower() == "neutral"),
        None,
    )
    emotions, scores, sentiments = [], [], []
    for i in range(0, len(texts), batch_size):
        batch = [str(t) for t in texts[i : i + batch_size]]
        inputs = tokenizer_cls(
            batch, return_tensors="pt", padding=True, truncation=True, max_length=512
        )
        with torch.no_grad():
            logits = model_cls(**inputs).logits
            probs = F.softmax(logits, dim=-1)
            confs, pred_ids = torch.max(probs, dim=-1)

        for prob_row, pid, conf in zip(probs.tolist(), pred_ids.tolist(), confs.tolist()):
            lbl = model_cls.config.id2label[pid].lower()
            conf_val = float(conf)
            neutral_prob = float(prob_row[neutral_idx]) if neutral_idx is not None else 0.0
            if lbl != "neutral" and conf_val < NEUTRAL_THRESHOLD and neutral_prob >= MIN_NEUTRAL_PROB:
                lbl = "neutral"
                conf_val = neutral_prob
            emotions.append(lbl)
            scores.append(round(conf_val, 4))
            sentiments.append(SENTIMENT_MAP.get(lbl, "Neutral"))
    return emotions, scores, sentiments

def predict_single_detailed(text_id: str) -> dict:
    tokenizer_cls, model_cls = load_classifier()
    inputs = tokenizer_cls(text_id, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        logits = model_cls(**inputs).logits
        probs = F.softmax(logits, dim=-1)[0].tolist()

    prob_dict = {
        model_cls.config.id2label[idx].lower(): round(float(p), 4)
        for idx, p in enumerate(probs)
    }
    top_emotion = max(prob_dict, key=prob_dict.get)
    top_conf = prob_dict[top_emotion]
    neutral_prob = prob_dict.get("neutral", 0.0)

    if top_emotion != "neutral" and top_conf < NEUTRAL_THRESHOLD and neutral_prob >= MIN_NEUTRAL_PROB:
        top_emotion = "neutral"
        top_conf = neutral_prob

    return {
        "emotion": top_emotion,
        "confidence": top_conf,
        "sentiment": SENTIMENT_MAP.get(top_emotion, "Neutral"),
        "probs": prob_dict,
    }

def extract_top_tfidf_keywords(texts: list[str], top_n: int = 15) -> pd.DataFrame:
    cleaned = [
        re.sub(r"[^a-zA-Z\s]", " ", str(t).lower())
        for t in texts
        if isinstance(t, str) and len(t.strip()) > 3
    ]
    if len(cleaned) < 2:
        return pd.DataFrame(columns=["keyword", "tfidf_score"])

    vectorizer = TfidfVectorizer(
        stop_words=list(STOPWORDS_ID),
        max_features=300,
        ngram_range=(1, 2),
        min_df=2,
    )
    try:
        matrix = vectorizer.fit_transform(cleaned)
    except ValueError:
        return pd.DataFrame(columns=["keyword", "tfidf_score"])

    scores = matrix.mean(axis=0).A1
    vocab = vectorizer.get_feature_names_out()
    top_df = (
        pd.DataFrame({"keyword": vocab, "tfidf_score": scores})
        .sort_values("tfidf_score", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return top_df

def summarize_with_llm(keyword: str, matched_df: pd.DataFrame, api_key: str) -> str:
    total = len(matched_df)
    top_emo = matched_df["emotion"].value_counts().idxmax()
    top_sent = matched_df["sentiment"].value_counts().idxmax()
    avg_score = matched_df["score"].mean() if matched_df["score"].gt(0).any() else 0.0

    sample_lines = []
    for _, row in matched_df.head(12).iterrows():
        sample_lines.append(
            f"- [{row.get('tanggal', '-')} | Rating {row['score']}/5 | {row['emotion']} | {row['sentiment']}] {row['text']}"
        )
    context_block = "\n".join(sample_lines)

    fallback = (
        f"**Ringkasan Statistik untuk kata kunci `{keyword}`**\n\n"
        f"- Ditemukan **{total} ulasan** yang relevan.\n"
        f"- Rata-rata rating bintang: **{avg_score:.2f} / 5.0**.\n"
        f"- Sentimen dominan: **{top_sent}** | Emosi dominan: **{top_emo.upper()}**.\n\n"
        f"*(Masukkan `KRYPTONCODE_API_KEY` yang valid di sidebar untuk menghasilkan ringkasan naratif otomatis dengan DeepSeek LLM.)*"
    )

    if not api_key:
        return fallback

    base_url = os.getenv("KRYPTONCODE_BASE_URL", "").strip().rstrip("/")
    if not base_url:
        base_url = "https://api.deepseek.com/v1/chat/completions"
    elif not base_url.endswith("/chat/completions"):
        base_url = f"{base_url}/chat/completions"

    model_name = os.getenv("KRYPTONCODE_MODEL", "deepseek-chat")

    prompt = (
        f"Kamu adalah analis produk dan NLP. Ringkas temuan dari {total} ulasan pengguna/aplikasi "
        f"yang mengandung kata kunci '{keyword}'. Rata-rata rating: {avg_score:.2f}/5, "
        f"sentimen dominan: {top_sent}, emosi dominan: {top_emo}.\n\n"
        f"Berikut sampel ulasan:\n{context_block}\n\n"
        f"Berikan ringkasan dalam bahasa Indonesia tanpa emoji (maksimal 4 poin singkat): "
        f"(1) Pola keluhan/pujian utama, (2) Akar pemicu emosi '{top_emo}', "
        f"dan (3) Rekomendasi perbaikan produk untuk tim pengembang."
    )

    try:
        resp = requests.post(
            base_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.4,
                "max_tokens": 1500,
            },
            timeout=35,
        )
        if resp.status_code == 200:
            data = resp.json()
            msg = data.get("choices", [{}])[0].get("message", {})
            content = msg.get("content") or msg.get("reasoning_content")
            if content and str(content).strip():
                return str(content).strip()
            return f"{fallback}\n\n*(Catatan API: `content` kosong. Raw response: `{str(data)[:250]}`)*"
        return f"{fallback}\n\n*(Catatan API: status {resp.status_code} | URL: `{base_url}` | Detail: `{resp.text[:200]}`)*"
    except Exception as exc:
        return f"{fallback}\n\n*(Catatan koneksi LLM: {exc})*"

# 4. CALLBACK STATE TAB 2 (SINKRONISASI BAHASA & CONTOH ACAK)
def get_sample_pool(mode: str) -> list[str]:
    return SAMPLE_REVIEWS_ID if mode == MODE_ID else SAMPLE_REVIEWS_EN

def handle_mode_change():
    pool = get_sample_pool(st.session_state.lab_mode)
    st.session_state.lab_text = random.choice(pool)

def handle_random_sample():
    pool = get_sample_pool(st.session_state.lab_mode)
    current = st.session_state.get("lab_text", "")
    candidates = [item for item in pool if item != current] or pool
    st.session_state.lab_text = random.choice(candidates)

# 5. PRE-LOAD DATASET DEFAULT UNTUK RINGKASAN SIDEBAR
default_dataset_path = resolve_default_dataset_path()
df_default = (
    load_csv_data(default_dataset_path, os.path.getmtime(default_dataset_path))
    if default_dataset_path
    else None
)
sample_total = len(df_default) if df_default is not None else 0

raw_dataset_path = resolve_raw_dataset_path()
if raw_dataset_path:
    raw_stats = load_raw_dataset_stats(raw_dataset_path)
    overall_total = raw_stats["total_rows"]
    overall_rating = raw_stats["overall_rating"]
    overall_date_range = raw_stats["date_range"]
    raw_label = "Ringkasan Raw Data (Kaggle)"

elif df_default is not None and not df_default.empty:
    overall_total = len(df_default)
    overall_rating = df_default["score"].mean() if df_default["score"].gt(0).any() else 0.0
    valid_dates = df_default["timestamp_dt"].dropna()
    overall_date_range = (
        f"{valid_dates.min().strftime('%Y-%m-%d')} s/d {valid_dates.max().strftime('%Y-%m-%d')}"
        if not valid_dates.empty
        else "Tidak tersedia"
    )
    raw_label = "Ringkasan Dataset (Sampel)"
else:
    overall_total = 0
    overall_rating = 0.0
    overall_date_range = "-"
    raw_label = "Ringkasan Raw Data (Kaggle)"


# 6. SIDEBAR (KOMBINASI WARNA MODERN, RINGKASAN DATA, & KONFIGURASI LLM)
with st.sidebar:
    st.markdown(
        """
        <div style="
            background: linear-gradient(135deg, #FE3C72 0%, #FF655B 55%, #FF9A44 100%);
            padding: 16px 18px;
            border-radius: 0px;
            margin-bottom: 16px;
            color: #FFFFFF;
        ">
            <div style="font-size: 1.25rem; font-weight: 700; letter-spacing: 0.2px;">
                Tinder NLP Analytics
            </div>
            <div style="font-size: 0.82rem; opacity: 0.92; margin-top: 2px;">
                Cross-Lingual Translate-Test Pipeline
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Ringkasan Raw Data Kaggle
    st.markdown(
        f"""
        <div style="
            background: linear-gradient(160deg, #1E1F2B 0%, #272336 100%);
            border: 1px solid rgba(254, 60, 114, 0.35);
            border-radius: 0px;
            padding: 14px 16px;
            margin-bottom: 16px;
        ">
            <div style="font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.8px; color: #FF8A65; font-weight: 700; margin-bottom: 10px;">
                {raw_label}
            </div>
            <div style="display: flex; justify-content: space-between; margin-bottom: 10px;">
                <div>
                    <div style="font-size: 0.75rem; color: #A6ACCD;">Total Raw Data</div>
                    <div style="font-size: 1.15rem; font-weight: 700; color: #FFFFFF;">{overall_total:,}</div>
                </div>
                <div style="text-align: right;">
                    <div style="font-size: 0.75rem; color: #A6ACCD;">Overall Rating</div>
                    <div style="font-size: 1.15rem; font-weight: 700; color: #FFB74D;">{overall_rating:.2f} / 5.0</div>
                </div>
            </div>
            <div style="border-top: 1px solid rgba(255,255,255,0.08); padding-top: 8px; margin-bottom: 8px;">
                <div style="font-size: 0.74rem; color: #A6ACCD;">Rentang Tanggal (Raw)</div>
                <div style="font-size: 0.82rem; font-weight: 600; color: #E2E8F0; margin-top: 2px;">{overall_date_range}</div>
            </div>
            <div style="border-top: 1px solid rgba(255,255,255,0.08); padding-top: 8px;">
                <div style="font-size: 0.74rem; color: #A6ACCD;">Sampel Teranalisis (Stratified)</div>
                <div style="font-size: 0.82rem; font-weight: 600; color: #58D68D; margin-top: 2px;">{sample_total:,} ulasan seimbang (1-5)</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Arsitektur Model dengan Kombinasi Warna Aksen
    st.markdown(
        """
        <div style="font-size: 0.95rem; font-weight: 700; color: #F8FAFC; margin-bottom: 8px;">
            Arsitektur Model
        </div>
        <div style="
            background-color: #181A24;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 2px;
            padding: 12px;
            margin-bottom: 16px;
        ">
            <div style="border-left: 3px solid #FE3C72; padding-left: 10px; margin-bottom: 10px;">
                <div style="font-size: 0.8rem; font-weight: 700; color: #FF7597;">1. Translasi (Encoder-Decoder)</div>
                <div style="font-size: 0.76rem; color: #CBD5E1; font-family: monospace;">Helsinki-NLP/opus-mt-en-id</div>
            </div>
            <div style="border-left: 3px solid #FF9A44; padding-left: 10px; margin-bottom: 10px;">
                <div style="font-size: 0.8rem; font-weight: 700; color: #FFB74D;">2. Klasifikasi Emosi (Encoder-Only)</div>
                <div style="font-size: 0.76rem; color: #CBD5E1; font-family: monospace;">Mapzoll/indoroberta-emotion-6class-id</div>
            </div>
            <div style="border-left: 3px solid #2ECC71; padding-left: 10px; margin-bottom: 10px;">
                <div style="font-size: 0.8rem; font-weight: 700; color: #58D68D;">3. Ekstraksi Kata Kunci (Statistik)</div>
                <div style="font-size: 0.76rem; color: #CBD5E1; font-family: monospace;">TF-IDF (1-2 Gram)</div>
            </div>
            <div style="border-left: 3px solid #A78BFA; padding-left: 10px;">
                <div style="font-size: 0.8rem; font-weight: 700; color: #C4B5FD;">4. Ringkasan Insight (Decoder-Only)</div>
                <div style="font-size: 0.76rem; color: #CBD5E1; font-family: monospace;">DeepSeek LLM</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Koneksi LLM Chatbot")
    api_key_input = st.text_input(
        "KRYPTONCODE / DeepSeek API Key",
        value=os.getenv("KRYPTONCODE_API_KEY", ""),
        type="password",
        help="Opsional. Jika kosong, Chatbot tetap berjalan menggunakan ringkasan statistik.",
    )

    st.divider()
    st.caption(
        "Sumber Dataset: Tinder Google Play Store Reviews (Kaggle) - "
        "Stratified Sample seimbang bintang 1 sampai 5 (EN -> ID)."
    )


# 7. HEADER UTAMA & TABS
st.title("Cross-Lingual App Review Emotion & Sentiment Analytics")
st.markdown(
    "Analisis sentimen dan **6 kelas emosi** ulasan aplikasi **Tinder (Google Play Store)** "
    "menggunakan pendekatan ***Translate-Test*** (`EN -> ID -> Fine-Tuned IndoRoBERTa`), "
    "validasi silang **Rating Bintang (1-5)**, **TF-IDF**, **Tren Waktu**, dan **Chatbot Insight**."
)

tab1, tab2 = st.tabs([
    "Dashboard & Chatbot Insight (Batch Dataset)",
    "Lab Uji Real-Time (EN -> ID -> IndoRoBERTa)",
])

# TAB 1: DASHBOARD ANALITIK & CHATBOT KEYWORD
with tab1:
    source_mode = st.radio(
        "Pilih Sumber Data:",
        ["Dataset Tinder Teranalisis (Instan)", "Upload File CSV Ulasan Baru"],
        horizontal=True,
    )

    df_active = None

    if source_mode == "Dataset Tinder Teranalisis (Instan)":
        if df_default is not None:
            df_active = df_default.copy()
            st.success(f"Memuat **{len(df_active):,} ulasan** dari `{default_dataset_path}` (Offline Batch Inference).")
        else:
            st.error(
                "File `tinder_reviews_analyzed.csv` tidak ditemukan di folder aplikasi maupun folder `data/`. "
                "Pastikan Cell 5 di Notebook sudah dijalankan."
            )
    else:
        uploaded = st.file_uploader("Unggah file CSV ulasan aplikasi apa saja", type=["csv"])
        if uploaded is not None:
            raw_up = pd.read_csv(uploaded)
            all_cols = raw_up.columns.tolist()

            # Deteksi otomatis kolom teks sebagai pilihan default
            default_col_idx = 0
            for idx, col in enumerate(all_cols):
                if col.lower() in ("text", "content", "review", "ulasan", "komentar"):
                    default_col_idx = idx
                    break

            u_col1, u_col2 = st.columns([2, 2])
            with u_col1:
                selected_text_col = st.selectbox(
                    "Pilih kolom yang berisi teks ulasan:",
                    options=all_cols,
                    index=default_col_idx,
                )

            has_emotion_col = "emotion" in raw_up.columns
            need_translate = False
            if not has_emotion_col:
                with u_col2:
                    st.write("")
                    need_translate = st.checkbox(
                        "Auto-Translate teks Inggris ke Indonesia (EN -> ID)",
                        value=False,
                        help="Centang jika teks pada CSV masih berbahasa Inggris. Dibatasi 50 baris pertama agar ringan di CPU.",
                    )

            if has_emotion_col:
                df_up = raw_up.copy()
                df_up["text"] = df_up[selected_text_col].astype(str)
                df_active = normalize_dataframe(df_up)
                st.success(f"Berhasil memuat **{len(df_active):,} ulasan** teranalisis dari file unggahan.")
            else:
                max_rows = 50 if need_translate else 200
                upload_sig = f"{uploaded.name}_{selected_text_col}_{need_translate}"

                if st.button(f"Proses & Analisis CSV (maks. {max_rows} baris)", type="primary"):
                    df_up = raw_up.head(max_rows).copy()
                    df_up["text"] = df_up[selected_text_col].fillna("").astype(str)

                    if need_translate:
                        df_up["text_en"] = df_up["text"].copy()
                        translated_all = []
                        with st.spinner(f"Menerjemahkan {len(df_up)} ulasan (EN -> ID)..."):
                            texts_src = df_up["text"].tolist()
                            for i in range(0, len(texts_src), 16):
                                translated_all.extend(translate_en_to_id(texts_src[i : i + 16]))
                        df_up["text"] = translated_all

                    with st.spinner(f"Menganalisis 6 kelas emosi ({len(df_up)} ulasan) dengan IndoRoBERTa..."):
                        emos, confs, sents = predict_emotions_batch(df_up["text"].tolist())
                        df_up["emotion"] = emos
                        df_up["emotion_score"] = confs
                        df_up["sentiment"] = sents

                    st.session_state["uploaded_df"] = normalize_dataframe(df_up)
                    st.session_state["uploaded_sig"] = upload_sig

                if st.session_state.get("uploaded_sig") == upload_sig:
                    df_active = st.session_state["uploaded_df"]
                    st.success(f"Berhasil menganalisis **{len(df_active):,} ulasan** dari file `{uploaded.name}`.")

    if df_active is not None and not df_active.empty:
        # --- Filter Bar ---
        with st.expander("Filter Data (Rating Bintang, Sentimen, Emosi, & Rentang Tanggal)", expanded=True):
            f_col1, f_col2, f_col3, f_col4 = st.columns([1.2, 1.1, 1.3, 1.4])
            with f_col1:
                avail_scores = sorted([s for s in df_active["score"].unique() if s > 0])
                selected_scores = st.multiselect(
                    "Rating Bintang (Play Store):",
                    options=avail_scores,
                    default=avail_scores,
                )
            with f_col2:
                avail_sents = sorted(df_active["sentiment"].unique().tolist())
                selected_sents = st.multiselect(
                    "Sentimen:",
                    options=avail_sents,
                    default=avail_sents,
                )
            with f_col3:
                avail_emos = sorted(df_active["emotion"].unique().tolist())
                selected_emos = st.multiselect(
                    "6 Kelas Emosi:",
                    options=avail_emos,
                    default=avail_emos,
                )
            with f_col4:
                valid_dt = df_active["timestamp_dt"].dropna()
                if not valid_dt.empty:
                    min_d = valid_dt.min().date()
                    max_d = valid_dt.max().date()
                    selected_date_range = st.date_input(
                        "Rentang Tanggal Ulasan:",
                        value=(min_d, max_d),
                        min_value=min_d,
                        max_value=max_d,
                    )
                else:
                    selected_date_range = None
                    st.caption("Kolom tanggal tidak tersedia pada file ini.")

        df_f = df_active.copy()
        if selected_scores:
            df_f = df_f[df_f["score"].isin(selected_scores)]
        if selected_sents:
            df_f = df_f[df_f["sentiment"].isin(selected_sents)]
        if selected_emos:
            df_f = df_f[df_f["emotion"].isin(selected_emos)]
        if isinstance(selected_date_range, tuple) and len(selected_date_range) == 2:
            start_d, end_d = selected_date_range
            if (start_d, end_d) != (min_d, max_d):
                df_f = df_f[
                    df_f["timestamp_dt"].notna()
                    & (df_f["timestamp_dt"].dt.date >= start_d)
                    & (df_f["timestamp_dt"].dt.date <= end_d)
                ]

        if df_f.empty:
            st.warning("Tidak ada ulasan yang cocok dengan kombinasi filter saat ini.")
        else:
            # --- KPI Cards (Terfilter) ---
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Ulasan Terfilter", f"{len(df_f):,}", delta=f"dari {len(df_active):,} total", delta_color="off")
            avg_rating = df_f["score"].mean() if df_f["score"].gt(0).any() else 0.0
            k2.metric("Rata-Rata Rating", f"{avg_rating:.2f} / 5.0")
            dom_sent = df_f["sentiment"].value_counts().idxmax()
            k3.metric("Sentimen Dominan", dom_sent)
            dom_emo = df_f["emotion"].value_counts().idxmax().upper()
            k4.metric("Emosi Dominan", dom_emo)
            avg_conf = df_f["emotion_score"].mean() * 100 if "emotion_score" in df_f.columns else 0.0
            k5.metric("Avg. Confidence", f"{avg_conf:.1f}%")

            st.divider()

            # --- ROW 1 CHARTS: Distribusi Emosi & Distribusi Sentimen ---
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("1. Distribusi 6 Kelas Emosi (IndoRoBERTa)")
                emo_counts = df_f["emotion"].value_counts().reset_index()
                emo_counts.columns = ["emotion", "count"]
                chart_emo = (
                    alt.Chart(emo_counts)
                    .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                    .encode(
                        x=alt.X("emotion:N", sort="-y", title="Kelas Emosi"),
                        y=alt.Y("count:Q", title="Jumlah Ulasan"),
                        color=alt.Color(
                            "emotion:N",
                            scale=alt.Scale(
                                domain=list(EMOTION_COLORS.keys()),
                                range=list(EMOTION_COLORS.values()),
                            ),
                            legend=None,
                        ),
                        tooltip=["emotion", "count"],
                    )
                    .properties(height=320)
                )
                st.altair_chart(chart_emo, width="stretch")

            with c2:
                st.subheader("2. Proporsi Sentimen (3 Kelas)")
                sent_counts = df_f["sentiment"].value_counts().reset_index()
                sent_counts.columns = ["sentiment", "count"]
                chart_sent = (
                    alt.Chart(sent_counts)
                    .mark_arc(innerRadius=60)
                    .encode(
                        theta=alt.Theta("count:Q"),
                        color=alt.Color(
                            "sentiment:N",
                            scale=alt.Scale(
                                domain=list(SENTIMENT_COLORS.keys()),
                                range=list(SENTIMENT_COLORS.values()),
                            ),
                            title="Sentimen",
                        ),
                        tooltip=["sentiment", "count"],
                    )
                    .properties(height=320)
                )
                st.altair_chart(chart_sent, width="stretch")

            # --- ROW 2 CHARTS: Validasi Silang Rating vs Emosi & TF-IDF Keywords ---
            c3, c4 = st.columns(2)
            with c3:
                st.subheader("3. Validasi Silang: Emosi per Rating Bintang (1-5)")
                if df_f["score"].gt(0).any():
                    rating_emo = (
                        df_f.groupby(["score", "emotion"]).size().reset_index(name="count")
                    )
                    chart_rating = (
                        alt.Chart(rating_emo)
                        .mark_bar()
                        .encode(
                            x=alt.X("score:O", title="Rating Bintang Play Store (1-5)"),
                            y=alt.Y("count:Q", stack="normalize", title="Proporsi Emosi (%)"),
                            color=alt.Color(
                                "emotion:N",
                                scale=alt.Scale(
                                    domain=list(EMOTION_COLORS.keys()),
                                    range=list(EMOTION_COLORS.values()),
                                ),
                                title="Emosi",
                            ),
                            tooltip=["score", "emotion", "count"],
                        )
                        .properties(height=340)
                    )
                    st.altair_chart(chart_rating, width="stretch")
                else:
                    st.info("Kolom `score` tidak tersedia untuk grafik validasi rating.")

            with c4:
                st.subheader("4. Top Keywords Keluhan & Pujian (TF-IDF)")
                tfidf_df = extract_top_tfidf_keywords(df_f["text"].tolist(), top_n=12)
                if not tfidf_df.empty:
                    chart_tfidf = (
                        alt.Chart(tfidf_df)
                        .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, color="#FE3C72")
                        .encode(
                            x=alt.X("tfidf_score:Q", title="Rata-rata Skor TF-IDF"),
                            y=alt.Y("keyword:N", sort="-x", title="Kata / Frasa Kunci"),
                            tooltip=["keyword", alt.Tooltip("tfidf_score:Q", format=".4f")],
                        )
                        .properties(height=340)
                    )
                    st.altair_chart(chart_tfidf, width="stretch")
                else:
                    st.info("Data belum cukup untuk mengekstrak kata kunci TF-IDF.")

            # --- ROW 3 CHART: Timeline Tren Sentimen Berdasarkan Tanggal ---
            st.subheader("5. Tren Sentimen Ulasan Berdasarkan Waktu (Timeline)")
            df_time = df_f[df_f["timestamp_dt"].notna()].copy()
            if not df_time.empty:
                unique_years = df_time["tahun"].nunique()
                if unique_years > 2:
                    df_time["periode"] = df_time["timestamp_dt"].dt.strftime("%Y")
                    time_label = "Tahun Ulasan"
                else:
                    df_time["periode"] = df_time["timestamp_dt"].dt.strftime("%Y-%m")
                    time_label = "Bulan Ulasan (YYYY-MM)"

                trend_df = (
                    df_time.groupby(["periode", "sentiment"]).size().reset_index(name="count")
                )
                chart_trend = (
                    alt.Chart(trend_df)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X("periode:O", title=time_label),
                        y=alt.Y("count:Q", title="Jumlah Ulasan"),
                        color=alt.Color(
                            "sentiment:N",
                            scale=alt.Scale(
                                domain=list(SENTIMENT_COLORS.keys()),
                                range=list(SENTIMENT_COLORS.values()),
                            ),
                            title="Sentimen",
                        ),
                        tooltip=["periode", "sentiment", "count"],
                    )
                    .properties(height=300)
                )
                st.altair_chart(chart_trend, width="stretch")
            else:
                st.info("Data tanggal tidak tersedia untuk menampilkan grafik tren waktu.")

            st.divider()

            # --- CHATBOT KEYWORD & INSIGHT PRODUK ---
            st.subheader("Chatbot Analisis Kata Kunci Ulasan/Komentar")
            st.caption("Cari kata kunci (Inggris atau Indonesia, misal: `banned`, `money`, `scam`, `match`, `blokir`, `bayar`) untuk melihat distribusi emosi dan ringkasan produk.")

            kw_col1, kw_col2 = st.columns([3, 1])
            with kw_col1:
                keyword_query = st.text_input(
                    "Masukkan kata kunci pencarian:",
                    placeholder="Contoh: banned, scam, match, gold, bayar...",
                    label_visibility="collapsed",
                )
            with kw_col2:
                run_chat = st.button("Analisis Kata Kunci", width="stretch", type="primary")

            if run_chat and keyword_query.strip():
                kw = keyword_query.strip()
                mask = (
                    df_f["text"].astype(str).str.contains(kw, case=False, na=False)
                    | df_f["text_en"].astype(str).str.contains(kw, case=False, na=False)
                )
                matched = df_f[mask]
                if matched.empty:
                    st.warning(f"Tidak ditemukan ulasan yang mengandung kata kunci `{kw}` pada filter aktif.")
                else:
                    with st.spinner("Menyusun ringkasan insight produk..."):
                        summary_text = summarize_with_llm(kw, matched, api_key_input)
                    st.markdown(summary_text)
                    with st.expander(f"Lihat {len(matched)} ulasan yang mengandung '{kw}'"):
                        st.dataframe(
                            matched[["tanggal", "score", "emotion", "sentiment", "text_en", "text"]],
                            width="stretch",
                            height=260,
                        )

            st.divider()

            # --- TABEL AUDIT TRANSLASI & EKSPOR ---
            st.subheader("Tabel Audit Cross-Lingual (Tanggal, Rating, Asli Inggris vs Terjemahan Indonesia)")
            display_cols = [
                c
                for c in ["tanggal", "score", "emotion", "sentiment", "emotion_score", "text_en", "text"]
                if c in df_f.columns
            ]
            st.dataframe(df_f[display_cols], width="stretch", height=360)

            export_cols = [c for c in df_f.columns if c not in ["timestamp_dt", "tahun"]]
            csv_bytes = df_f[export_cols].to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Unduh Data Terfilter (CSV)",
                data=csv_bytes,
                file_name="tinder_reviews_filtered.csv",
                mime="text/csv",
            )


# TAB 2: LAB UJI REAL-TIME (CROSS-LINGUAL EN -> ID -> INDOROBERTA)
with tab2:
    st.subheader("Uji Langsung Pipeline Cross-Lingual (Translate-Test)")
    st.markdown(
        "Uji ulasan aplikasi secara *real-time*. Jika memilih mode **Inggris**, teks akan diterjemahkan terlebih dahulu "
        "menggunakan `Helsinki-NLP/opus-mt-en-id` sebelum diprediksi 6 kelas emosinya oleh **Fine-Tuned IndoRoBERTa**."
    )

    if "lab_mode" not in st.session_state:
        st.session_state.lab_mode = MODE_EN
    if "lab_text" not in st.session_state:
        st.session_state.lab_text = SAMPLE_REVIEWS_EN[0]

    top_c1, top_c2 = st.columns([3, 1])
    with top_c1:
        input_mode = st.radio(
            "Mode Bahasa Input:",
            [MODE_EN, MODE_ID],
            key="lab_mode",
            on_change=handle_mode_change,
            horizontal=True,
        )
    with top_c2:
        st.button(
            "Isi Contoh Ulasan",
            width="stretch",
            on_click=handle_random_sample,
        )

    user_review = st.text_area(
        "Masukkan ulasan aplikasi Tinder:",
        key="lab_text",
        height=130,
    )

    if st.button("Analisis Emosi & Sentimen", type="primary"):
        if not user_review.strip():
            st.warning("Teks ulasan tidak boleh kosong.")
        else:
            if input_mode == MODE_EN:
                raw_sentences = [
                    s.strip()
                    for s in re.split(r"(?<=[.!?])\s+", user_review.strip())
                    if s.strip()
                ]
                with st.spinner("Menerjemahkan EN -> ID dengan Helsinki-NLP/opus-mt-en-id..."):
                    if len(raw_sentences) > 1:
                        translated_parts = []
                        for part in raw_sentences:
                            translated_parts.append(translate_en_to_id([part])[0])
                        translated_text = " ".join(translated_parts)
                    else:
                        translated_text = translate_en_to_id([user_review.strip()])[0]
                st.info(f"**Hasil Translasi (EN -> ID):**\n\n{translated_text}")
                text_for_cls = translated_text
            else:
                text_for_cls = user_review.strip()

            with st.spinner("Memprediksi 6 kelas emosi dengan Fine-Tuned IndoRoBERTa..."):
                res = predict_single_detailed(text_for_cls)

            r1, r2, r3 = st.columns(3)
            r1.metric("Prediksi Emosi", res["emotion"].upper())
            r2.metric("Sentimen", res["sentiment"])
            r3.metric("Confidence", f"{res['confidence'] * 100:.2f}%")

            # Grafik Probabilitas 6 Emosi
            prob_df = pd.DataFrame(
                [{"emotion": k, "probability": v} for k, v in res["probs"].items()]
            ).sort_values("probability", ascending=False)

            chart_prob = (
                alt.Chart(prob_df)
                .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
                .encode(
                    x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), title="Probabilitas Softmax"),
                    y=alt.Y("emotion:N", sort="-x", title="Kelas Emosi"),
                    color=alt.Color(
                        "emotion:N",
                        scale=alt.Scale(
                            domain=list(EMOTION_COLORS.keys()),
                            range=list(EMOTION_COLORS.values()),
                        ),
                        legend=None,
                    ),
                    tooltip=["emotion", alt.Tooltip("probability:Q", format=".4f")],
                )
                .properties(height=240)
            )
            st.altair_chart(chart_prob, width="stretch")

            # Analisis Per Kalimat
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text_for_cls) if len(s.strip()) > 3]
            if len(sentences) > 1:
                st.markdown("#### Breakdown Emosi per Kalimat")
                sent_rows = []
                for idx, s in enumerate(sentences, start=1):
                    sr = predict_single_detailed(s)
                    sent_rows.append({
                        "No": idx,
                        "Kalimat (ID)": s,
                        "Emosi": sr["emotion"],
                        "Sentimen": sr["sentiment"],
                        "Confidence": f"{sr['confidence'] * 100:.1f}%",
                    })
                st.dataframe(pd.DataFrame(sent_rows), width="stretch")