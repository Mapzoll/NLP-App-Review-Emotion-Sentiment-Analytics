# Cross-Lingual App Review Emotion & Sentiment Analytics

An end-to-end Natural Language Processing (NLP) analytics pipeline and interactive Streamlit dashboard for 6-class emotion classification and 3-class sentiment analysis on mobile application reviews using a **Cross-Lingual Translate-Test** architecture (`EN -> ID -> Fine-Tuned IndoRoBERTa`).

## System Architecture

1. **Neural Machine Translation (Encoder-Decoder):** `Helsinki-NLP/opus-mt-en-id` (MarianMT) for translating English reviews into Indonesian.
2. **Emotion & Sentiment Classification (Encoder-Only):** [`Mapzoll/indoroberta-emotion-6class-id`](https://huggingface.co/Mapzoll/indoroberta-emotion-6class-id) classifying texts into 6 emotion classes (`anger`, `fear`, `happy`, `love`, `neutral`, `sadness`) mapped to 3 sentiments (`Positive`, `Neutral`, `Negative`).
3. **Keyword Extraction (Statistical NLP):** `TF-IDF` (1–2 Gram) with Indonesian stopword filtering to extract dominant complaint and praise topics.
4. **Insight Summarization (Decoder-Only LLM):** DeepSeek LLM (via KryptonCode API) powering an interactive keyword-based analytics chatbot.

## Dataset Overview

- **Source:** Tinder Google Play Store Reviews (Kaggle)
- **Raw Dataset:** 681,319 text reviews (2013–2026, raw text average rating `2.86 / 5.0`)
- **Analyzed Balanced Sample:** 1,500 stratified reviews (300 samples per star rating 1–5) stored in `streamlit-empathetic-chatbot/tinder_reviews_analyzed.csv`
- **Custom CSV Support:** Supports uploading reviews from any other application with dynamic text-column selection and optional `EN -> ID` auto-translation.

> Note: Raw third-party datasets and API keys (`.env`) are intentionally excluded via `.gitignore`.

## Repository Structure

```text
NLP-App-Review-Emotion-Sentiment-Analytics/
├── docs/                                  # Academic report (PDF)
├── streamlit-empathetic-chatbot/
│   ├── app.py                             # Main Streamlit dashboard & real-time lab
│   ├── requirements.txt                   # Python dependencies
│   ├── tinder_reviews_analyzed.csv        # 1,500 stratified analyzed reviews
│   └── .env.example                       # Environment variable template
├── 01_cleaning_tinder_reviews.ipynb       # Data cleaning, sampling & batch inference notebook
└── .gitignore
