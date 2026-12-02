import re
import pandas as pd

def norm(val) -> str:
    if pd.isna(val):
        return ""
    s = re.sub(r"\s+", " ", str(val)).strip().lower()
    return re.sub(r"[^a-z0-9 ]+", "", s)

raw = pd.read_csv(
    "data/tinder_google_play_reviews-selected-columns.csv",
    usecols=["content", "at"],
    low_memory=False,
)
raw["_k"] = raw["content"].map(norm)
raw["_dt"] = pd.to_datetime(raw["at"], errors="coerce", utc=True).dt.tz_localize(None)
dmap = raw.dropna(subset=["_dt"]).drop_duplicates("_k").set_index("_k")["_dt"]

paths = [
    "data/tinder_reviews_analyzed.csv",
    "streamlit-empathetic-chatbot/tinder_reviews_analyzed.csv",
]

for p in paths:
    df = pd.read_csv(p)
    df = df.loc[:, ~df.columns.duplicated()]
    tgl_series = df["tanggal"].iloc[:, 0] if isinstance(df["tanggal"], pd.DataFrame) else df["tanggal"]
    keys = df["text_en"].map(norm)

    new_tgl = []
    for t, k in zip(tgl_series, keys):
        t_str = str(t).strip()
        if t_str in ("", "-", "nan", "None", "NaT") and k in dmap.index:
            new_tgl.append(dmap[k].strftime("%Y-%m-%d"))
        else:
            new_tgl.append(t_str)

    df["tanggal"] = new_tgl
    df.to_csv(p, index=False)
    sisa = sum(str(x).strip() in ("", "-", "nan", "None", "NaT") for x in df["tanggal"])
    print(f"{p} -> cols: {df.columns.tolist()} | sisa minus: {sisa}")