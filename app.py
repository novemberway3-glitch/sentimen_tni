import streamlit as st
import requests
import json
import pandas as pd
import re
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from urllib.parse import urlparse
from wordcloud import WordCloud

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import numpy as np

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="TikTok Sentiment Analyzer", page_icon="📊", layout="wide")

# -------------------- HEADER --------------------
st.markdown("""
<div style="text-align:center; padding: 20px 0;">
    <h1>📊 TikTok Sentiment Analyzer</h1>
    <p style="font-size:18px; font-weight:500;">Analisis otomatis sentimen komentar TikTok berdasarkan URL Video</p>
</div>
""", unsafe_allow_html=True)

# -------------------- THEME SWITCH --------------------
is_dark_mode = st.toggle("🌙 Aktifkan Mode Gelap", value=False)

if not is_dark_mode:  # Mode Terang
    bg_gradient = "linear-gradient(135deg, #fdf2f8, #ffe4e6, #fecaca)"
    card_bg = "rgba(255,255,255,0.8)"
    text_color = "#991b1b"
    positive_color = "#22c55e"
    negative_color = "#ef4444"
    neutral_color = "#facc15"
    wc_bg = "white"
else:  # Mode Gelap
    bg_gradient = "linear-gradient(135deg, #1f2937, #111827, #000000)"
    card_bg = "rgba(31,41,55,0.8)"
    text_color = "#fff"
    positive_color = "#4ade80"
    negative_color = "#f87171"
    neutral_color = "#fde047"
    wc_bg = "black"

# -------------------- CUSTOM CSS --------------------
st.markdown(f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;800&display=swap');
        html, body, .stApp{{
            background: {bg_gradient};
            background-attachment: fixed;
            font-family: 'Poppins', sans-serif;
            color: {text_color};
        }}
        h1, h2, h3 {{
            font-weight: 800;
            text-align: center;
            color: {text_color};
        }}
        .title-card {{
            background: {card_bg};
            padding: 20px;
            border-radius: 15px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.1);
            margin-bottom: 20px;
        }}
        .subtitle {{
            text-align: center;
            color: {text_color};
            font-weight: 500;
            font-size: 18px;
            margin-bottom: 10px;
        }}
        .stButton>button, .stDownloadButton>button {{
            background: linear-gradient(to right, #ef4444, #dc2626);
            color: white;
            font-weight: bold;
            border: none;
            padding: 8px 16px;
            border-radius: 8px;
            transition: 0.3s ease-in-out;
        }}
        .stButton>button:hover, .stDownloadButton>button:hover {{
            background: #b91c1c;
            transform: scale(1.05);
            box-shadow: 0 4px 10px rgba(0,0,0,0.2);
        }}
        .stTextInput>div>div>input {{
            border: 2px solid #b91c1c;
            border-radius: 8px;
            padding: 10px;
        }}
        .guide-box {{
            background: {card_bg};
            padding: 15px;
            border-radius: 12px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.05);
            font-size: 15px;
            margin-bottom: 20px;
        }}
        .guide-box ul {{
            padding-left: 20px;
        }}
        .clickable-div {{
            color: #1a0dab;
            text-decoration: underline;
            cursor: pointer;
            display: inline-block;
        }}
    </style>
    <script>
    function setUrlToInput(url) {{
        const inputs = window.parent.document.querySelectorAll('input[type="text"]');
        for(let input of inputs){{
            if(input.placeholder && input.placeholder.toLowerCase().includes("url")){{
                input.value = url;
                input.dispatchEvent(new Event('input', {{ bubbles: true }}));
                input.focus();
                break;
            }}
        }}
    }}
    </script>
""", unsafe_allow_html=True)

# -------------------- USER GUIDE --------------------
st.markdown(f"""
<div class="guide-box">
  <h4>📝 Panduan Penggunaan:</h4>
  <ul>
    <li>Salin <b>URL video TikTok</b> yang ingin dianalisis dan berkaitan dengan tema TNI menduduki Jabatan Sipil.</li>
    <li>Tempelkan pada kotak input di bawah atau klik contoh link di bawah untuk mengisi otomatis.</li>
    <li>Contoh URL video TikTok yang benar:<br>
      <div class="clickable-div" role="button" tabindex="0"
           onclick="setUrlToInput('https://www.tiktok.com/@nusantarasatu_/video/7481196599603973384')"
           onkeydown="if(event.key==='Enter'){{setUrlToInput('https://www.tiktok.com/@nusantarasatu_/video/7481196599603973384');}}">
           https://www.tiktok.com/@nusantarasatu_/video/7481196599603973384?q=tni%20masuk%20jabatan%20sipil&t=1754842200076
      </div>
    </li>
    <li>Klik tombol <b>🚀 Ambil & Analisis Komentar</b>.</li>
    <li>Tunggu hingga proses pengambilan dan analisis selesai.</li>
    <li>Lihat hasil analisis sentimen & visualisasi yang tersedia.</li>
  </ul>
  <p><i>Tips:</i> Pastikan video memiliki komentar publik agar hasil analisis lebih akurat.</p>
</div>
""", unsafe_allow_html=True)

# -------------------- NLP Tools --------------------
stemmer = StemmerFactory().create_stemmer()
stopword_remover = StopWordRemoverFactory().create_stop_word_remover()

def case_folding(text):
    return text.lower()

def cleansing(text):
    text = re.sub(r"http\S+|www\S+|pic.twitter\S+", "", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\d+", " ", text)
    return text

def remove_stopwords(text):
    return stopword_remover.remove(text)

def tokenization(text):
    return text.split()

def stemming_process(tokens):
    stemmed_tokens = [stemmer.stem(token) for token in tokens]
    return " ".join(stemmed_tokens) if stemmed_tokens else "[Hasil kosong setelah preprocessing]"

# -------------------- TikTok Scraper --------------------
@st.cache_data
def extract_post_id(post_url):
    try:
        return urlparse(post_url).path.strip('/').split('/')[-1]
    except:
        return None

@st.cache_data
def get_comments(post_id, max_comments=500):
    headers = {
        'accept': '*/*',
        'accept-language': 'en-US,en;q=0.9',
        'referer': 'https://www.tiktok.com/',
        'user-agent': 'Mozilla/5.0'
    }
    comments = []
    cursor = 0
    while len(comments) < max_comments:
        url = f'https://www.tiktok.com/api/comment/list/?aid=1988&count=20&cursor={cursor}&aweme_id={post_id}'
        res = requests.get(url, headers=headers)
        if res.status_code != 200:
            break
        data = json.loads(res.text)
        for cm in data.get('comments', []):
            text = cm.get('text', '')
            if text:
                comments.append({'comment': text})
        if data.get('has_more') != 1:
            break
        cursor += 20
    return pd.DataFrame(comments[:max_comments])

# -------------------- Model Loader --------------------
@st.cache_resource
def load_lstm_model_and_tokenizer():
    model = load_model("models/model_lstm_glove.h5")
    with open("models/tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer

model_lstm, tokenizer = load_lstm_model_and_tokenizer()

def predict_sentiment_lstm(texts, tokenizer, model, max_len=150):
    sequences = tokenizer.texts_to_sequences(texts)
    padded = pad_sequences(sequences, maxlen=max_len)
    preds = model.predict(padded)
    labels = preds.argmax(axis=1)
    label_map = {0: "Negatif", 1: "Positif", 2: "Netral"}
    return [label_map[label] for label in labels]

# -------------------- Kata-kata opini --------------------
negative_words = set([
    "langgar", "oknum", "buruk", "jelek", "bodoh", "malas", "lemot",
    "benci", "tidak", "salah", "parah", "kecewa",
    "jahat", "menyerah", "lambat", "korupsi", "bohong", "rusak", "kontil"
])

positive_words = set([
    "bagus", "mantap", "keren", "baik", "hebat", "terbaik", "rajin",
    "cinta", "terima kasih", "luar biasa", "wow", "woww", "penuh"
])

neutral_words = set([
    "banyak", "sedikit", "sah", "panjang", "isi", "contoh", "ok", "memang", "emg","beli", "ketupat",
    "ruston", "soekarno", "jendral", "tandain"
])


def contains_any(text, word_set):
    tokens = text.split()
    return any(word in tokens for word in word_set)

def adjust_sentiment_label(comment, predicted_label, stemmed_text):
    if stemmed_text == "[Hasil kosong setelah preprocessing]":
        return "Tidak Dianalisis"
    
    # Prioritaskan koreksi berdasar kata positif/negatif/netral
    if contains_any(stemmed_text, positive_words):
        return "Positif"
    elif contains_any(stemmed_text, negative_words):
        return "Negatif"
    elif contains_any(stemmed_text, neutral_words):
        return "Netral"
    
    return predicted_label

# -------------------- MAIN APP --------------------
post_url = st.text_input("🔗 Masukkan URL Video TikTok")

if post_url:
    post_id = extract_post_id(post_url)
    if post_id:
        st.success(f"✅ ID Video: `{post_id}`")
        if st.button("🚀 Ambil & Analisis Komentar"):
            with st.spinner("⏳ Mengambil komentar dari TikTok..."):
                df = get_comments(post_id)

            if df.empty:
                st.warning("⚠️ Tidak ada komentar ditemukan.")
            else:
                st.subheader("💬 Komentar Asli")
                st.dataframe(df)

                # Preprocessing
                with st.spinner("🛠️ Melakukan Preprocessing Data..."):
                    df["case_folding"] = df["comment"].apply(case_folding)
                    df["cleansing"] = df["case_folding"].apply(cleansing)
                    df["no_stopwords"] = df["cleansing"].apply(remove_stopwords)
                    df["tokenized"] = df["no_stopwords"].apply(tokenization)
                    df["stemming"] = df["tokenized"].apply(stemming_process)

                st.subheader("🛠️ Hasil Tahapan Preprocessing")
                st.dataframe(df[["comment", "case_folding", "cleansing", "no_stopwords", "tokenized", "stemming"]])

                with st.spinner("🔍 Melakukan Analisis Sentimen..."):
                    df_non_empty = df[df["stemming"] != "[Hasil kosong setelah preprocessing]"].copy()
                    df_non_empty["sentiment_raw"] = predict_sentiment_lstm(df_non_empty["stemming"].tolist(), tokenizer, model_lstm)
                    df_non_empty["sentiment"] = df_non_empty.apply(
                        lambda row: adjust_sentiment_label(row["comment"], row["sentiment_raw"], row["stemming"]), axis=1)

                df = df.merge(df_non_empty[["stemming", "sentiment"]], how="left", on="stemming")
                df["sentiment"].fillna("Tidak Dianalisis", inplace=True)

                st.subheader("📊 Hasil Analisis Sentimen")
                st.dataframe(df[["comment", "case_folding", "cleansing", "no_stopwords", "tokenized", "stemming", "sentiment"]])
                
                st.subheader("📈 Distribusi Sentimen")
                df_viz = df[df["sentiment"] != "Tidak Dianalisis"]
                if not df_viz.empty:
                    sentiment_counts = df_viz["sentiment"].value_counts().reset_index()
                    sentiment_counts.columns = ["Sentimen", "Jumlah"]

                    colors = {
                        "Positif": positive_color,
                        "Negatif": negative_color,
                        "Netral": neutral_color
                    }
                    
                    fig = go.Figure(data=[go.Pie(
                        labels=sentiment_counts["Sentimen"],
                        values=sentiment_counts["Jumlah"],
                        hole=0.3,
                        marker=dict(
                            colors=[colors[s] for s in sentiment_counts["Sentimen"]],
                            line=dict(color='black', width=2)  # garis tepi slice
                        ),
                        pull=[0.1 if i == 0 else 0 for i in range(len(sentiment_counts))],  # slice pertama sedikit keluar
                        hoverinfo='label+percent+value',
                        textinfo='percent+label',
                        textfont_size=14,
                    )])

                    fig.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)', 
                        plot_bgcolor='rgba(0,0,0,0)',
                        margin=dict(t=40, b=0, l=0, r=0)
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    st.subheader("☁️ WordCloud Tiap Sentimen")
                    for label in df_viz["sentiment"].unique():
                        label_text = " ".join(df_viz[df_viz["sentiment"] == label]["stemming"])
                        if label_text.strip() and label_text != "[Hasil kosong setelah preprocessing]":
                            wordcloud = WordCloud(width=800, height=400, background_color=wc_bg).generate(label_text)
                            fig_wc, ax = plt.subplots(figsize=(10, 5))
                            ax.imshow(wordcloud, interpolation="bilinear")
                            ax.axis("off")
                            st.markdown(f"**Kata-kata Dominan untuk Sentimen: _{label}_**")
                            st.pyplot(fig_wc)
                        else:
                            st.info(f"⚠️ Tidak ada kata yang bisa divisualisasikan untuk sentimen: {label}")
                else:
                    st.info("⚠️ Tidak ada data valid untuk visualisasi distribusi atau wordcloud.")

                st.download_button("💾 Download Hasil CSV", df.to_csv(index=False),
                                   file_name="hasil_sentimen_tiktok.csv", mime="text/csv")
    else:
        st.error("❌ Gagal memproses URL TikTok. Pastikan format URL benar.")
