import pandas as pd
from transformers import pipeline

# 1. Baca dataset gabungan (hasil concat 4 file)
df = pd.read_csv("gabungan_dataset.csv")

# 2. Pastikan ada kolom komentar
# Gantilah 'comment' sesuai nama kolom sebenarnya jika berbeda
if "comment" not in df.columns:
    raise ValueError("Kolom 'comment' tidak ditemukan dalam file CSV.")

# 3. Load model sentimen w11wo
sentiment_model = pipeline("text-classification", model="w11wo/indonesian-roberta-base-sentiment-classifier")

# 4. Bersihkan teks (opsional tapi disarankan)
import re
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|pic.twitter\S+", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\d+", "", text)
    return text.strip()

df["clean_text"] = df["comment"].apply(clean_text)

# 5. Prediksi sentimen
df["sentiment"] = df["clean_text"].apply(lambda x: sentiment_model(x)[0]['label'].upper())

# 6. Simpan ke CSV
df.to_csv("gabungan_dataset_label_sentimen.csv", index=False)
print("✅ Labeling selesai. File disimpan sebagai 'gabungan_dataset_label_sentimen.csv'")
