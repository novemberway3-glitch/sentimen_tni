import pandas as pd

# Baca keempat dataset
df1 = pd.read_csv("output.csv")
df2 = pd.read_csv("output_2.csv")
df3 = pd.read_csv("output_3.csv")
df4 = pd.read_csv("output_4.csv")

# Gabungkan semua
combined_df = pd.concat([df1, df2, df3, df4], ignore_index=True)

# Tampilkan
print(combined_df.head())

# 3. (Opsional) Hapus duplikat jika perlu
combined_df = combined_df.drop_duplicates()

# 4. Simpan ke satu file CSV
combined_df.to_csv("gabungan_dataset.csv", index=False)
