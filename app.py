import streamlit as st
import torch
import pandas as pd

st.set_page_config(page_title="Rekomendasi Skincare", page_icon="🧴")

#fungsi memuat model
@st.cache_resource
def load_model():
    # model dimuat dari file .pth dari folder yang sama
    return torch.load("model_cluster.pth", 
                      map_location="cpu", weights_only=False)

#fungsi memuat data
@st.cache_data
def load_data():
    return pd.read_csv("hasil_cluster.csv")


#memuat model dan data
try:
    saved = load_model()
    model_ok = True
except Exception as e:
    saved = None
    model_ok = False
    st.warning(f"Model .pth belum bisa dimuat: {e}")

df = load_data()

#mencari kolom cluster secara otomatis
kolom_cluster = next((c for c in df.columns if "cluster" in c.lower()), None)

st.title("🧴 Rekomendasi Produk Skincare")
st.caption("Menggunakan Agglomerative Clustering")

if model_ok:
    st.success("Model berhasil dimuat dari model_cluster.pth")

if kolom_cluster is None:
    st.error("Kolom cluster tidak ditemukan di hasil_cluster.csv")
    st.write("Kolom yang ada:", df.columns.tolist())
    st.stop()

#kolom untuk nama produk
kolom_teks = df.select_dtypes(include="object").columns.tolist()
kolom_nama = st.selectbox(
    "Kolom nama produk",
    kolom_teks if kolom_teks else df.columns.tolist(),
)

#pilih produk
pilihan = st.selectbox("Pilih produk yang kamu suka", df[kolom_nama].astype(str).tolist())
jumlah = st.slider("Jumlah rekomendasi", 1, 20, 5)

if st.button("Tampilkan rekomendasi"):
    baris = df[df[kolom_nama].astype(str) == pilihan].iloc[0]
    cluster_id = baris[kolom_cluster]

    hasil = df[(df[kolom_cluster] == cluster_id) & (df[kolom_nama].astype(str) != pilihan)]

    st.info(f"Produk '{pilihan}' masuk ke Cluster {cluster_id}")
    st.subheader("Produk serupa yang direkomendasikan")

    if hasil.empty:
        st.write("Tidak ada produk lain di cluster ini.")
    else:
        st.dataframe(hasil.head(jumlah), use_container_width=True)

with st.expander("Lihat seluruh data"):
    st.dataframe(df, use_container_width=True)