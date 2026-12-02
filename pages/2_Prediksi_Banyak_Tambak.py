"""Prediksi banyak tambak sekaligus dari file CSV/Excel (untuk penyuluh/peneliti)."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import config
from antarmuka import komponen
from wsd import data, grafik, peta
from wsd.prediksi import prediksi_lapangan

st.set_page_config(page_title="Prediksi Banyak Tambak", page_icon="📄", layout="wide")
pipeline, metadata = komponen.butuh_model()

st.title("Prediksi Banyak Tambak (file CSV/Excel)")
st.markdown("Unggah file dengan format yang sama seperti contoh. Kolom **ID_Tambak**, **Latitude**, dan "
            "**Longitude** opsional; jika koordinat ada, hasil ditampilkan di peta. Kode isian mengikuti sheet "
            "`DataCoding` pada dataset.")
st.download_button("Unduh contoh format (CSV)", config.FILE_CONTOH_LAPANGAN.read_bytes(),
                   file_name="contoh_data_lapangan.csv", mime="text/csv")

berkas = st.file_uploader("Unggah data lapangan", type=["csv", "xlsx"])
pakai_contoh = st.checkbox("Coba dengan contoh data (5 tambak)")
if berkas is None and not pakai_contoh:
    st.stop()

df = data.baca_file_lapangan(berkas, berkas.name) if berkas else pd.read_csv(config.FILE_CONTOH_LAPANGAN)
try:
    hasil, nilai_shap = prediksi_lapangan(pipeline, metadata, df)
except ValueError as galat:
    st.error(f"Data tidak valid:\n\n{galat}")
    st.stop()

kolom1, kolom2, kolom3 = st.columns(3)
kolom1.metric("Jumlah tambak", len(hasil))
kolom2.metric("Risiko tinggi", int((hasil["Kategori_Risiko"] == "Tinggi").sum()))
kolom3.metric("Baris dengan peringatan", int((hasil["Peringatan"] != "").sum()))

st.dataframe(hasil, width="stretch", hide_index=True)
st.download_button("Unduh hasil (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                   file_name="hasil_prediksi.csv", mime="text/csv")

st.subheader("Alasan prediksi per tambak (SHAP)")
nomor = st.selectbox("Pilih tambak", range(len(hasil)),
                     format_func=lambda i: f"{hasil.iloc[i][config.KOLOM_ID_LAPANGAN]} – risiko "
                                           f"{hasil.iloc[i]['Kategori_Risiko']} ({hasil.iloc[i]['Peluang_Terinfeksi']:.0%})")
gambar = grafik.shap_waterfall(nilai_shap[nomor])
st.pyplot(gambar)
plt.close(gambar)
st.caption("Batang merah menaikkan peluang terinfeksi, batang biru menurunkannya (satuan log-odds).")

if {config.KOLOM_LINTANG, config.KOLOM_BUJUR} <= set(hasil.columns):
    st.subheader("Peta hasil prediksi")
    st_folium(peta.buat_peta(hasil, "Prediksi", [config.KOLOM_ID_LAPANGAN, "Kategori_Risiko",
                                                  "Peluang_Terinfeksi", "Faktor_Utama_SHAP"]),
              height=500, use_container_width=True, returned_objects=[])
