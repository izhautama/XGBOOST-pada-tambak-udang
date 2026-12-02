"""Beranda aplikasi web prediksi WSD.

Jalankan dari folder ini:  streamlit run Beranda.py
Syarat: model sudah dilatih (python main.py latih).
Halaman lain ada di folder pages/ dan otomatis muncul di menu samping.
"""

import streamlit as st

from antarmuka import komponen

st.set_page_config(page_title="Prediksi WSD Udang Windu", page_icon="🦐", layout="wide")
_, metadata = komponen.butuh_model()

st.title("🦐 Prediksi Risiko White Spot Disease Tambak Udang")
st.markdown(
    "Aplikasi ini memperkirakan **peluang tambak udang terserang White Spot Disease (WSD)** dari kondisi tambak, "
    "lalu menjelaskan **faktor apa yang paling berpengaruh** dan **saran tindakannya**."
)

st.subheader("Mulai dari sini")
kiri, tengah, kanan = st.columns(3)
with kiri:
    st.page_link("pages/1_Prediksi_Satu_Tambak.py", label="**Prediksi satu tambak**", icon="🔍")
    st.caption("Untuk petambak: pilih lokasi di peta, isi formulir, lihat hasil.")
with tengah:
    st.page_link("pages/2_Prediksi_Banyak_Tambak.py", label="**Prediksi banyak tambak**", icon="📄")
    st.caption("Untuk penyuluh: unggah file Excel/CSV berisi banyak tambak.")
with kanan:
    st.page_link("pages/3_Riwayat_dan_Peta.py", label="**Riwayat dan peta**", icon="🗺️")
    st.caption("Lihat semua hasil yang sudah disimpan di peta.")

st.subheader("Cara membaca hasil")
st.markdown("""
- **Risiko Rendah** (peluang < 40%), **Sedang** (40–60%, model ragu), **Tinggi** (≥ 60%).
- **Batang merah** = faktor yang menaikkan risiko, **batang hijau** = faktor yang menurunkan risiko.
- Hasil adalah **perkiraan**, bukan diagnosis. Kepastian infeksi tetap memerlukan **uji PCR**.
""")
st.info(f"Model: XGBoost dilatih pada {metadata['jumlah_data_latih']} tambak udang windu di Bangladesh "
        "(Hasan & Haque, 2020). Baca batasannya di halaman **Panduan dan Batasan**.")
