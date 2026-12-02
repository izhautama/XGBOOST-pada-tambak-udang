"""Panduan pemakaian dan batasan model."""

import streamlit as st

st.set_page_config(page_title="Panduan dan Batasan", page_icon="📘", layout="wide")
st.title("Panduan dan Batasan")

st.markdown("""
### Cara memakai (petambak)
1. Buka **Prediksi Satu Tambak**.
2. **Pilih lokasi**: klik peta, pilih provinsi–desa, cari alamat, atau pakai GPS ponsel.
3. **Isi kondisi tambak** di setiap tab. Semua isian sudah terisi nilai umum; ubah yang berbeda.
   Suhu, pH, dan salinitas boleh dikosongkan bila tidak diukur.
4. Tekan **Prediksi risiko**, baca hasil dan saran, lalu **Simpan** bila perlu.

### Cara membaca hasil
- **Rendah** (< 40%), **Sedang** (40–60%, model ragu), **Tinggi** (≥ 60%).
- **Batang merah** menaikkan risiko, **batang hijau** menurunkannya. Saran hanya muncul untuk faktor yang
  bisa diubah petambak.
- Kotak kuning = **peringatan**: data kosong, lokasi di luar wilayah data latih, atau nilai di luar kebiasaan.

### Batasan (wajib dibaca)
- Model dilatih dari **233 tambak udang windu di Khulna, Bagerhat, dan Satkhira, Bangladesh (2017–2018)**,
  seluruhnya tambak yang pernah terkena WSD.
- Kemampuan model **terbatas**: pada validasi silang bersarang (nested CV) akurasi sekitar 70% dan ROC-AUC 0,71
  (menebak "semua terinfeksi" saja sudah 61,8%). Pada pembagian satu kali per skala, akurasi uji 64–69%.
- Di wilayah yang tidak pernah dilihat model (validasi per zona dan blok spasial), ROC-AUC turun ke 0,54–0,68
  dan akurasi mendekati tebakan. Pita risiko diuji kalibrasinya, tetapi hanya untuk wilayah serupa data latih.
- Untuk tambak di **Indonesia** atau spesies lain (mis. vaname), hasil **belum tervalidasi**.
  Gunakan sebagai bahan diskusi dengan penyuluh, **bukan pengganti uji PCR**.
- Variabel prevalensi siklus berjalan (CurrentPrevalance) sengaja **tidak dipakai** karena baru diketahui
  setelah wabah terjadi (kebocoran data).
- Lokasi (latitude/longitude) hanya dipakai untuk peta dan menentukan zona, **bukan** sebagai fitur model.
  Tambak di luar Khulna, Bagerhat, dan Satkhira diprediksi sebagai **rata-rata tiga zona** tersebut.
- SHAP menjelaskan cara model menimbang faktor (asosiasi), **bukan sebab-akibat**.
""")
