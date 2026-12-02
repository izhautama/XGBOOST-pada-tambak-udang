# Program Prediksi White Spot Disease (WSD) Tambak Udang Windu

XGBoost + SHAP + peta sebaran tambak. Alur mengikuti Abdurrosyid & Almais (2025, JEPIN 11(1)) tanpa PCA.

## Struktur folder

```
07_Program_Final/
├── Jalankan_Aplikasi.bat  ← klik dua kali untuk membuka aplikasi web (demo/sidang)
├── PANDUAN_DEMO_SIDANG.md ← skenario demo, angka kunci, antisipasi pertanyaan penguji
├── .streamlit/config.toml ← tema terang, menu pengembang disembunyikan
├── config.py              ← SEMUA pengaturan (path, kolom, grid, skala, seed, batas risiko)
├── main.py                ← perintah terminal: eksperimen | latih | prediksi | contoh
├── uji_black_box.py       ← uji black-box aplikasi web + perintah terminal → hasil/tabel/uji_black_box.csv
├── uji_isian_tidak_tahu.py ← uji tambahan isian "Tidak tahu" dan catatan bebas
├── Beranda.py             ← aplikasi web: halaman awal (streamlit run Beranda.py)
├── pages/                 ← halaman aplikasi web (otomatis muncul di menu samping)
│   ├── 1_Prediksi_Satu_Tambak.py    untuk petambak: lokasi di peta + formulir berbahasa awam
│   ├── 2_Prediksi_Banyak_Tambak.py  untuk penyuluh: unggah CSV/Excel
│   ├── 3_Riwayat_dan_Peta.py        hasil yang disimpan (SQLite) di peta
│   ├── 4_Peta_Data_Penelitian.py    233 tambak data latih
│   ├── 5_Kinerja_Model.py
│   └── 6_Panduan_dan_Batasan.py
├── antarmuka/             ← kode tampilan (tidak berisi logika model)
│   ├── komponen.py        muat model, isian awal formulir, gauge, grafik faktor, peta
│   ├── geolokasi.py       wilayah provinsi→desa, cari alamat, koordinat → alamat (butuh internet)
│   └── riwayat.py         simpan/baca/hapus riwayat prediksi (SQLite)
├── wsd/                   ← kode inti model, satu file satu tugas
│   ├── data.py            muat dataset, ubah teks → angka, periksa data lapangan
│   ├── kamus.py           label bahasa Indonesia, pilihan, satuan, konversi, saran (kode = DataCoding)
│   ├── lokasi.py          zona otomatis dari koordinat (tambak penelitian terdekat)
│   ├── model.py           pipeline, grid search, simpan/muat model
│   ├── evaluasi.py        metrik, uji per skala, kestabilan, patokan, permutasi, per zona, grid search, praproses
│   ├── penjelasan.py      SHAP (audit kebocoran + alasan per tambak)
│   ├── peta.py            peta sebaran tambak (GIS, Folium)
│   ├── grafik.py          semua gambar PNG (termasuk diagram alur dan arsitektur aplikasi)
│   ├── naskah.py          tabel pendukung Bab III/IV (spesifikasi, deskripsi, pengodean, pencilan, skenario, Hasan dkk.)
│   └── prediksi.py        alur prediksi + kategori risiko
├── requirements.txt
├── data/
│   ├── WSSVRiskFactor_rev.xlsx      dataset Hasan & Haque (2020), 233 tambak
│   └── contoh_data_lapangan.csv     contoh format input (untuk unggah banyak tambak)
├── model/                 ← hasil `latih`: model_wsd.joblib + metadata.json
└── hasil/                 ← hasil `eksperimen`, `prediksi`, dan riwayat_prediksi.db
    ├── tabel/   gambar/   peta/   prediksi/
    └── gambar/aplikasi/   tangkapan layar halaman aplikasi (dibuat manual di browser, untuk Bab IV)
```

## Formulir untuk orang awam

Halaman **Prediksi Satu Tambak** tidak meminta kode angka:

- **Lokasi**: klik peta, pilih provinsi → kabupaten → kecamatan → desa, cari alamat, atau GPS ponsel.
  Zona model (Khulna/Bagerhat/Satkhira) ditentukan **otomatis** dari tambak penelitian terdekat (≤ 30 km);
  di luar itu zona = "Lainnya": peluang dihitung sebagai rata-rata log-odds tiga zona penelitian
  (bukan semua kolom zona = 0, yang oleh model dibaca "bukan Khulna" sehingga peluang ikut naik) dan muncul peringatan.
- **Kondisi tambak**: 42 pertanyaan berbahasa Indonesia dalam 9 tab, berupa pilihan/Ya-Tidak/angka,
  sudah terisi nilai paling umum. Satuan dibuat akrab: kedalaman dalam **meter** (dikonversi ke kaki),
  padat tebar **ekor per m²** (dikonversi ke per 40 m²).
- **Hasil**: gauge risiko Rendah/Sedang/Tinggi, 5 faktor SHAP, saran tindakan, tombol simpan ke peta.
- Kode pilihan di `wsd/kamus.py` mengikuti sheet `DataCoding` dataset asli (dicek otomatis saat pengujian).

## Alur program

```mermaid
flowchart TD
    A[Dataset 233 tambak] --> B[Buang SlNo, Latitude, Longitude<br>pendidikan → angka, zona → one-hot]
    B --> C{Skenario}
    C -->|A: 46 fitur| D
    C -->|B: 45 fitur, tanpa CurrentPrevalance| D
    D[Bagi data 70:30 / 80:20 / 90:10] --> E[Pipeline: imputasi rata-rata → Min-Max → XGBoost]
    E --> F[Grid search 48 kombinasi × 5-fold di data latih]
    F --> G[Uji 1 kali di data uji<br>precision, recall, F1, accuracy, ROC-AUC, MCC]
    G --> H[SHAP + kestabilan 10 seed + permutasi + per zona]
    B -->|Latitude, Longitude| P[Peta sebaran]
    B -->|skenario B, 233 data| M[Model final → prediksi data lapangan]
```

## Cara menjalankan

**Untuk demo/sidang:** klik dua kali `Jalankan_Aplikasi.bat` (browser terbuka di `http://localhost:8501`).
Skenario demo, angka kunci, dan antisipasi pertanyaan ada di `PANDUAN_DEMO_SIDANG.md`.
Pengaturan tampilan (tema terang, menu pengembang disembunyikan) ada di `.streamlit/config.toml`.

Sekali saja (Windows):

```bash
py -3.12 -m venv %USERPROFILE%\.venvs\wsd-paper
%USERPROFILE%\.venvs\wsd-paper\Scripts\pip install -r requirements.txt
```

Di VS Code: buka folder ini → menu **Run and Debug** → pilih salah satu dari 5 profil → **Ctrl+F5**.
Atau lewat terminal (venv aktif):

| Perintah | Fungsi | Waktu |
|---|---|---|
| `python main.py eksperimen` | Ulang seluruh eksperimen paper → `hasil/` | ±4 menit |
| `python main.py latih` | Latih model final (skenario B, 233 data) → `model/` | ±10 detik |
| `python main.py prediksi data/contoh_data_lapangan.csv` | Prediksi data lapangan → `hasil/prediksi/` | ±5 detik |
| `python main.py contoh` | Buat ulang contoh format data lapangan | ±3 detik |
| `python main.py sensitivitas` | Analisis sensitivitas + pencarian peningkatan akurasi (nested CV, kalibrasi, spasial) → `hasil/tabel/sensitivitas_*.csv`; tidak mengubah tabel paper | ±8 menit |
| `streamlit run Beranda.py` | Aplikasi web (prediksi satu/banyak tambak, riwayat, peta) | — |
| `python uji_black_box.py` | Uji black-box 21 kasus (aplikasi web, tanpa internet, terminal) → `hasil/tabel/uji_black_box.csv` | ±1 menit |
| `python uji_isian_tidak_tahu.py` | 7 uji tambahan: opsi "Tidak tahu / tidak sesuai" (diisi nilai paling umum data latih, dengan peringatan) dan kolom "Catatan lain" (tersimpan di riwayat, tidak memengaruhi prediksi) | ±30 detik |

## Keluaran untuk naskah (Bab III–IV)

Semua file di bawah dibuat ulang oleh `python main.py eksperimen`, kecuali `uji_black_box.csv`
(`python uji_black_box.py`) dan `gambar/aplikasi/` (tangkapan layar).

| Sub-bab | File di `hasil/` | Isi |
|---|---|---|
| 3.1 | `gambar/gambar3_alur_penelitian.png` | Diagram alur penelitian |
| 3.2 | `tabel/spesifikasi_lingkungan.csv` | Prosesor, RAM, OS, versi Python dan pustaka |
| 3.3–3.4 | `tabel/sampel_data.csv`, `tabel/datacoding.csv` | 5 baris pertama dataset; kamus kode asli (sheet DataCoding) |
| 3.4 | `tabel/deskripsi_data.csv`, `tabel/distribusi_kelas.csv`, `gambar/gambar1_…` | Tipe, kosong, min, max, rata-rata, SD; sebaran kelas per zona |
| 3.5 | `tabel/pengkodean_variabel.csv`, `tabel/cek_outlier.csv` | Pendidikan → 0–7, zona → one-hot; jumlah pencilan 1,5×IQR (dilaporkan, tidak dibuang) |
| 3.6 | `tabel/pembagian_data.csv` | Jumlah latih/uji dan kelasnya per skala, bobot satu kesalahan |
| 3.8 | `tabel/ruang_hiperparameter.csv` | Nilai grid search (4 × 4 × 3 = 48 kombinasi) |
| 3.10 | `tabel/skenario_pengujian.csv` | Matriks 6 model: skenario A/B × skala |
| 3.x desain aplikasi | `gambar/gambar16_arsitektur_aplikasi.png`, `gambar/gambar17_alur_prediksi_aplikasi.png` | Lapisan aplikasi; alur halaman prediksi satu tambak |
| 4.1 | `tabel/korelasi_target.csv`, `gambar/gambar2_…` | Korelasi fitur dengan target |
| 4.2 | `tabel/statistik_praproses_B_80_20.csv`, `tabel/contoh_praproses_B_80_20.csv` | Rata-rata imputasi, min/max; 5 tambak asli → imputasi → Min-Max |
| 4.3 | `tabel/hasil_grid_search.csv`, `gambar/gambar13_grid_search_B_80_20.png` | F1 CV 48 kombinasi × 6 model; heatmap model B 80:20 |
| 4.4 | `tabel/hasil_utama.csv`, `gambar/gambar4_…`, `gambar5_…`, `gambar12_confusion_matrix_semua.png`, `gambar9_kurva_roc.png` | Hiperparameter terbaik + metrik uji; confusion matrix; ROC |
| 4.5 | `tabel/patokan.csv`, `hasil_kestabilan.csv`, `ringkasan_kestabilan.csv`, `gambar/gambar6_…` | Patokan dan kestabilan 10 seed |
| 4.5 (hipotesis) | `tabel/ringkasan.json`, `tabel/permutasi_skor_acak.csv`, `gambar/gambar14_uji_permutasi.png` | Uji permutasi 500 kali |
| 4.6 | `tabel/shap_A.csv`, `shap_B.csv`, `gambar/gambar7_…`, `gambar8_…` | SHAP global |
| 4.6 | `tabel/contoh_waterfall_B_80_20.csv`, `gambar/gambar10_…`, `gambar11_…` | SHAP per tambak (waterfall) |
| 4.6–4.7 | `tabel/perbandingan_faktor_hasan.csv` | Lima faktor signifikan Hasan dkk. (2020) vs peringkat dan arah SHAP skenario B |
| 4.7 | `tabel/validasi_per_zona.csv`, `gambar/gambar15_validasi_per_zona.png` | Latih 2 zona, uji 1 zona (keterbatasan) |
| implementasi | `tabel/uji_black_box.csv`, `gambar/aplikasi/*.png` | Hasil uji black-box; tangkapan layar halaman |

## Format data lapangan

Sama dengan kolom dataset, **tanpa** `SlNo`, `VirusDetected`, dan `CurrentPrevalance(%)`.
Opsional: `ID_Tambak`, `Latitude`, `Longitude` (untuk peta). Lihat `data/contoh_data_lapangan.csv`.

- `FarmerEduaction`: No, Primary, Junior Secondary, Secondary, Higher Secondary, Diploma, Bachelor's, Master's
- `Zone`: Khulna, Bagerhat, Satkhira (zona lain tetap diproses, tetapi diberi peringatan)
- Kolom lain berupa angka sesuai kode di sheet `DataCoding` dataset; Temperature, pH, Salinity boleh kosong.

## Mengapa SHAP dan GIS

- **SHAP** dipakai untuk (1) audit: pada skenario A, 95,2% kontribusi berasal dari CurrentPrevalance → bukti
  kebocoran data; (2) alasan per tambak: faktor apa yang menaikkan/menurunkan peluang terinfeksi.
- **Latitude/Longitude** dipakai untuk peta dan validasi per zona, **tidak** sebagai fitur model,
  agar model tidak menghafal lokasi survei.

## Batasan

Model hanya sedikit lebih baik daripada menebak "semua terinfeksi" (akurasi uji ±64–69%, ROC-AUC ±0,64–0,70).
Data berasal dari tambak udang windu Bangladesh 2017–2018 yang pernah terkena WSD. Hasil untuk lokasi atau
spesies lain belum tervalidasi. Gunakan sebagai bahan pertimbangan, bukan pengganti uji PCR.

## Peningkatan akurasi dan analisis sensitivitas

Tabel paper (`hasil_utama.csv` dan lainnya) memakai F1 sebagai kriteria tuning, mengikuti paper acuan, dan tidak diubah.
Model final aplikasi dituning dengan ROC-AUC (`config.KRITERIA_MODEL_FINAL`). Dasarnya `python main.py sensitivitas`:

| Protokol (nested CV, 15 lipatan luar) | ROC-AUC | Akurasi |
|---|---|---|
| XGBoost, tuning F1 (alur paper) | 0,669 | 66,5% |
| XGBoost, tuning ROC-AUC / MCC (model final) | 0,708 / 0,710 | 70,1% |
| XGBoost, grid 288 kombinasi | 0,710 | 69,1% |
| Random Forest (pembanding, bukan model aplikasi) | 0,748 | 72,5% |

Plafon XGBoost pada 233 baris adalah sekitar 0,71 / 70%: regularisasi, one-hot, seleksi fitur, ambang, dan grid lebih
luas tidak menambah (selisih di bawah noise, `sensitivitas_kandidat.csv`). Peluang dikalibrasi cukup baik per pita risiko
(`sensitivitas_kalibrasi.csv`). Pembagian blok spasial hanya ROC-AUC 0,59 (`sensitivitas_validasi_spasial.csv`).
