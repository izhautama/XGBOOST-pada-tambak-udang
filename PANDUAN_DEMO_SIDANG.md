# Panduan Demo Sidang — Program Prediksi WSD

Semua angka di dokumen ini diambil dari `hasil/` (hasil `python main.py eksperimen`) dan dari aplikasi dengan
isian bawaan. Jika eksperimen dijalankan ulang tanpa mengubah kode, angkanya tetap sama.

## 1. Persiapan H-1

- [ ] Laptop terisi penuh dan charger dibawa.
- [ ] Klik dua kali `Jalankan_Aplikasi.bat` sekali untuk memastikan aplikasi terbuka, lalu tutup.
- [ ] Jalankan `python uji_black_box.py` (±1 menit). Hasilnya harus **21/21 kasus berhasil**. Lalu jalankan `python uji_isian_tidak_tahu.py`: harus **7/7 kasus tambahan berhasil**.
- [ ] Siapkan internet (hotspot ponsel). Tanpa internet, **prediksi tetap berjalan**, tetapi latar peta,
      daftar wilayah, pencarian alamat, dan nama alamat otomatis tidak tampil (lihat bagian 4).
- [ ] Salin arsip program (`07_Program_Final_sidang_*.zip`) ke flashdisk sebagai cadangan.
- [ ] Atur zoom browser 110–125% agar tulisan terbaca di proyektor.
- [ ] Tutup aplikasi lain yang berat; eksperimen ulang tidak perlu dijalankan saat sidang (±3 menit).

## 2. Membuka dan menutup aplikasi

1. Klik dua kali `Jalankan_Aplikasi.bat` di folder `07_Program_Final`.
2. Browser terbuka otomatis di `http://localhost:8501`. Jika tidak, ketik alamat itu secara manual.
3. Untuk menutup, tutup jendela hitam (terminal) atau tekan Ctrl+C di jendela tersebut.

## 3. Skenario demo (±7 menit)

| No | Halaman | Langkah | Yang ditunjukkan / hasil yang muncul |
|---|---|---|---|
| 1 | Beranda | Buka aplikasi | Tujuan aplikasi, cara membaca risiko Rendah (< 40%), Sedang (40–60%), Tinggi (≥ 60%) |
| 2 | Prediksi Satu Tambak | Tekan **Coba lokasi tambak penelitian (Khulna, Bangladesh)** | Zona terdeteksi otomatis: **Khulna** (0,0 km) |
| 3 | Prediksi Satu Tambak | Tanpa mengubah formulir, tekan **Prediksi risiko** | Peluang **82,9%**, risiko **Tinggi**; lima faktor SHAP; saran untuk faktor yang menaikkan risiko |
| 4 | Prediksi Satu Tambak | Tab *Pengelolaan air* → **Seberapa sering air diganti** = *29–42 hari sekali* → Prediksi | Peluang turun ke **62,4%** (faktor terkuat model) |
| 5 | Prediksi Satu Tambak | Kembalikan ke *7–28 hari sekali*; **Punya kolam tandon (reservoir)?** = *Ya* → Prediksi | Peluang **65,0%** (reservoir protektif, sejalan dengan Hasan dkk. 2020) |
| 6 | Prediksi Satu Tambak | Kembalikan reservoir ke *Tidak*; tab *Peta/koordinat*: Latitude **-7.45**, Longitude **112.72** (Sidoarjo) → Prediksi | Peringatan di luar wilayah data latih; peluang **85,5%** = rata-rata tiga zona (Khulna 82,9%, Bagerhat/Satkhira 86,7%) |
| 7 | Prediksi Banyak Tambak | Centang **Coba dengan contoh data (5 tambak)** | T01 35,8% Rendah; T02 87,2%, T03 87,5%, T04 65,2%, T05 86,2% Tinggi; waterfall SHAP per tambak; peta |
| 8 | Kinerja Model | Buka tab satu per satu | Lihat ringkasan angka di bagian 5 |
| 9 | Panduan dan Batasan | Gulir ke **Batasan** | Data Bangladesh 2017–2018, belum tervalidasi di Indonesia, bukan pengganti PCR |

Catatan: contoh 5 tambak diambil dari dataset penelitian, jadi hanya contoh format, bukan validasi lapangan.

### 3b. Skenario tiga tingkat risiko (satu tambak, lokasi Khulna)

Mulai dari **Coba lokasi tambak penelitian (Khulna, Bangladesh)**. Ubah hanya isian di tabel, biarkan yang lain bawaan,
lalu tekan **Prediksi risiko**. Angka di bawah sudah dijalankan di aplikasi dan sama dengan perhitungan program.

| Tingkat | Tab *Pengelolaan air* | Tab *Riwayat penyakit* | Hasil |
|---|---|---|---|
| Tinggi | bawaan (*7–28 hari sekali*, reservoir *Tidak*) | bawaan (**65**) | **82,9%**, risiko **Tinggi** |
| Sedang | **Seberapa sering air diganti** = *7–28 hari sekali*; **Punya kolam tandon (reservoir)?** = *Ya* | **30** | **55,2%**, risiko **Sedang** |
| Rendah | **Seberapa sering air diganti** = *Lebih dari 42 hari sekali*; **Punya kolam tandon** = *Ya* | **0** | **12,9%**, risiko **Rendah** (muncul peringatan "di luar rentang data latih: PreviousPrevalence(%)", karena 0% tidak ada di data latih) |

Urutan demo yang aman: Tinggi (tanpa mengubah apa pun), lalu Sedang, lalu Rendah. Isian angka diketik di kotak, lalu
tekan Tab sebelum **Prediksi risiko**. Dropdown dibuka dengan satu klik, lalu pilih opsinya.

### 3c. Isian "Tidak tahu / tidak sesuai" dan "Catatan lain"

1. Kembali ke isian bawaan (Tinggi). Pada tab *Pengelolaan air*, pilih **Seberapa sering air diganti** = *Tidak tahu / tidak sesuai*.
2. Tulis di kolom **Catatan lain**: "Air diganti mengikuti pasang surut, tidak teratur."
3. Tekan **Prediksi risiko**.
4. Yang muncul: peringatan *"tidak diketahui, diisi nilai paling umum data latih: Seberapa sering air diganti"*,
   catatan Anda tampil dengan keterangan *tidak memengaruhi prediksi*, dan peluang **82,9%** (sama dengan isian bawaan,
   karena nilai bawaan memang nilai paling umum data latih).
5. Penjelasan untuk penguji: isian berkode (pilihan dan Ya/Tidak) hanya berlaku pada kode kuesioner Hasan dan Haque. Nilai
   di luar opsi tidak punya arti bagi model, jadi pengguna memilih *Tidak tahu*, dan program memakai nilai paling umum
   dengan peringatan. Bila lima isian atau lebih tidak diketahui, muncul peringatan hasil kurang dapat diandalkan.

### 3d. Unggah banyak tambak dengan berkas demo (9 tambak)

1. Buka **Prediksi Banyak Tambak**. Unggah `data/demo_banyak_tambak.csv` (alih-alih contoh 5 tambak).
2. Yang muncul: **Jumlah tambak 9**, **Risiko tinggi 3**, **Baris dengan peringatan 3**.

| ID_Tambak | Peluang | Kategori |
|---|---|---|
| Rendah-1 (Khulna) | 0,167 | Rendah |
| Rendah-2 (Satkhira), Rendah-3 (Bagerhat) | 0,198 | Rendah |
| Sedang-1 (Bagerhat), Sedang-2 (Satkhira) | 0,515 | Sedang |
| Sedang-3 (Khulna) | 0,519 | Sedang |
| Tinggi-1 (Bagerhat), Tinggi-2 (Satkhira) | 0,851 | Tinggi |
| Tinggi-3 (Khulna) | 0,869 | Tinggi |

3. Gulir ke **Alasan prediksi per tambak (SHAP)** dan pilih satu tambak untuk memperlihatkan waterfall.
4. Berkas ini dibuat untuk demo (nilai tambak disusun dari isian bawaan), bukan data lapangan.

## 4. Jika internet tidak tersedia

| Fitur | Tanpa internet |
|---|---|
| Prediksi satu tambak (tombol contoh lokasi atau koordinat diketik) | Berjalan normal |
| Prediksi banyak tambak, riwayat, kinerja, panduan | Berjalan normal |
| Latar peta (OpenStreetMap/citra satelit) | Kosong abu-abu, penanda tetap ada |
| Daftar provinsi–desa, cari alamat, nama alamat otomatis | Muncul peringatan "Layanan lokasi tidak dapat dihubungi" |

Kasus ini ikut diuji otomatis di `uji_black_box.py` (kasus "Layanan lokasi tidak tersedia").

## 5. Angka kunci untuk presentasi

| Hal | Angka |
|---|---|
| Data | 233 tambak (Khulna 150, Satkhira 57, Bagerhat 26); terinfeksi 144 (61,8%) |
| Pembagian | 70:30 = 163/70; 80:20 = 186/47; 90:10 = 209/24 (bertingkat, seed 42) |
| Skenario A (dengan CurrentPrevalance), rata-rata 3 skala | Accuracy 99,52%, F1 99,61%, ROC-AUC 0,996, MCC 0,990 |
| Aturan tunggal "CurrentPrevalance > 0" (tanpa ML) | Accuracy 97,85%, MCC 0,956 |
| Porsi SHAP CurrentPrevalance pada skenario A | 95,2% |
| Skenario B (tanpa CurrentPrevalance), rata-rata 3 skala | Accuracy 66,36%, F1 74,15%, ROC-AUC 0,635, MCC 0,267 |
| Skenario B per skala (accuracy / ROC-AUC / MCC) | 70:30 = 68,6% / 0,652 / 0,314; 80:20 = 63,8% / 0,699 / 0,198; 90:10 = 66,7% / 0,556 / 0,289 |
| Baseline "selalu terinfeksi" | Accuracy 61,8%, F1 76,4%, MCC 0 |
| Kestabilan 10 seed, skenario B (F1 rata-rata ± SD) | 70:30 = 0,769 ± 0,022; 80:20 = 0,760 ± 0,023; 90:10 = 0,781 ± 0,048 |
| Uji permutasi (hipotesis) | ROC-AUC 0,704 vs label acak 0,503 (SD 0,052); p = 0,002 → H₀ ditolak |
| Faktor SHAP teratas skenario B | Frekuensi ganti air 14,4%, Zona Khulna 12,8%, prevalensi siklus sebelumnya 11,5% |
| Validasi per zona (ROC-AUC / MCC) | Bagerhat 0,667 / −0,023; Khulna 0,538 / 0,020; Satkhira 0,677 / 0,264 |
| Model final aplikasi (tuning ROC-AUC), nested CV 15 lipatan | Akurasi 70,1%, ROC-AUC 0,708, MCC 0,341 (protokol F1 paper pada nested CV: 66,5% / 0,669) |
| Random Forest (pembanding, nested CV) | Akurasi 72,5%, ROC-AUC 0,748 |
| Validasi blok spasial (10 gugus koordinat) | ROC-AUC 0,592, akurasi 61,8% (acak: 0,711 / 67,0%) |
| Kalibrasi pita risiko (nested CV) | Rendah ≈ 18% terinfeksi, Sedang ≈ 62%, Tinggi ≈ 74% |
| Uji permutasi, hiperparameter acuan (tanpa seleksi di data ini) | ROC-AUC 0,715; p = 0,002 |
| Uji black-box | 21/21 kasus berhasil |

## 6. Antisipasi pertanyaan penguji

**Mengapa akurasi skenario B hanya sekitar 66%?**
Skenario B adalah estimasi yang jujur setelah CurrentPrevalance dibuang. Akurasi 97–99% pada penelitian terdahulu
sama dengan akurasi aturan tunggal "CurrentPrevalance > 0" (97,85%), sehingga angka tinggi itu berasal dari
kebocoran data, bukan dari kemampuan model. Uji permutasi (p = 0,002) membuktikan sinyal skenario B nyata, walau lemah.

**Mengapa tidak memakai SMOTE?**
Perbandingan kelas 61,8% : 38,2% tergolong sedang. Ketidakseimbangan ditangani dengan pembagian bertingkat
(*stratified*), pemilihan model berdasarkan F1, dan pelaporan MCC serta ROC-AUC yang tidak tertipu kelas mayoritas.

**Mengapa tidak membandingkan dengan Random Forest, SVM, atau Logistic Regression?**
Alur utama mengikuti Abdurrosyid dan Almais (2025) yang hanya memakai XGBoost; pembanding utamanya dua patokan tanpa *machine learning*
(*baseline* kelas mayoritas dan aturan tunggal) yang membuktikan kebocoran. Sebagai analisis tambahan (`python main.py sensitivitas`)
diuji pula Random Forest, Extra Trees, dan regresi logistik dengan nested CV: Random Forest memperoleh akurasi 72,5% dan
ROC-AUC 0,748, lebih tinggi dari XGBoost ROC-AUC (70,1% / 0,708). Uji berpasangan pada 15 lipatan luar (corrected resampled t-test) menyatakan selisih itu belum signifikan: ROC-AUC p = 0,107 (RF menang di 13 dari 15 lipatan), akurasi p = 0,437, MCC p = 0,469. Jawab terus terang: pada data sekecil 233 baris, model berbasis
rata-rata banyak pohon (bagging) memang lebih stabil daripada boosting; XGBoost dipertahankan karena itu fokus penelitian
dan SHAP-nya langsung tersedia (TreeExplainer). Perlu dikonfirmasi ke pembimbing.

**Mengapa Latitude/Longitude dibuang tetapi zona dipakai?**
Koordinat per tambak membuat model menghafal lokasi survei. Zona hanya tiga kategori dengan prevalensi berbeda
(52,7%; 77,2%; 80,8%) dan tersedia saat prediksi. Ketergantungan pada wilayah diuji lewat validasi per zona.

**Apakah aplikasi bisa dipakai di Indonesia?**
Belum tervalidasi. Saat diuji pada zona yang tidak ikut dilatih, ROC-AUC turun ke 0,54–0,68. Aplikasi memberi
peringatan dan memakai rata-rata tiga zona untuk lokasi di luar Bangladesh. Hasilnya bahan diskusi, bukan diagnosis.

**Mengapa hiperparameter terbaik berbeda di tiap skala?**
Data kecil membuat skor F1 validasi silang antarkombinasi sangat berdekatan (lihat heatmap grid search). Pada
skenario A banyak kombinasi meraih skor yang sama persis, tanda lain bahwa satu fitur sudah menentukan hasil.

**Mengapa pengelola tambak (Operator) tidak berpengaruh, padahal signifikan pada Hasan dkk. (2020)?**
Pada model ini nilai SHAP Operator nol untuk semua tambak, artinya pohon XGBoost tidak pernah memakainya. Secara
univariat pada dataset, tambak yang dikelola pemilik 64,0% terinfeksi vs 50,0% (chi-kuadrat p = 0,16, tidak signifikan);
hubungan signifikan pada Hasan dkk. (2020) baru muncul setelah variabel lain dikendalikan (regresi logistik). Arah pada Tabel 7
Hasan dkk. (pemilik = OR 2,7) sejalan dengan data. Jawab sebagai keterbatasan, bukan sebab-akibat.

**Apa bedanya SHAP dengan *feature importance* biasa?**
SHAP memberi kontribusi per tambak dengan tanda (menaikkan/menurunkan) dan jumlahnya sama dengan keluaran model,
sehingga bisa menjelaskan satu prediksi (waterfall) sekaligus seluruh data (beeswarm).

**Apa hubungannya dengan integrasi Islam?**
QS. Al-Hujurat: 6 (*tabayyun*): luaran model diperlakukan sebagai berita yang harus diperiksa. SHAP dipakai untuk
menelusuri dasar prediksi, dan aplikasi menegaskan bahwa kepastian infeksi tetap memerlukan uji PCR.

## 7. Masalah saat demo

| Gejala | Tindakan |
|---|---|
| Browser tidak terbuka otomatis | Buka `http://localhost:8501` secara manual |
| "Port 8501 is already in use" | Aplikasi sudah berjalan di jendela lain; pakai tab browser yang ada atau tutup jendela lama |
| Halaman kosong / berputar lama | Tekan F5; halaman pertama memuat model ±5 detik |
| Peta abu-abu | Internet tidak tersedia; lanjutkan dengan tombol contoh lokasi atau koordinat |
| "Model belum ada" | `Jalankan_Aplikasi.bat` akan melatih model otomatis (±10 detik) |
