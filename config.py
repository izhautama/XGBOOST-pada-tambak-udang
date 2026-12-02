"""Semua pengaturan program di satu tempat.

Ubah nilai di file ini, bukan di dalam kode program lain.
"""

from pathlib import Path

# ---------------------------------------------------------------- lokasi file
ROOT = Path(__file__).resolve().parent

FILE_DATASET = ROOT / "data" / "WSSVRiskFactor_rev.xlsx"
SHEET_DATASET = "Dateset"  # ejaan asli dari sumber data
FILE_CONTOH_LAPANGAN = ROOT / "data" / "contoh_data_lapangan.csv"

FILE_MODEL = ROOT / "model" / "model_wsd.joblib"
FILE_METADATA = ROOT / "model" / "metadata.json"

FOLDER_TABEL = ROOT / "hasil" / "tabel"
FOLDER_GAMBAR = ROOT / "hasil" / "gambar"
FOLDER_PETA = ROOT / "hasil" / "peta"
FOLDER_PREDIKSI = ROOT / "hasil" / "prediksi"

# ---------------------------------------------------------------- kolom dataset
KOLOM_TARGET = "VirusDetected"           # 1 = WSSV terdeteksi, 0 = tidak
KOLOM_BOCOR = "CurrentPrevalance(%)"     # baru diketahui setelah wabah -> kebocoran data
KOLOM_ID = "SlNo"                        # nomor urut, bukan informasi tambak
KOLOM_LINTANG = "Latitude"
KOLOM_BUJUR = "Longitude"
KOLOM_ZONA = "Zone"
KOLOM_PENDIDIKAN = "FarmerEduaction"     # ejaan asli dari sumber data

# Lokasi tidak dipakai sebagai fitur model (hanya untuk peta),
# supaya model tidak menghafal lokasi survei.
KOLOM_BUKAN_FITUR = [KOLOM_ID, KOLOM_LINTANG, KOLOM_BUJUR, KOLOM_TARGET]

URUTAN_PENDIDIKAN = [
    "No", "Primary", "Junior Secondary", "Secondary",
    "Higher Secondary", "Diploma", "Bachelor's", "Master's",
]
DAFTAR_ZONA = ["Bagerhat", "Khulna", "Satkhira"]  # urutan alfabet = urutan kolom one-hot

# Kolom opsional pada data lapangan (tidak dipakai model).
KOLOM_ID_LAPANGAN = "ID_Tambak"

# ---------------------------------------------------------------- eksperimen
SEED = 42
JUMLAH_FOLD = 5
SKALA_PEMBAGIAN = {"70:30": 0.30, "80:20": 0.20, "90:10": 0.10}
SEED_KESTABILAN = list(range(10))
JUMLAH_PERMUTASI = 500

# Ruang pencarian grid search: 4 x 4 x 3 = 48 kombinasi.
# Nilai acuan JEPIN (0,1; 6; 50) ada di dalamnya.
GRID_HIPERPARAMETER = {
    "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
    "model__max_depth": [2, 3, 4, 6],
    "model__n_estimators": [50, 100, 200],
}

# Ambang probabilitas: >= AMBANG dianggap "terinfeksi".
AMBANG = 0.5

# Kriteria pemilihan hiperparameter. Eksperimen paper memakai F1 (mengikuti paper acuan; hasil_utama.csv).
# Model final aplikasi memakai ROC-AUC: pada nested CV akurasi naik 66,5% -> 70,1% dan ROC-AUC 0,669 -> 0,708
# (hasil/tabel/sensitivitas_kriteria_tuning.csv), karena F1 kelas positif tertipu kelas mayoritas (61,8%).
KRITERIA_MODEL_FINAL = "roc_auc"
KRITERIA_MODEL_FINAL_NAMA = "ROC-AUC"  # nama pada tabel sensitivitas

# ---------------------------------------------------------------- aplikasi
# Kategori risiko untuk pengguna awam (berdasarkan peluang terinfeksi).
# Pita "Sedang" = model ragu; jangan dibaca sebagai aman/tidak aman.
BATAS_RISIKO_SEDANG = 0.4
BATAS_RISIKO_TINGGI = 0.6

# Zona otomatis: tambak penelitian terdekat harus <= radius ini (km),
# selain itu zona = "Lainnya" (di luar wilayah data latih).
RADIUS_ZONA_KM = 30

FILE_RIWAYAT = ROOT / "hasil" / "riwayat_prediksi.db"
