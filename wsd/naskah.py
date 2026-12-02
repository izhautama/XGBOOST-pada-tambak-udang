"""Tabel pendukung naskah skripsi (Bab III dan Bab IV) yang tidak memengaruhi model.

Semua fungsi mengembalikan DataFrame; penyimpanan ke CSV dilakukan oleh main.py.
"""

import importlib.metadata
import os
import platform
import sys

import pandas as pd
import shap
from sklearn.model_selection import train_test_split

import config
from wsd import kamus

PUSTAKA = ["pandas", "numpy", "scikit-learn", "xgboost", "shap", "matplotlib", "openpyxl", "joblib",
           "folium", "streamlit", "streamlit-folium", "plotly"]

# Lima faktor risiko signifikan pada model akhir regresi logistik Hasan dkk. (2020), Aquaculture 526:735348,
# bagian 3.7 dan Tabel 7. Temuan ditulis mengikuti narasi bagian 3.7.
FAKTOR_HASAN = [
    ("Operator", "Pengelola tambak", 4.8, "0,03",
     "Tabel 7: tambak yang dioperasikan pemilik (Yes) memiliki OR 2,7 (95% CI 1,1–6,5) dibanding tidak "
     "(Ref.); pada dataset, 63,9% tambak yang dikelola pemilik terinfeksi vs 50,0% yang tidak. Narasi "
     "bagian 3.7 menyebut arah sebaliknya, sehingga arah mengikuti Tabel 7 dan data"),
    ("FertilizerUse", "Jenis pupuk", 11.7, "0,009",
     "Pupuk campuran organik + anorganik paling berisiko; organik OR 0,08, anorganik OR 0,2, "
     "tanpa pupuk OR 0,3 dibanding campuran"),
    ("WaterSource_DirectNatural", "Sumber air (alami langsung)", 16.2, "0,001",
     "Sumber tidak langsung (melalui tambak lain, kanal, air olahan) paling berisiko; "
     "langsung dari sungai/laut OR 1,4; air bor OR 0,2; air hujan OR 0,5"),
    ("Reservoir", "Reservoir", 13.8, "< 0,001",
     "Reservoir bersifat protektif: odds WSD 0,05 (0,003–0,3) dibanding tambak tanpa reservoir"),
    ("WaterExchangeFrequency", "Frekuensi pergantian air", 20.8, "< 0,001",
     "Ganti air < 29 hari OR 1,8 (0,8–4,3); 29–42 hari OR 0,3 (0,1–0,8); > 42 hari OR 0,29 (0,09–0,93) "
     "dibanding tidak pernah mengganti air"),
]


def distribusi_kelas(mentah: pd.DataFrame) -> pd.DataFrame:
    """Jumlah tambak terinfeksi/tidak per zona dan total, beserta persentasenya."""
    tabel = pd.crosstab(mentah[config.KOLOM_ZONA], mentah[config.KOLOM_TARGET])
    tabel = tabel.loc[["Khulna", "Satkhira", "Bagerhat"]]
    tabel.loc["Total"] = tabel.sum()
    tabel.columns = ["tidak_terinfeksi", "terinfeksi"]
    tabel["jumlah"] = tabel.sum(axis=1)
    tabel["persen_terinfeksi"] = 100 * tabel["terinfeksi"] / tabel["jumlah"]
    return tabel.rename_axis("zona").reset_index()


def deskripsi_data(mentah: pd.DataFrame) -> pd.DataFrame:
    """Statistik deskriptif setiap kolom dataset (kecuali nomor urut dan koordinat).

    Tipe diambil dari kamus formulir; kolom teks (Zone, FarmerEduaction) tidak
    punya min/max/rata-rata karena baru diubah ke angka saat praproses.
    """
    tipe_kamus = {"angka": "numerik", "pilihan": "kategori (kode DataCoding)", "yatidak": "biner (1 = ya, 0 = tidak)"}
    tipe_khusus = {
        config.KOLOM_ZONA: "kategori (teks)",
        config.KOLOM_PENDIDIKAN: "ordinal (teks)",
        config.KOLOM_BOCOR: "numerik (%)",
        config.KOLOM_TARGET: "target biner (1 = terinfeksi)",
    }
    baris = []
    for kolom in mentah.columns.drop([config.KOLOM_ID, config.KOLOM_LINTANG, config.KOLOM_BUJUR]):
        isi = mentah[kolom]
        angka = pd.api.types.is_numeric_dtype(isi)
        info = kamus.KAMUS.get(kolom, {})
        baris.append({
            "variabel": kolom,
            "keterangan": info.get("label", ""),
            "tipe": tipe_khusus.get(kolom) or tipe_kamus[info["tipe"]],
            "n_terisi": int(isi.notna().sum()),
            "n_kosong": int(isi.isna().sum()),
            "min": isi.min() if angka else None,
            "max": isi.max() if angka else None,
            "rata2": isi.mean() if angka else None,
            "sd": isi.std() if angka else None,
            "jumlah_nilai_unik": int(isi.nunique()),
        })
    return pd.DataFrame(baris)


def sampel_data(mentah: pd.DataFrame, jumlah: int = 5) -> pd.DataFrame:
    """Beberapa baris pertama dataset mentah (semua kolom) untuk tabel contoh data."""
    return mentah.head(jumlah)


def datacoding(path=config.FILE_DATASET) -> pd.DataFrame:
    """Sheet DataCoding (kamus pengodean asli dataset) dengan sel gabungan diisi ke bawah."""
    tabel = pd.read_excel(path, sheet_name="DataCoding")
    kolom_isi = ["Variables category", "Variables", "Variables type"]
    tabel[kolom_isi] = tabel[kolom_isi].ffill()
    return tabel


def pengkodean_variabel() -> pd.DataFrame:
    """Pengodean dua variabel teks: pendidikan (ordinal 0-7) dan zona (one-hot 3 kolom)."""
    arti = kamus.KAMUS[config.KOLOM_PENDIDIKAN]["opsi"]
    baris = [{"variabel": config.KOLOM_PENDIDIKAN, "nilai_asli": nama, "arti": arti[nama], "hasil_kode": str(i)}
             for i, nama in enumerate(config.URUTAN_PENDIDIKAN)]
    kolom_zona = [f"Zone_{z}" for z in config.DAFTAR_ZONA]
    for zona in config.DAFTAR_ZONA:
        kode = ", ".join(f"{k} = {int(k == f'Zone_{zona}')}" for k in kolom_zona)
        baris.append({"variabel": config.KOLOM_ZONA, "nilai_asli": zona, "arti": f"Zona {zona}", "hasil_kode": kode})
    return pd.DataFrame(baris)


def cek_outlier(mentah: pd.DataFrame) -> pd.DataFrame:
    """Jumlah pencilan per variabel numerik menurut aturan 1,5 x IQR (hanya dilaporkan, tidak dibuang)."""
    numerik = [k for k, v in kamus.KAMUS.items() if v["tipe"] == "angka"] + [config.KOLOM_BOCOR]
    baris = []
    for kolom in numerik:
        isi = mentah[kolom].dropna()
        q1, q3 = isi.quantile([0.25, 0.75])
        bawah, atas = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        jumlah = int(((isi < bawah) | (isi > atas)).sum())
        baris.append({"variabel": kolom, "n": len(isi), "q1": q1, "q3": q3, "batas_bawah": bawah,
                      "batas_atas": atas, "jumlah_pencilan": jumlah, "persen_pencilan": 100 * jumlah / len(isi)})
    return pd.DataFrame(baris)


def pembagian_data(target: pd.Series) -> pd.DataFrame:
    """Jumlah data latih/uji dan kelasnya per skala (pembagian sama dengan eksperimen)."""
    baris = []
    for skala, porsi in config.SKALA_PEMBAGIAN.items():
        latih, uji = train_test_split(target.index, test_size=porsi, stratify=target, random_state=config.SEED)
        baris.append({
            "skala": skala,
            "n_latih": len(latih), "latih_terinfeksi": int(target[latih].sum()),
            "latih_tidak_terinfeksi": int((target[latih] == 0).sum()),
            "n_uji": len(uji), "uji_terinfeksi": int(target[uji].sum()),
            "uji_tidak_terinfeksi": int((target[uji] == 0).sum()),
            "poin_akurasi_per_kesalahan": 100 / len(uji),
        })
    return pd.DataFrame(baris)


def ruang_hiperparameter() -> pd.DataFrame:
    baris = [{"hiperparameter": k.removeprefix("model__"), "nilai_diuji": "; ".join(str(v) for v in nilai),
              "jumlah_nilai": len(nilai)} for k, nilai in config.GRID_HIPERPARAMETER.items()]
    return pd.DataFrame(baris)


def skenario_pengujian(skenario: dict[str, pd.DataFrame], target: pd.Series) -> pd.DataFrame:
    """Matriks skenario: 2 skenario fitur x 3 skala pembagian = 6 model."""
    kombinasi = 1
    for nilai in config.GRID_HIPERPARAMETER.values():
        kombinasi *= len(nilai)
    bagi = pembagian_data(target).set_index("skala")
    baris = []
    for nama, fitur in skenario.items():
        for i, skala in enumerate(config.SKALA_PEMBAGIAN, 1):
            baris.append({
                "kode": f"{nama}{i}", "skenario": nama,
                "CurrentPrevalance": "disertakan" if config.KOLOM_BOCOR in fitur.columns else "dikeluarkan",
                "jumlah_fitur": fitur.shape[1], "skala": skala,
                "n_latih": bagi.at[skala, "n_latih"], "n_uji": bagi.at[skala, "n_uji"],
                "penalaan": f"grid search {kombinasi} kombinasi x {config.JUMLAH_FOLD}-fold stratified CV (F1)",
                "seed": config.SEED,
            })
    return pd.DataFrame(baris)


def spesifikasi_lingkungan() -> pd.DataFrame:
    """Perangkat keras dan perangkat lunak tempat eksperimen dijalankan."""
    baris = [
        ("Perangkat keras", "Prosesor", _nama_prosesor()),
        ("Perangkat keras", "Jumlah inti logis", str(os.cpu_count())),
        ("Perangkat keras", "RAM", f"{_ram_gb():.1f} GB".replace(".", ",")),
        ("Perangkat keras", "GPU", "tidak dipakai (XGBoost dijalankan di CPU)"),
        ("Perangkat lunak", "Sistem operasi", platform.platform()),
        ("Perangkat lunak", "Python", platform.python_version()),
    ]
    baris += [("Pustaka Python", paket, importlib.metadata.version(paket)) for paket in PUSTAKA]
    return pd.DataFrame(baris, columns=["kelompok", "komponen", "keterangan"])


def perbandingan_faktor_hasan(penjelasan: shap.Explanation, kepentingan: pd.DataFrame) -> pd.DataFrame:
    """Posisi lima faktor signifikan Hasan dkk. (2020) pada SHAP skenario B.

    arah_shap dibaca dari korelasi Spearman antara nilai fitur dan nilai SHAP-nya:
    positif = nilai kode lebih besar menaikkan peluang terinfeksi menurut model.
    """
    nilai = pd.DataFrame(penjelasan.values, columns=penjelasan.feature_names)
    data = pd.DataFrame(penjelasan.data, columns=penjelasan.feature_names)
    peringkat = {f: i + 1 for i, f in enumerate(kepentingan["fitur"])}
    porsi = kepentingan.set_index("fitur")["porsi_persen"]
    baris = []
    for kolom, faktor, deviance, p, temuan in FAKTOR_HASAN:
        info = kamus.KAMUS[kolom]
        kode = kamus.YA_TIDAK if info["tipe"] == "yatidak" else info["opsi"]
        dipakai = porsi[kolom] > 0
        rho = data[kolom].corr(nilai[kolom], method="spearman") if dipakai else None
        if not dipakai:
            arah = "tidak dipakai model (SHAP = 0 untuk semua tambak)"
        else:
            arah = "kode lebih besar menaikkan risiko" if rho > 0 else "kode lebih besar menurunkan risiko"
        baris.append({
            "faktor_hasan": faktor, "kolom_dataset": kolom,
            "kode_nilai": "; ".join(f"{k} = {v}" for k, v in kode.items()),
            "deviance_hasan": deviance, "p_hasan": p, "temuan_hasan": temuan,
            "peringkat_shap_B": peringkat[kolom] if dipakai else None, "dari_jumlah_fitur": len(peringkat),
            "porsi_shap_persen": porsi[kolom], "rho_spearman_nilai_vs_shap": rho, "arah_shap": arah,
        })
    tabel = pd.DataFrame(baris)
    tabel["peringkat_shap_B"] = tabel["peringkat_shap_B"].astype("Int64")
    return tabel


def _nama_prosesor() -> str:
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as kunci:
            return winreg.QueryValueEx(kunci, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def _ram_gb() -> float:
    if sys.platform == "win32":
        import ctypes

        class _Status(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        status = _Status()
        status.dwLength = ctypes.sizeof(_Status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return status.ullTotalPhys / 1024 ** 3
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3
