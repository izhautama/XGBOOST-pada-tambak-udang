"""Uji black-box aplikasi web (Streamlit) dan perintah terminal.

Setiap kasus memberi masukan dari sisi pengguna (klik tombol, isi formulir, jalankan
perintah) lalu membandingkan keluaran yang terlihat dengan hasil yang diharapkan.
Aplikasi dijalankan dengan streamlit.testing (AppTest), tanpa membuka browser.

Jalankan dari folder ini:  python uji_black_box.py
Hasil: hasil/tabel/uji_black_box.csv

Riwayat prediksi asli tidak disentuh: selama pengujian dipakai database sementara.
Fitur yang memakai komponen peta/GPS (klik peta, lokasi ponsel) tidak dapat dijalankan
oleh AppTest dan harus diuji manual di browser.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

import config
from antarmuka import geolokasi
from wsd import data

BATAS_WAKTU = 180  # detik per eksekusi halaman (halaman pertama memuat model)
FOLDER_SEMENTARA = Path(tempfile.mkdtemp(prefix="uji_wsd_"))
config.FILE_RIWAYAT = FOLDER_SEMENTARA / "riwayat_uji.db"  # AppTest berjalan di proses yang sama

HALAMAN = {
    "beranda": "Beranda.py",
    "satu": "pages/1_Prediksi_Satu_Tambak.py",
    "banyak": "pages/2_Prediksi_Banyak_Tambak.py",
    "riwayat": "pages/3_Riwayat_dan_Peta.py",
    "peta": "pages/4_Peta_Data_Penelitian.py",
    "kinerja": "pages/5_Kinerja_Model.py",
    "panduan": "pages/6_Panduan_dan_Batasan.py",
}
NAMA_HALAMAN = {
    "beranda": "Beranda", "satu": "Prediksi Satu Tambak", "banyak": "Prediksi Banyak Tambak",
    "riwayat": "Riwayat dan Peta", "peta": "Peta Data Penelitian", "kinerja": "Kinerja Model",
    "panduan": "Panduan dan Batasan", "cli": "Perintah terminal (main.py)",
}
hasil_uji = []


def catat(halaman: str, kasus: str, masukan: str, harapan: str, lolos: bool, aktual: str) -> None:
    hasil_uji.append({
        "no": len(hasil_uji) + 1, "halaman": NAMA_HALAMAN[halaman], "kasus_uji": kasus, "masukan": masukan,
        "hasil_diharapkan": harapan, "hasil_aktual": aktual, "status": "Berhasil" if lolos else "Gagal",
    })
    print(f"[{'OK ' if lolos else 'GAGAL'}] {kasus}: {aktual}")


def buka(halaman: str) -> AppTest:
    at = AppTest.from_file(str(config.ROOT / HALAMAN[halaman]), default_timeout=BATAS_WAKTU)
    return at.run()


def teks(elemen) -> list[str]:
    return [str(e.value) for e in elemen]


def tombol(at: AppTest, potongan_label: str):
    return next(b for b in at.button if potongan_label in b.label)


def persen(peluang: float) -> str:
    """0.848 -> '84,8%' (desimal koma)."""
    return f"{peluang * 100:.1f}%".replace(".", ",")


def tanpa_galat(at: AppTest) -> bool:
    return len(at.exception) == 0


def pilih_koordinat(at: AppTest, lat: float, lon: float) -> AppTest:
    angka = {n.label: n for n in at.number_input}
    angka["Latitude"].set_value(lat)
    angka["Longitude"].set_value(lon)
    return at.run()


def prediksi(at: AppTest) -> dict | None:
    tombol(at, "Prediksi risiko").click()
    at.run()
    return at.session_state["hasil"]["baris"] if "hasil" in at.session_state else None


def uji_halaman_web(mentah: pd.DataFrame) -> None:
    # ---------------------------------------------------------------- Beranda
    at = buka("beranda")
    judul = teks(at.title)
    catat("beranda", "Membuka beranda", "Membuka aplikasi",
          "Judul aplikasi dan tautan menu tampil tanpa galat",
          tanpa_galat(at) and any("Prediksi Risiko" in j for j in judul), f"Judul: {judul[0] if judul else '-'}")

    # ---------------------------------------------------------------- Prediksi satu tambak
    at = buka("satu")
    prediksi(at)
    galat = teks(at.error)
    catat("satu", "Prediksi tanpa lokasi", "Tekan Prediksi risiko sebelum memilih lokasi",
          "Muncul pesan galat meminta lokasi dipilih", any("Pilih lokasi tambak" in g for g in galat),
          galat[0] if galat else "tidak ada pesan galat")

    tombol(at, "Coba lokasi tambak penelitian").click()
    at.run()
    info = teks(at.info)
    catat("satu", "Zona otomatis dari koordinat", "Tekan tombol contoh lokasi Khulna",
          "Zona terdeteksi otomatis = Khulna", any("Zona terdeteksi otomatis: **Khulna**" in i for i in info),
          next((i for i in info if "Zona" in i), "zona tidak tampil").replace("**", ""))

    hasil = prediksi(at)
    lolos = (hasil is not None and 0 <= hasil["Peluang_Terinfeksi"] <= 1
             and hasil["Kategori_Risiko"] in ("Rendah", "Sedang", "Tinggi") and len(at.get("plotly_chart")) == 2)
    catat("satu", "Prediksi dengan isian bawaan", "Lokasi Khulna, formulir tidak diubah, tekan Prediksi risiko",
          "Gauge peluang, kategori risiko, dan grafik 5 faktor SHAP tampil", lolos,
          f"Peluang {persen(hasil['Peluang_Terinfeksi'])}, risiko {hasil['Kategori_Risiko']}, "
          f"{len(at.get('plotly_chart'))} grafik" if hasil else "tidak ada hasil")

    peluang_zona = {"Khulna": hasil["Peluang_Terinfeksi"] if hasil else None}
    for zona in ("Bagerhat", "Satkhira"):
        tambak = mentah[mentah[config.KOLOM_ZONA] == zona].iloc[0]
        pilih_koordinat(at, float(tambak[config.KOLOM_LINTANG]), float(tambak[config.KOLOM_BUJUR]))
        baris = prediksi(at)
        peluang_zona[zona] = baris["Peluang_Terinfeksi"] if baris and baris[config.KOLOM_ZONA] == zona else None

    pilih_koordinat(at, -7.45, 112.72)  # tambak di Sidoarjo, Indonesia
    peringatan = teks(at.warning)
    catat("satu", "Lokasi di luar wilayah data latih", "Koordinat -7,45; 112,72 (Sidoarjo)",
          "Muncul peringatan lokasi di luar wilayah data latih",
          any("di luar wilayah data latih" in p for p in peringatan),
          next((p for p in peringatan if "wilayah" in p), "tidak ada peringatan")[:90])

    hasil = prediksi(at)
    tiga = [p for p in peluang_zona.values() if p is not None]
    lolos = (hasil is not None and len(tiga) == 3 and min(tiga) <= hasil["Peluang_Terinfeksi"] <= max(tiga)
             and "rata-rata tiga zona" in hasil["Peringatan"])
    catat("satu", "Prediksi di luar zona penelitian", "Lokasi Sidoarjo, formulir sama dengan kasus sebelumnya",
          "Peluang berada di antara peluang tiga zona penelitian dan diberi peringatan rata-rata tiga zona", lolos,
          (f"Peluang {persen(hasil['Peluang_Terinfeksi'])}; Khulna/Bagerhat/Satkhira = "
           + "/".join(persen(p) for p in tiga)) if hasil else "tidak ada hasil")

    at.checkbox(key="kosong_Temperature").check()
    hasil = prediksi(at)
    catat("satu", "Suhu air tidak diukur", "Centang 'Suhu air tidak diukur', tekan Prediksi risiko",
          "Prediksi tetap dibuat dan muncul peringatan suhu diisi rata-rata data latih",
          hasil is not None and "kosong diisi rata-rata data latih: Temperature" in hasil["Peringatan"],
          next((p for p in teks(at.warning) if "diisi rata-rata" in p), "tidak ada peringatan"))

    # ---------------------------------------------------------------- Riwayat
    at_riwayat = buka("riwayat")
    catat("riwayat", "Riwayat masih kosong", "Membuka halaman riwayat sebelum menyimpan",
          "Muncul petunjuk belum ada hasil tersimpan", any("Belum ada hasil" in i for i in teks(at_riwayat.info)),
          next(iter(teks(at_riwayat.info)), "tidak ada petunjuk")[:60])

    tombol(at, "Simpan ke riwayat").click()
    at.run()
    catat("satu", "Menyimpan hasil prediksi", "Tekan Simpan ke riwayat & peta",
          "Muncul konfirmasi tersimpan", any("Tersimpan" in s for s in teks(at.success)),
          next((s for s in teks(at.success) if "Tersimpan" in s), "tidak ada konfirmasi"))

    at_riwayat = buka("riwayat")
    jumlah = {m.label: m.value for m in at_riwayat.metric}.get("Tambak tersimpan")
    catat("riwayat", "Menampilkan riwayat", "Membuka halaman riwayat setelah menyimpan 1 tambak",
          "Jumlah tambak tersimpan = 1 dan tabel riwayat tampil",
          str(jumlah) == "1" and len(at_riwayat.dataframe) == 1, f"Tambak tersimpan = {jumlah}")

    tombol(at_riwayat, "Hapus").click()
    at_riwayat.run()
    catat("riwayat", "Menghapus riwayat", "Pilih data #1, tekan Hapus",
          "Data terhapus dan halaman kembali kosong", any("Belum ada hasil" in i for i in teks(at_riwayat.info)),
          "riwayat kosong" if any("Belum ada hasil" in i for i in teks(at_riwayat.info)) else "data masih ada")

    # ---------------------------------------------------------------- Prediksi banyak tambak
    at = buka("banyak")
    at.checkbox[0].check()
    at.run()
    metrik = {m.label: m.value for m in at.metric}
    tabel = at.dataframe[0].value if len(at.dataframe) else pd.DataFrame()
    catat("banyak", "Prediksi contoh 5 tambak", "Centang 'Coba dengan contoh data (5 tambak)'",
          "Tabel 5 tambak berisi peluang, kategori, dan faktor SHAP tampil",
          tanpa_galat(at) and str(metrik.get("Jumlah tambak")) == "5" and len(tabel) == 5
          and {"Peluang_Terinfeksi", "Kategori_Risiko", "Faktor_Utama_SHAP"} <= set(tabel.columns),
          f"Jumlah tambak = {metrik.get('Jumlah tambak')}, baris tabel = {len(tabel)}")

    # ---------------------------------------------------------------- Halaman informasi
    at = buka("peta")
    tabel = at.dataframe[0].value if len(at.dataframe) else pd.DataFrame()
    catat("peta", "Peta data penelitian", "Membuka halaman peta",
          "Tabel sebaran 3 zona tampil tanpa galat", tanpa_galat(at) and len(tabel) == 3,
          f"{len(tabel)} baris zona")

    at = buka("kinerja")
    tabel = at.dataframe[0].value if len(at.dataframe) else pd.DataFrame()
    catat("kinerja", "Kinerja model", "Membuka halaman kinerja",
          "8 tab hasil tampil; tabel hasil utama 2 skenario x 3 skala",
          tanpa_galat(at) and len(at.tabs) == 8 and len(tabel) == 6,
          f"{len(at.tabs)} tab, {len(tabel)} baris hasil utama")

    at = buka("panduan")
    catat("panduan", "Panduan dan batasan", "Membuka halaman panduan",
          "Bagian batasan model tampil", tanpa_galat(at) and any("Batasan" in m for m in teks(at.markdown)),
          "bagian Batasan tampil" if any("Batasan" in m for m in teks(at.markdown)) else "tidak tampil")

    # ---------------------------------------------------------------- Tanpa internet (mis. ruang sidang)
    url_asli = geolokasi.URL_WILAYAH, geolokasi.URL_NOMINATIM
    geolokasi.URL_WILAYAH = geolokasi.URL_NOMINATIM = "http://127.0.0.1:9"  # port tertutup = layanan mati
    st.cache_data.clear()  # buang daftar wilayah/alamat yang sudah tersimpan dari kasus sebelumnya
    try:
        at = buka("satu")
        tombol(at, "Coba lokasi tambak penelitian").click()
        at.run()
        hasil = prediksi(at)
        peringatan = teks(at.warning)
        catat("satu", "Layanan lokasi tidak tersedia (tanpa internet)",
              "API wilayah dan Nominatim tidak dapat dihubungi; tombol contoh lokasi + Prediksi risiko",
              "Muncul peringatan layanan lokasi, prediksi tetap berjalan",
              tanpa_galat(at) and hasil is not None and any("tidak dapat dihubungi" in p for p in peringatan),
              f"Peluang {persen(hasil['Peluang_Terinfeksi'])}, peringatan layanan lokasi tampil"
              if hasil else "tidak ada hasil")
    finally:
        geolokasi.URL_WILAYAH, geolokasi.URL_NOMINATIM = url_asli
        st.cache_data.clear()


def jalankan_cli(*argumen: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "main.py", *argumen], cwd=config.ROOT, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=BATAS_WAKTU)


def uji_cli(mentah: pd.DataFrame) -> None:
    proses = jalankan_cli("prediksi", str(config.FILE_CONTOH_LAPANGAN))
    file_hasil = config.FOLDER_PREDIKSI / f"prediksi_{config.FILE_CONTOH_LAPANGAN.stem}.csv"
    catat("cli", "Prediksi file data lapangan", "python main.py prediksi data/contoh_data_lapangan.csv",
          "Tabel prediksi 5 tambak tercetak dan file hasil tersimpan",
          proses.returncode == 0 and file_hasil.exists() and len(pd.read_csv(file_hasil)) == 5,
          f"kode keluar {proses.returncode}, {len(pd.read_csv(file_hasil)) if file_hasil.exists() else 0} baris")

    contoh = pd.read_csv(config.FILE_CONTOH_LAPANGAN)
    kasus = [
        ("Kolom wajib hilang", "file tanpa kolom Aerator", contoh.drop(columns=["Aerator"]),
         "Kolom wajib tidak ditemukan"),
        ("Teks pendidikan tidak dikenal", "FarmerEduaction = 'SMA'",
         contoh.assign(**{config.KOLOM_PENDIDIKAN: "SMA"}), "tidak dikenal"),
        ("Isian bukan angka", "Area_ha = 'satu hektar'", contoh.assign(Area_ha="satu hektar"), "berisi bukan angka"),
    ]
    for judul, masukan, df, pesan in kasus:
        path = FOLDER_SEMENTARA / f"salah_{len(hasil_uji)}.csv"
        df.to_csv(path, index=False)
        proses = jalankan_cli("prediksi", str(path))
        keluaran = (proses.stdout + proses.stderr).strip()
        catat("cli", judul, masukan, f"Prediksi dibatalkan dengan pesan '{pesan}'",
              proses.returncode != 0 and pesan in keluaran, keluaran.splitlines()[-1][:90] if keluaran else "-")

    proses = jalankan_cli("prediksi", str(FOLDER_SEMENTARA / "tidak_ada.csv"))
    keluaran = (proses.stdout + proses.stderr).strip()
    catat("cli", "File tidak ditemukan", "path file yang tidak ada", "Muncul pesan 'File tidak ditemukan'",
          proses.returncode != 0 and "File tidak ditemukan" in keluaran, keluaran.splitlines()[-1][:90])


if __name__ == "__main__":
    mentah = data.muat_dataset()
    uji_halaman_web(mentah)
    uji_cli(mentah)
    tabel = pd.DataFrame(hasil_uji)
    config.FOLDER_TABEL.mkdir(parents=True, exist_ok=True)
    tabel.to_csv(config.FOLDER_TABEL / "uji_black_box.csv", index=False, encoding="utf-8-sig")
    berhasil = int((tabel["status"] == "Berhasil").sum())
    print(f"\n{berhasil}/{len(tabel)} kasus berhasil. Hasil: {config.FOLDER_TABEL / 'uji_black_box.csv'}")
    sys.exit(0 if berhasil == len(tabel) else 1)
