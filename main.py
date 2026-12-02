"""Program prediksi White Spot Disease (WSD) tambak udang windu dengan XGBoost.

Cara pakai (dari folder ini):
    python main.py eksperimen               # ulang seluruh eksperimen paper (+-3 menit)
    python main.py latih                    # latih & simpan model final (skenario B)
    python main.py prediksi FILE.csv        # prediksi data lapangan (CSV/Excel)
    python main.py contoh                   # buat contoh file data lapangan
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config
from wsd import data, evaluasi, grafik, model, naskah, penjelasan, peta
from wsd.prediksi import prediksi_lapangan


def _tabel(tabel: pd.DataFrame, nama_file: str) -> None:
    tabel.to_csv(config.FOLDER_TABEL / nama_file, index=False)


def jalankan_eksperimen() -> None:
    """Alur paper: 2 skenario x 3 skala, lalu analisis tambahan."""
    mulai = time.time()
    config.FOLDER_TABEL.mkdir(parents=True, exist_ok=True)
    config.FOLDER_PETA.mkdir(parents=True, exist_ok=True)

    mentah = data.muat_dataset()
    target = mentah[config.KOLOM_TARGET]
    fitur_semua = data.ubah_ke_fitur(mentah)
    skenario = {"A": data.fitur_skenario(fitur_semua, "A"), "B": data.fitur_skenario(fitur_semua, "B")}
    print(f"Data: {len(target)} tambak | terinfeksi {target.sum()} | "
          f"fitur A = {skenario['A'].shape[1]}, B = {skenario['B'].shape[1]}")

    # 1. Gambaran data dan tabel pendukung Bab III
    _tabel(naskah.spesifikasi_lingkungan(), "spesifikasi_lingkungan.csv")
    _tabel(naskah.sampel_data(mentah), "sampel_data.csv")
    _tabel(naskah.datacoding(), "datacoding.csv")
    _tabel(naskah.deskripsi_data(mentah), "deskripsi_data.csv")
    _tabel(naskah.distribusi_kelas(mentah), "distribusi_kelas.csv")
    _tabel(naskah.cek_outlier(mentah), "cek_outlier.csv")
    _tabel(naskah.pengkodean_variabel(), "pengkodean_variabel.csv")
    _tabel(naskah.pembagian_data(target), "pembagian_data.csv")
    _tabel(naskah.ruang_hiperparameter(), "ruang_hiperparameter.csv")
    _tabel(naskah.skenario_pengujian(skenario, target), "skenario_pengujian.csv")
    grafik.arsitektur_aplikasi()
    grafik.alur_prediksi_aplikasi()
    grafik.distribusi_per_zona(mentah)
    grafik.matriks_korelasi(fitur_semua, target).to_csv(config.FOLDER_TABEL / "korelasi_target.csv")
    grafik.alur_penelitian()
    evaluasi.patokan(mentah, target).to_csv(config.FOLDER_TABEL / "patokan.csv", index=False)
    peta.peta_data_penelitian(mentah).save(config.FOLDER_PETA / "peta_data_penelitian.html")

    # 2. Alur utama (seperti paper acuan): tuning di data latih, uji 1 kali di data uji
    hasil_utama, hasil_grid, kurva, model_b_80, uji_b_80 = [], [], {}, None, None
    for nama, fitur in skenario.items():
        for skala, porsi in config.SKALA_PEMBAGIAN.items():
            baris, pencarian, x_latih, uji = evaluasi.uji_satu_pembagian(fitur, target, porsi, config.SEED)
            hasil_utama.append({"skenario": nama, "skala": skala, "jumlah_fitur": fitur.shape[1], **baris})
            grid = evaluasi.hasil_grid(pencarian)
            hasil_grid.append(grid.assign(skenario=nama, skala=skala))
            kurva[(nama, skala)] = uji[1:]
            print(f"  [utama] skenario {nama} {skala}: F1 = {baris['f1']:.4f}, akurasi = {baris['accuracy']:.4f}")
            if skala == "80:20":
                shap_latih = penjelasan.hitung_shap(pencarian.best_estimator_, x_latih)
                kepentingan = penjelasan.kepentingan_global(shap_latih)
                _tabel(kepentingan, f"shap_{nama}.csv")
                grafik.shap_beeswarm(shap_latih, f"gambar{7 if nama == 'A' else 8}_shap_{nama}.png")
                if nama == "B":
                    model_b_80, uji_b_80 = pencarian, uji
                    _tabel(evaluasi.statistik_praproses(pencarian.best_estimator_, x_latih),
                           "statistik_praproses_B_80_20.csv")
                    _tabel(evaluasi.contoh_praproses(pencarian.best_estimator_, x_latih, mentah[config.KOLOM_ID]),
                           "contoh_praproses_B_80_20.csv")
                    _tabel(naskah.perbandingan_faktor_hasan(shap_latih, kepentingan), "perbandingan_faktor_hasan.csv")
                    grafik.grid_search(grid, "Grid search skenario B, skala 80:20 (kotak merah = terpilih)",
                                       "gambar13_grid_search_B_80_20.png")
    hasil_utama = pd.DataFrame(hasil_utama)
    hasil_utama.to_csv(config.FOLDER_TABEL / "hasil_utama.csv", index=False)
    hasil_grid = pd.concat(hasil_grid, ignore_index=True)
    _tabel(hasil_grid[["skenario", "skala", *hasil_grid.columns[:-2]]], "hasil_grid_search.csv")
    grafik.kurva_roc(kurva)
    contoh_waterfall(model_b_80.best_estimator_, *uji_b_80, mentah)

    patok = pd.read_csv(config.FOLDER_TABEL / "patokan.csv")
    baseline = patok[(patok["patokan"] == "Baseline selalu terinfeksi") & (patok["data"] == "233 baris")].iloc[0]
    grafik.perbandingan_metrik(hasil_utama, baseline["accuracy"], baseline["f1"])
    grafik.confusion_matrix_80_20(hasil_utama)
    grafik.confusion_matrix_semua(hasil_utama)

    # 3. Uji kestabilan: alur yang sama diulang dengan 10 seed pembagian data
    hasil_stabil = []
    for nama, fitur in skenario.items():
        for skala, porsi in config.SKALA_PEMBAGIAN.items():
            for seed in config.SEED_KESTABILAN:
                baris, _, _, _ = evaluasi.uji_satu_pembagian(fitur, target, porsi, seed)
                hasil_stabil.append({"skenario": nama, "skala": skala, "seed": seed, **baris})
            print(f"  [kestabilan] skenario {nama} {skala} selesai")
    hasil_stabil = pd.DataFrame(hasil_stabil)
    hasil_stabil.to_csv(config.FOLDER_TABEL / "hasil_kestabilan.csv", index=False)
    evaluasi.ringkas_kestabilan(hasil_stabil).to_csv(config.FOLDER_TABEL / "ringkasan_kestabilan.csv", index=False)
    grafik.kestabilan(hasil_stabil)

    # 4. Uji permutasi (skenario B) dan validasi per zona (GIS)
    permutasi, skor_acak = evaluasi.uji_permutasi(model_b_80.best_estimator_, skenario["B"], target)
    _tabel(pd.DataFrame({"roc_auc_label_acak": skor_acak}), "permutasi_skor_acak.csv")
    grafik.uji_permutasi(permutasi, skor_acak)
    print(f"  [permutasi] ROC-AUC asli {permutasi['roc_auc_asli']:.3f} vs acak "
          f"{permutasi['roc_auc_acak_rata2']:.3f}, p = {permutasi['p_value']:.4f}")
    per_zona = evaluasi.validasi_per_zona(skenario["B"], target, mentah[config.KOLOM_ZONA])
    per_zona.to_csv(config.FOLDER_TABEL / "validasi_per_zona.csv", index=False)
    grafik.validasi_per_zona(per_zona)
    print("  [per zona] " + ", ".join(f"{r.zona_uji}: AUC {r.roc_auc:.3f}" for r in per_zona.itertuples()))

    ringkasan = {
        "dibuat": time.strftime("%Y-%m-%d %H:%M:%S"),
        "durasi_detik": round(time.time() - mulai, 1),
        "hiperparameter_permutasi": {k.replace("model__", ""): v for k, v in model_b_80.best_params_.items()},
        "permutasi": permutasi,
    }
    (config.FOLDER_TABEL / "ringkasan.json").write_text(json.dumps(ringkasan, indent=2), encoding="utf-8")
    print(f"Selesai dalam {ringkasan['durasi_detik']} detik. Hasil: {config.ROOT / 'hasil'}")


def contoh_waterfall(pipeline, x_uji, y_uji, peluang, mentah: pd.DataFrame) -> None:
    """Alasan prediksi (SHAP waterfall) dua tambak data uji 80:20 skenario B yang diprediksi benar:
    tambak terinfeksi dengan peluang tertinggi dan tambak tidak terinfeksi dengan peluang terendah.
    """
    aktual = y_uji.to_numpy()
    positif = peluang >= config.AMBANG
    benar_positif = np.flatnonzero((aktual == 1) & positif)
    benar_negatif = np.flatnonzero((aktual == 0) & ~positif)
    pilihan = {
        "gambar10_shap_waterfall_risiko_tinggi.png": benar_positif[np.argmax(peluang[benar_positif])],
        "gambar11_shap_waterfall_risiko_rendah.png": benar_negatif[np.argmin(peluang[benar_negatif])],
    }
    shap_uji = penjelasan.hitung_shap(pipeline, x_uji)
    baris = []
    for nama_file, i in pilihan.items():
        grafik.simpan(grafik.shap_waterfall(shap_uji[i]), nama_file)
        idx, nilai = x_uji.index[i], shap_uji.values[i]
        lima = np.argsort(-np.abs(nilai))[:5]
        baris.append({
            "gambar": nama_file,
            "SlNo": int(mentah.at[idx, config.KOLOM_ID]),
            "zona": mentah.at[idx, config.KOLOM_ZONA],
            "aktual": int(aktual[i]),
            "peluang_terinfeksi": float(peluang[i]),
            "log_odds_dasar": float(shap_uji.base_values[i]),
            "log_odds_tambak": float(shap_uji.base_values[i] + nilai.sum()),
            "lima_faktor_terbesar": "; ".join(f"{shap_uji.feature_names[j]} ({nilai[j]:+.3f})" for j in lima),
        })
    pd.DataFrame(baris).to_csv(config.FOLDER_TABEL / "contoh_waterfall_B_80_20.csv", index=False)


def latih() -> None:
    metadata = model.latih_model_final()
    kinerja = metadata["kinerja_validasi_silang"]
    print(f"Model tersimpan: {config.FILE_MODEL}")
    print(f"Hiperparameter: {metadata['hiperparameter']}")
    print("Kinerja 5-fold CV: " + ", ".join(f"{k} {v['rata2']:.3f}" for k, v in kinerja.items()))


def prediksi(file_input: str) -> None:
    path = Path(file_input)
    if not path.exists():
        sys.exit(f"File tidak ditemukan: {path}")
    pipeline, metadata = model.muat_model()
    try:
        hasil, _ = prediksi_lapangan(pipeline, metadata, data.baca_file_lapangan(path, path.name))
    except ValueError as galat:
        sys.exit(f"Data tidak valid:\n{galat}")

    config.FOLDER_PREDIKSI.mkdir(parents=True, exist_ok=True)
    file_hasil = config.FOLDER_PREDIKSI / f"prediksi_{path.stem}.csv"
    hasil.to_csv(file_hasil, index=False)
    print(hasil[[config.KOLOM_ID_LAPANGAN, "Peluang_Terinfeksi", "Prediksi", "Faktor_Utama_SHAP"]].to_string(index=False))
    print(f"\nHasil tersimpan: {file_hasil}")

    if {config.KOLOM_LINTANG, config.KOLOM_BUJUR} <= set(hasil.columns):
        file_peta = config.FOLDER_PREDIKSI / f"peta_{path.stem}.html"
        peta.buat_peta(hasil, "Prediksi", [config.KOLOM_ID_LAPANGAN, "Prediksi", "Peluang_Terinfeksi",
                                           "Faktor_Utama_SHAP"]).save(file_peta)
        print(f"Peta tersimpan: {file_peta}")


def buat_contoh() -> None:
    """Contoh format data lapangan: 5 tambak dari dataset tanpa label dan tanpa CurrentPrevalance."""
    mentah = data.muat_dataset()
    contoh = mentah.iloc[[0, 40, 120, 180, 230]].copy()
    contoh.insert(0, config.KOLOM_ID_LAPANGAN, [f"T{i:02d}" for i in range(1, 6)])
    contoh = contoh[[config.KOLOM_ID_LAPANGAN, config.KOLOM_LINTANG, config.KOLOM_BUJUR]
                    + data.kolom_input_wajib(mentah)]
    contoh.to_csv(config.FILE_CONTOH_LAPANGAN, index=False)
    print(f"Contoh data lapangan: {config.FILE_CONTOH_LAPANGAN}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prediksi White Spot Disease dengan XGBoost")
    perintah = parser.add_subparsers(dest="perintah", required=True)
    perintah.add_parser("eksperimen", help="ulang seluruh eksperimen paper")
    perintah.add_parser("latih", help="latih dan simpan model final")
    p = perintah.add_parser("prediksi", help="prediksi data lapangan (CSV/Excel)")
    p.add_argument("file", help="path file data lapangan")
    perintah.add_parser("contoh", help="buat contoh file data lapangan")
    perintah.add_parser("sensitivitas", help="analisis sensitivitas dan pencarian peningkatan akurasi (terpisah dari paper)")
    argumen = parser.parse_args()

    if argumen.perintah == "eksperimen":
        jalankan_eksperimen()
    elif argumen.perintah == "latih":
        latih()
    elif argumen.perintah == "sensitivitas":
        from wsd import optimasi
        optimasi.jalankan_sensitivitas()
    elif argumen.perintah == "prediksi":
        prediksi(argumen.file)
    else:
        buat_contoh()
