"""Prediksi data lapangan: periksa input -> prediksi -> alasan SHAP."""

import numpy as np
import pandas as pd
import shap

import config
from wsd import data, penjelasan


def kategori_risiko(peluang: float) -> str:
    """Rendah / Sedang (model ragu) / Tinggi, untuk pengguna awam."""
    if peluang >= config.BATAS_RISIKO_TINGGI:
        return "Tinggi"
    if peluang >= config.BATAS_RISIKO_SEDANG:
        return "Sedang"
    return "Rendah"


def _rata_rata_zona(pipeline, fitur: pd.DataFrame) -> tuple[np.ndarray, shap.Explanation]:
    """Prediksi untuk tambak di luar tiga zona penelitian.

    Jika semua kolom Zone_* bernilai 0, model membacanya sebagai "bukan Khulna"
    sehingga peluang ikut naik (artefak one-hot). Sebagai gantinya tambak
    diprediksi tiga kali (seolah-olah di Khulna, Bagerhat, Satkhira), lalu
    nilai SHAP dan log-odds-nya dirata-rata. Peluang = sigmoid(rata-rata log-odds),
    sehingga jumlah nilai SHAP tetap sama dengan keluaran model.
    """
    kolom_zona = [f"Zone_{nama}" for nama in config.DAFTAR_ZONA]
    per_zona = []
    for kolom in kolom_zona:
        varian = fitur.copy()
        varian[kolom_zona] = 0
        varian[kolom] = 1
        per_zona.append(penjelasan.hitung_shap(pipeline, varian))

    nilai = np.mean([e.values for e in per_zona], axis=0)
    dasar = per_zona[0].base_values
    isi = fitur.to_numpy(dtype=float)
    isi[:, [fitur.columns.get_loc(k) for k in kolom_zona]] = np.nan  # ditampilkan "rata-rata 3 zona"
    log_odds = dasar + nilai.sum(axis=1)
    peluang = 1 / (1 + np.exp(-log_odds))
    return peluang, shap.Explanation(values=nilai, base_values=dasar, data=isi,
                                     feature_names=list(fitur.columns))


def prediksi_lapangan(pipeline, metadata: dict, df_lapangan: pd.DataFrame):
    """Prediksi status WSD untuk tambak baru.

    Return: (tabel hasil, objek SHAP untuk grafik per tambak)
    Melempar ValueError jika format data salah.
    """
    bersih, peringatan = data.periksa_data_lapangan(df_lapangan, metadata)
    fitur = data.ubah_ke_fitur(bersih)[metadata["fitur"]]

    peluang = pipeline.predict_proba(fitur)[:, 1]
    shap_lapangan = penjelasan.hitung_shap(pipeline, fitur)

    luar = ~bersih[config.KOLOM_ZONA].isin(config.DAFTAR_ZONA).to_numpy()
    if luar.any():
        peluang_luar, shap_luar = _rata_rata_zona(pipeline, fitur[luar])
        peluang = peluang.astype(float)
        nilai, isi = shap_lapangan.values.copy(), shap_lapangan.data.copy()
        peluang[luar], nilai[luar], isi[luar] = peluang_luar, shap_luar.values, shap_luar.data
        shap_lapangan = shap.Explanation(values=nilai, base_values=shap_lapangan.base_values, data=isi,
                                         feature_names=shap_lapangan.feature_names)

    hasil = pd.DataFrame({
        config.KOLOM_ID_LAPANGAN: bersih.get(config.KOLOM_ID_LAPANGAN, pd.Series(range(1, len(bersih) + 1))),
        "Peluang_Terinfeksi": peluang.round(3),
        "Prediksi": ["Terinfeksi" if p >= config.AMBANG else "Tidak terinfeksi" for p in peluang],
        "Kategori_Risiko": [kategori_risiko(p) for p in peluang],
        "Faktor_Utama_SHAP": penjelasan.faktor_utama(shap_lapangan),
        "Peringatan": peringatan,
    })
    for kolom in (config.KOLOM_ZONA, config.KOLOM_LINTANG, config.KOLOM_BUJUR):
        if kolom in bersih.columns:
            hasil[kolom] = bersih[kolom].to_numpy()
    return hasil, shap_lapangan
