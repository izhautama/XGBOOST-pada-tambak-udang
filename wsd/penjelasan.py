"""Penjelasan model dengan SHAP.

Dua kegunaan SHAP di program ini:
1. Audit: jika satu fitur menguasai hampir seluruh kontribusi (CurrentPrevalance
   = 95,2% pada skenario A), itu tanda kebocoran data.
2. Alasan per tambak: faktor apa yang paling menaikkan/menurunkan peluang
   terinfeksi pada tambak tertentu.

Nilai SHAP dalam satuan log-odds: positif = menaikkan peluang terinfeksi.
"""

import numpy as np
import pandas as pd
import shap

from wsd import kamus


def hitung_shap(pipeline, fitur: pd.DataFrame) -> shap.Explanation:
    """Hitung nilai SHAP untuk setiap tambak dan setiap fitur.

    Model menerima data yang sudah diimputasi dan dinormalisasi, tetapi
    yang ditampilkan adalah nilai asli fitur agar mudah dibaca.
    """
    data_model = pipeline[:-1].transform(fitur)
    penjelas = shap.TreeExplainer(pipeline.named_steps["model"])
    nilai = penjelas.shap_values(data_model)
    return shap.Explanation(
        values=nilai,
        base_values=np.full(len(fitur), penjelas.expected_value),
        data=fitur.to_numpy(dtype=float),
        feature_names=list(fitur.columns),
    )


def kepentingan_global(penjelasan: shap.Explanation) -> pd.DataFrame:
    """Rata-rata |SHAP| per fitur, diurutkan dari yang paling berpengaruh."""
    tabel = pd.DataFrame({
        "fitur": penjelasan.feature_names,
        "mean_abs_shap": abs(penjelasan.values).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    total = tabel["mean_abs_shap"].sum()
    tabel["porsi_persen"] = 100 * tabel["mean_abs_shap"] / total if total > 0 else 0.0
    return tabel


def faktor_utama(penjelasan: shap.Explanation, jumlah: int = 3) -> list[str]:
    """Tiga faktor terbesar per tambak, contoh: 'Seberapa sering air diganti (+0,41)'."""
    hasil = []
    for nilai_baris in penjelasan.values:
        urutan = abs(nilai_baris).argsort()[::-1][:jumlah]
        teks = [
            f"{kamus.label(penjelasan.feature_names[i])} ({nilai_baris[i]:+.2f})".replace(".", ",")
            for i in urutan if nilai_baris[i] != 0
        ]
        hasil.append("; ".join(teks))
    return hasil


def faktor_satu_tambak(penjelasan_satu: shap.Explanation, jumlah: int = 5) -> pd.DataFrame:
    """Tabel faktor terbesar untuk SATU tambak: label, nilai yang diisi, SHAP, dan saran."""
    tabel = pd.DataFrame({
        "fitur": penjelasan_satu.feature_names,
        "shap": penjelasan_satu.values,
        "nilai_data": penjelasan_satu.data,
    })
    tabel = tabel[tabel["shap"] != 0]
    tabel = tabel.reindex(tabel["shap"].abs().sort_values(ascending=False).index).head(jumlah)
    tabel["faktor"] = [kamus.label(f) for f in tabel["fitur"]]
    tabel["nilai"] = [kamus.tampilkan_nilai(f, v) for f, v in zip(tabel["fitur"], tabel["nilai_data"])]
    tabel["pengaruh"] = ["Menaikkan risiko" if s > 0 else "Menurunkan risiko" for s in tabel["shap"]]
    tabel["saran"] = [kamus.saran(f) if s > 0 else "" for f, s in zip(tabel["fitur"], tabel["shap"])]
    return tabel.reset_index(drop=True)
