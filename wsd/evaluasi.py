"""Evaluasi model: metrik, uji per skala, kestabilan, patokan, permutasi, per zona, dan praproses."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import permutation_test_score, train_test_split

import config
from wsd import model


def hitung_metrik(y_asli, y_prediksi, probabilitas) -> dict:
    """Metrik acuan JEPIN (precision, recall, F1, accuracy) + ROC-AUC dan MCC."""
    tn, fp, fn, tp = confusion_matrix(y_asli, y_prediksi, labels=[0, 1]).ravel()
    return {
        "precision": precision_score(y_asli, y_prediksi, zero_division=0),
        "recall": recall_score(y_asli, y_prediksi, zero_division=0),
        "f1": f1_score(y_asli, y_prediksi, zero_division=0),
        "accuracy": accuracy_score(y_asli, y_prediksi),
        "roc_auc": roc_auc_score(y_asli, probabilitas),
        "mcc": matthews_corrcoef(y_asli, y_prediksi),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def uji_satu_pembagian(fitur, target, porsi_uji: float, seed: int):
    """Bagi data -> tuning di data latih -> uji SATU kali di data uji.

    Return: (baris hasil, hasil grid search, data latih, (x_uji, y_uji, peluang uji))
    """
    x_latih, x_uji, y_latih, y_uji = train_test_split(
        fitur, target, test_size=porsi_uji, stratify=target, random_state=seed
    )
    pencarian = model.tuning(x_latih, y_latih)
    probabilitas = pencarian.predict_proba(x_uji)[:, 1]
    prediksi = (probabilitas >= config.AMBANG).astype(int)

    terbaik = {k.replace("model__", ""): v for k, v in pencarian.best_params_.items()}
    baris = {
        "n_latih": len(y_latih),
        "n_uji": len(y_uji),
        **terbaik,
        "f1_cv_latih": pencarian.best_score_,
        **hitung_metrik(y_uji, prediksi, probabilitas),
    }
    return baris, pencarian, x_latih, (x_uji, y_uji, probabilitas)


# Fitur numerik yang ditampilkan pada contoh praproses (termasuk 3 fitur yang punya nilai kosong).
FITUR_CONTOH_PRAPROSES = ["Area_ha", "GherDepth_ft", "StockingDensity_PL/40MeterSquare",
                          "Temperature", "pH", "Salinity"]


def statistik_praproses(pipeline, x_latih: pd.DataFrame) -> pd.DataFrame:
    """Rata-rata (imputasi) serta min dan max (Min-Max) yang dipelajari pipeline dari data latih."""
    imputer, scaler = pipeline.named_steps["imputer"], pipeline.named_steps["scaler"]
    return pd.DataFrame({
        "fitur": x_latih.columns,
        "n_kosong_latih": x_latih.isna().sum().to_numpy(),
        "rata2_imputasi": imputer.statistics_,
        "min_latih": scaler.data_min_,
        "max_latih": scaler.data_max_,
    })


def contoh_praproses(pipeline, x_latih: pd.DataFrame, nomor_tambak: pd.Series) -> pd.DataFrame:
    """Nilai sebelum dan sesudah imputasi + Min-Max untuk 5 tambak data latih.

    Empat tambak pertama ditambah satu tambak pertama yang suhunya kosong,
    supaya efek imputasi terlihat.
    """
    kosong = x_latih.index[x_latih["Temperature"].isna()]
    pilih = list(dict.fromkeys(list(x_latih.index[:4]) + list(kosong[:1])))
    sesudah_imputasi = pd.DataFrame(pipeline.named_steps["imputer"].transform(x_latih.loc[pilih]),
                                    index=pilih, columns=x_latih.columns)
    sesudah_minmax = pd.DataFrame(pipeline[:-1].transform(x_latih.loc[pilih]), index=pilih, columns=x_latih.columns)
    baris = []
    for idx in pilih:
        for fitur in FITUR_CONTOH_PRAPROSES:
            baris.append({
                "SlNo": int(nomor_tambak.loc[idx]),
                "fitur": fitur,
                "nilai_asli": x_latih.at[idx, fitur],
                "setelah_imputasi": sesudah_imputasi.at[idx, fitur],
                "setelah_minmax": sesudah_minmax.at[idx, fitur],
            })
    return pd.DataFrame(baris)


def patokan(mentah: pd.DataFrame, target: pd.Series) -> pd.DataFrame:
    """Dua patokan tanpa machine learning, dihitung pada seluruh data dan tiap data uji."""
    aturan = (mentah[config.KOLOM_BOCOR] > 0).astype(int)
    semua_positif = pd.Series(1, index=target.index)
    setengah = pd.Series(0.5, index=target.index)

    daftar_data = [("233 baris", target.index)]
    for skala, porsi in config.SKALA_PEMBAGIAN.items():
        _, indeks_uji = train_test_split(
            target.index, test_size=porsi, stratify=target, random_state=config.SEED
        )
        daftar_data.append((f"uji {skala}", indeks_uji))

    baris = []
    for nama_data, idx in daftar_data:
        y = target.loc[idx]
        baris.append({"patokan": "Aturan CurrentPrevalance > 0", "data": nama_data,
                      **hitung_metrik(y, aturan.loc[idx], mentah.loc[idx, config.KOLOM_BOCOR])})
        baris.append({"patokan": "Baseline selalu terinfeksi", "data": nama_data,
                      **hitung_metrik(y, semua_positif.loc[idx], setengah.loc[idx])})
    return pd.DataFrame(baris)


def uji_permutasi(pipeline, fitur, target) -> tuple[dict, np.ndarray]:
    """Apakah model lebih baik dari label acak? (500 kali acak, skor ROC-AUC).

    Return: (ringkasan, skor ROC-AUC tiap model berlabel acak)
    """
    skor_asli, skor_acak, p_value = permutation_test_score(
        pipeline, fitur, target,
        scoring="roc_auc",
        cv=model.lipatan(),
        n_permutations=config.JUMLAH_PERMUTASI,
        random_state=config.SEED,
        n_jobs=-1,
    )
    ringkasan = {
        "roc_auc_asli": float(skor_asli),
        "roc_auc_acak_rata2": float(np.mean(skor_acak)),
        "roc_auc_acak_sd": float(np.std(skor_acak)),
        "n_permutasi": config.JUMLAH_PERMUTASI,
        "p_value": float(p_value),
    }
    return ringkasan, skor_acak


def hasil_grid(pencarian) -> pd.DataFrame:
    """Skor F1 validasi silang setiap kombinasi grid search, diurutkan dari peringkat terbaik."""
    cv = pencarian.cv_results_
    tabel = pd.DataFrame({k.removeprefix("param_model__"): np.asarray(cv[k], dtype=float)
                          for k in cv if k.startswith("param_model__")})
    tabel["n_estimators"] = tabel["n_estimators"].astype(int)
    tabel["max_depth"] = tabel["max_depth"].astype(int)
    tabel["f1_cv_rata2"] = cv["mean_test_score"]
    tabel["f1_cv_sd"] = cv["std_test_score"]
    tabel["peringkat"] = cv["rank_test_score"]
    return tabel.sort_values(["peringkat", "learning_rate", "max_depth", "n_estimators"], ignore_index=True)


def validasi_per_zona(fitur, target, zona: pd.Series) -> pd.DataFrame:
    """Validasi spasial: latih di dua zona, uji di zona ketiga.

    Menjawab pertanyaan: apakah model tetap bekerja di wilayah yang
    tidak pernah dilihatnya? Kolom Zone_* dibuang karena di zona uji
    nilainya selalu 'baru' bagi model.
    """
    fitur = fitur.drop(columns=[k for k in fitur.columns if k.startswith("Zone_")])
    baris = []
    for nama in config.DAFTAR_ZONA:
        uji = zona == nama
        pencarian = model.tuning(fitur[~uji], target[~uji])
        probabilitas = pencarian.predict_proba(fitur[uji])[:, 1]
        prediksi = (probabilitas >= config.AMBANG).astype(int)
        baris.append({"zona_uji": nama, "n_latih": int((~uji).sum()), "n_uji": int(uji.sum()),
                      **hitung_metrik(target[uji], prediksi, probabilitas)})
    return pd.DataFrame(baris)


def ringkas_kestabilan(hasil: pd.DataFrame) -> pd.DataFrame:
    """Rata-rata dan simpangan baku metrik per skenario dan skala."""
    metrik = ["precision", "recall", "f1", "accuracy", "roc_auc", "mcc"]
    ringkas = hasil.groupby(["skenario", "skala"])[metrik].agg(["mean", "std"])
    ringkas.columns = [f"{m}_{s}" for m, s in ringkas.columns]
    return ringkas.reset_index()
