"""Membangun, menala (grid search), menyimpan, dan memuat model XGBoost."""

import json
import platform
import time

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
from sklearn.impute import SimpleImputer
from sklearn.metrics import make_scorer, matthews_corrcoef
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBClassifier

import config
from wsd import data


def buat_pipeline() -> Pipeline:
    """Imputasi rata-rata -> normalisasi Min-Max -> XGBoost.

    Semua langkah ada di satu pipeline, jadi rata-rata, min, dan max
    hanya dihitung dari data latih (tidak bocor dari data uji).
    """
    return Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", MinMaxScaler()),
        ("model", XGBClassifier(eval_metric="logloss", random_state=config.SEED, n_jobs=1)),
    ])


def lipatan() -> StratifiedKFold:
    """5-fold bertingkat: proporsi terinfeksi/tidak sama di setiap fold."""
    return StratifiedKFold(n_splits=config.JUMLAH_FOLD, shuffle=True, random_state=config.SEED)


def tuning(fitur: pd.DataFrame, target: pd.Series, scoring: str = "f1") -> GridSearchCV:
    """Grid search 48 kombinasi x 5 fold; model terbaik dipilih dengan `scoring` (F1 = alur paper)."""
    pencarian = GridSearchCV(
        buat_pipeline(),
        config.GRID_HIPERPARAMETER,
        scoring=scoring,
        cv=lipatan(),
        n_jobs=-1,
        refit=True,
    )
    return pencarian.fit(fitur, target)


def _kinerja_nested() -> dict | None:
    """Estimasi kinerja prosedur 'tuning + latih' dari nested CV (15 lipatan luar), bila sudah dihitung."""
    file = config.FOLDER_TABEL / "sensitivitas_kriteria_tuning.csv"
    if not file.exists():
        return None
    tabel = pd.read_csv(file).set_index("kandidat")
    nama = f"XGBoost (grid 48, {config.KRITERIA_MODEL_FINAL_NAMA})"
    if nama not in tabel.index:
        return None
    baris = tabel.loc[nama]
    return {m: {"rata2": float(baris[f"{m}_rata2"]), "sd": float(baris[f"{m}_sd"])}
            for m in ("f1", "accuracy", "roc_auc", "mcc")}


def latih_model_final() -> dict:
    """Latih model untuk dipakai (skenario B, tanpa kebocoran) pada seluruh 233 data.

    Model ini yang dipakai untuk memprediksi data lapangan.
    Angka kinerja untuk paper tetap berasal dari perintah `eksperimen`.
    """
    mentah = data.muat_dataset()
    target = mentah[config.KOLOM_TARGET]
    fitur = data.fitur_skenario(data.ubah_ke_fitur(mentah), "B")

    pencarian = tuning(fitur, target, config.KRITERIA_MODEL_FINAL)
    terbaik = pencarian.best_estimator_
    nested = _kinerja_nested()

    # Cadangan bila nested CV belum dihitung: validasi silang pada fold yang sama dengan tuning (optimistis).
    skor = cross_validate(
        terbaik, fitur, target, cv=lipatan(), n_jobs=-1,
        scoring={"f1": "f1", "accuracy": "accuracy", "roc_auc": "roc_auc",
                 "mcc": make_scorer(matthews_corrcoef)},
    )

    kolom_input = data.kolom_input_wajib(mentah)
    kolom_angka = [k for k in kolom_input if k not in (config.KOLOM_PENDIDIKAN, config.KOLOM_ZONA)]
    metadata = {
        "dibuat": time.strftime("%Y-%m-%d %H:%M:%S"),
        "skenario": "B (tanpa CurrentPrevalance)",
        "jumlah_data_latih": int(len(target)),
        "hiperparameter": {k.replace("model__", ""): v for k, v in pencarian.best_params_.items()},
        "kriteria_tuning": config.KRITERIA_MODEL_FINAL_NAMA,
        "kinerja_validasi_silang": nested or {
            nama.replace("test_", ""): {"rata2": float(np.mean(v)), "sd": float(np.std(v))}
            for nama, v in skor.items() if nama.startswith("test_")
        },
        "keterangan_kinerja": (
            "Nested CV (tuning di dalam lipatan; 5-fold x 3 ulangan = 15 lipatan luar): estimasi tanpa bias untuk "
            "prosedur 'tuning lalu latih'. Dihitung oleh `python main.py sensitivitas`." if nested else
            "5-fold CV pada fold yang sama dengan tuning (optimistis). Jalankan `python main.py sensitivitas` "
            "untuk estimasi nested CV yang jujur."),
        "ambang": config.AMBANG,
        "fitur": list(fitur.columns),
        "kolom_input": kolom_input,
        "rentang": {k: [float(mentah[k].min()), float(mentah[k].max())] for k in kolom_angka},
        "versi": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "shap": shap.__version__,
        },
    }
    config.FILE_MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(terbaik, config.FILE_MODEL)
    config.FILE_METADATA.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata


def muat_model() -> tuple[Pipeline, dict]:
    """Muat model dan metadata yang dibuat oleh `python main.py latih`."""
    if not config.FILE_MODEL.exists():
        raise FileNotFoundError("Model belum ada. Jalankan dulu: python main.py latih")
    metadata = json.loads(config.FILE_METADATA.read_text(encoding="utf-8"))
    return joblib.load(config.FILE_MODEL), metadata
