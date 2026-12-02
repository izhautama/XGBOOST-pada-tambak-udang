"""Analisis sensitivitas dan pencarian peningkatan akurasi (di luar alur paper).

Semua perbandingan memakai validasi silang bertingkat berulang (5-fold x 5 ulangan = 25 lipatan) pada skenario B
(tanpa CurrentPrevalance). Praproses ada di dalam pipeline, jadi tidak ada kebocoran. Selisih terhadap model acuan
diuji dengan corrected resampled t-test (Nadeau & Bengio, 2003) supaya "peningkatan" yang hanya noise tidak diklaim.

Hasil ditulis ke hasil/tabel/sensitivitas_*.csv; tabel paper tidak disentuh.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, matthews_corrcoef
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

import config

NOMINAL = ["SoilType", "FertilizerUse", "SludgeRemovalMethods", "SludgeRemovalInterval", "MaintainAndRepairDikes",
           "WaterSource_DirectNatural", "WaterSource_IndirectNatural", "CultureMethod", "SourceOfFingerling",
           "PLQuality", "FeedType"]
DUPLIKAT = ["CrabFench", "FootBath"]  # sama dengan -CulturePractice (r = +-1)
METRIK = {
    "roc_auc": "roc_auc", "accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy", "f1": "f1",
    "mcc": make_scorer(matthews_corrcoef), "neg_brier": "neg_brier_score",
}
ULANGAN = 5


def lipatan_berulang() -> RepeatedStratifiedKFold:
    return RepeatedStratifiedKFold(n_splits=5, n_repeats=ULANGAN, random_state=config.SEED)


def xgb(**param) -> XGBClassifier:
    dasar = dict(eval_metric="logloss", random_state=config.SEED, n_jobs=1)
    return XGBClassifier(**{**dasar, **param})


def bangun(model, kolom: list[str], onehot: bool = False, skala: str = "minmax", imputasi: bool = True,
           seleksi: int | None = None) -> Pipeline:
    """Pipeline praproses (satu-satunya tempat statistik data dipelajari) + model."""
    langkah = []
    if onehot:
        nominal = [k for k in NOMINAL if k in kolom]
        langkah.append(("onehot", ColumnTransformer(
            [("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nominal)],
            remainder="passthrough")))
    if imputasi:
        langkah.append(("imputer", SimpleImputer(strategy="mean")))
    if skala == "minmax":
        langkah.append(("scaler", MinMaxScaler()))
    elif skala == "standar":
        langkah.append(("scaler", StandardScaler()))
    if seleksi:
        langkah.append(("seleksi", SelectFromModel(RandomForestClassifier(300, random_state=config.SEED, n_jobs=1),
                                                   max_features=seleksi, threshold=-np.inf)))
    langkah.append(("model", model))
    return Pipeline(langkah)


def nilai_lipatan(pipeline, fitur: pd.DataFrame, target: pd.Series) -> pd.DataFrame:
    hasil = cross_validate(pipeline, fitur, target, cv=lipatan_berulang(), scoring=METRIK, n_jobs=-1)
    return pd.DataFrame({k: hasil[f"test_{k}"] for k in METRIK})


def bandingkan(kandidat: dict, fitur_b: pd.DataFrame, target: pd.Series, acuan: str) -> tuple[pd.DataFrame, dict]:
    """Jalankan semua kandidat, kembalikan tabel ringkas dan skor per lipatan."""
    skor = {}
    for nama, (pipeline, kolom_dibuang) in kandidat.items():
        skor[nama] = nilai_lipatan(pipeline, fitur_b.drop(columns=kolom_dibuang), target)
        print(f"  [optimasi] {nama}: ROC-AUC {skor[nama]['roc_auc'].mean():.3f}, "
              f"akurasi {skor[nama]['accuracy'].mean():.3f}")
    n_lipatan = len(skor[acuan])
    faktor = 1 / n_lipatan + 0.25  # n_uji / n_latih = 1/4 untuk 5-fold
    baris = []
    for nama, s in skor.items():
        baris_nama = {"kandidat": nama}
        for m in METRIK:
            baris_nama[f"{m}_rata2"] = s[m].mean()
            baris_nama[f"{m}_sd"] = s[m].std()
        for m in ("roc_auc", "accuracy"):
            selisih = s[m] - skor[acuan][m]
            if nama == acuan or selisih.std() == 0:
                baris_nama[f"{m}_selisih"], baris_nama[f"{m}_p"] = selisih.mean(), np.nan
            else:
                t = selisih.mean() / np.sqrt(faktor * selisih.var())
                baris_nama[f"{m}_selisih"] = selisih.mean()
                baris_nama[f"{m}_p"] = 2 * stats.t.sf(abs(t), n_lipatan - 1)
        baris.append(baris_nama)
    return pd.DataFrame(baris).sort_values("roc_auc_rata2", ascending=False, ignore_index=True), skor


def _skor(nama: str):
    return make_scorer(matthews_corrcoef) if nama == "mcc" else nama


def nested_cv(nama: str, pipeline, grid: dict, scoring: str, fitur: pd.DataFrame, target: pd.Series,
              ulangan: int = 3) -> tuple[pd.DataFrame, np.ndarray]:
    """Nested CV: tuning (grid search 5-fold) hanya di data latih tiap lipatan luar; uji di lipatan luar.

    Return: (metrik per lipatan luar, peluang out-of-fold [ulangan x n tambak]).
    """
    from sklearn.model_selection import GridSearchCV, StratifiedKFold

    from wsd import evaluasi

    luar = RepeatedStratifiedKFold(n_splits=5, n_repeats=ulangan, random_state=config.SEED)
    oof = np.full((ulangan, len(target)), np.nan)
    baris = []
    for i, (latih, uji) in enumerate(luar.split(fitur, target)):
        dalam = StratifiedKFold(5, shuffle=True, random_state=config.SEED)
        cari = GridSearchCV(clone(pipeline), grid, scoring=_skor(scoring), cv=dalam, n_jobs=-1, refit=True)
        cari.fit(fitur.iloc[latih], target.iloc[latih])
        peluang = cari.predict_proba(fitur.iloc[uji])[:, 1]
        oof[i // 5, uji] = peluang
        metrik = evaluasi.hitung_metrik(target.iloc[uji], (peluang >= config.AMBANG).astype(int), peluang)
        baris.append({"kandidat": nama, "lipatan": i, **{k: metrik[k] for k in
                      ("roc_auc", "accuracy", "f1", "mcc", "precision", "recall")},
                      "hiperparameter": str({k.split("__")[-1]: v for k, v in cari.best_params_.items()})})
    return pd.DataFrame(baris), oof


def ringkas_nested(lipatan: pd.DataFrame, acuan: str) -> pd.DataFrame:
    """Rata-rata, SD, dan uji corrected resampled t terhadap kandidat acuan (15 lipatan luar)."""
    metrik = ["roc_auc", "accuracy", "f1", "mcc"]
    n = lipatan[lipatan["kandidat"] == acuan].shape[0]
    faktor = 1 / n + 0.25
    ref = lipatan[lipatan["kandidat"] == acuan].set_index("lipatan")
    baris = []
    for nama, g in lipatan.groupby("kandidat", sort=False):
        g = g.set_index("lipatan")
        b = {"kandidat": nama}
        for m in metrik:
            b[f"{m}_rata2"], b[f"{m}_sd"] = g[m].mean(), g[m].std()
            selisih = g[m] - ref[m]
            b[f"{m}_selisih"] = selisih.mean()
            b[f"{m}_p"] = (np.nan if nama == acuan or selisih.std() == 0 else
                           2 * stats.t.sf(abs(selisih.mean() / np.sqrt(faktor * selisih.var())), n - 1))
        baris.append(b)
    return pd.DataFrame(baris).sort_values("roc_auc_rata2", ascending=False, ignore_index=True)


# ------------------------------------------------------------------ paket analisis lengkap (main.py sensitivitas)
ACUAN_PAPER = dict(learning_rate=0.1, max_depth=6, n_estimators=50)
GRID_LUAS = {"model__learning_rate": [0.01, 0.03, 0.1], "model__max_depth": [1, 2, 3, 4],
             "model__n_estimators": [100, 300], "model__subsample": [0.6, 1.0],
             "model__colsample_bytree": [0.4, 0.7, 1.0], "model__min_child_weight": [1, 3]}
GRID_RF = {"model__min_samples_leaf": [1, 2, 3, 5], "model__max_features": ["sqrt", 0.3, 0.5]}
ZONA = [f"Zone_{z}" for z in config.DAFTAR_ZONA]


def kandidat_penyaringan(kolom: list[str]) -> dict:
    """Varian fitur dan model dengan hiperparameter tetap (tanpa tuning), untuk validasi silang berulang."""
    reg = dict(learning_rate=0.03, max_depth=2, n_estimators=300, subsample=0.7, colsample_bytree=0.5,
               min_child_weight=3, reg_lambda=5)
    rf = lambda **p: RandomForestClassifier(**{**dict(n_estimators=500, random_state=config.SEED, n_jobs=1), **p})
    return {
        "XGBoost acuan paper (0,1 / 6 / 50)": (bangun(xgb(**ACUAN_PAPER), kolom), []),
        "XGBoost dangkal (0,1 / 2 / 100)": (bangun(xgb(learning_rate=0.1, max_depth=2, n_estimators=100), kolom), []),
        "XGBoost teregularisasi": (bangun(xgb(**reg), kolom), []),
        "XGBoost teregularisasi + one-hot nominal": (bangun(xgb(**reg), kolom, onehot=True), []),
        "XGBoost teregularisasi tanpa fitur duplikat": (bangun(xgb(**reg), kolom), DUPLIKAT),
        "XGBoost teregularisasi tanpa zona": (bangun(xgb(**reg), kolom), ZONA),
        "XGBoost teregularisasi tanpa PreviousPrevalence": (bangun(xgb(**reg), kolom), ["PreviousPrevalence(%)"]),
        "XGBoost teregularisasi nilai kosong asli (tanpa imputasi)": (bangun(xgb(**reg), kolom, imputasi=False,
                                                                             skala=None), []),
        "XGBoost teregularisasi + seleksi 15 fitur": (bangun(xgb(**reg), kolom, seleksi=15), []),
        "XGBoost teregularisasi + seleksi 25 fitur": (bangun(xgb(**reg), kolom, seleksi=25), []),
        "XGBoost RF-like (XGBRF)": (bangun(xgb_rf(), kolom), []),
        "Regresi logistik L2 (C = 0,03)": (bangun(LogisticRegression(C=0.03, max_iter=2000), kolom, onehot=True,
                                                  skala="standar"), []),
        "Random Forest (500 pohon, leaf 1)": (bangun(rf(min_samples_leaf=1), kolom, skala=None), []),
        "Random Forest (500 pohon, leaf 3)": (bangun(rf(min_samples_leaf=3), kolom, skala=None), []),
        "Extra Trees (500 pohon, leaf 3)": (bangun(ExtraTreesClassifier(500, min_samples_leaf=3,
                                                                        random_state=config.SEED, n_jobs=1),
                                                   kolom, skala=None), []),
    }


def xgb_rf():
    from xgboost import XGBRFClassifier
    return XGBRFClassifier(eval_metric="logloss", random_state=config.SEED, n_jobs=1, n_estimators=500,
                           max_depth=6, subsample=0.7, colsample_bynode=0.3, min_child_weight=2, learning_rate=1.0)


def zona_lainnya(fitur: pd.DataFrame, target: pd.Series) -> pd.DataFrame:
    """Apakah rata-rata tiga zona (tambak di luar Bangladesh) mengurangi kemampuan model dibanding zona asli?

    Tiap tambak uji diprediksi (a) dengan zona aslinya, (b) rata-rata log-odds tiga zona, (c) semua dummy zona = 0
    (cara lama). Model dilatih dengan hiperparameter acuan paper pada lipatan latih.
    """
    from sklearn.metrics import roc_auc_score

    kolom = list(fitur.columns)
    hasil = []
    for latih, uji in lipatan_berulang().split(fitur, target):
        pipa = bangun(xgb(**ACUAN_PAPER), kolom).fit(fitur.iloc[latih], target.iloc[latih])
        x = fitur.iloc[uji]
        asli = pipa.predict_proba(x)[:, 1]
        margin = []
        for z in ZONA:
            v = x.copy()
            v[ZONA] = 0
            v[z] = 1
            p = np.clip(pipa.predict_proba(v)[:, 1], 1e-6, 1 - 1e-6)
            margin.append(np.log(p / (1 - p)))
        nol = x.copy()
        nol[ZONA] = 0
        y = target.iloc[uji]
        hasil.append({"zona_asli": roc_auc_score(y, asli), "rata_rata_tiga_zona": roc_auc_score(y, np.mean(margin, 0)),
                      "semua_dummy_nol": roc_auc_score(y, pipa.predict_proba(nol)[:, 1])})
    h = pd.DataFrame(hasil)
    return pd.DataFrame({"cara_zona": h.columns, "roc_auc_rata2": h.mean().to_numpy(), "roc_auc_sd": h.std().to_numpy(),
                         "selisih_vs_zona_asli": (h.mean() - h["zona_asli"].mean()).to_numpy()})


def validasi_spasial(fitur: pd.DataFrame, target: pd.Series, lintang: pd.Series, bujur: pd.Series) -> pd.DataFrame:
    """Acak vs blok spasial (KMeans 10 gugus koordinat, GroupKFold): seberapa optimistis pembagian acak?"""
    from sklearn.cluster import KMeans
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict

    gugus = KMeans(10, n_init=10, random_state=config.SEED).fit_predict(np.c_[lintang, bujur])
    kolom = list(fitur.columns)
    baris = []
    for nama, cv, grup in [("Acak (StratifiedKFold 5)", StratifiedKFold(5, shuffle=True, random_state=config.SEED), None),
                           ("Blok spasial (10 gugus, GroupKFold 5)", GroupKFold(5), gugus)]:
        p = cross_val_predict(bangun(xgb(**ACUAN_PAPER), kolom), fitur, target, cv=cv, groups=grup,
                              method="predict_proba")[:, 1]
        pred = (p >= config.AMBANG).astype(int)
        baris.append({"skema": nama, "roc_auc": roc_auc_score(target, p), "accuracy": accuracy_score(target, pred),
                      "mcc": matthews_corrcoef(target, pred)})
    return pd.DataFrame(baris)


def kalibrasi(target: pd.Series, peluang_oof: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """Seberapa sesuai peluang model dengan proporsi terinfeksi sebenarnya (peluang out-of-fold, rata-rata ulangan)."""
    from sklearn.metrics import brier_score_loss

    p = peluang_oof.mean(axis=0)
    batas = [0, config.BATAS_RISIKO_SEDANG, config.BATAS_RISIKO_TINGGI, 1.0001]
    nama = ["Rendah", "Sedang", "Tinggi"]
    baris = []
    for n, a, b in zip(nama, batas[:-1], batas[1:]):
        pilih = (p >= a) & (p < b)
        baris.append({"kelompok": f"Risiko {n}", "n": int(pilih.sum()),
                      "rata2_peluang_model": p[pilih].mean() if pilih.any() else np.nan,
                      "proporsi_terinfeksi_sebenarnya": target[pilih].mean() if pilih.any() else np.nan})
    kuintil = pd.qcut(p, 5, labels=False, duplicates="drop")
    for k in sorted(set(kuintil)):
        pilih = kuintil == k
        baris.append({"kelompok": f"Kuintil {k + 1}", "n": int(pilih.sum()), "rata2_peluang_model": p[pilih].mean(),
                      "proporsi_terinfeksi_sebenarnya": target[pilih].mean()})
    ringkas = {"brier_model": brier_score_loss(target, p),
               "brier_tebakan_prevalensi": brier_score_loss(target, np.full(len(target), target.mean()))}
    return pd.DataFrame(baris), ringkas


def univariat_faktor_hasan(mentah: pd.DataFrame) -> pd.DataFrame:
    """Proporsi terinfeksi per kategori untuk lima faktor Hasan dkk. (2020) + uji chi-kuadrat tiap faktor."""
    baris = []
    for kolom in ("Operator", "FertilizerUse", "WaterSource_DirectNatural", "Reservoir", "WaterExchangeFrequency"):
        tabel = pd.crosstab(mentah[kolom], mentah[config.KOLOM_TARGET])
        p = stats.chi2_contingency(tabel)[1]
        for nilai, r in tabel.iterrows():
            baris.append({"kolom": kolom, "kode": nilai, "n": int(r.sum()), "terinfeksi": int(r.get(1, 0)),
                          "persen_terinfeksi": 100 * r.get(1, 0) / r.sum(), "p_chi_kuadrat_faktor": p})
    return pd.DataFrame(baris)


def jalankan_sensitivitas() -> None:
    """Seluruh analisis sensitivitas dan pencarian peningkatan akurasi. Tidak menyentuh tabel paper."""
    import json
    import time

    from wsd import data, evaluasi, grafik

    mulai = time.time()
    folder = config.FOLDER_TABEL
    folder.mkdir(parents=True, exist_ok=True)
    mentah = data.muat_dataset()
    target = mentah[config.KOLOM_TARGET]
    fitur_b = data.fitur_skenario(data.ubah_ke_fitur(mentah), "B")
    kolom = list(fitur_b.columns)

    def simpan(tabel: pd.DataFrame, nama: str) -> None:
        tabel.to_csv(folder / nama, index=False)

    # 1. Penyaringan varian fitur/model (hiperparameter tetap, 25 lipatan)
    tabel, _ = bandingkan(kandidat_penyaringan(kolom), fitur_b, target, "XGBoost acuan paper (0,1 / 6 / 50)")
    simpan(tabel, "sensitivitas_kandidat.csv")

    # 2. Nested CV: kriteria tuning dan model (estimasi jujur, tuning di dalam lipatan)
    protokol = [
        ("XGBoost paper (grid 48, F1)", bangun(xgb(), kolom), config.GRID_HIPERPARAMETER, "f1"),
        ("XGBoost (grid 48, ROC-AUC)", bangun(xgb(), kolom), config.GRID_HIPERPARAMETER, "roc_auc"),
        ("XGBoost (grid 48, MCC)", bangun(xgb(), kolom), config.GRID_HIPERPARAMETER, "mcc"),
        ("XGBoost (grid 48, log-loss)", bangun(xgb(), kolom), config.GRID_HIPERPARAMETER, "neg_log_loss"),
        ("XGBoost (grid luas 288, ROC-AUC)", bangun(xgb(), kolom), GRID_LUAS, "roc_auc"),
        ("Random Forest (grid 12, ROC-AUC)", bangun(RandomForestClassifier(
            n_estimators=500, random_state=config.SEED, n_jobs=1), kolom, skala=None), GRID_RF, "roc_auc"),
    ]
    lipatan, oof_xgb = [], None
    for nama, pipa, grid, skor in protokol:
        l, oof = nested_cv(nama, pipa, grid, skor, fitur_b, target)
        lipatan.append(l)
        if nama == "XGBoost (grid 48, ROC-AUC)":
            oof_xgb = oof
        print(f"  [nested] {nama}: ROC-AUC {l['roc_auc'].mean():.3f}, akurasi {l['accuracy'].mean():.3f}")
    lipatan = pd.concat(lipatan, ignore_index=True)
    simpan(lipatan, "sensitivitas_nested_lipatan.csv")
    simpan(ringkas_nested(lipatan, "XGBoost paper (grid 48, F1)"), "sensitivitas_kriteria_tuning.csv")
    simpan(ringkas_nested(lipatan, "XGBoost (grid 48, ROC-AUC)"), "sensitivitas_vs_model_final.csv")  # pembanding = model aplikasi

    # 3. Uji permutasi dengan hiperparameter yang ditetapkan sebelum melihat data (tanpa seleksi pada data ini)
    ringkasan, _ = evaluasi.uji_permutasi(bangun(xgb(**ACUAN_PAPER), kolom), fitur_b, target)
    simpan(pd.DataFrame([ringkasan]), "sensitivitas_permutasi.csv")
    print(f"  [permutasi a priori] ROC-AUC {ringkasan['roc_auc_asli']:.3f}, p = {ringkasan['p_value']:.4f}")

    # 4. Zona "Lainnya", validasi spasial, kalibrasi, faktor Hasan
    simpan(zona_lainnya(fitur_b, target), "sensitivitas_zona_lainnya.csv")
    simpan(validasi_spasial(fitur_b, target, mentah[config.KOLOM_LINTANG], mentah[config.KOLOM_BUJUR]),
           "sensitivitas_validasi_spasial.csv")
    tabel_kal, brier = kalibrasi(target, oof_xgb)
    simpan(tabel_kal, "sensitivitas_kalibrasi.csv")
    grafik.kalibrasi(tabel_kal[tabel_kal["kelompok"].str.startswith("Kuintil")])
    simpan(univariat_faktor_hasan(mentah), "univariat_faktor_hasan.csv")
    (folder / "ringkasan_sensitivitas.json").write_text(json.dumps(
        {"dibuat": time.strftime("%Y-%m-%d %H:%M:%S"), "durasi_detik": round(time.time() - mulai, 1), **brier},
        indent=2), encoding="utf-8")
    print(f"Selesai dalam {time.time() - mulai:.0f} detik. Hasil: {folder}")
