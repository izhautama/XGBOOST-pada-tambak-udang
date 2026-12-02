"""Kinerja model: ringkasan hasil eksperimen untuk dipresentasikan (dibaca dari folder hasil/)."""

import json

import pandas as pd
import streamlit as st

import config
from antarmuka import komponen

st.set_page_config(page_title="Kinerja Model", page_icon="📊", layout="wide")
_, metadata = komponen.butuh_model()
st.title("Kinerja Model")

METRIK = {"precision": "Precision", "recall": "Recall", "f1": "F1-score", "accuracy": "Accuracy",
          "roc_auc": "ROC-AUC", "mcc": "MCC"}


def tabel(df: pd.DataFrame, desimal: int = 3):
    """Tabel dengan desimal koma dan ribuan titik."""
    return df.style.format(precision=desimal, decimal=",", thousands=".")


def koma(nilai: float, desimal: int = 3) -> str:
    return f"{nilai:.{desimal}f}".replace(".", ",")


def baca(nama_file: str) -> pd.DataFrame | None:
    path = config.FOLDER_TABEL / nama_file
    return pd.read_csv(path) if path.exists() else None


def gambar(nama_file: str, judul: str) -> None:
    path = config.FOLDER_GAMBAR / nama_file
    if path.exists():
        st.image(str(path), caption=judul)


hp = metadata["hiperparameter"]
kartu = st.columns(6)
kartu[0].metric("Tambak data latih", metadata["jumlah_data_latih"])
kartu[1].metric("Skenario", "B", help="Tanpa CurrentPrevalance (bebas kebocoran data)")
kartu[2].metric("learning rate", f"{hp['learning_rate']:g}".replace(".", ","))
kartu[3].metric("max depth", hp["max_depth"])
kartu[4].metric("n estimators", hp["n_estimators"])
kartu[5].metric("Fitur", len(metadata["fitur"]))

utama = baca("hasil_utama.csv")
if utama is None:
    st.info("Jalankan `python main.py eksperimen` untuk menampilkan hasil eksperimen di halaman ini.")
    st.stop()

tab = st.tabs(["Hasil utama", "Kebocoran data", "Kestabilan & uji permutasi", "Faktor risiko (SHAP)",
               "Validasi per zona", "Kurva ROC & tuning", "Model final", "Sensitivitas & akurasi"])

with tab[0]:
    st.markdown("Uji satu kali pada data uji untuk 2 skenario × 3 skala pembagian (hiperparameter dari grid search "
                "48 kombinasi × 5-fold pada data latih).")
    tampil = utama[["skenario", "skala", "learning_rate", "max_depth", "n_estimators", *METRIK]].rename(
        columns=METRIK)
    st.dataframe(tabel(tampil), width="stretch", hide_index=True)
    gambar("gambar4_perbandingan_metrik.png", "Perbandingan metrik per skala")
    gambar("gambar12_confusion_matrix_semua.png", "Confusion matrix keenam model")

with tab[1]:
    patokan = baca("patokan.csv")
    if patokan is not None:
        semua = patokan[patokan["data"] == "233 baris"][["patokan", *METRIK]].rename(columns=METRIK)
        st.markdown("**Patokan tanpa machine learning (seluruh 233 tambak)**")
        st.dataframe(tabel(semua), width="stretch", hide_index=True)
    shap_a = baca("shap_A.csv")
    if shap_a is not None:
        teratas = shap_a.iloc[0]
        st.warning(f"Pada skenario A, **{koma(teratas['porsi_persen'], 1)}%** kontribusi SHAP berasal dari "
                   f"{teratas['fitur']}. Variabel ini baru diketahui setelah wabah, sehingga akurasi tinggi "
                   "skenario A adalah akibat kebocoran data.", icon="⚠️")
    kiri, kanan = st.columns(2)
    with kiri:
        gambar("gambar7_shap_A.png", "SHAP skenario A (dengan CurrentPrevalance)")
    with kanan:
        gambar("gambar8_shap_B.png", "SHAP skenario B (tanpa CurrentPrevalance)")

with tab[2]:
    stabil = baca("ringkasan_kestabilan.csv")
    if stabil is not None:
        dipilih = ("f1", "accuracy", "roc_auc", "mcc")
        kolom = {f"{k}_mean": f"{METRIK[k]} (rata-rata)" for k in dipilih}
        kolom.update({f"{k}_std": f"{METRIK[k]} (SD)" for k in dipilih})
        st.markdown("**Kestabilan: alur yang sama diulang dengan 10 seed pembagian data**")
        st.dataframe(tabel(stabil[["skenario", "skala", *kolom]].rename(columns=kolom)), width="stretch",
                     hide_index=True)
    gambar("gambar6_kestabilan_seed.png", "Sebaran F1 dan akurasi pada 10 seed")
    path_ringkasan = config.FOLDER_TABEL / "ringkasan.json"
    if path_ringkasan.exists():
        perm = json.loads(path_ringkasan.read_text(encoding="utf-8"))["permutasi"]
        a, b, c = st.columns(3)
        a.metric("ROC-AUC model asli", koma(perm["roc_auc_asli"]))
        b.metric("ROC-AUC label acak (rata-rata)", koma(perm["roc_auc_acak_rata2"]))
        c.metric(f"p-value ({perm['n_permutasi']} permutasi)", koma(perm["p_value"]))
    gambar("gambar14_uji_permutasi.png", "Uji permutasi skenario B")

with tab[3]:
    shap_b = baca("shap_B.csv")
    if shap_b is not None:
        st.markdown("**Sepuluh faktor teratas skenario B (rata-rata |SHAP|, model 80:20)**")
        st.dataframe(tabel(shap_b.head(10).rename(columns={"mean_abs_shap": "rata-rata |SHAP|",
                                                           "porsi_persen": "porsi (%)"})),
                     width="stretch", hide_index=True)
    hasan = baca("perbandingan_faktor_hasan.csv")
    if hasan is not None:
        st.markdown("**Lima faktor signifikan Hasan dkk. (2020) pada model ini**")
        st.dataframe(tabel(hasan[["faktor_hasan", "kolom_dataset", "p_hasan", "peringkat_shap_B",
                                  "porsi_shap_persen", "arah_shap"]], 2), width="stretch", hide_index=True)
    kiri, kanan = st.columns(2)
    with kiri:
        gambar("gambar10_shap_waterfall_risiko_tinggi.png", "Contoh tambak terinfeksi (peluang tertinggi)")
    with kanan:
        gambar("gambar11_shap_waterfall_risiko_rendah.png", "Contoh tambak tidak terinfeksi (peluang terendah)")

with tab[4]:
    zona = baca("validasi_per_zona.csv")
    if zona is not None:
        st.markdown("**Latih di dua zona, uji di zona ketiga** (kolom zona tidak dipakai)")
        st.dataframe(tabel(zona[["zona_uji", "n_latih", "n_uji", "accuracy", "roc_auc", "mcc"]]
                           .rename(columns=METRIK)), width="stretch", hide_index=True)
        st.caption("ROC-AUC mendekati 0,5 dan MCC mendekati 0 berarti model hampir tidak bekerja di wilayah baru.")
    gambar("gambar15_validasi_per_zona.png", "Validasi per zona")

with tab[5]:
    gambar("gambar9_kurva_roc.png", "Kurva ROC pada data uji")
    gambar("gambar13_grid_search_B_80_20.png", "Hasil grid search skenario B, skala 80:20")

with tab[6]:
    kinerja = pd.DataFrame(metadata["kinerja_validasi_silang"]).T
    kinerja.columns = ["Rata-rata", "Simpangan baku"]
    st.markdown("**Kinerja 5-fold cross-validation model final (233 tambak)**")
    st.dataframe(tabel(kinerja.rename(index=METRIK)), width="stretch")
    st.caption(metadata["keterangan_kinerja"])

with tab[7]:
    st.markdown("Analisis di luar alur paper (`python main.py sensitivitas`): apakah akurasi bisa ditingkatkan tanpa "
                "kebocoran data? Semua angka memakai nested CV (tuning di dalam lipatan) atau validasi silang berulang.")
    kriteria = baca("sensitivitas_kriteria_tuning.csv")
    if kriteria is not None:
        st.markdown("**Kriteria tuning dan model (nested CV, 15 lipatan luar)**")
        st.dataframe(tabel(kriteria[["kandidat", "roc_auc_rata2", "roc_auc_sd", "accuracy_rata2", "accuracy_selisih",
                                     "accuracy_p", "f1_rata2", "mcc_rata2"]].rename(columns={
            "kandidat": "Protokol", "roc_auc_rata2": "ROC-AUC", "roc_auc_sd": "SD ROC-AUC", "accuracy_rata2": "Akurasi",
            "accuracy_selisih": "Selisih akurasi vs paper", "accuracy_p": "p (selisih akurasi)",
            "f1_rata2": "F1", "mcc_rata2": "MCC"})), width="stretch", hide_index=True)
        st.caption("Mengganti kriteria tuning dari F1 ke ROC-AUC menaikkan akurasi XGBoost; grid yang lebih luas tidak "
                   "menambah. p dari corrected resampled t-test (Nadeau & Bengio, 2003).")
    kalibrasi = baca("sensitivitas_kalibrasi.csv")
    kiri, kanan = st.columns(2)
    with kiri:
        if kalibrasi is not None:
            st.markdown("**Kalibrasi pita risiko**")
            st.dataframe(tabel(kalibrasi.rename(columns={"kelompok": "Kelompok", "n": "n",
                                                         "rata2_peluang_model": "Peluang model",
                                                         "proporsi_terinfeksi_sebenarnya": "Terinfeksi sebenarnya"})),
                         width="stretch", hide_index=True)
    with kanan:
        gambar("gambar18_kalibrasi.png", "Diagram keandalan (kuintil peluang)")
    spasial = baca("sensitivitas_validasi_spasial.csv")
    if spasial is not None:
        st.markdown("**Pembagian acak vs blok spasial**")
        st.dataframe(tabel(spasial), width="stretch", hide_index=True)
    kandidat = baca("sensitivitas_kandidat.csv")
    if kandidat is not None:
        st.markdown("**Varian fitur dan model (hiperparameter tetap, 25 lipatan)**")
        st.dataframe(tabel(kandidat[["kandidat", "roc_auc_rata2", "accuracy_rata2", "mcc_rata2", "roc_auc_selisih",
                                     "roc_auc_p"]]), width="stretch", hide_index=True)
