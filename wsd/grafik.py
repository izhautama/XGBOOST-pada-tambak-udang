"""Semua grafik (PNG 300 dpi, label bahasa Indonesia, desimal koma)."""

import re

import matplotlib
import matplotlib.text
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import roc_auc_score, roc_curve

import config

plt.rcParams.update({"font.size": 10, "savefig.dpi": 300, "savefig.bbox": "tight"})
WARNA_SKENARIO = {"A": "#c0504d", "B": "#4f81bd"}
LABEL_SKENARIO = {"A": "Skenario A (dengan CurrentPrevalance)", "B": "Skenario B (tanpa CurrentPrevalance)"}


def angka(nilai: float, desimal: int) -> str:
    """Format angka dengan koma desimal: 0.5 -> '0,5'."""
    return f"{nilai:.{desimal}f}".replace(".", ",")


def simpan(fig, nama_file: str) -> None:
    config.FOLDER_GAMBAR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FOLDER_GAMBAR / nama_file)
    plt.close(fig)


def distribusi_per_zona(mentah: pd.DataFrame) -> None:
    tabel = pd.crosstab(mentah[config.KOLOM_ZONA], mentah[config.KOLOM_TARGET]).loc[["Khulna", "Satkhira", "Bagerhat"]]
    tabel.loc["Total"] = tabel.sum()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    posisi = np.arange(len(tabel))
    b0 = ax.bar(posisi - 0.19, tabel[0], 0.38, label="Tidak terinfeksi (0)", color="#9bbb59")
    b1 = ax.bar(posisi + 0.19, tabel[1], 0.38, label="Terinfeksi (1)", color="#c0504d")
    ax.bar_label(b0, padding=2)
    ax.bar_label(b1, padding=2)
    ax.set_xticks(posisi, [f"{z}\n(n = {tabel.loc[z].sum()})" for z in tabel.index])
    ax.set_ylabel("Jumlah tambak")
    ax.set_ylim(0, tabel.values.max() * 1.15)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    simpan(fig, "gambar1_distribusi_target_zona.png")


def matriks_korelasi(fitur: pd.DataFrame, target: pd.Series) -> pd.DataFrame:
    """Heatmap 10 fitur dengan korelasi terkuat terhadap target. Return tabel korelasi."""
    korelasi = fitur.corrwith(target).rename("r").to_frame()
    korelasi["abs_r"] = korelasi["r"].abs()
    korelasi = korelasi.sort_values("abs_r", ascending=False)

    atas = korelasi.head(10).index.tolist()
    matriks = fitur[atas].assign(**{config.KOLOM_TARGET: target}).corr()
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    gambar = ax.imshow(matriks.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(matriks)), matriks.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(matriks)), matriks.columns, fontsize=8)
    for i in range(len(matriks)):
        for j in range(len(matriks)):
            v = matriks.values[i, j]
            ax.text(j, i, angka(v, 2), ha="center", va="center", fontsize=6.5,
                    color="white" if abs(v) > 0.6 else "black")
    fig.colorbar(gambar, ax=ax, fraction=0.046, pad=0.04, label="Koefisien Pearson")
    simpan(fig, "gambar2_matriks_korelasi.png")
    return korelasi


def _diagram(langkah: list[str], nama_file: str, lebar: float = 5.2) -> None:
    """Diagram kotak bertingkat dari atas ke bawah dengan panah di antaranya."""
    fig, ax = plt.subplots(figsize=(lebar, 1.17 * len(langkah)))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, len(langkah))
    ax.axis("off")
    tinggi = 0.72
    for i, teks in enumerate(langkah):
        tengah = len(langkah) - i - 0.5
        ax.add_patch(FancyBboxPatch((0.04, tengah - tinggi / 2), 0.92, tinggi, boxstyle="round,pad=0.02",
                                    fc="#eef3fa", ec="#4f81bd", lw=1.2))
        ax.text(0.5, tengah, teks, ha="center", va="center", fontsize=8.5)
        if i < len(langkah) - 1:
            ax.annotate("", xy=(0.5, tengah - tinggi / 2 - 0.26), xytext=(0.5, tengah - tinggi / 2 - 0.02),
                        arrowprops={"arrowstyle": "->", "lw": 1.2, "color": "#4f81bd"})
    simpan(fig, nama_file)


def alur_penelitian() -> None:
    """Diagram alur penelitian (sama dengan Gambar 3 paper)."""
    _diagram([
        "Dataset Hasan & Haque (2020)\n233 tambak, 48 kolom",
        "Buang SlNo, Latitude, Longitude\nSandikan Zone (one-hot) dan pendidikan (ordinal)",
        "Skenario A: 46 fitur\nSkenario B: 45 fitur (tanpa CurrentPrevalance)",
        "Pembagian bertingkat\n70:30 | 80:20 | 90:10",
        "Pipeline: imputasi rata-rata → Min-Max → XGBoost\nGrid search 48 kombinasi, 5-fold stratified CV (F1)",
        "Uji pada data uji: precision, recall, F1,\naccuracy, ROC-AUC, confusion matrix",
        "Analisis: patokan, kestabilan 10 seed,\nuji permutasi, SHAP TreeExplainer",
    ], "gambar3_alur_penelitian.png")


def arsitektur_aplikasi() -> None:
    """Lapisan aplikasi web, dari pengguna sampai penyimpanan data."""
    _diagram([
        "Pengguna: petambak (satu tambak) dan penyuluh (banyak tambak)\nmelalui peramban web atau ponsel",
        "Antarmuka Streamlit: Beranda + 6 halaman\n(prediksi satu/banyak tambak, riwayat, peta, kinerja, panduan)",
        "Paket antarmuka/: komponen (gauge, grafik SHAP, peta),\ngeolokasi (wilayah, alamat, GPS), riwayat (SQLite)",
        "Paket wsd/: periksa data → zona otomatis → fitur →\nprediksi XGBoost → kategori risiko → penjelasan SHAP",
        "Penyimpanan: model_wsd.joblib + metadata.json,\nriwayat_prediksi.db, API wilayah emsifa dan Nominatim (OSM)",
    ], "gambar16_arsitektur_aplikasi.png", lebar=6.0)


def alur_prediksi_aplikasi() -> None:
    """Alur halaman Prediksi Satu Tambak."""
    _diagram([
        "Pilih lokasi tambak: klik peta, koordinat,\nwilayah provinsi–desa, cari alamat, atau GPS",
        f"Zona otomatis: tambak penelitian terdekat ≤ {config.RADIUS_ZONA_KM} km\n"
        "(di luar radius: rata-rata tiga zona + peringatan)",
        "Isi kondisi tambak: 42 pertanyaan dalam 9 kelompok\n(satuan meter dan ekor/m² dikonversi otomatis)",
        "Pemeriksaan isian: kolom wajib, teks dikenal, angka,\nnilai kosong, rentang data latih",
        "Model XGBoost skenario B → peluang terinfeksi\n→ risiko Rendah (< 40%), Sedang, Tinggi (≥ 60%)",
        "Lima faktor SHAP terbesar + saran tindakan\nuntuk faktor yang menaikkan risiko",
        "Simpan ke riwayat (SQLite) → tampil di peta riwayat",
    ], "gambar17_alur_prediksi_aplikasi.png", lebar=5.6)


def perbandingan_metrik(hasil: pd.DataFrame, baseline_akurasi: float, baseline_f1: float) -> None:
    """Empat panel (precision, recall, F1, accuracy) per skala, seperti Gambar 4-7 paper acuan."""
    metrik = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score"), ("accuracy", "Accuracy")]
    skala = list(config.SKALA_PEMBAGIAN)
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.2), sharey=True)
    posisi = np.arange(len(skala) + 1)
    for ax, (kunci, judul) in zip(axes.ravel(), metrik):
        for k, skenario in enumerate(["A", "B"]):
            nilai = hasil[hasil["skenario"] == skenario].set_index("skala").loc[skala, kunci].tolist()
            nilai.append(np.mean(nilai))
            batang = ax.bar(posisi + (k - 0.5) * 0.38, np.array(nilai) * 100, 0.38,
                            color=WARNA_SKENARIO[skenario], label=LABEL_SKENARIO[skenario])
            ax.bar_label(batang, labels=[angka(v * 100, 1) for v in nilai], fontsize=7, padding=1,
                         bbox={"fc": "white", "ec": "none", "pad": 0.3, "alpha": 0.85})
        if kunci == "accuracy":
            ax.axhline(baseline_akurasi * 100, ls="--", c="k", lw=1, zorder=0,
                       label=f"Baseline akurasi ({angka(baseline_akurasi * 100, 1)}%)")
        if kunci == "f1":
            ax.axhline(baseline_f1 * 100, ls=":", c="k", lw=1.2, zorder=0,
                       label=f"Baseline F1 ({angka(baseline_f1 * 100, 1)}%)")
        ax.set_title(judul)
        ax.set_xticks(posisi, skala + ["Rata-rata"])
        ax.set_ylim(0, 112)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Nilai (%)")
    axes[1, 0].set_ylabel("Nilai (%)")
    legenda = {}
    for ax in axes.ravel():
        for h, l in zip(*ax.get_legend_handles_labels()):
            legenda.setdefault(l, h)
    fig.legend(legenda.values(), legenda.keys(), loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    simpan(fig, "gambar4_perbandingan_metrik.png")


def _confusion_matrix(ax, baris, judul: str) -> None:
    cm = np.array([[baris.TN, baris.FP], [baris.FN, baris.TP]])
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Tidak terinfeksi", "Terinfeksi"])
    ax.set_yticks([0, 1], ["Tidak terinfeksi", "Terinfeksi"])
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(judul)


def confusion_matrix_80_20(hasil: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for ax, skenario in zip(axes, ["A", "B"]):
        baris = hasil[(hasil["skenario"] == skenario) & (hasil["skala"] == "80:20")].iloc[0]
        _confusion_matrix(ax, baris, f"Skenario {skenario}")
    fig.tight_layout()
    simpan(fig, "gambar5_confusion_matrix_80_20.png")


def confusion_matrix_semua(hasil: pd.DataFrame) -> None:
    """Confusion matrix keenam model (2 skenario x 3 skala)."""
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.4))
    for baris, ax in zip(hasil.itertuples(), axes.ravel()):
        _confusion_matrix(ax, baris, f"Skenario {baris.skenario}, {baris.skala}")
    for ax in axes[:, 1:].ravel():
        ax.set_ylabel("")
    fig.tight_layout()
    simpan(fig, "gambar12_confusion_matrix_semua.png")


def kestabilan(hasil: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
    for ax, (kunci, judul) in zip(axes, [("f1", "F1-score"), ("accuracy", "Accuracy")]):
        data, label, warna = [], [], []
        for skala in config.SKALA_PEMBAGIAN:
            for skenario in ["A", "B"]:
                pilih = (hasil["skala"] == skala) & (hasil["skenario"] == skenario)
                data.append(hasil.loc[pilih, kunci].to_numpy() * 100)
                label.append(f"{skenario}\n{skala}")
                warna.append(WARNA_SKENARIO[skenario])
        kotak = ax.boxplot(data, patch_artist=True, widths=0.6)
        for patch, w in zip(kotak["boxes"], warna):
            patch.set_facecolor(w)
            patch.set_alpha(0.7)
        ax.set_xticks(range(1, len(label) + 1), label, fontsize=8)
        ax.set_title(f"{judul} pada 10 seed pembagian data")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Nilai (%)")
    fig.tight_layout()
    simpan(fig, "gambar6_kestabilan_seed.png")


def kurva_roc(kurva: dict) -> None:
    """Kurva ROC pada data uji. `kurva[(skenario, skala)] = (y_uji, peluang)`."""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.9), sharey=True)
    gaya = dict(zip(config.SKALA_PEMBAGIAN, ["-", "--", ":"]))
    for ax, skenario in zip(axes, ["A", "B"]):
        for skala in config.SKALA_PEMBAGIAN:
            y, peluang = kurva[(skenario, skala)]
            fpr, tpr, _ = roc_curve(y, peluang)
            ax.plot(fpr, tpr, gaya[skala], lw=1.6, color=WARNA_SKENARIO[skenario],
                    label=f"{skala} (AUC = {angka(roc_auc_score(y, peluang), 3)})")
        ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls="-.", label="Tebakan acak (AUC = 0,5)")
        ax.set_title(LABEL_SKENARIO[skenario], fontsize=9)
        ax.set_xlabel("False positive rate (1 − spesifisitas)")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(loc="lower right", fontsize=7.5, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("True positive rate (recall)")
    fig.tight_layout()
    simpan(fig, "gambar9_kurva_roc.png")


def grid_search(tabel: pd.DataFrame, judul: str, nama_file: str) -> None:
    """Heatmap F1 validasi silang: learning rate x max depth, satu panel per n_estimators."""
    daftar_n = sorted(tabel["n_estimators"].unique())
    fig, axes = plt.subplots(1, len(daftar_n), figsize=(3.3 * len(daftar_n), 3.4), sharey=True)
    terbaik = tabel.loc[tabel["peringkat"].idxmin()]
    vmin, vmax = tabel["f1_cv_rata2"].min(), tabel["f1_cv_rata2"].max()
    for ax, n in zip(axes, daftar_n):
        matriks = tabel[tabel["n_estimators"] == n].pivot(index="learning_rate", columns="max_depth",
                                                           values="f1_cv_rata2")
        gambar = ax.imshow(matriks.values, cmap="YlGnBu", vmin=vmin, vmax=vmax, aspect="auto")
        for i, lr in enumerate(matriks.index):
            for j, kedalaman in enumerate(matriks.columns):
                tebal = (lr, kedalaman, n) == (terbaik.learning_rate, terbaik.max_depth, terbaik.n_estimators)
                ax.text(j, i, angka(matriks.values[i, j], 3), ha="center", va="center", fontsize=8,
                        fontweight="bold" if tebal else "normal",
                        bbox={"fc": "none", "ec": "red", "lw": 1.5} if tebal else None)
        ax.set_xticks(range(len(matriks.columns)), matriks.columns)
        ax.set_yticks(range(len(matriks.index)), [angka(v, 2) for v in matriks.index])
        ax.set_xlabel("max depth")
        ax.set_title(f"n estimators = {n}", fontsize=9)
    axes[0].set_ylabel("learning rate")
    fig.suptitle(judul, fontsize=10, y=1.03)
    batang_warna = fig.colorbar(gambar, ax=axes, fraction=0.025, pad=0.02, label="F1 5-fold CV (data latih)")
    batang_warna.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: angka(v, 2)))
    simpan(fig, nama_file)


def uji_permutasi(ringkasan: dict, skor_acak) -> None:
    """Sebaran ROC-AUC model berlabel acak dibanding ROC-AUC model asli."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.hist(skor_acak, bins=30, color="#bfbfbf", ec="white", label=f"{len(skor_acak)} model berlabel acak")
    ax.axvline(ringkasan["roc_auc_asli"], color=WARNA_SKENARIO["B"], lw=2,
               label=f"Model asli (ROC-AUC = {angka(ringkasan['roc_auc_asli'], 3)})")
    ax.axvline(0.5, color="grey", ls="--", lw=1, label="Tebakan acak (0,5)")
    ax.set_xlabel("ROC-AUC 5-fold stratified CV (skenario B)")
    ax.set_ylabel("Jumlah model")
    ax.set_title(f"Uji permutasi: p = {angka(ringkasan['p_value'], 3)}", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: angka(v, 2)))
    simpan(fig, "gambar14_uji_permutasi.png")


def validasi_per_zona(hasil: pd.DataFrame) -> None:
    """ROC-AUC dan MCC saat model diuji pada zona yang tidak ikut dilatih."""
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.4))
    label = [f"{r.zona_uji}\n(n uji = {r.n_uji})" for r in hasil.itertuples()]
    for ax, (kunci, judul, acuan) in zip(axes, [("roc_auc", "ROC-AUC", 0.5), ("mcc", "MCC", 0.0)]):
        batang = ax.bar(label, hasil[kunci], color=WARNA_SKENARIO["B"], width=0.55)
        ax.bar_label(batang, labels=[angka(v, 3) for v in hasil[kunci]], padding=2, fontsize=8)
        ax.axhline(acuan, color="grey", ls="--", lw=1)
        ax.set_title(f"{judul} (garis putus = tebakan acak)", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: angka(v, 2)))
    axes[0].set_ylim(0, 1)
    fig.tight_layout()
    simpan(fig, "gambar15_validasi_per_zona.png")


def shap_beeswarm(penjelasan: shap.Explanation, nama_file: str) -> None:
    """Ringkasan SHAP: 10 fitur teratas, warna = nilai fitur."""
    plt.figure()
    shap.summary_plot(penjelasan.values, pd.DataFrame(penjelasan.data, columns=penjelasan.feature_names),
                      max_display=10, show=False, plot_size=(7.0, 4.6), color_bar_label="Nilai fitur")
    fig = plt.gcf()
    _indonesiakan_colorbar(fig)
    fig.axes[0].set_xlabel("Nilai SHAP (dampak terhadap keluaran model, log-odds)")
    _desimal_koma(fig)
    simpan(fig, nama_file)


def shap_waterfall(penjelasan_satu: shap.Explanation):
    """Grafik alasan prediksi untuk SATU tambak. Return figure (dipakai di aplikasi web)."""
    plt.figure()
    shap.plots.waterfall(penjelasan_satu, max_display=10, show=False)
    fig = plt.gcf()
    fig.set_size_inches(7.0, 4.6)
    _desimal_koma(fig)
    return fig


def _indonesiakan_colorbar(fig) -> None:
    for ax in fig.axes:
        if ax.get_ylabel() == "Nilai fitur":
            ax.set_yticks(ax.get_yticks(), ["Rendah", "Tinggi"])


def _koma(teks: str) -> str:
    koma = r"\1{,}\2" if "$" in teks else r"\1,\2"  # di mathtext koma biasa diberi spasi
    return re.sub(r"(\d)\.(\d)", koma, teks).replace("other features", "fitur lainnya")


def _desimal_koma(fig) -> None:
    """Gambar bawaan SHAP memakai titik desimal dan teks Inggris; ubah ke koma dan bahasa Indonesia."""
    fig.canvas.draw()  # label sumbu baru terisi setelah digambar
    for ax in fig.axes:
        batas_x, batas_y = ax.get_xlim(), ax.get_ylim()
        ax.set_xticks(ax.get_xticks(), [_koma(t.get_text()) for t in ax.get_xticklabels()])
        ax.set_yticks(ax.get_yticks(), [_koma(t.get_text()) for t in ax.get_yticklabels()])
        ax.set_xlim(batas_x)
        ax.set_ylim(batas_y)
    for objek in fig.findobj(matplotlib.text.Text):
        objek.set_text(_koma(objek.get_text()))


def kalibrasi(kuintil: pd.DataFrame) -> None:
    """Diagram keandalan: peluang rata-rata model vs proporsi terinfeksi sebenarnya (peluang out-of-fold)."""
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="Kalibrasi sempurna")
    ax.plot(kuintil["rata2_peluang_model"], kuintil["proporsi_terinfeksi_sebenarnya"], "o-",
            color=WARNA_SKENARIO["B"], label="XGBoost skenario B (5 kuintil)")
    for r in kuintil.itertuples():
        ax.annotate(f"n = {r.n}", (r.rata2_peluang_model, r.proporsi_terinfeksi_sebenarnya),
                    textcoords="offset points", xytext=(6, -10), fontsize=7)
    ax.set_xlabel("Peluang rata-rata menurut model")
    ax.set_ylabel("Proporsi tambak terinfeksi sebenarnya")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    for sumbu in (ax.xaxis, ax.yaxis):
        sumbu.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: angka(v, 1)))
    simpan(fig, "gambar18_kalibrasi.png")
