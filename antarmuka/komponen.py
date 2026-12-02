"""Komponen yang dipakai bersama oleh halaman-halaman aplikasi."""

import folium
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from wsd import data, kamus, model

WARNA_RISIKO = {"Rendah": "#2ca02c", "Sedang": "#ff9f1c", "Tinggi": "#d62728"}
PUSAT_INDONESIA = (-2.5, 118.0)


@st.cache_resource
def ambil_model():
    """(pipeline, metadata) dari folder model/. Error jika belum dilatih."""
    return model.muat_model()


@st.cache_data
def ambil_dataset() -> pd.DataFrame:
    return data.muat_dataset()


@st.cache_data
def nilai_awal() -> dict:
    """Isian awal formulir: median untuk angka (dalam satuan formulir), pilihan terbanyak untuk pilihan."""
    mentah = ambil_dataset()
    awal = {}
    for kolom, info in kamus.KAMUS.items():
        if info["tipe"] == "angka":
            awal[kolom] = round(float(mentah[kolom].median()) / info.get("konversi", 1), 2)
        else:
            awal[kolom] = mentah[kolom].mode()[0]
    return awal


def butuh_model():
    """Ambil model; jika belum ada tampilkan petunjuk dan hentikan halaman."""
    try:
        return ambil_model()
    except FileNotFoundError as galat:
        st.error(str(galat))
        st.stop()


def gauge(peluang: float, kategori: str) -> go.Figure:
    """Jarum peluang terinfeksi 0-100% dengan pita Rendah/Sedang/Tinggi."""
    sedang, tinggi = config.BATAS_RISIKO_SEDANG * 100, config.BATAS_RISIKO_TINGGI * 100
    gambar = go.Figure(go.Indicator(
        mode="gauge+number", value=peluang * 100, number={"suffix": "%"},
        title={"text": f"Risiko <b>{kategori}</b>"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": WARNA_RISIKO[kategori]},
               "steps": [{"range": [0, sedang], "color": "#e8f5e9"},
                         {"range": [sedang, tinggi], "color": "#fff3e0"},
                         {"range": [tinggi, 100], "color": "#ffebee"}]},
    ))
    gambar.update_layout(height=280, margin=dict(t=60, b=10, l=30, r=30), separators=",.")
    return gambar


def grafik_faktor(tabel: pd.DataFrame) -> go.Figure:
    """Batang SHAP: merah menaikkan risiko, hijau menurunkan."""
    urut = tabel.iloc[::-1]
    gambar = go.Figure(go.Bar(
        x=urut["shap"], y=[f"{f} = {n}" for f, n in zip(urut["faktor"], urut["nilai"])], orientation="h",
        marker_color=["#d62728" if s > 0 else "#2ca02c" for s in urut["shap"]],
    ))
    gambar.update_layout(title="Faktor paling berpengaruh (SHAP)", height=320,
                         xaxis_title="← menurunkan risiko | menaikkan risiko →",
                         margin=dict(t=50, b=40, l=10, r=10), separators=",.")
    return gambar


def peta_dasar(pusat, zoom: int) -> folium.Map:
    peta = folium.Map(location=pusat, zoom_start=zoom, tiles="OpenStreetMap", control_scale=True)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery", name="Citra satelit").add_to(peta)
    folium.LayerControl().add_to(peta)
    return peta


def peta_pilih_lokasi(lat, lon) -> folium.Map:
    """Peta untuk memilih lokasi tambak dengan klik."""
    if lat is None:
        return peta_dasar(PUSAT_INDONESIA, 5)
    peta = peta_dasar((lat, lon), 13)
    folium.Marker((lat, lon), tooltip="Lokasi tambak", icon=folium.Icon(color="blue", icon="home")).add_to(peta)
    return peta


def peta_riwayat(riwayat: pd.DataFrame) -> folium.Map:
    """Titik hasil prediksi yang disimpan, warna sesuai kategori risiko."""
    pusat = (riwayat["latitude"].mean(), riwayat["longitude"].mean())
    peta = peta_dasar(pusat, 7)
    warna = {"Rendah": "green", "Sedang": "orange", "Tinggi": "red"}
    for _, baris in riwayat.iterrows():
        isi = (f"<b>{baris['nama_tambak'] or 'Tambak tanpa nama'}</b><br>{baris['alamat'] or ''}<br>"
               f"Peluang terinfeksi: {baris['peluang']:.0%}<br>Risiko: {baris['kategori']}<br>{baris['waktu']}")
        folium.Marker((baris["latitude"], baris["longitude"]), tooltip=f"Risiko {baris['kategori']}",
                      icon=folium.Icon(color=warna[baris["kategori"]], icon="info-sign"),
                      popup=folium.Popup(isi, max_width=260)).add_to(peta)
    if len(riwayat) > 1:  # titik bisa berjauhan (mis. Bangladesh dan Indonesia): tampilkan semuanya
        peta.fit_bounds([[riwayat["latitude"].min(), riwayat["longitude"].min()],
                         [riwayat["latitude"].max(), riwayat["longitude"].max()]], padding=(30, 30))
    return peta


def catatan_kalibrasi() -> str:
    """Tingkat infeksi sebenarnya per pita risiko pada validasi (nested CV), agar pengguna tahu arti 'Rendah/Sedang/Tinggi'."""
    file = config.FOLDER_TABEL / "sensitivitas_kalibrasi.csv"
    if not file.exists():
        return ""
    tabel = pd.read_csv(file).set_index("kelompok")
    bagian = []
    for nama in ("Rendah", "Sedang", "Tinggi"):
        baris = tabel.loc[f"Risiko {nama}"]
        bagian.append(f"{nama} ≈ {100 * baris['proporsi_terinfeksi_sebenarnya']:.0f}%".replace(".", ","))
    return ("Pada validasi silang, tingkat infeksi sebenarnya: " + "; ".join(bagian) +
            " (rata-rata seluruh data 62%).")
