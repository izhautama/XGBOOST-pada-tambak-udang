"""Peta sebaran tambak (GIS) dengan Folium.

Latitude dan Longitude hanya dipakai di sini untuk visualisasi,
tidak dipakai sebagai fitur model.
"""

import folium
import pandas as pd

import config

WARNA = {"Terinfeksi": "red", "Tidak terinfeksi": "green"}


def buat_peta(df: pd.DataFrame, kolom_status: str, kolom_popup: list[str]) -> folium.Map:
    """Satu titik per tambak; warna merah = terinfeksi, hijau = tidak terinfeksi.

    df wajib punya kolom Latitude, Longitude, dan kolom_status berisi
    'Terinfeksi' / 'Tidak terinfeksi'. Baris tanpa koordinat dilewati.
    """
    titik = df.dropna(subset=[config.KOLOM_LINTANG, config.KOLOM_BUJUR])
    pusat = [titik[config.KOLOM_LINTANG].mean(), titik[config.KOLOM_BUJUR].mean()]
    peta = folium.Map(location=pusat, zoom_start=9, tiles="OpenStreetMap")

    for _, baris in titik.iterrows():
        isi = "<br>".join(f"<b>{k}</b>: {baris[k]}" for k in kolom_popup if k in baris)
        folium.CircleMarker(
            location=[baris[config.KOLOM_LINTANG], baris[config.KOLOM_BUJUR]],
            radius=6,
            color=WARNA[baris[kolom_status]],
            fill=True,
            fill_opacity=0.8,
            popup=folium.Popup(isi, max_width=300),
        ).add_to(peta)

    legenda = (
        '<div style="position:fixed;bottom:25px;left:25px;z-index:9999;background:white;'
        'padding:8px 12px;border:1px solid #999;border-radius:4px;font-size:13px">'
        '<span style="color:red">&#9679;</span> Terinfeksi<br>'
        '<span style="color:green">&#9679;</span> Tidak terinfeksi</div>'
    )
    peta.get_root().html.add_child(folium.Element(legenda))
    return peta


def peta_data_penelitian(mentah: pd.DataFrame) -> folium.Map:
    """Peta 233 tambak penelitian berdasarkan status WSD sebenarnya (hasil PCR)."""
    df = mentah.copy()
    df["Status"] = df[config.KOLOM_TARGET].map({1: "Terinfeksi", 0: "Tidak terinfeksi"})
    return buat_peta(df, "Status", [config.KOLOM_ID, config.KOLOM_ZONA, "Status",
                                    "WaterExchangeFrequency", "PreviousPrevalence(%)"])
