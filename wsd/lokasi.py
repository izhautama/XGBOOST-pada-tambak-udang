"""Menentukan zona tambak dari koordinat (GIS).

Model memakai zona Khulna/Bagerhat/Satkhira. Pengguna tidak perlu memilih zona:
zona diambil dari tambak penelitian terdekat. Jika tambak terdekat lebih jauh dari
RADIUS_ZONA_KM, tambak dianggap di luar wilayah data latih ("Lainnya").
"""

import numpy as np
import pandas as pd

import config

ZONA_LUAR = "Lainnya"


def jarak_km(lat1, lon1, lat2, lon2):
    """Jarak garis lurus di permukaan bumi (rumus haversine), dalam km."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def zona_dari_koordinat(lat: float, lon: float, mentah: pd.DataFrame) -> tuple[str, float]:
    """Return (nama zona, jarak ke tambak penelitian terdekat dalam km)."""
    jarak = jarak_km(lat, lon, mentah[config.KOLOM_LINTANG], mentah[config.KOLOM_BUJUR])
    terdekat = jarak.idxmin()
    if jarak[terdekat] <= config.RADIUS_ZONA_KM:
        return mentah.at[terdekat, config.KOLOM_ZONA], float(jarak[terdekat])
    return ZONA_LUAR, float(jarak[terdekat])
