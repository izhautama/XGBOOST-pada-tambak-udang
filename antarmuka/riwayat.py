"""Riwayat prediksi disimpan di SQLite (file hasil/riwayat_prediksi.db)."""

import json
import sqlite3
from datetime import datetime

import pandas as pd

import config

SKEMA = """
CREATE TABLE IF NOT EXISTS prediksi (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    waktu       TEXT NOT NULL,
    nama_tambak TEXT,
    alamat      TEXT,
    latitude    REAL NOT NULL,
    longitude   REAL NOT NULL,
    zona        TEXT,
    peluang     REAL NOT NULL,
    kategori    TEXT NOT NULL,
    faktor      TEXT,
    input_json  TEXT NOT NULL
)"""


def _koneksi() -> sqlite3.Connection:
    config.FILE_RIWAYAT.parent.mkdir(parents=True, exist_ok=True)
    koneksi = sqlite3.connect(config.FILE_RIWAYAT)
    koneksi.execute(SKEMA)
    return koneksi


def simpan(nama_tambak: str, alamat: str, lat: float, lon: float, zona: str,
           peluang: float, kategori: str, faktor: str, isian: dict) -> None:
    with _koneksi() as koneksi:  # query berparameter (?) mencegah SQL injection
        koneksi.execute(
            "INSERT INTO prediksi (waktu, nama_tambak, alamat, latitude, longitude, zona, peluang, kategori, "
            "faktor, input_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (datetime.now().isoformat(sep=" ", timespec="seconds"), nama_tambak or None, alamat or None,
             lat, lon, zona, peluang, kategori, faktor, json.dumps(isian, ensure_ascii=False, default=str)),
        )


def semua() -> pd.DataFrame:
    with _koneksi() as koneksi:
        return pd.read_sql_query("SELECT * FROM prediksi ORDER BY id DESC", koneksi)


def hapus(id_prediksi: int) -> None:
    with _koneksi() as koneksi:
        koneksi.execute("DELETE FROM prediksi WHERE id = ?", (id_prediksi,))
