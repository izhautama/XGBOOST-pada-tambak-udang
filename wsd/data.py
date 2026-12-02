"""Memuat dataset, mengubah kolom teks menjadi angka, dan memeriksa data lapangan."""

from functools import lru_cache

import pandas as pd

import config
from wsd import kamus


def muat_dataset() -> pd.DataFrame:
    """Baca dataset Hasan & Haque (2020): 233 tambak x 48 kolom."""
    return pd.read_excel(config.FILE_DATASET, sheet_name=config.SHEET_DATASET)


def ubah_ke_fitur(df: pd.DataFrame) -> pd.DataFrame:
    """Ubah data mentah menjadi tabel fitur angka untuk model.

    - Kolom bukan fitur (ID, koordinat, target) dibuang.
    - Pendidikan diubah ke angka urut 0-7.
    - Zona diubah menjadi 3 kolom 0/1 (one-hot). Zona di luar daftar -> semua 0.
    """
    buang = config.KOLOM_BUKAN_FITUR + [config.KOLOM_ID_LAPANGAN]
    fitur = df.drop(columns=[k for k in buang if k in df.columns])

    kode_pendidikan = {nama: i for i, nama in enumerate(config.URUTAN_PENDIDIKAN)}
    fitur[config.KOLOM_PENDIDIKAN] = fitur[config.KOLOM_PENDIDIKAN].map(kode_pendidikan)

    zona = fitur.pop(config.KOLOM_ZONA)
    for nama in config.DAFTAR_ZONA:
        fitur[f"Zone_{nama}"] = (zona == nama).fillna(False).astype(int)
    return fitur


def fitur_skenario(fitur: pd.DataFrame, skenario: str) -> pd.DataFrame:
    """Skenario A = semua fitur (46). Skenario B = tanpa CurrentPrevalance (45)."""
    if skenario == "A":
        return fitur
    return fitur.drop(columns=[config.KOLOM_BOCOR])


def kolom_input_wajib(df_mentah: pd.DataFrame) -> list[str]:
    """Kolom yang wajib ada pada data lapangan (urutan sesuai dataset)."""
    tidak_perlu = set(config.KOLOM_BUKAN_FITUR) | {config.KOLOM_BOCOR}
    return [k for k in df_mentah.columns if k not in tidak_perlu]


def baca_file_lapangan(path_or_buffer, nama_file: str) -> pd.DataFrame:
    """Baca CSV atau Excel data lapangan."""
    if nama_file.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path_or_buffer)
    return pd.read_csv(path_or_buffer)


def periksa_data_lapangan(df: pd.DataFrame, metadata: dict) -> tuple[pd.DataFrame, list[str]]:
    """Periksa data lapangan sebelum diprediksi.

    Kesalahan fatal (kolom hilang, teks tidak dikenal, isian bukan angka) -> ValueError.
    Hal yang masih bisa diproses (nilai kosong, zona baru, nilai di luar rentang
    data latih) -> dicatat sebagai peringatan per baris.

    Return: (data yang sudah dirapikan, daftar peringatan per baris)
    """
    df = df.copy().reset_index(drop=True)
    df.columns = [str(k).strip() for k in df.columns]

    wajib = metadata["kolom_input"]
    hilang = [k for k in wajib if k not in df.columns]
    if hilang:
        raise ValueError("Kolom wajib tidak ditemukan: " + ", ".join(hilang))

    salah = []
    pendidikan = df[config.KOLOM_PENDIDIKAN].astype("string").str.strip()
    asing = pendidikan.notna() & ~pendidikan.isin(config.URUTAN_PENDIDIKAN)
    if asing.any():
        salah.append(
            f"{config.KOLOM_PENDIDIKAN} tidak dikenal di baris {_baris(asing)}; "
            f"pilihan: {', '.join(config.URUTAN_PENDIDIKAN)}"
        )
    df[config.KOLOM_PENDIDIKAN] = pendidikan
    df[config.KOLOM_ZONA] = df[config.KOLOM_ZONA].astype("string").str.strip()

    kolom_angka = [k for k in wajib if k not in (config.KOLOM_PENDIDIKAN, config.KOLOM_ZONA)]
    for kolom in kolom_angka:
        angka = pd.to_numeric(df[kolom], errors="coerce")
        bukan_angka = angka.isna() & df[kolom].notna()
        if bukan_angka.any():
            salah.append(f"{kolom} berisi bukan angka di baris {_baris(bukan_angka)}")
        df[kolom] = angka
    if salah:
        raise ValueError("\n".join(salah))

    # Isian berkode (pilihan, ya/tidak, pendidikan) yang dikosongkan dianggap "tidak tahu". Kodenya nominal, jadi
    # rata-rata (mis. 2,7) tidak bermakna; dipakai nilai paling umum pada data latih.
    kode = [k for k in wajib if k in kamus.KAMUS and kamus.KAMUS[k]["tipe"] in ("pilihan", "yatidak")]
    modus = _modus_dataset(tuple(kode))
    tidak_tahu = {}
    for kolom in kode:
        kosong_kode = df[kolom].isna()
        tidak_tahu[kolom] = kosong_kode
        df.loc[kosong_kode, kolom] = modus[kolom]

    zona_dikenal = df[config.KOLOM_ZONA].isin(config.DAFTAR_ZONA)
    peringatan = []
    for i, baris in df.iterrows():
        catatan = []
        if not zona_dikenal[i]:
            catatan.append("zona kosong/di luar data latih: peluang dihitung sebagai rata-rata tiga zona "
                           "penelitian (hasil kurang dapat diandalkan)")
        belum = [kamus.KAMUS[k]["label"] for k in kode if tidak_tahu[k][i]]
        if belum:
            catatan.append("tidak diketahui, diisi nilai paling umum data latih: " + ", ".join(belum))
            if len(belum) >= 5:
                catatan.append(f"{len(belum)} isian tidak diketahui, hasil kurang dapat diandalkan")
        kosong = [k for k in kolom_angka if k not in kode and pd.isna(baris[k])]
        if kosong:
            catatan.append("kosong diisi rata-rata data latih: " + ", ".join(kosong))
        luar = [
            k for k in kolom_angka
            if pd.notna(baris[k])
            and not metadata["rentang"][k][0] <= baris[k] <= metadata["rentang"][k][1]
        ]
        if luar:
            catatan.append("di luar rentang data latih: " + ", ".join(luar))
        peringatan.append("; ".join(catatan))
    return df, peringatan


def _baris(mask: pd.Series) -> str:
    """Nomor baris (mulai 1, seperti di Excel tanpa header) untuk pesan kesalahan."""
    return ", ".join(str(i + 1) for i in mask[mask].index)


@lru_cache(maxsize=1)
def _modus_dataset(kolom: tuple) -> dict:
    """Nilai paling umum tiap kolom berkode pada dataset latih (untuk isian 'tidak tahu')."""
    mentah = muat_dataset()
    return {k: mentah[k].mode()[0] for k in kolom}
