"""Uji tambahan (di luar 21 kasus uji_black_box.py): isian 'Tidak tahu' dan 'Catatan lain'.

Jalankan dari folder ini:  python uji_isian_tidak_tahu.py
"""

import logging
import tempfile
import warnings
from pathlib import Path

import joblib
import json
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

import config
from wsd import data, kamus
from wsd.prediksi import prediksi_lapangan

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
config.FILE_RIWAYAT = Path(tempfile.mkdtemp(prefix="uji_tt_")) / "riwayat_uji.db"

hasil = []


def catat(kasus: str, lolos: bool, aktual: str) -> None:
    hasil.append(bool(lolos))
    print(f"[{'OK ' if lolos else 'GAGAL'}] {kasus}: {aktual}")


pipeline = joblib.load(config.FILE_MODEL)
metadata = json.loads(config.FILE_METADATA.read_text(encoding="utf-8"))
mentah = data.muat_dataset()
contoh = pd.read_csv(config.ROOT / "data" / "contoh_data_lapangan.csv")
baris = contoh.iloc[[0]].copy()

# ---- 1. lapisan data: kosong pada isian berkode diisi nilai paling umum, bukan rata-rata
kode_uji = ["FeedType", "SoilType", "Aerator", "FarmerEduaction"]
kosong = baris.copy()
for k in kode_uji:
    kosong[k] = np.nan
terisi = baris.copy()
for k in kode_uji:
    terisi[k] = mentah[k].mode()[0]
hk, pk = prediksi_lapangan(pipeline, metadata, kosong)
ht, _ = prediksi_lapangan(pipeline, metadata, terisi)
catat("Kosong pada isian berkode diisi modus",
      float(hk["Peluang_Terinfeksi"].iloc[0]) == float(ht["Peluang_Terinfeksi"].iloc[0]),
      f"peluang kosong {hk['Peluang_Terinfeksi'].iloc[0]} = peluang diisi modus {ht['Peluang_Terinfeksi'].iloc[0]}")
catat("Peringatan menyebut isian yang tidak diketahui", "tidak diketahui" in hk["Peringatan"].iloc[0],
      hk["Peringatan"].iloc[0][:110])

banyak = baris.copy()
for k in ["FeedType", "SoilType", "Aerator", "Reservoir", "FertilizerUse", "CultureMethod"]:
    banyak[k] = np.nan
hb, _ = prediksi_lapangan(pipeline, metadata, banyak)
catat("Lima isian atau lebih tidak diketahui memicu peringatan keandalan",
      "kurang dapat diandalkan" in hb["Peringatan"].iloc[0], hb["Peringatan"].iloc[0][-70:])

catat("Isian berkode tidak diisi rata-rata (nilai tetap salah satu kode sah)",
      all(float(x).is_integer() for x in data.periksa_data_lapangan(kosong, metadata)[0][["FeedType", "SoilType", "Aerator"]].iloc[0]),
      "FeedType, SoilType, Aerator bernilai bilangan bulat")

# ---- 2. antarmuka: pilihan 'Tidak tahu' dan catatan bebas
at = AppTest.from_file(str(config.ROOT / "pages/1_Prediksi_Satu_Tambak.py"), default_timeout=180).run()
next(b for b in at.button if "Coba lokasi tambak penelitian" in b.label).click()
at.run()
pakan = next(s for s in at.selectbox if s.label == kamus.KAMUS["FeedType"]["label"])
air = next(s for s in at.selectbox if s.label == kamus.KAMUS["WaterExchangeFrequency"]["label"])
pakan.set_value("__tidak_tahu__")
air.set_value("__tidak_tahu__")
next(t for t in at.text_area if t.key == "catatan_Pengelolaan air").set_value("Air diganti mengikuti pasang surut, tidak teratur.")
next(b for b in at.button if "Prediksi risiko" in b.label).click()
at.run()
peringatan = " ".join(str(w.value) for w in at.warning)
catat("Formulir: pilihan Tidak tahu diterima tanpa galat", len(at.exception) == 0 and "hasil" in at.session_state,
      f"peluang {at.session_state['hasil']['baris']['Peluang_Terinfeksi']}" if "hasil" in at.session_state else "tidak ada hasil")
catat("Formulir: peringatan menyebut isian yang tidak diketahui",
      "Jenis pakan" in peringatan and "Seberapa sering air diganti" in peringatan, peringatan[:110])
catatan_tampil = " ".join(str(i.value) for i in at.info)
catat("Formulir: catatan bebas tampil dan tersimpan di hasil, tidak memengaruhi angka",
      "pasang surut" in catatan_tampil and at.session_state["hasil"]["isian"]["_catatan"],
      at.session_state["hasil"]["isian"]["_catatan"].get("Pengelolaan air", "-"))

print(f"\n{sum(hasil)}/{len(hasil)} kasus tambahan berhasil.")
raise SystemExit(0 if all(hasil) else 1)
