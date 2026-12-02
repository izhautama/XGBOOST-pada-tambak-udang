"""Kamus variabel: label bahasa Indonesia, pilihan, satuan, dan saran tindakan.

Kode pilihan mengikuti sheet `DataCoding` pada dataset asli (Hasan & Haque, 2020).
Satu-satunya tempat untuk mengubah teks yang dilihat pengguna.

Tipe:
- "angka"   : isian angka. `konversi` = pengali dari satuan formulir ke satuan dataset
              (contoh: kedalaman diisi meter, dataset memakai kaki -> x 3,28084).
- "pilihan" : daftar pilihan {kode di dataset: teks untuk pengguna}.
- "yatidak" : pilihan Ya (1) / Tidak (0).
"""

import math

YA_TIDAK = {1: "Ya", 0: "Tidak"}

KAMUS = {
    # ---------------------------------------------------------------- Profil petambak
    "FarmerAge": dict(kelompok="Profil petambak", label="Usia petambak", tipe="angka", satuan="tahun"),
    "FarmerEduaction": dict(kelompok="Profil petambak", label="Pendidikan terakhir petambak", tipe="pilihan", opsi={
        "No": "Tidak sekolah", "Primary": "SD", "Junior Secondary": "SMP", "Secondary": "SMA kelas 10",
        "Higher Secondary": "SMA/SMK lulus", "Diploma": "Diploma", "Bachelor's": "Sarjana (S1)",
        "Master's": "Magister (S2)"}),
    "InvolveWithShrimpFarming": dict(kelompok="Profil petambak", label="Lama pengalaman budi daya udang",
                                     tipe="angka", satuan="tahun"),

    # ---------------------------------------------------------------- Karakteristik tambak
    "PriorLandUse": dict(kelompok="Karakteristik tambak", label="Penggunaan lahan sebelum jadi tambak", tipe="pilihan",
                         opsi={3: "Sawah / lahan pertanian", 1: "Lahan basah / lainnya"}),
    "Area_ha": dict(kelompok="Karakteristik tambak", label="Luas kolam produksi", tipe="angka", satuan="ha",
                    bantuan="1 ha = 10.000 m²"),
    "SoilType": dict(kelompok="Karakteristik tambak", label="Jenis tanah dominan", tipe="pilihan",
                     opsi={1: "Liat (lengket)", 2: "Lempung", 3: "Berpasir"}),
    "CanalDepth_ft": dict(kelompok="Karakteristik tambak", label="Kedalaman saluran/kanal", tipe="angka",
                          satuan="meter", konversi=3.28084),
    "GherDepth_ft": dict(kelompok="Karakteristik tambak", label="Kedalaman air tambak", tipe="angka",
                         satuan="meter", konversi=3.28084),
    "CulturePractice": dict(kelompok="Karakteristik tambak", label="Sistem budi daya", tipe="pilihan",
                            opsi={2: "Ekstensif / tradisional", 1: "Semi-intensif"}),

    # ---------------------------------------------------------------- Pengelolaan tambak
    "Operator": dict(kelompok="Pengelolaan tambak", label="Tambak dikelola langsung oleh pemilik?", tipe="yatidak",
                     saran="Pastikan penggarap/penyewa menerapkan prosedur biosekuriti yang sama dengan pemilik."),
    "FertilizerUse": dict(kelompok="Pengelolaan tambak", label="Penggunaan pupuk", tipe="pilihan", opsi={
        4: "Tidak memakai pupuk", 3: "Anorganik (kimia)", 2: "Organik", 1: "Campuran organik & anorganik"},
        saran="Gunakan satu jenis pupuk dengan dosis anjuran; hindari pupuk campuran tanpa takaran."),
    "ChemicalUsePondPreparation": dict(kelompok="Pengelolaan tambak", label="Bahan untuk persiapan kolam",
                                       tipe="pilihan", opsi={1: "Bahan terapeutik (kapur, probiotik)", 3: "Bahan kimia"},
                                       saran="Gunakan bahan persiapan kolam sesuai dosis anjuran."),
    "ChemicalUseWaterTreatment": dict(kelompok="Pengelolaan tambak", label="Bahan untuk perlakuan air",
                                      tipe="pilihan", opsi={1: "Bahan terapeutik (kapur, probiotik)", 3: "Bahan kimia"},
                                      saran="Gunakan bahan perlakuan air sesuai dosis anjuran."),
    "Aerator": dict(kelompok="Pengelolaan tambak", label="Memakai kincir/aerator?", tipe="yatidak",
                    saran="Gunakan aerator untuk menjaga oksigen terlarut."),
    "GherDryAfterHarvest": dict(kelompok="Pengelolaan tambak", label="Dasar tambak dikeringkan setelah panen?",
                                tipe="yatidak", saran="Keringkan dasar tambak setelah panen hingga retak."),
    "SludgeRemovalMethods": dict(kelompok="Pengelolaan tambak", label="Cara membuang lumpur", tipe="pilihan", opsi={
        1: "Dibilas, lumpur dibuang ke luar tambak", 2: "Dibilas, lumpur di dalam & luar tambak",
        3: "Dibilas, lumpur ditimbun di area tambak", 5: "Lumpur tidak dibuang"},
        saran="Buang lumpur ke luar area tambak, jangan ditimbun di pematang."),
    "SludgeRemovalInterval": dict(kelompok="Pengelolaan tambak", label="Seberapa sering lumpur dibuang",
                                  tipe="pilihan", opsi={2: "Setiap 1 tahun", 3: "Setiap 2 tahun atau lebih",
                                                        1: "Tidak pernah"},
                                  saran="Lakukan pembuangan lumpur setiap siklus atau setiap tahun."),
    "MaintainAndRepairDikes": dict(kelompok="Pengelolaan tambak", label="Cara memperbaiki pematang", tipe="pilihan",
                                   opsi={1: "Tanah dari lahan bera", 2: "Tanah dasar kolam sendiri",
                                         4: "Tidak diperbaiki / tanah dari tambak lain"},
                                   saran="Perbaiki pematang dengan tanah bersih, bukan tanah dari tambak lain."),
    "PeriodOfFallow": dict(kelompok="Pengelolaan tambak", label="Lama istirahat (bera) kolam antar-siklus",
                           tipe="angka", satuan="hari",
                           saran="Perpanjang masa istirahat kolam untuk memutus siklus penyakit."),

    # ---------------------------------------------------------------- Pengelolaan air
    "WaterSource_DirectNatural": dict(kelompok="Pengelolaan air", label="Sumber air alami langsung", tipe="pilihan",
                                      opsi={0: "Tidak memakai sumber alami langsung",
                                            1: "Langsung dari laut/sungai (pasang surut)", 2: "Sumur bor",
                                            3: "Air hujan"},
                                      saran="Endapkan dan desinfeksi air dari sumber alami sebelum dipakai."),
    "WaterSource_IndirectNatural": dict(kelompok="Pengelolaan air", label="Sumber air tidak langsung", tipe="pilihan",
                                        opsi={0: "Tidak memakai sumber tidak langsung", 1: "Air yang sudah diolah",
                                              2: "Saluran dari laut/sungai", 4: "Air melewati tambak lain"},
                                        saran="Hindari air yang melewati tambak lain; endapkan di kolam tandon."),
    "WaterComingViaOtherFarms": dict(kelompok="Pengelolaan air", label="Air masuk melewati tambak lain?",
                                     tipe="yatidak", saran="Putus aliran air dari tambak lain; buat saluran masuk sendiri."),
    "Reservoir": dict(kelompok="Pengelolaan air", label="Punya kolam tandon (reservoir)?", tipe="yatidak",
                      saran="Sediakan kolam tandon untuk pengendapan dan sterilisasi air."),
    "WaterExchangeFrequency": dict(kelompok="Pengelolaan air", label="Seberapa sering air diganti", tipe="pilihan",
                                   opsi={1: "Tidak pernah", 2: "Lebih dari 42 hari sekali", 3: "29–42 hari sekali",
                                         4: "7–28 hari sekali"},
                                   saran="Kurangi pergantian air dari luar; gunakan air yang sudah diendapkan di tandon."),
    "InletOutlet": dict(kelompok="Pengelolaan air", label="Saluran masuk dan keluar air sama?", tipe="yatidak",
                        saran="Pisahkan saluran masuk dan keluar agar air buangan tidak masuk kembali."),

    # ---------------------------------------------------------------- Budi daya & benur
    "CultureMethod": dict(kelompok="Budi daya & benur", label="Metode budi daya", tipe="pilihan",
                          opsi={4: "Monokultur (udang saja)", 3: "Polikultur udang + udang galah",
                                1: "Polikultur udang + ikan"},
                          saran="Evaluasi metode budi daya bersama penyuluh perikanan."),
    "SourceOfFingerling": dict(kelompok="Budi daya & benur", label="Asal benur", tipe="pilihan",
                               opsi={2: "Hatchery terdaftar", 3: "Campuran / hatchery tidak terdaftar", 1: "Alam (liar)"},
                               saran="Gunakan benur dari hatchery bersertifikat dengan hasil uji PCR bebas WSSV."),
    "StockingDensity_PL/40MeterSquare": dict(kelompok="Budi daya & benur", label="Padat tebar", tipe="angka",
                                             satuan="ekor per m²", konversi=40,
                                             saran="Sesuaikan padat tebar dengan daya dukung tambak."),
    "StockingAge_Days": dict(kelompok="Budi daya & benur", label="Umur benur saat ditebar", tipe="angka", satuan="hari",
                             saran="Tebar benur pada umur yang dianjurkan (PL ≥ 12) agar lebih tahan penyakit."),
    "PLQuality": dict(kelompok="Budi daya & benur", label="Kualitas benur", tipe="pilihan",
                      opsi={1: "Tinggi", 2: "Sedang", 3: "Rendah"},
                      saran="Seleksi benur (uji stres dan PCR) sebelum ditebar."),
    "CropRotation": dict(kelompok="Budi daya & benur", label="Melakukan rotasi komoditas (mis. udang-padi)?",
                         tipe="yatidak", saran="Evaluasi pola rotasi komoditas untuk memutus siklus penyakit."),

    # ---------------------------------------------------------------- Pakan
    "FeedType": dict(kelompok="Pakan", label="Jenis pakan", tipe="pilihan", opsi={
        2: "Pelet pabrik", 3: "Campuran pelet buatan sendiri & pabrik", 4: "Pelet buatan sendiri",
        5: "Pakan hidup", 1: "Tanpa pakan tambahan"},
        saran="Gunakan pakan pabrik berkualitas; hindari pakan hidup yang bisa membawa virus."),
    "FeedAdditives": dict(kelompok="Pakan", label="Memakai suplemen/aditif pakan?", tipe="yatidak",
                          saran="Pertimbangkan imunostimulan atau probiotik sebagai aditif pakan."),

    # ---------------------------------------------------------------- Biosekuriti
    "BirdScare": dict(kelompok="Biosekuriti", label="Ada jaring/pengusir burung?", tipe="yatidak",
                      saran="Pasang jaring atau pengusir burung (burung dapat membawa virus)."),
    "CrabFench": dict(kelompok="Biosekuriti", label="Ada pagar penghalang kepiting?", tipe="yatidak",
                      saran="Pasang pagar penghalang kepiting (kepiting pembawa WSSV)."),
    "FootBath": dict(kelompok="Biosekuriti", label="Ada bak celup kaki (desinfektan) di pintu masuk?", tipe="yatidak",
                     saran="Sediakan bak celup kaki berdesinfektan di pintu masuk."),
    "LimitedAccess": dict(kelompok="Biosekuriti", label="Akses orang ke tambak dibatasi?", tipe="yatidak",
                          saran="Batasi akses orang dan kendaraan ke area tambak."),
    "SameEquipmentForWholeCultureArea": dict(kelompok="Biosekuriti", label="Satu set peralatan dipakai untuk semua kolam?",
                                             tipe="yatidak",
                                             saran="Gunakan peralatan terpisah per kolam atau desinfeksi setiap pemakaian."),

    # ---------------------------------------------------------------- Kualitas air (boleh kosong)
    "Temperature": dict(kelompok="Kualitas air", label="Suhu air", tipe="angka", satuan="°C", opsional=True,
                        saran="Pantau suhu harian; suhu ekstrem menurunkan daya tahan udang."),
    "pH": dict(kelompok="Kualitas air", label="pH air", tipe="angka", satuan="", opsional=True,
               saran="Jaga pH stabil (sekitar 7,5–8,5) dengan pengapuran terukur."),
    "Salinity": dict(kelompok="Kualitas air", label="Salinitas (kadar garam)", tipe="angka", satuan="ppt", opsional=True,
                     saran="Pantau salinitas dan hindari perubahan mendadak saat pergantian air."),

    # ---------------------------------------------------------------- Riwayat penyakit
    "PreviousPrevalence(%)": dict(kelompok="Riwayat penyakit", label="Persentase udang terserang WSD pada siklus sebelumnya",
                                  tipe="angka", satuan="%", bantuan="Isi 0 jika siklus sebelumnya tidak terserang.",
                                  saran="Riwayat serangan tinggi: perketat seluruh protokol biosekuriti."),
}

# Faktor yang tidak bisa diubah petambak dalam waktu dekat -> tidak diberi saran.
TANPA_SARAN = {"FarmerAge", "FarmerEduaction", "InvolveWithShrimpFarming", "PriorLandUse", "Area_ha",
               "SoilType", "CanalDepth_ft", "GherDepth_ft", "CulturePractice"}


def opsi(kolom: str) -> dict:
    """Pilihan sebuah variabel ({kode: teks}); untuk ya/tidak memakai YA_TIDAK."""
    info = KAMUS[kolom]
    return YA_TIDAK if info["tipe"] == "yatidak" else info["opsi"]


def label(fitur: str) -> str:
    """Label untuk nama fitur model (termasuk kolom one-hot Zone_*)."""
    if fitur.startswith("Zone_"):
        return f"Zona {fitur.removeprefix('Zone_')}"
    return KAMUS[fitur]["label"]


def tampilkan_nilai(fitur: str, nilai) -> str:
    """Nilai fitur dalam bahasa pengguna, contoh: 3.28 kaki -> '1 meter', 4 -> '7–28 hari sekali'."""
    if fitur.startswith("Zone_"):  # NaN = tambak di luar zona penelitian (dirata-rata, lihat prediksi.py)
        return "rata-rata 3 zona" if nilai is None or math.isnan(nilai) else ("Ya" if nilai == 1 else "Tidak")
    if nilai is None or (isinstance(nilai, float) and math.isnan(nilai)):
        return "tidak diisi"
    info = KAMUS[fitur]
    if info["tipe"] == "angka":
        angka = nilai / info.get("konversi", 1)
        return f"{angka:g} {info.get('satuan', '')}".strip().replace(".", ",")
    if fitur == "FarmerEduaction":  # di dalam model sudah berupa angka urut 0-7
        teks = list(info["opsi"].values())
        return teks[int(nilai)] if 0 <= int(nilai) < len(teks) else str(nilai)
    return opsi(fitur).get(int(nilai), str(nilai))


def saran(fitur: str) -> str:
    """Saran tindakan untuk faktor yang menaikkan risiko (kosong jika tidak ada)."""
    if fitur.startswith("Zone_") or fitur in TANPA_SARAN:
        return ""
    return KAMUS[fitur].get("saran", "Konsultasikan dengan penyuluh perikanan.")
