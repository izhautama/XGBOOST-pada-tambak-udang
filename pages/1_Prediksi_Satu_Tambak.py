"""Prediksi satu tambak: 1) pilih lokasi  2) isi kondisi tambak  3) lihat hasil & simpan."""

import math

import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium
from streamlit_js_eval import get_geolocation

import config
from antarmuka import geolokasi, komponen, riwayat
from wsd import kamus, lokasi, penjelasan
from wsd.prediksi import prediksi_lapangan

st.set_page_config(page_title="Prediksi Satu Tambak", page_icon="🦐", layout="wide")
pipeline, metadata = komponen.butuh_model()
mentah = komponen.ambil_dataset()
awal = komponen.nilai_awal()

st.session_state.setdefault("lat", None)
st.session_state.setdefault("lon", None)
st.session_state.setdefault("sumber_lokasi", "")
st.session_state.setdefault("minta_gps", 0)
for _k in geolokasi.KOLOM_ALAMAT:
    st.session_state.setdefault(f"al_{_k}", "")


def set_lokasi(lat, lon, sumber: str, alamat: dict | None = None) -> None:
    """Simpan koordinat dan isi alamat otomatis (jika internet tersedia)."""
    st.session_state.lat, st.session_state.lon = round(float(lat), 6), round(float(lon), 6)
    st.session_state.sumber_lokasi = sumber
    if alamat is None:
        try:
            alamat = geolokasi.balik_geokode(st.session_state.lat, st.session_state.lon)
        except geolokasi.GagalLokasi:
            alamat = {}
    for k in geolokasi.KOLOM_ALAMAT:
        st.session_state[f"al_{k}"] = alamat.get(k, "")


st.title("Prediksi Risiko White Spot Disease – Satu Tambak")
st.caption("Isi tiga langkah di bawah. Tidak perlu tahu kode atau istilah teknis.")

# ================================================================= 1. LOKASI
st.subheader("1. Lokasi tambak")
kiri, kanan = st.columns([3, 2])
with kiri:
    klik = st_folium(komponen.peta_pilih_lokasi(st.session_state.lat, st.session_state.lon), height=430,
                     use_container_width=True, returned_objects=["last_clicked"], key="peta_lokasi")
    titik = (klik or {}).get("last_clicked")
    if titik and (round(titik["lat"], 6), round(titik["lng"], 6)) != (st.session_state.lat, st.session_state.lon):
        with st.spinner("Mengambil nama wilayah..."):
            set_lokasi(titik["lat"], titik["lng"], "Klik pada peta")
        st.rerun()

with kanan:
    tab_peta, tab_wilayah, tab_cari, tab_gps = st.tabs(["🗺️ Peta/koordinat", "🏛️ Wilayah", "🔎 Cari alamat",
                                                         "📱 Lokasi saya"])
    with tab_peta:
        st.caption("Klik lokasi tambak pada peta di sebelah kiri, atau ketik koordinatnya.")
        lat = st.number_input("Latitude", -90.0, 90.0, value=st.session_state.lat, format="%.6f",
                              placeholder="contoh: -7.450000")
        lon = st.number_input("Longitude", -180.0, 180.0, value=st.session_state.lon, format="%.6f",
                              placeholder="contoh: 112.720000")
        if lat is not None and lon is not None and (lat, lon) != (st.session_state.lat, st.session_state.lon):
            with st.spinner("Mengambil nama wilayah..."):
                set_lokasi(lat, lon, "Koordinat diketik")
            st.rerun()
        if st.button("Coba lokasi tambak penelitian (Khulna, Bangladesh)", width="stretch"):
            contoh = mentah[mentah[config.KOLOM_ZONA] == "Khulna"].iloc[0]
            set_lokasi(contoh[config.KOLOM_LINTANG], contoh[config.KOLOM_BUJUR], "Contoh data penelitian")
            st.rerun()

    with tab_wilayah:
        try:
            prov = st.selectbox("Provinsi", geolokasi.daftar_provinsi(), index=None, placeholder="Pilih provinsi",
                                format_func=lambda w: geolokasi.rapikan_nama(w["name"]))
            kab = st.selectbox("Kabupaten/Kota", geolokasi.daftar_kabupaten(prov["id"]) if prov else [],
                               index=None, placeholder="Pilih kabupaten/kota", disabled=prov is None,
                               format_func=lambda w: geolokasi.rapikan_nama(w["name"]))
            kec = st.selectbox("Kecamatan", geolokasi.daftar_kecamatan(kab["id"]) if kab else [],
                               index=None, placeholder="Pilih kecamatan", disabled=kab is None,
                               format_func=lambda w: geolokasi.rapikan_nama(w["name"]))
            desa = st.selectbox("Desa/Kelurahan", geolokasi.daftar_desa(kec["id"]) if kec else [],
                                index=None, placeholder="Pilih desa/kelurahan", disabled=kec is None,
                                format_func=lambda w: geolokasi.rapikan_nama(w["name"]))
            if st.button("📍 Tampilkan di peta", disabled=prov is None, width="stretch"):
                nama = {k: geolokasi.rapikan_nama(w["name"]) if w else ""
                        for k, w in [("provinsi", prov), ("kabupaten", kab), ("kecamatan", kec), ("desa", desa)]}
                with st.spinner("Mencari koordinat wilayah..."):
                    hasil_geo = geolokasi.geokode_wilayah(nama["provinsi"], nama["kabupaten"],
                                                          nama["kecamatan"], nama["desa"])
                if hasil_geo is None:
                    st.error("Koordinat wilayah tidak ditemukan. Silakan klik lokasi pada peta.")
                else:
                    set_lokasi(hasil_geo[0], hasil_geo[1], f"Wilayah (titik tengah {hasil_geo[2]})",
                               dict(negara="Indonesia", alamat_detail="", **nama))
                    st.rerun()
        except geolokasi.GagalLokasi as galat:
            st.warning(str(galat))

    with tab_cari:
        teks = st.text_input("Nama tempat / alamat", placeholder="contoh: Kalanganyar, Sedati, Sidoarjo")
        luar_negeri = st.checkbox("Cari di luar Indonesia")
        if st.button("Cari", disabled=not teks.strip(), width="stretch"):
            try:
                with st.spinner("Mencari..."):
                    st.session_state.hasil_cari = geolokasi.cari_alamat(teks.strip(), not luar_negeri)
                if not st.session_state.hasil_cari:
                    st.info("Alamat tidak ditemukan. Coba kata kunci yang lebih umum.")
            except geolokasi.GagalLokasi as galat:
                st.warning(str(galat))
        if st.session_state.get("hasil_cari"):
            pilih = st.radio("Hasil pencarian", range(len(st.session_state.hasil_cari)),
                             format_func=lambda i: st.session_state.hasil_cari[i]["nama"])
            if st.button("Gunakan lokasi ini", type="primary", width="stretch"):
                h = st.session_state.hasil_cari[pilih]
                set_lokasi(h["lat"], h["lon"], "Pencarian alamat", h["alamat"])
                st.session_state.hasil_cari = []
                st.rerun()

    with tab_gps:
        st.caption("Memakai GPS perangkat. Paling akurat bila dibuka dari ponsel di area tambak.")
        if st.button("📱 Ambil lokasi saya", width="stretch"):
            st.session_state.minta_gps += 1
        if st.session_state.minta_gps:
            posisi = get_geolocation(component_key=f"gps_{st.session_state.minta_gps}")
            if posisi is None:
                st.info("Menunggu izin lokasi dari browser...")
            elif "coords" in posisi:
                st.session_state.minta_gps = 0
                set_lokasi(posisi["coords"]["latitude"], posisi["coords"]["longitude"], "GPS perangkat")
                st.rerun()
            else:
                st.session_state.minta_gps = 0
                st.error("Lokasi tidak dapat diambil (izin ditolak atau GPS mati).")

zona, jarak = None, None
if st.session_state.lat is not None:
    zona, jarak = lokasi.zona_dari_koordinat(st.session_state.lat, st.session_state.lon, mentah)
    st.success(f"Koordinat {st.session_state.lat:.5f}, {st.session_state.lon:.5f} · sumber: "
               f"{st.session_state.sumber_lokasi}", icon="📍")
    if zona == lokasi.ZONA_LUAR:
        km = f"{jarak:,.0f}".replace(",", ".")
        st.warning(f"Tambak ini {km} km dari tambak penelitian terdekat (di luar wilayah data latih: "
                   "Khulna, Bagerhat, Satkhira – Bangladesh). Prediksi tetap dibuat sebagai rata-rata tiga zona "
                   "penelitian, tetapi kurang dapat diandalkan.")
    else:
        km = f"{jarak:.1f}".replace(".", ",")
        st.info(f"Zona terdeteksi otomatis: **{zona}** (tambak penelitian terdekat {km} km).")
    with st.expander("🏠 Alamat tambak (terisi otomatis, boleh dikoreksi)"):
        kolom_alamat = st.columns(3)
        for i, k in enumerate(geolokasi.KOLOM_ALAMAT):
            with kolom_alamat[i % 3]:
                st.text_input(geolokasi.LABEL_ALAMAT[k], key=f"al_{k}", max_chars=120)


# ================================================================= 2. FORMULIR
TIDAK_TAHU = "__tidak_tahu__"  # opsi 'Tidak tahu / tidak sesuai': dikosongkan, lalu diisi nilai paling umum data latih


def isian(kolom: str):
    """Satu isian formulir sesuai tipe di kamus. Return nilai dalam satuan formulir (NaN = tidak tahu)."""
    info = kamus.KAMUS[kolom]
    if info["tipe"] == "yatidak":
        pilihan = [1, 0, TIDAK_TAHU]
        nilai_pilihan = st.radio(info["label"], pilihan, index=pilihan.index(int(awal[kolom])),
                                 format_func=lambda k: kamus.YA_TIDAK.get(k, "Tidak tahu"), horizontal=True, key=kolom)
        return np.nan if nilai_pilihan == TIDAK_TAHU else nilai_pilihan
    if info["tipe"] == "pilihan":
        pilihan = list(info["opsi"]) + [TIDAK_TAHU]
        nilai_pilihan = st.selectbox(info["label"], pilihan, index=pilihan.index(awal[kolom]),
                                     format_func=lambda k: info["opsi"].get(k, "Tidak tahu / tidak sesuai"), key=kolom)
        return np.nan if nilai_pilihan == TIDAK_TAHU else nilai_pilihan
    teks = f"{info['label']} ({info['satuan']})" if info.get("satuan") else info["label"]
    if info.get("opsional") and st.checkbox(f"{info['label']} tidak diukur", key=f"kosong_{kolom}"):
        return np.nan
    return st.number_input(teks, min_value=0.0, value=float(awal[kolom]), step=0.5, format="%.2f",
                           help=info.get("bantuan"), key=kolom)


st.subheader("2. Kondisi tambak")
st.caption("Semua isian sudah terisi nilai yang paling umum. Ubah yang berbeda dengan tambak Anda.")
kelompok = {}
for kolom, info in kamus.KAMUS.items():
    kelompok.setdefault(info["kelompok"], []).append(kolom)

with st.form("formulir"):
    nama_tambak = st.text_input("Nama tambak / pemilik (opsional)", max_chars=80)
    nilai, catatan = {}, {}
    for tab, (nama_kelompok, daftar) in zip(st.tabs(list(kelompok)), kelompok.items()):
        with tab:
            kolom_kiri_kanan = st.columns(2)
            for i, kolom in enumerate(daftar):
                with kolom_kiri_kanan[i % 2]:
                    nilai[kolom] = isian(kolom)
            catatan[nama_kelompok] = st.text_area(
                "Catatan lain (opsional)", key=f"catatan_{nama_kelompok}", max_chars=300, height=68,
                placeholder="Tulis kondisi khusus yang tidak ada di pilihan. Catatan ini disimpan di riwayat, "
                            "tetapi tidak memengaruhi prediksi.")
    kirim = st.form_submit_button("🔍 Prediksi risiko", type="primary", width="stretch")

if kirim:
    if st.session_state.lat is None:
        st.error("Pilih lokasi tambak dulu pada langkah 1.")
    else:
        baris = {config.KOLOM_ID_LAPANGAN: nama_tambak.strip() or "Tambak",
                 config.KOLOM_LINTANG: st.session_state.lat, config.KOLOM_BUJUR: st.session_state.lon,
                 config.KOLOM_ZONA: zona}
        for kolom, isi in nilai.items():  # ubah ke satuan dataset (meter -> kaki, per m² -> per 40 m²)
            konversi = kamus.KAMUS[kolom].get("konversi", 1)
            baris[kolom] = isi * konversi if isinstance(isi, float) else isi
        try:
            hasil, nilai_shap = prediksi_lapangan(pipeline, metadata, pd.DataFrame([baris]))
        except ValueError as galat:
            st.error(f"Isian tidak valid:\n\n{galat}")
        else:
            st.session_state.hasil = dict(
                baris=hasil.iloc[0].to_dict(),
                faktor=penjelasan.faktor_satu_tambak(nilai_shap[0]),
                alamat=geolokasi.teks_alamat({k: st.session_state[f"al_{k}"] for k in geolokasi.KOLOM_ALAMAT}),
                isian={**{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in nilai.items()},
                       "_catatan": {k: v.strip() for k, v in catatan.items() if v.strip()}},
                tersimpan=False,
            )

# ================================================================= 3. HASIL
h = st.session_state.get("hasil")
if h:
    b = h["baris"]
    st.subheader("3. Hasil prediksi")
    if h["alamat"]:
        st.caption(f"📍 {h['alamat']}")
    for catatan in filter(None, b["Peringatan"].split("; ")):
        st.warning(catatan)
    if h["isian"].get("_catatan"):
        st.info("Catatan Anda (tidak memengaruhi prediksi): "
                + "; ".join(f"{k}: {v}" for k, v in h["isian"]["_catatan"].items()), icon="📝")

    kiri, kanan = st.columns([1, 2])
    with kiri:
        st.plotly_chart(komponen.gauge(b["Peluang_Terinfeksi"], b["Kategori_Risiko"]), width="stretch")
        st.caption("Peluang tambak terdeteksi WSSV menurut model. **Bukan diagnosis laboratorium** – "
                   "pastikan dengan uji PCR.")
        if komponen.catatan_kalibrasi():
            st.caption(komponen.catatan_kalibrasi())
    with kanan:
        st.plotly_chart(komponen.grafik_faktor(h["faktor"]), width="stretch")

    saran = h["faktor"][h["faktor"]["saran"] != ""]
    if not saran.empty:
        st.markdown("**Saran tindakan untuk faktor yang menaikkan risiko:**")
        for _, r in saran.iterrows():
            st.markdown(f"- **{r['faktor']}** ({r['nilai']}): {r['saran']}")

    if h["tersimpan"]:
        st.success("Tersimpan. Lihat di halaman **Riwayat dan Peta**.")
    elif st.button("💾 Simpan ke riwayat & peta", type="primary"):
        riwayat.simpan(b[config.KOLOM_ID_LAPANGAN], h["alamat"], b[config.KOLOM_LINTANG], b[config.KOLOM_BUJUR],
                       b[config.KOLOM_ZONA], float(b["Peluang_Terinfeksi"]), b["Kategori_Risiko"],
                       b["Faktor_Utama_SHAP"], h["isian"])
        h["tersimpan"] = True
        st.rerun()
