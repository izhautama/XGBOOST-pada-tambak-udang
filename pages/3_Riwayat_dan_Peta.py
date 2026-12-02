"""Riwayat prediksi yang disimpan, ditampilkan di peta dan tabel."""

import streamlit as st
from streamlit_folium import st_folium

from antarmuka import komponen, riwayat

st.set_page_config(page_title="Riwayat dan Peta", page_icon="🗺️", layout="wide")
st.title("Riwayat Prediksi dan Peta Sebaran")

data_riwayat = riwayat.semua()
if data_riwayat.empty:
    st.info("Belum ada hasil yang disimpan. Buka halaman **Prediksi Satu Tambak**, lalu tekan "
            "**Simpan ke riwayat & peta**.")
    st.stop()

kolom1, kolom2, kolom3 = st.columns(3)
kolom1.metric("Tambak tersimpan", len(data_riwayat))
kolom2.metric("Risiko tinggi", int((data_riwayat["kategori"] == "Tinggi").sum()))
kolom3.metric("Risiko sedang", int((data_riwayat["kategori"] == "Sedang").sum()))

st_folium(komponen.peta_riwayat(data_riwayat), height=480, use_container_width=True, returned_objects=[])

tampil = data_riwayat[["id", "waktu", "nama_tambak", "alamat", "zona", "peluang", "kategori", "faktor"]]
st.dataframe(tampil, width="stretch", hide_index=True,
             column_config={"peluang": st.column_config.ProgressColumn("Peluang terinfeksi", format="percent",
                                                                       min_value=0, max_value=1)})
st.download_button("Unduh riwayat (CSV)", data_riwayat.to_csv(index=False).encode("utf-8"),
                   file_name="riwayat_prediksi.csv", mime="text/csv")

with st.expander("Hapus data"):
    pilih = st.selectbox("Pilih data yang dihapus", data_riwayat["id"],
                         format_func=lambda i: f"#{i} – {data_riwayat.set_index('id').at[i, 'nama_tambak'] or 'Tambak'}")
    if st.button("🗑️ Hapus", type="secondary"):
        riwayat.hapus(int(pilih))
        st.rerun()
