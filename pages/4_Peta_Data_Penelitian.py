"""Peta 233 tambak penelitian (data latih) dan sebarannya per zona."""

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import config
from antarmuka import komponen
from wsd import peta

st.set_page_config(page_title="Peta Data Penelitian", page_icon="📍", layout="wide")
st.title("Peta Data Penelitian")
mentah = komponen.ambil_dataset()
st.markdown("Sebaran 233 tambak udang windu (Hasan & Haque, 2020) di Bangladesh berdasarkan status WSD hasil "
            "pemeriksaan. Merah = terinfeksi, hijau = tidak terinfeksi.")
st_folium(peta.peta_data_penelitian(mentah), height=520, use_container_width=True, returned_objects=[])

tabel = pd.crosstab(mentah[config.KOLOM_ZONA], mentah[config.KOLOM_TARGET])
tabel.columns = ["Tidak terinfeksi", "Terinfeksi"]
tabel["% terinfeksi"] = (100 * tabel["Terinfeksi"] / tabel.sum(axis=1)).round(1)
st.dataframe(tabel, width="stretch")
