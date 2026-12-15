"""Aplikasi Streamlit untuk sidang skripsi
Hibridisasi Dragonfly Algorithm dan Iterated Local Search untuk VRPTW.

Jalankan dari folder ini:
    streamlit run app.py
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="DA-ILS untuk VRPTW", page_icon="🚚", layout="wide")

from aplikasi import hal_demo, hal_ringkasan, hal_rute, hal_validasi  # noqa: E402
from aplikasi.gaya import CSS  # noqa: E402

HALAMAN = {
    "📊 Ringkasan hasil": hal_ringkasan,
    "🗺️ Peta rute": hal_rute,
    "✅ Validasi solusi": hal_validasi,
    "▶️ Demo langsung": hal_demo,
}
# Halaman awal bisa dipilih lewat alamat, misalnya http://localhost:8501/?halaman=rute
_SINGKAT = ["ringkasan", "rute", "validasi", "demo"]

st.markdown(CSS, unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Hibridisasi DA dan ILS untuk VRPTW")
    st.caption("Dragonfly Algorithm + Iterated Local Search pada benchmark Solomon")
    awal = st.query_params.get("halaman", "ringkasan")
    pilihan = st.radio("Halaman", list(HALAMAN), label_visibility="collapsed",
                       index=_SINGKAT.index(awal) if awal in _SINGKAT else 0)

HALAMAN[pilihan].tampilkan()
