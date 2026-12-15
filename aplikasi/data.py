"""Pembacaan hasil eksperimen, dataset, dan kode algoritma.

Aplikasi ini TIDAK mengubah kode algoritma. Kode di kode_final/ dan
kode_inkremen2/ hanya diimpor dan dipanggil apa adanya, sama seperti
`run experiment.py` memanggilnya.
"""

import importlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import streamlit as st

AKAR = Path(__file__).resolve().parent.parent
KODE_FINAL = AKAR / "kode_final"
KODE_INK2 = AKAR / "kode_inkremen2"
FOLDER_DATASET = KODE_FINAL / "Datasets"   # isinya identik dengan kode_inkremen2/Datasets
HASIL = AKAR / "hasil"

SKENARIO = {
    "S1": dict(
        nama="Skenario 1", pendek="DA murni",
        uraian="Kawanan capung saja, tanpa pencarian lokal.",
        kode=KODE_FINAL, metode="pure", n_seed=1,
        csv=HASIL / "skenario1_DA_murni" / "hasil_dragonfly.csv",
        rute=HASIL / "skenario1_DA_murni" / "routes",
    ),
    "S2": dict(
        nama="Skenario 2", pendek="DA-ILS inkremen 2",
        uraian="DA + ILS. Lapisan bayangan memakai pencarian lokal "
               "(2-opt, Or-opt, exchange), lalu ILS akhir. Belum ada penghapusan rute.",
        kode=KODE_INK2, metode="ils", n_seed=1,
        csv=HASIL / "skenario2_DA-ILS_inkremen2" / "hasil_dragonfly_ils.csv",
        rute=HASIL / "skenario2_DA-ILS_inkremen2" / "routes_ils",
    ),
    "S3": dict(
        nama="Skenario 3", pendek="DA-ILS akhir",
        uraian="DA + ILS dengan reduksi kendaraan di lapisan bayangan, "
               "dijalankan dengan 5 seed (42–46) dan diambil yang terbaik.",
        kode=KODE_FINAL, metode="ils", n_seed=5,
        csv=HASIL / "skenario3_DA-ILS_final" / "hasil_dragonfly_ils.csv",
        rute=HASIL / "skenario3_DA-ILS_final" / "routes_ils",
    ),
}

KELAS = ["C1", "C2", "R1"]


def dari_label(teks):
    """Kebalikan label(): teks pilihan widget -> kode skenario."""
    return next(k for k in SKENARIO if label(k) == teks)


def label(kode_skenario):
    s = SKENARIO[kode_skenario]
    return f"{s['nama']} · {s['pendek']}"


def kelas_instance(nama):
    return nama[:2].upper()


# ----------------------------------------------------------------------
# Hasil eksperimen yang sudah tersimpan
# ----------------------------------------------------------------------

@st.cache_data
def tabel_hasil():
    """Gabungan CSV ketiga skenario dalam format panjang (satu baris per
    instance per skenario)."""
    bagian = []
    for kode, s in SKENARIO.items():
        df = pd.read_csv(s["csv"])
        df["skenario"] = kode
        bagian.append(df)
    df = pd.concat(bagian, ignore_index=True)
    df["kelas"] = df["instance"].map(kelas_instance)
    df["gap_percent"] = df["gap_percent"].astype(float) + 0.0   # -0.0 -> 0.0
    return df


@st.cache_data
def daftar_instance():
    return sorted(tabel_hasil()["instance"].unique(),
                  key=lambda n: (KELAS.index(kelas_instance(n)), n))


@st.cache_data
def rute_tersimpan(kode_skenario, nama_instance):
    path = SKENARIO[kode_skenario]["rute"] / f"{nama_instance}.json"
    with open(path) as f:
        return json.load(f)


# ----------------------------------------------------------------------
# Kode algoritma (dua versi dengan nama modul yang sama)
# ----------------------------------------------------------------------

_NAMA_MODUL = ("dragonfly_vrptw", "local_search", "dragonfly_optimizer")


@st.cache_resource
def modul_kode(folder: str):
    """Mengimpor dragonfly_vrptw, local_search, dan dragonfly_optimizer dari
    satu folder kode. Kedua folder memakai nama modul yang sama, jadi
    sys.modules dikosongkan sementara supaya versi yang benar yang termuat."""
    simpan = {n: sys.modules.pop(n) for n in _NAMA_MODUL if n in sys.modules}
    sys.path.insert(0, folder)
    try:
        vrptw = importlib.import_module("dragonfly_vrptw")
        ls = importlib.import_module("local_search")
        opt = importlib.import_module("dragonfly_optimizer")
    finally:
        sys.path.remove(folder)
        for n in _NAMA_MODUL:
            sys.modules.pop(n, None)
        sys.modules.update(simpan)
    return SimpleNamespace(vrptw=vrptw, local_search=ls, optimizer=opt)


def modul_skenario(kode_skenario):
    return modul_kode(str(SKENARIO[kode_skenario]["kode"]))


@st.cache_resource
def muat_instance(nama_instance):
    """Membaca dataset persis seperti `run experiment.py`
    (os.path.join ke folder Datasets), supaya hasil demo dengan seed yang
    sama identik dengan hasil eksperimen."""
    vrptw = modul_kode(str(KODE_FINAL)).vrptw
    return vrptw.load_instance(os.path.join(str(FOLDER_DATASET), nama_instance + ".csv"))


def bks(nama_instance):
    return modul_kode(str(KODE_FINAL)).vrptw.BKS_TABLE.get(nama_instance)


def konfigurasi_naskah(nama_instance):
    """Jumlah capung dan iterasi per kelas (DEFAULT_CONFIG di run experiment.py)."""
    k = kelas_instance(nama_instance)
    if k == "C1":
        return dict(num_agents=30, max_iter=150)
    if k == "C2":
        return dict(num_agents=25, max_iter=80)
    return dict(num_agents=25, max_iter=100)


# ----------------------------------------------------------------------
# Perhitungan jadwal (untuk halaman validasi)
# ----------------------------------------------------------------------

def jadwal_rute(route, inst):
    """Jadwal kunjungan satu rute dengan aturan yang sama dengan
    validate_solution: tiba = waktu selesai sebelumnya + jarak; layanan
    dimulai pada max(tiba, ready); pelanggaran bila tiba > due."""
    baris = []
    t, akhir, muatan = 0.0, 0, 0.0
    for urut, c in enumerate(route, start=1):
        tiba = t + inst.dist[akhir, c]
        mulai = max(tiba, inst.ready_time[c])
        selesai = mulai + inst.service_time[c]
        muatan += inst.demand[c]
        baris.append(dict(
            urutan=urut, pelanggan=int(c),
            permintaan=float(inst.demand[c]), muatan_kumulatif=muatan,
            ready=float(inst.ready_time[c]), due=float(inst.due_time[c]),
            tiba=tiba, tunggu=mulai - tiba, mulai=mulai, selesai=selesai,
            tepat_waktu=bool(tiba <= inst.due_time[c] + 1e-6),
        ))
        t, akhir = selesai, c
    kembali = t + inst.dist[akhir, 0]
    jarak = sum(inst.dist[a, b] for a, b in zip([0] + list(route), list(route) + [0]))
    ringkas = dict(
        n_pelanggan=len(route), muatan=muatan, kapasitas=inst.capacity,
        jarak=jarak, kembali=kembali, batas_depot=float(inst.due_time[0]),
        total_tunggu=sum(b["tunggu"] for b in baris),
    )
    ringkas["valid"] = (muatan <= inst.capacity + 1e-6
                        and kembali <= inst.due_time[0] + 1e-6
                        and all(b["tepat_waktu"] for b in baris))
    return pd.DataFrame(baris), ringkas
