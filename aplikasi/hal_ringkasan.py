import pandas as pd
import streamlit as st

from . import grafik
from .data import KELAS, SKENARIO, label, tabel_hasil
from .gaya import WARNA_SKENARIO, titik


def tampilkan():
    st.title("Ringkasan hasil eksperimen")
    st.caption("29 instance Solomon (C1, C2, R1), 100 pelanggan. Angka dibaca langsung dari "
               "berkas hasil di folder `hasil/` dan sama dengan BAB V.")

    df = tabel_hasil()

    kartu = "".join(kartu_skenario(kode, df[df["skenario"] == kode]) for kode in SKENARIO)
    st.markdown(f'<div class="baris-kartu">{kartu}</div>', unsafe_allow_html=True)

    st.divider()

    st.subheader("Rata-rata gap per kelas")
    kiri, kanan = st.columns([3, 2])
    with kiri:
        st.plotly_chart(grafik.gap_per_kelas(df), theme=None, use_container_width=True)
    with kanan:
        rekap = (df.groupby(["kelas", "skenario"])
                   .agg(gap=("gap_percent", "mean"), kendaraan=("n_vehicles", "sum"),
                        waktu=("runtime_sec", "mean"))
                   .reset_index())
        rekap = rekap.rename(columns={"kelas": "Kelas"})
        tabel = rekap.pivot(index="Kelas", columns="skenario", values="gap").reindex(KELAS)
        tabel.columns = [SKENARIO[c]["pendek"] for c in tabel.columns]
        st.markdown("**Rata-rata gap (%)**")
        st.dataframe(tabel.style.format("{:.2f}"), use_container_width=True)
        kend = rekap.pivot(index="Kelas", columns="skenario", values="kendaraan").reindex(KELAS)
        kend.columns = [SKENARIO[c]["pendek"] for c in kend.columns]
        st.markdown("**Total kendaraan**")
        st.dataframe(kend, use_container_width=True)
        wkt = rekap.pivot(index="Kelas", columns="skenario", values="waktu").reindex(KELAS)
        wkt.columns = [SKENARIO[c]["pendek"] for c in wkt.columns]
        st.markdown("**Rata-rata waktu komputasi per instance (detik)**")
        st.dataframe(wkt.style.format("{:.0f}"), use_container_width=True)
        st.caption("Waktu Skenario 3 adalah total kelima seed.")

    st.divider()

    st.subheader("Gap per instance")
    pilih_kelas = st.radio("Kelas", ["Semua"] + KELAS, horizontal=True, label_visibility="collapsed")
    tampil = df if pilih_kelas == "Semua" else df[df["kelas"] == pilih_kelas]
    st.plotly_chart(grafik.gap_per_instance(tampil), theme=None, use_container_width=True)
    negatif = tampil[tampil["gap_percent"] < -0.005]
    if not negatif.empty:
        daftar = ", ".join(f"{r.instance} ({SKENARIO[r.skenario]['pendek']}, {r.n_vehicles} kendaraan)"
                           for r in negatif.itertuples())
        st.caption(f"Gap negatif: {daftar}. Jaraknya lebih pendek dari BKS karena solusi ini memakai "
                   "lebih banyak kendaraan daripada BKS. BKS Solomon meminimalkan jumlah kendaraan "
                   "lebih dulu, baru jarak, jadi gap negatif bukan berarti solusinya lebih baik dari BKS.")

    with st.expander("Tabel lengkap per instance", expanded=False):
        st.dataframe(tabel_lebar(tampil), use_container_width=True, hide_index=True)


def kartu_skenario(kode, sub):
    """Kartu HTML satu skenario. Angka diletakkan di atas uraian supaya angka
    ketiga skenario tetap sejajar walaupun panjang uraiannya berbeda."""
    s = SKENARIO[kode]
    n = len(sub)
    angka = [
        ("Sama dengan BKS", f"{(sub['gap_percent'].abs() <= 0.005).sum()} / {n}"),
        ("Total kendaraan", f"{sub['n_vehicles'].sum()}"),
        ("Solusi valid", f"{sub['valid'].sum()} / {n}"),
    ]
    rinci = "".join(f"<div><dt>{nama}</dt><dd>{nilai}</dd></div>" for nama, nilai in angka)
    uraian = s["uraian"].replace("2-opt", '<span class="utuh">2-opt</span>')
    return (
        '<div class="kartu-skenario">'
        f'<div class="kartu-nomor">{titik(WARNA_SKENARIO[kode])}{s["nama"]}</div>'
        f'<div class="kartu-nama">{s["pendek"]}</div>'
        f'<div class="kartu-gap">{sub["gap_percent"].mean():.2f}%</div>'
        '<div class="kartu-ket">Rata-rata gap terhadap BKS</div>'
        f'<dl class="kartu-rinci">{rinci}</dl>'
        f'<div class="kartu-uraian">{uraian}</div>'
        '</div>'
    )


def tabel_lebar(df):
    """Satu baris per instance: kendaraan, jarak, dan gap tiap skenario."""
    dasar = df[df["skenario"] == "S1"][["instance", "kelas", "bks"]].set_index("instance")
    for kode in SKENARIO:
        sub = df[df["skenario"] == kode].set_index("instance")
        p = SKENARIO[kode]["nama"].replace("Skenario ", "S")
        dasar[f"{p} kendaraan"] = sub["n_vehicles"]
        dasar[f"{p} jarak"] = sub["total_distance"]
        dasar[f"{p} gap %"] = sub["gap_percent"]
    dasar["S3 seed terbaik"] = df[df["skenario"] == "S3"].set_index("instance")["seed_terbaik"]
    dasar = dasar.reset_index().rename(columns={"instance": "Instance", "kelas": "Kelas", "bks": "BKS"})
    return dasar
