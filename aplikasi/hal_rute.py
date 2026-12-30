import streamlit as st

from . import grafik
from .data import SKENARIO, bks, daftar_instance, dari_label, label, muat_instance, rute_tersimpan
from .gaya import WARNA_SKENARIO, titik


def tampilkan():
    st.title("Peta rute: DA murni vs DA-ILS")
    st.caption("Rute dibaca dari berkas JSON hasil eksperimen, jadi algoritma tidak dijalankan ulang. "
               "Arahkan kursor ke titik untuk melihat detail pelanggan dan rutenya, atau ke panah "
               "untuk melihat detail rute.")

    a, b = st.columns([1, 3])
    instances = daftar_instance()
    nama = a.selectbox("Instance", instances, index=instances.index("R101") if "R101" in instances else 0,
                       key="instance_rute")
    pilihan = b.multiselect("Skenario yang dibandingkan", [label(k) for k in SKENARIO],
                            default=[label("S1"), label("S3")], key="skenario_rute")
    pilihan = [dari_label(p) for p in pilihan]
    if not pilihan:
        st.info("Pilih minimal satu skenario.")
        return

    inst = muat_instance(nama)
    nilai_bks = bks(nama)
    data = {k: rute_tersimpan(k, nama) for k in pilihan}
    dasar = rute_tersimpan("S1", nama)

    kol = st.columns(len(pilihan))
    for k, kode in zip(kol, pilihan):
        d = data[kode]
        routes = [r for r in d["routes"] if r]
        with k:
            st.markdown(f'{titik(WARNA_SKENARIO[kode])}<b>{label(kode)}</b>', unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            dk = d["n_vehicles"] - dasar["n_vehicles"]
            dj = d["total_distance"] - dasar["total_distance"]
            m1.metric("Kendaraan", d["n_vehicles"])
            m2.metric("Jarak", f"{d['total_distance']:.2f}")
            gap = round((d["total_distance"] - nilai_bks) / nilai_bks * 100, 2) + 0.0 if nilai_bks else None
            m3.metric("Gap ke BKS", f"{gap:.2f}%" if gap is not None else "-")
            if kode == "S1":
                st.caption("Acuan pembanding untuk skenario lain.")
            else:
                st.caption(f"Dibanding DA murni: **{dk:+d} kendaraan**, **jarak {dj:+.2f}**")

            opsi = ["Semua rute"] + [f"Rute {i + 1} ({len(r)} pelanggan)" for i, r in enumerate(routes)]
            sorot = opsi.index(st.selectbox("Sorot rute", opsi, key=f"sorot_{kode}_{nama}"))
            st.plotly_chart(grafik.peta_rute(inst, routes, sorot=None if sorot == 0 else sorot - 1,
                                             kolom_legenda={1: 0, 2: 2}.get(len(pilihan), 1)),
                            theme=None, use_container_width=True, key=f"peta_{kode}_{nama}")

    st.caption(f"BKS {nama}: {nilai_bks}. Angka di titik adalah nomor pelanggan, dan keterangan rute berisi "
               "jumlah pelanggan serta muatan/kapasitas. Pilih satu rute di *Sorot rute* untuk menebalkannya; "
               "angka di titiknya berubah menjadi urutan kunjungan. Warna hanya membedakan rute dalam satu peta, "
               "jadi warna yang sama di dua peta bukan berarti rutenya sama.")
