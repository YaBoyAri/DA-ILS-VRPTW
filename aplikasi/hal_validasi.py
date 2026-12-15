import pandas as pd
import streamlit as st

from . import grafik
from .data import (KODE_FINAL, SKENARIO, daftar_instance, dari_label, jadwal_rute, label, modul_kode,
                   muat_instance, rute_tersimpan)
from .gaya import WARNA_SKENARIO


def tampilkan():
    st.title("Validasi solusi")
    st.caption("Memeriksa kapasitas kendaraan, jendela waktu tiap pelanggan, batas waktu depot, "
               "dan bahwa setiap pelanggan dilayani tepat satu kali.")

    a, b = st.columns([1, 2])
    instances = daftar_instance()
    nama = a.selectbox("Instance", instances, index=instances.index("C101") if "C101" in instances else 0,
                       key="instance_validasi")
    kode = dari_label(b.radio("Skenario", [label(k) for k in SKENARIO], index=2, horizontal=True,
                              key="skenario_validasi"))

    inst = muat_instance(nama)
    routes = [r for r in rute_tersimpan(kode, nama)["routes"] if r]
    warna = WARNA_SKENARIO[kode]

    validate_solution = modul_kode(str(KODE_FINAL)).vrptw.validate_solution
    valid, pesan = validate_solution(routes, inst)
    dikunjungi = [c for r in routes for c in r]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Hasil validate_solution", "VALID" if valid else "TIDAK VALID")
    k2.metric("Pelanggan dilayani", f"{len(set(dikunjungi))} / {inst.n_customers}")
    k3.metric("Kunjungan ganda", len(dikunjungi) - len(set(dikunjungi)))
    k4.metric("Jumlah rute", len(routes))
    if valid:
        st.success("Semua batasan terpenuhi: kapasitas, jendela waktu, batas depot, "
                   "dan setiap pelanggan dilayani tepat satu kali.", icon="✅")
    else:
        st.error("Pelanggaran ditemukan:\n\n" + "\n".join(f"- {p}" for p in pesan), icon="⚠️")

    ringkas = []
    jadwal_semua = []
    for i, r in enumerate(routes):
        jadwal, info = jadwal_rute(r, inst)
        jadwal_semua.append(jadwal)
        ringkas.append({
            "Rute": i + 1,
            "Pelanggan": info["n_pelanggan"],
            "Muatan": f"{info['muatan']:.0f} / {info['kapasitas']:.0f}",
            "Pemakaian kapasitas": 100 * info["muatan"] / info["kapasitas"],
            "Jarak": info["jarak"],
            "Kembali ke depot": f"{info['kembali']:.1f} / {info['batas_depot']:.0f}",
            "Total menunggu": info["total_tunggu"],
            "Status": "✅ Valid" if info["valid"] else "❌ Melanggar",
        })

    st.subheader("Ringkasan per rute")
    st.dataframe(
        pd.DataFrame(ringkas), hide_index=True, use_container_width=True,
        column_config={
            "Pemakaian kapasitas": st.column_config.ProgressColumn(
                "Pemakaian kapasitas", format="%.0f%%", min_value=0, max_value=100),
            "Jarak": st.column_config.NumberColumn(format="%.2f"),
            "Total menunggu": st.column_config.NumberColumn(format="%.1f"),
        },
    )

    st.subheader("Jadwal satu rute")
    opsi = [f"Rute {i + 1} ({len(r)} pelanggan)" for i, r in enumerate(routes)]
    pilih = opsi.index(st.selectbox("Rute", opsi, key=f"rute_{kode}_{nama}"))
    jadwal = jadwal_semua[pilih]
    st.plotly_chart(grafik.garis_waktu_rute(jadwal, warna, float(inst.due_time[0])),
                    theme=None, use_container_width=True)
    st.caption("Batang abu-abu adalah jendela waktu pelanggan. Batang berwarna adalah waktu pelayanan, "
               "dan garis tegak hitam adalah saat kendaraan tiba. Kendaraan yang tiba sebelum jendela "
               "dibuka menunggu, lalu pelayanan dimulai saat jendela dibuka.")

    tampil = jadwal.rename(columns={
        "urutan": "Urutan", "pelanggan": "Pelanggan", "permintaan": "Permintaan",
        "muatan_kumulatif": "Muatan kumulatif", "ready": "Ready", "due": "Due", "tiba": "Tiba",
        "tunggu": "Menunggu", "mulai": "Mulai layanan", "selesai": "Selesai", "tepat_waktu": "Tepat waktu",
    })
    tampil["Tepat waktu"] = tampil["Tepat waktu"].map({True: "✅", False: "❌"})
    st.dataframe(tampil.style.format({c: "{:.1f}" for c in
                                      ["Tiba", "Menunggu", "Mulai layanan", "Selesai"]}
                                     | {c: "{:.0f}" for c in
                                        ["Permintaan", "Muatan kumulatif", "Ready", "Due"]}),
                 hide_index=True, use_container_width=True)
