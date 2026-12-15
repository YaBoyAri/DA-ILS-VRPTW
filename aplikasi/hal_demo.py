import time

import pandas as pd
import streamlit as st

from . import grafik
from .data import (KODE_FINAL, SKENARIO, bks, daftar_instance, dari_label, konfigurasi_naskah, label,
                   modul_kode, modul_skenario, muat_instance, tabel_hasil)
from .gaya import WARNA_SKENARIO

PRESET = ["Cepat (untuk demo sidang)", "Sesuai naskah (BAB V)", "Atur sendiri"]


def tampilkan():
    st.title("Demo langsung")
    st.caption("Menjalankan kode algoritma asli (kode_final atau kode_inkremen2) pada satu instance, "
               "lalu menampilkan konvergensi, jenis gerak capung, dan peta rutenya.")

    a, b = st.columns([1, 2])
    instances = daftar_instance()
    nama = a.selectbox("Instance", instances, index=instances.index("R101") if "R101" in instances else 0,
                       key="instance_demo")
    kode = dari_label(b.radio("Skenario", [label(k) for k in SKENARIO], index=2, horizontal=True,
                              key="skenario_demo"))
    st.caption(SKENARIO[kode]["uraian"])

    preset = st.radio("Pengaturan", PRESET, horizontal=True)
    naskah = konfigurasi_naskah(nama)
    pakai_ils = SKENARIO[kode]["metode"] == "ils"
    if preset == PRESET[0]:
        # Kelas C2 jauh lebih berat per evaluasi, jadi kawanannya dibuat lebih kecil.
        cfg = dict(num_agents=6, max_iter=10) if nama.startswith("C2") else dict(num_agents=10, max_iter=15)
        ils_iters, n_seed, seed = 3, (2 if kode == "S3" else 1), 42
    elif preset == PRESET[1]:
        cfg = dict(naskah)
        ils_iters, n_seed, seed = 30, SKENARIO[kode]["n_seed"], 42
    else:
        k = st.columns(5)
        cfg = dict(num_agents=k[0].number_input("Jumlah capung", 2, 200, naskah["num_agents"]),
                   max_iter=k[1].number_input("Iterasi DA", 1, 2000, naskah["max_iter"]))
        ils_iters = k[2].number_input("Iterasi ILS akhir", 0, 200, 30, disabled=not pakai_ils)
        seed = k[3].number_input("Seed awal", 0, 10_000, 42)
        n_seed = k[4].number_input("Jumlah seed", 1, 10, SKENARIO[kode]["n_seed"])

    seeds = list(range(seed, seed + n_seed))
    teks = (f"{cfg['num_agents']} capung × {cfg['max_iter']} iterasi"
            + (f", ILS akhir {ils_iters} iterasi" if pakai_ils else "")
            + f", seed {seeds[0]}" + (f"–{seeds[-1]}" if len(seeds) > 1 else ""))
    perkiraan = _perkiraan_detik(kode, nama, cfg, naskah, ils_iters, len(seeds), pakai_ils)
    st.markdown(f"**{teks}** · perkiraan waktu ±{_format_waktu(perkiraan)}")
    if perkiraan > 60:
        st.warning("Pengaturan ini butuh waktu lama. Untuk sidang, pakai pengaturan *Cepat*, "
                   "lalu tunjukkan angka lengkapnya di halaman Ringkasan.", icon="⏱️")

    if st.button("▶ Jalankan", type="primary"):
        st.session_state["demo"] = _jalankan(kode, nama, cfg, ils_iters, seeds, pakai_ils)
        st.session_state["demo"]["preset"] = preset

    hasil = st.session_state.get("demo")
    if hasil:
        _tampilkan_hasil(hasil)


def _perkiraan_detik(kode, nama, cfg, naskah, ils_iters, n_seed, pakai_ils):
    """Perkiraan kasar dari waktu eksperimen asli, diskalakan dengan jumlah
    evaluasi (capung × iterasi)."""
    df = tabel_hasil()
    baris = df[(df["skenario"] == kode) & (df["instance"] == nama)]
    if baris.empty:
        return 0
    per_seed = float(baris["runtime_sec"].iloc[0]) / SKENARIO[kode]["n_seed"]
    skala = (cfg["num_agents"] * cfg["max_iter"]) / (naskah["num_agents"] * naskah["max_iter"])
    return per_seed * max(skala, 0.05) * n_seed


def _format_waktu(detik):
    if detik < 60:
        return f"{max(detik, 1):.0f} detik"
    return f"{detik / 60:.0f} menit"


def _jalankan(kode, nama, cfg, ils_iters, seeds, pakai_ils):
    m = modul_skenario(kode)
    validate_solution = modul_kode(str(KODE_FINAL)).vrptw.validate_solution
    inst = muat_instance(nama)
    per_seed, riwayat = [], {}
    terbaik = None
    bar = st.progress(0.0, text="Menyiapkan…")
    t0 = time.time()
    for i, s in enumerate(seeds):
        bar.progress(i / len(seeds), text=f"Menjalankan seed {s} ({i + 1} dari {len(seeds)})…")
        res = m.optimizer.run_dragonfly(inst, seed=s, verbose=False, use_ils=pakai_ils,
                                        ils_final_iters=ils_iters, **cfg)
        ok, _ = validate_solution(res.best_routes, inst)
        riwayat[s] = pd.DataFrame(res.history, columns=["iterasi", "fitness", "jarak", "kendaraan"])
        riwayat[s]["iterasi"] += 1
        per_seed.append(dict(seed=s, kendaraan=res.best_vehicles, jarak=res.best_distance,
                             valid=ok, waktu=res.runtime_sec, gerak=dict(res.gerak),
                             routes=res.best_routes))
        if terbaik is None or (res.best_vehicles, res.best_distance) < (terbaik["kendaraan"], terbaik["jarak"]):
            terbaik = per_seed[-1]
    bar.progress(1.0, text=f"Selesai dalam {_format_waktu(time.time() - t0)}.")
    return dict(kode=kode, nama=nama, cfg=cfg, ils_iters=ils_iters, seeds=seeds, ils=pakai_ils,
                per_seed=per_seed, riwayat=riwayat, terbaik=terbaik, total_waktu=time.time() - t0)


def _tampilkan_hasil(h):
    kode, nama, best = h["kode"], h["nama"], h["terbaik"]
    warna = WARNA_SKENARIO[kode]
    inst = muat_instance(nama)
    nilai_bks = bks(nama)
    gap = round((best["jarak"] - nilai_bks) / nilai_bks * 100, 2) + 0.0 if nilai_bks else None

    st.divider()
    st.subheader(f"Hasil {nama} · {label(kode)}")
    k = st.columns(5)
    k[0].metric("Kendaraan", best["kendaraan"])
    k[1].metric("Jarak", f"{best['jarak']:.2f}")
    k[2].metric("Gap ke BKS", f"{gap:.2f}%" if gap is not None else "-")
    k[3].metric("Valid", "Ya" if best["valid"] else "Tidak")
    k[4].metric("Waktu", _format_waktu(h["total_waktu"]))

    if h.get("preset") == PRESET[1]:
        df = tabel_hasil()
        acuan = df[(df["skenario"] == kode) & (df["instance"] == nama)].iloc[0]
        cocok = (best["kendaraan"] == acuan["n_vehicles"]
                 and abs(round(best["jarak"], 2) - acuan["total_distance"]) < 0.011)
        teks = (f"Hasil di naskah: {acuan['n_vehicles']} kendaraan, jarak {acuan['total_distance']:.2f}. "
                f"Hasil demo ini: {best['kendaraan']} kendaraan, jarak {best['jarak']:.2f}.")
        if cocok:
            st.success("Identik dengan hasil di naskah. " + teks, icon="✅")
        else:
            st.warning("Berbeda dengan hasil di naskah. " + teks, icon="⚠️")

    if len(h["per_seed"]) > 1:
        st.markdown("**Hasil tiap seed** (terbaik dipilih berdasarkan kendaraan paling sedikit, lalu jarak terpendek)")
        tabel = pd.DataFrame([{k_: v for k_, v in p.items() if k_ not in ("gerak", "routes")}
                              for p in h["per_seed"]])
        tabel["terbaik"] = tabel["seed"].eq(best["seed"]).map({True: "★", False: ""})
        tabel["valid"] = tabel["valid"].map({True: "✅", False: "❌"})
        st.dataframe(tabel.rename(columns={"seed": "Seed", "kendaraan": "Kendaraan", "jarak": "Jarak",
                                           "valid": "Valid", "waktu": "Waktu (detik)", "terbaik": "Terbaik"})
                     .style.format({"Jarak": "{:.2f}", "Waktu (detik)": "{:.1f}"}),
                     hide_index=True, use_container_width=True)

    st.markdown("**Konvergensi DA**")
    kiri, kanan = st.columns(2)
    akhir_ils = h["ils"]
    with kiri:
        st.plotly_chart(grafik.konvergensi(h["riwayat"], best["seed"], warna, "kendaraan",
                                           "Jumlah kendaraan",
                                           best["kendaraan"] if akhir_ils else None),
                        theme=None, use_container_width=True)
    with kanan:
        st.plotly_chart(grafik.konvergensi(h["riwayat"], best["seed"], warna, "jarak", "Jarak tempuh",
                                           best["jarak"] if akhir_ils else None),
                        theme=None, use_container_width=True)
    st.caption("Garis menunjukkan solusi terbaik kawanan capung (food source) di setiap iterasi. "
               "Fungsi tujuan F = 5000·E + 1000·K + D memprioritaskan jumlah kendaraan, jadi jarak "
               "bisa naik sesaat ketika jumlah kendaraan turun."
               + (" Titik belah ketupat adalah hasil setelah lapisan bayangan dan ILS akhir." if akhir_ils else ""))

    kiri, kanan = st.columns([2, 3])
    with kiri:
        st.markdown("**Jenis gerak capung**")
        st.plotly_chart(grafik.jenis_gerak(best["gerak"], warna), theme=None, use_container_width=True)
        st.caption("Banyaknya langkah tiap jenis gerak selama iterasi DA (seed terbaik). "
                   "Ini menunjukkan perilaku separation, alignment, cohesion, food, enemy, "
                   "dan Lévy flight benar-benar terjadi.")
    with kanan:
        st.markdown("**Peta rute hasil**")
        routes = [r for r in best["routes"] if r]
        st.plotly_chart(grafik.peta_rute(inst, routes, warna, tinggi=480), theme=None, use_container_width=True)
