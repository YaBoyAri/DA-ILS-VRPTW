"""
Skrip ini menjalankan dua kelompok pengujian pada Subbab 4.2.4:

  Bagian 1 - Uji fungsional modul (Tabel IV-11, U-01 sampai U-07 dan U-13)
  Bagian 2 - Validasi seluruh solusi akhir yang tersimpan (Tabel IV-12)

Uji U-08 sampai U-12 (halaman antarmuka Streamlit) diperiksa melalui
peramban, sehingga tidak termasuk dalam skrip ini. U-13 (fungsi fitness)
ditambahkan setelah U-12 agar penomoran uji yang sudah dirujuk naskah tetap.

Cara menjalankan (dari folder utama proyek, sejajar dengan app.py):

    python uji_fungsional.py

Skrip tidak mengubah kode algoritma maupun berkas hasil. Keluaran uji
end-to-end (U-07) ditulis ke folder sementara lalu dihapus.
======================================================================
"""

import contextlib
import csv
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile

import numpy as np

# ----------------------------------------------------------------------
# Lokasi folder. Modul inti (dragonfly_vrptw.py) identik pada kode_final
# dan kode_inkremen2, sehingga validator dari kode_final dipakai untuk
# memeriksa hasil ketiga skenario.
# ----------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
KODE_FINAL = os.path.join(ROOT, "kode_final")
DATASET = os.path.join(KODE_FINAL, "Datasets")
HASIL = os.path.join(ROOT, "hasil")
sys.path.insert(0, KODE_FINAL)

from dragonfly_vrptw import (load_instance, vehicle_policy, decode,  # noqa: E402
                             _base_priority, fitness, validate_solution)
# pyrefly: ignore
from dragonfly_optimizer import run_dragonfly  # noqa: E402
# pyrefly: ignore
from local_search import reduce_vehicles_once, solution_fitness  # noqa: E402

# "run experiment.py" memakai spasi pada namanya, jadi dimuat lewat importlib
_spec = importlib.util.spec_from_file_location(
    "run_experiment", os.path.join(KODE_FINAL, "run experiment.py"))
run_experiment = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_experiment)

# Konfigurasi mini untuk U-06 dan U-07 agar uji selesai dalam hitungan detik
KONFIG_MINI = dict(num_agents=6, max_iter=8)
SEED = 42

hasil_uji = []   # (id, modul, lulus, keterangan)


def catat(uid, modul, lulus, ket):
    hasil_uji.append((uid, modul, bool(lulus), ket))
    print(f"[{'LULUS' if lulus else 'GAGAL'}] {uid} {modul}: {ket}")


def muat(nama):
    # Path digabung dengan "/" karena load_instance mengambil nama instance
    # dari bagian setelah "/" terakhir. Dengan os.path.join, path di Windows
    # memakai "\\" sehingga nama instance (dan batas K_max C1/C2) terbaca salah.
    return load_instance(DATASET + "/" + nama + ".csv")


def jarak_total(routes, inst):
    tot = 0.0
    for r in routes:
        jalur = [0] + list(r) + [0]
        tot += sum(inst.dist[a, b] for a, b in zip(jalur[:-1], jalur[1:]))
    return tot


# ======================================================================
# BAGIAN 1 - UJI FUNGSIONAL MODUL
# ======================================================================

def u01_load_instance():
    harapan = {"C101": (200, 1236), "C201": (700, 3390), "R101": (200, 230)}
    ket, lulus = [], True
    for nama, (kap, horizon) in harapan.items():
        inst = muat(nama)
        ok = (inst.n_customers == 100 and inst.capacity == kap
              and inst.due_time[0] == horizon
              and inst.dist.shape == (101, 101)
              and np.allclose(inst.dist, inst.dist.T)
              and np.allclose(np.diag(inst.dist), 0))
        lulus &= ok
        ket.append(f"{nama}: {inst.n_customers} pelanggan, kapasitas {inst.capacity:.0f}, "
                   f"batas depot {inst.due_time[0]:.0f}")
    catat("U-01", "load_instance", lulus,
          "; ".join(ket) + "; matriks 101 x 101 simetris berdiagonal nol")


def u02_vehicle_policy():
    harapan = {"C101": 10, "C205": 3, "R112": None, "RC101": None}
    hasil = {n: vehicle_policy(n)[0] for n in harapan}
    lulus = hasil == harapan
    teks = ", ".join(f"{n}={'bebas' if v is None else v}" for n, v in hasil.items())
    catat("U-02", "vehicle_policy", lulus, f"K_max {teks}")


def u03_decode(n_vektor=40):
    rng = np.random.default_rng(SEED)
    ket, lulus = [], True
    for nama in ("C101", "C201", "R101"):
        inst = muat(nama)
        k_max, vf = vehicle_policy(inst.name)
        prio = _base_priority(inst)
        layak, nv = 0, []
        for _ in range(n_vektor):
            x = rng.uniform(-1, 1, inst.n_customers)
            routes, dist, kend, exc = decode(x, inst, prio, k_max=k_max, vehicles_first=vf)
            ok, _ = validate_solution(routes, inst)
            layak += ok
            nv.append(kend)
        lulus &= (layak == n_vektor)
        ket.append(f"{nama}: {layak}/{n_vektor} layak, {min(nv)}-{max(nv)} kendaraan")
    catat("U-03", "decode", lulus, "; ".join(ket))


def u04_validate_solution():
    inst = muat("C101")
    with open(os.path.join(HASIL, "skenario3_DA-ILS_final", "routes_ils", "C101.json")) as f:
        asli = [list(r) for r in json.load(f)["routes"]]

    ok_asli, _ = validate_solution(asli, inst)

    ganda = [r[:] for r in asli]
    ganda[1].append(ganda[0][0])                        # pelanggan dilayani dua kali
    hilang = [r[:] for r in asli]
    hilang[0] = hilang[0][1:]                           # satu pelanggan tidak dilayani
    gabung = [asli[0] + asli[1]] + [r[:] for r in asli[2:]]   # kapasitas terlampaui
    balik = [asli[0][::-1]] + [r[:] for r in asli[1:]]  # urutan rute dibalik

    rusak = {"pelanggan ganda": ganda, "pelanggan hilang": hilang,
             "rute digabung": gabung, "rute dibalik": balik}
    ditolak = {k: not validate_solution(v, inst)[0] for k, v in rusak.items()}
    lulus = ok_asli and all(ditolak.values())
    catat("U-04", "validate_solution", lulus,
          f"solusi asli {'lolos' if ok_asli else 'DITOLAK'}; "
          + ", ".join(f"{k} {'ditolak' if v else 'LOLOS'}" for k, v in ditolak.items()))


def u05_reduce_vehicles_once():
    rng = np.random.default_rng(SEED)
    ket, lulus = [], True
    for nama in ("C101", "R101"):
        inst = muat(nama)
        k_max, vf = vehicle_policy(inst.name)
        prio = _base_priority(inst)
        for _ in range(2):
            x = rng.uniform(-1, 1, inst.n_customers)
            routes, dist, nv, exc = decode(x, inst, prio, k_max=k_max, vehicles_first=vf)
            f0 = solution_fitness(routes, inst, k_max, vf)[0]
            baru = reduce_vehicles_once(routes, inst)
            f1 = solution_fitness(baru, inst, k_max, vf)[0]
            ok, _ = validate_solution(baru, inst)
            lulus &= ok and f1 <= f0 + 1e-6
            ket.append(f"{nama}: {nv} -> {len(baru)} kendaraan, "
                       f"jarak {dist:.2f} -> {jarak_total(baru, inst):.2f}")
    catat("U-05", "reduce_vehicles_once", lulus, "; ".join(ket))


def u06_reprodusibilitas():
    inst = muat("C101")
    ket, lulus = [], True
    for label, use_ils in (("DA murni", False), ("DA-ILS", True)):
        with contextlib.redirect_stdout(io.StringIO()):
            a = run_dragonfly(inst, seed=SEED, use_ils=use_ils, ils_final_iters=3, **KONFIG_MINI)
            b = run_dragonfly(inst, seed=SEED, use_ils=use_ils, ils_final_iters=3, **KONFIG_MINI)
        sama = a.best_routes == b.best_routes
        lulus &= sama
        ket.append(f"{label} {'identik' if sama else 'BERBEDA'} "
                   f"({a.best_vehicles} kendaraan, {a.best_distance:.2f})")
    catat("U-06", "run_dragonfly", lulus, "; ".join(ket))


def u07_end_to_end():
    folder = tempfile.mkdtemp(prefix="uji_e2e_")
    asli = run_experiment.get_config
    run_experiment.get_config = lambda nama: dict(KONFIG_MINI)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            run_experiment.run_all(DATASET, ["C101"], folder, seed=SEED, plot_instances=["C101"],
                                   method="ils", ils_final_iters=3, n_seeds=2)
        p_csv = os.path.join(folder, "hasil_dragonfly_ils.csv")
        p_json = os.path.join(folder, "routes_ils", "C101.json")
        p_png = os.path.join(folder, "routes_ils_C101.png")
        ada = all(os.path.exists(p) for p in (p_csv, p_json, p_png))
        kolom_harapan = ["instance", "n_vehicles", "total_distance", "bks",
                         "gap_percent", "valid", "runtime_sec", "seed_terbaik"]
        with open(p_csv) as f:
            baris = list(csv.DictReader(f))
        kolom_ok = list(baris[0].keys()) == kolom_harapan
        valid = baris[0]["valid"] == "True"
        lulus = ada and kolom_ok and valid
        catat("U-07", "run_all (end-to-end)", lulus,
              f"CSV, JSON, PNG {'tersimpan' if ada else 'TIDAK LENGKAP'}; "
              f"kolom CSV {'sesuai' if kolom_ok else 'BERBEDA dari'} Tabel III-2; "
              f"solusi {'valid' if valid else 'TIDAK VALID'}")
    finally:
        run_experiment.get_config = asli
        shutil.rmtree(folder, ignore_errors=True)


def u13_fitness():
    # Nilai harapan dihitung manual dari Persamaan II-9 (F = 5000 E + 1000 K + D),
    # bukan dari konstanta di kode, sehingga perubahan bobot ikut terdeteksi.
    ket, lulus = [], True

    # (1) Rumus: E = 0, K = 10, D = 828,94 -> F = 10828,94
    f = fitness(None, 828.94, 10, 0)
    ok = abs(f - 10828.94) < 1e-6
    lulus &= ok
    ket.append(f"rumus {f:.2f} (harapan 10828.94)")

    # (2) Hierarki: 10 kendaraan/jarak 900 lebih baik daripada 11 kendaraan/jarak 850
    ok = fitness(None, 900.0, 10, 0) < fitness(None, 850.0, 11, 0)
    lulus &= ok
    ket.append(f"hierarki kendaraan {'terjaga' if ok else 'RUSAK'}")

    # (3) Penalti K_max pada solusi nyata: solusi C101 skenario 3 (10 rute)
    #     dipecah satu rutenya menjadi dua -> 11 rute, E = 1 terhadap K_max = 10
    inst = muat("C101")
    k_max, vf = vehicle_policy(inst.name)
    with open(os.path.join(HASIL, "skenario3_DA-ILS_final", "routes_ils", "C101.json")) as fj:
        routes = json.load(fj)["routes"]
    f10, d10, nv10 = solution_fitness(routes, inst, k_max, vf)
    r = routes[0]
    pecah = [r[:len(r) // 2], r[len(r) // 2:]] + routes[1:]
    f11, d11, nv11 = solution_fitness(pecah, inst, k_max, vf)
    ok = (nv10 == 10 and abs(f10 - (10 * 1000 + d10)) < 1e-6
          and nv11 == 11 and abs(f11 - (5000 + 11 * 1000 + d11)) < 1e-6)
    lulus &= ok
    ket.append(f"C101 10 rute F={f10:.2f}, 11 rute F={f11:.2f} (penalti 5000 "
               f"{'dikenakan' if ok else 'TIDAK SESUAI'})")

    # (4) Mode vehicles_first=False mengabaikan suku jumlah kendaraan
    ok = abs(fitness(None, 850.0, 11, 0, vehicles_first=False) - 850.0) < 1e-6
    lulus &= ok
    ket.append(f"vehicles_first=False {'sesuai' if ok else 'TIDAK SESUAI'}")

    catat("U-13", "fitness", lulus, "; ".join(ket))


# ======================================================================
# BAGIAN 2 - VALIDASI SELURUH SOLUSI AKHIR YANG TERSIMPAN
# ======================================================================

SKENARIO = [
    ("Inkremen 1 (DA murni)", "skenario1_DA_murni", "hasil_dragonfly.csv", "routes"),
    ("Inkremen 2 (DA-ILS, 1 seed)", "skenario2_DA-ILS_inkremen2", "hasil_dragonfly_ils.csv", "routes_ils"),
    ("Inkremen 3 (DA-ILS, multi-seed)", "skenario3_DA-ILS_final", "hasil_dragonfly_ils.csv", "routes_ils"),
]


def validasi_solusi_akhir():
    rekap = []
    for label, folder, nama_csv, sub in SKENARIO:
        with open(os.path.join(HASIL, folder, nama_csv)) as f:
            tabel = {r["instance"]: r for r in csv.DictReader(f)}
        diperiksa = valid = 0
        pelanggaran = []
        for nama, baris in sorted(tabel.items()):
            inst = muat(nama)
            with open(os.path.join(HASIL, folder, sub, nama + ".json")) as f:
                js = json.load(f)
            routes = js["routes"]
            ok, err = validate_solution(routes, inst)
            n_pelanggan = sum(len(r) for r in routes)
            cocok = (len(routes) == js["n_vehicles"] == int(baris["n_vehicles"])
                     and abs(jarak_total(routes, inst) - js["total_distance"]) < 1e-6
                     and abs(round(js["total_distance"], 2) - float(baris["total_distance"])) < 0.006)
            diperiksa += 1
            if ok and cocok and n_pelanggan == 100:
                valid += 1
            else:
                pelanggaran.append((nama, err if not ok else ["JSON dan CSV tidak cocok"]))
        rekap.append((label, diperiksa, valid, len(pelanggaran)))
        for nama, e in pelanggaran:
            print(f"    !! {label} {nama}: {e}")
    return rekap


# ======================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("BAGIAN 1 - UJI FUNGSIONAL MODUL (Tabel IV-11)")
    print("=" * 70)
    for uji in (u01_load_instance, u02_vehicle_policy, u03_decode, u04_validate_solution,
                u05_reduce_vehicles_once, u06_reprodusibilitas, u07_end_to_end, u13_fitness):
        try:
            uji()
        except Exception as e:  # satu uji gagal tidak menghentikan uji lain
            catat("U-" + uji.__name__[1:3], uji.__name__[4:], False, f"error: {e}")

    print()
    print("=" * 70)
    print("BAGIAN 2 - VALIDASI SOLUSI AKHIR (Tabel IV-12)")
    print("=" * 70)
    rekap = validasi_solusi_akhir()
    print(f"{'Versi kode':<34}{'Diperiksa':>10}{'Valid':>8}{'Pelanggaran':>13}")
    for label, n, v, p in rekap:
        print(f"{label:<34}{n:>10}{v:>8}{p:>13}")
    tot = [sum(x[i] for x in rekap) for i in (1, 2, 3)]
    print(f"{'Jumlah':<34}{tot[0]:>10}{tot[1]:>8}{tot[2]:>13}")

    print()
    n_lulus = sum(1 for h in hasil_uji if h[2])
    semua_ok = n_lulus == len(hasil_uji) and tot[2] == 0
    print(f"Ringkasan: {n_lulus}/{len(hasil_uji)} uji fungsional lulus; "
          f"{tot[1]}/{tot[0]} solusi akhir valid dan konsisten.")
    sys.exit(0 if semua_ok else 1)
