"""
======================================================================
 SKRIPSI: OPTIMASI RUTE PENGANGKUTAN SAMPAH PERKOTAAN
 MENGGUNAKAN METODE DRAGONFLY ALGORITHM (DA) MURNI
======================================================================
Script utama untuk menjalankan eksperimen:
  1. Membaca seluruh file dataset (.csv format Solomon) pada folder
     yang ditentukan.
  2. Menjalankan Dragonfly Algorithm MURNI (tanpa hibridisasi VNS)
     pada tiap instance.
  3. Memvalidasi ulang setiap solusi akhir (jaminan feasibility).
  4. Menyimpan tabel hasil (jumlah kendaraan, total jarak, gap
     terhadap BKS) ke file CSV, mengikuti format Tabel 6-8 pada
     paper acuan.
  5. Menggambar peta rute untuk instance yang dipilih (mirip Fig. 3,
     5, 7 pada paper acuan).

Cara pakai (contoh):
    python run_experiment.py --data_dir "Dataset Solomon/Dataset" \
        --instances C101 C103 C104 C201 C204 R101 R104 \
        --out_dir hasil

Untuk menjalankan SEMUA 29 instance (C1+C2+R1, sama seperti paper
acuan), cukup jalankan tanpa --instances:
    python run_experiment.py --data_dir "Dataset Solomon/Dataset" --out_dir hasil

Catatan: dataset C2 dan R1/RC menggunakan mekanisme reduksi armada
yang lebih berat secara komputasi (cheapest-feasible-insertion penuh)
sehingga butuh waktu lebih lama per instance dibanding C1. Silakan
sesuaikan num_agents/max_iter bila ingin proses lebih cepat (dengan
konsekuensi kualitas solusi sedikit menurun) atau lebih optimal
(dengan konsekuensi waktu proses lebih lama).
======================================================================
"""

import argparse
import glob
import json
import os
import time
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dragonfly_vrptw import load_instance, validate_solution, BKS_TABLE
from dragonfly_optimizer import run_dragonfly


# ----------------------------------------------------------------------
# Konfigurasi default jumlah agent & iterasi PER KELAS dataset.
# C2 & R/RC lebih berat secara komputasi (mekanisme reduksi armada
# penuh) sehingga default-nya dibuat lebih hemat waktu. Silakan
# dinaikkan (mis. mendekati Table 2 pada paper acuan: C1/C2 = 40
# agent x 300 iterasi, R1 = 120 agent x 1000 iterasi) apabila waktu
# komputasi yang tersedia mencukupi.
# ----------------------------------------------------------------------
DEFAULT_CONFIG = {
    "C1": dict(num_agents=30, max_iter=150),
    "C2": dict(num_agents=25, max_iter=80),
    "R":  dict(num_agents=25, max_iter=100),
    "RC": dict(num_agents=25, max_iter=100),
}


DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Datasets")


def get_config(instance_name: str):
    tag = instance_name.upper()
    if tag.startswith("C1"):
        return DEFAULT_CONFIG["C1"]
    if tag.startswith("C2"):
        return DEFAULT_CONFIG["C2"]
    if tag.startswith("RC"):
        return DEFAULT_CONFIG["RC"]
    return DEFAULT_CONFIG["R"]


def plot_routes(inst, routes, title, save_path, annotate=True):
    """
    Gambar peta rute lengkap dengan:
      - Tiap rute diberi warna berbeda + panah arah tempuh (depot -> TPS -> ... -> depot)
      - Nomor pelanggan/TPS diberi label di sebelah titiknya
      - Depot digambar sebagai kotak merah terpisah dari titik pelanggan
      - Ringkasan (jumlah kendaraan, total jarak, load per rute) di title/legend
    """
    fig, ax = plt.subplots(figsize=(8, 7))
    cmap = plt.get_cmap("tab20")

    for i, route in enumerate(routes):
        pts = [0] + route + [0]
        xs = inst.coords[pts, 0]
        ys = inst.coords[pts, 1]
        color = cmap(i % 20)
        load = sum(inst.demand[c] for c in route)

        ax.plot(xs, ys, "-o", color=color, markersize=4, linewidth=1.3,
                label=f"Rute {i + 1} ({len(route)} TPS, muatan {load:.0f}/{inst.capacity:.0f})")

        # panah arah tempuh di tiap segmen, supaya urutan kunjungan terlihat
        for k in range(len(pts) - 1):
            x0, y0 = inst.coords[pts[k]]
            x1, y1 = inst.coords[pts[k + 1]]
            ax.annotate(
                "", xy=((x0 + x1) / 2 + (x1 - x0) * 0.001, (y0 + y1) / 2 + (y1 - y0) * 0.001),
                xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, shrinkA=6, shrinkB=6),
            )

    if annotate:
        for c in range(1, inst.n_customers + 1):
            x, y = inst.coords[c]
            ax.annotate(str(c), (x, y), fontsize=6, xytext=(3, 3),
                        textcoords="offset points", color="dimgray")

    ax.scatter(*inst.coords[0], c="red", s=160, marker="s", zorder=5, label="Depot (TPA)")
    ax.set_title(title)
    ax.set_xlabel("Koordinat X")
    ax.set_ylabel("Koordinat Y")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(fontsize=6, ncol=1, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_routes_json(name, routes, n_vehicles, total_distance, save_path):
    """
    Simpan hasil rute (bukan cuma ringkasan angka) ke JSON, supaya peta
    rute bisa digambar ulang kapan saja lewat `visualize_routes.py`
    TANPA perlu menjalankan ulang Dragonfly Algorithm dari nol.
    """
    with open(save_path, "w") as f:
        json.dump({
            "instance": name,
            "n_vehicles": n_vehicles,
            "total_distance": total_distance,
            "routes": routes,
        }, f, indent=2)


def run_dragonfly_best_of_n(inst, base_seed, n_seeds, use_ils, ils_final_iters, cfg):
    """
    Jalankan run_dragonfly N kali dengan seed berbeda (base_seed, base_seed+1,
    ..., base_seed+N-1), lalu kembalikan hasil TERBAIK secara hierarkis
    (jumlah kendaraan paling sedikit dulu, baru jarak terpendek).

    Alasan: DA+ILS bersifat stokastik - topologi rute yang terbentuk bisa
    beda signifikan antar seed (lihat catatan analisis: beberapa instance
    kelas R kadang mentok di struktur rute yang sangat padat jadwalnya
    sehingga TIDAK ADA satu rute pun yang bisa dihapus lagi walau sudah
    dicoba restrukturisasi lokal - kemungkinan hasil ini spesifik ke satu
    seed/trayektori DA tertentu, bukan batas keras dari metodenya). Mencoba
    beberapa seed dan mengambil yang terbaik adalah praktik standar untuk
    algoritma metaheuristik stokastik.
    """
    best_res = None
    all_runtime = 0.0
    per_seed = []   # hasil setiap seed, untuk rata-rata & simpangan baku (Bab V)
    for i in range(n_seeds):
        s = base_seed + i
        res = run_dragonfly(inst, seed=s, verbose=False, use_ils=use_ils,
                             ils_final_iters=ils_final_iters, **cfg)
        all_runtime += res.runtime_sec
        ok, _ = validate_solution(res.best_routes, inst)
        per_seed.append(dict(seed=s, n_vehicles=res.best_vehicles,
                             total_distance=round(res.best_distance, 2),
                             valid=ok, runtime_sec=round(res.runtime_sec, 1)))
        print(f"      seed {s}: kendaraan={res.best_vehicles}  jarak={res.best_distance:.2f}  "
              f"waktu={res.runtime_sec:.1f}s", flush=True)
        if best_res is None or (res.best_vehicles, res.best_distance) < \
                (best_res.best_vehicles, best_res.best_distance):
            best_res = res
            best_res.seed_used = s
    best_res.runtime_sec = all_runtime  # waktu total semua seed, bukan cuma yang terbaik
    best_res.per_seed = per_seed
    return best_res


def run_all(data_dir, instances, out_dir, seed=42, plot_instances=None,
            method="pure", ils_final_iters=30, n_seeds=1):
    os.makedirs(out_dir, exist_ok=True)
    # hasil metode "pure" dan "ils" disimpan terpisah (file & folder beda)
    # supaya tabel baseline DA murni yang sudah ada TIDAK tertimpa saat
    # Anda menjalankan varian DA+ILS untuk perbandingan.
    tag = "" if method == "pure" else "_ils"
    routes_dir = os.path.join(out_dir, f"routes{tag}")
    os.makedirs(routes_dir, exist_ok=True)
    plot_instances = plot_instances or []
    plot_all = len(plot_instances) == 1 and plot_instances[0].lower() == "all"
    use_ils = (method == "ils")

    if instances is None:
        files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
        instances = [os.path.basename(f).replace(".csv", "") for f in files
                     if os.path.basename(f).replace(".csv", "") in BKS_TABLE]
        if not instances:
            instances = [os.path.basename(f).replace(".csv", "") for f in files]

    results = []
    for name in instances:
        csv_path = os.path.join(data_dir, name + ".csv")
        if not os.path.exists(csv_path):
            print(f"[!] Lewati {name}: file tidak ditemukan di {csv_path}")
            continue

        inst = load_instance(csv_path)
        cfg = get_config(name)
        seed_note = f", {n_seeds} seed" if n_seeds > 1 else ""
        print(f"=== {name} [{method}]  (agents={cfg['num_agents']}, iter={cfg['max_iter']}{seed_note}) ===")

        t0 = time.time()
        if n_seeds > 1:
            res = run_dragonfly_best_of_n(inst, seed, n_seeds, use_ils, ils_final_iters, cfg)
        else:
            res = run_dragonfly(inst, seed=seed, verbose=False, use_ils=use_ils,
                                 ils_final_iters=ils_final_iters, **cfg)
        runtime = time.time() - t0

        is_valid, errors = validate_solution(res.best_routes, inst)
        bks = BKS_TABLE.get(name)
        gap = ((res.best_distance - bks) / bks * 100) if bks else None
        seed_used = getattr(res, "seed_used", seed)

        print(f"    kendaraan={res.best_vehicles:3d}  jarak={res.best_distance:9.2f}  "
              f"BKS={bks}  gap={f'{gap:+.2f}%' if gap is not None else '-'}  "
              f"valid={is_valid}  waktu={runtime:.1f}s"
              + (f"  seed_terbaik={seed_used}" if n_seeds > 1 else ""))
        if not is_valid:
            print(f"    !! PELANGGARAN DITEMUKAN: {errors}")

        results.append(dict(
            instance=name, n_vehicles=res.best_vehicles,
            total_distance=round(res.best_distance, 2),
            bks=bks, gap_percent=round(gap, 2) if gap is not None else "",
            valid=is_valid, runtime_sec=round(runtime, 1),
            seed_terbaik=seed_used if n_seeds > 1 else seed,
        ))

        # Hasil setiap seed disimpan ke hasil_per_seed{tag}.csv (ditambah baris
        # demi baris agar tetap tersimpan walau eksekusi terhenti di tengah).
        if n_seeds > 1:
            ps_csv = os.path.join(out_dir, f"hasil_per_seed{tag}.csv")
            baru = not os.path.exists(ps_csv)
            with open(ps_csv, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["instance", "seed", "n_vehicles", "total_distance",
                                                  "bks", "gap_percent", "valid", "runtime_sec"])
                if baru:
                    w.writeheader()
                for r in res.per_seed:
                    g = round((r["total_distance"] - bks) / bks * 100, 2) if bks else ""
                    w.writerow(dict(instance=name, bks=bks, gap_percent=g, **r))

        # Rute selalu disimpan sebagai JSON (bukan cuma saat --plot), agar
        # peta rute untuk instance mana pun bisa digambar belakangan lewat
        # `visualize_routes.py` tanpa perlu menjalankan ulang DA (yang bisa
        # makan waktu menit-jam per instance).
        save_routes_json(
            name, res.best_routes, res.best_vehicles, res.best_distance,
            os.path.join(routes_dir, f"{name}.json"),
        )

        if plot_all or name in plot_instances:
            label = "DA murni" if method == "pure" else "DA+ILS"
            plot_routes(
                inst, res.best_routes,
                f"Rute Pengangkutan Sampah - {name} ({label})\n"
                f"Kendaraan={res.best_vehicles}, Jarak={res.best_distance:.2f}",
                os.path.join(out_dir, f"routes{tag}_{name}.png"),
            )

    # simpan tabel hasil (nama file beda per metode, tidak saling menimpa)
    out_csv = os.path.join(out_dir, f"hasil_dragonfly{tag}.csv")
    if results:
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"\nTabel hasil disimpan ke: {out_csv}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR,
                         help="Folder berisi file .csv dataset Solomon "
                              "(default: folder 'Datasets' yang satu paket dengan script ini)")
    parser.add_argument("--instances", type=str, nargs="*", default=None,
                         help="Daftar nama instance (mis. C101 C201 R101). "
                              "Kosongkan untuk menjalankan semua instance "
                              "C1/C2/R1 (29 instance, sama seperti paper acuan).")
    parser.add_argument("--out_dir", type=str, default="hasil")
    parser.add_argument("--seed", type=int, default=42,
                         help="Seed awal. Kalau --n_seeds > 1, seed yang dicoba adalah "
                              "--seed, --seed+1, ..., --seed+n_seeds-1.")
    parser.add_argument("--n_seeds", type=int, default=1,
                         help="Jumlah seed yang dicoba per instance; hasil TERBAIK "
                              "(kendaraan paling sedikit, baru jarak terpendek) yang disimpan. "
                              "Berguna terutama untuk kelas R/RC yang kadang mentok di satu "
                              "topologi rute per seed (lihat catatan di run_dragonfly_best_of_n).")
    parser.add_argument("--method", type=str, choices=["pure", "ils"], default="pure",
                         help="'pure' = DA murni (baseline, default). "
                              "'ils' = hibridisasi DA+ILS (local search + double-bridge perturbation).")
    parser.add_argument("--ils_iters", type=int, default=30,
                         help="Jumlah iterasi ILS penuh (perturb+local search) di tahap "
                              "intensifikasi akhir. Hanya berlaku jika --method ils.")
    parser.add_argument("--plot", type=str, nargs="*", default=[],
                         help="Nama instance yang rute-nya ingin digambar (PNG). "
                              "Isi 'all' untuk menggambar SEMUA instance yang diproses.")
    args = parser.parse_args()

    run_all(args.data_dir, args.instances, args.out_dir, args.seed, args.plot,
            method=args.method, ils_final_iters=args.ils_iters, n_seeds=args.n_seeds)
