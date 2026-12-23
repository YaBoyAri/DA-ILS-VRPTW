"""
======================================================================
 VISUALISASI RUTE - dari hasil yang SUDAH TERSIMPAN (tanpa run ulang DA)
======================================================================
`run experiment.py` sekarang otomatis menyimpan urutan rute tiap
instance ke `hasil/routes/<NAMA_INSTANCE>.json` setiap kali dijalankan
(lihat fungsi save_routes_json). Script ini membaca file JSON itu +
dataset aslinya, lalu menggambar peta rute (PNG) - TANPA perlu
menjalankan ulang Dragonfly Algorithm dari nol.

Ini penting karena `hasil/hasil_dragonfly.csv` hanya berisi ringkasan
angka (jumlah kendaraan, total jarak, gap), bukan urutan kunjungan
tiap kendaraan - jadi tabel CSV itu sendiri TIDAK CUKUP untuk
menggambar peta rute.

Cara pakai:
    # gambar 1 instance
    python visualize_routes.py --data_dir Datasets --routes_dir hasil/routes \
        --instances C101 --out_dir hasil

    # gambar semua instance yang sudah ada JSON rutenya
    python visualize_routes.py --data_dir Datasets --routes_dir hasil/routes --out_dir hasil

    # judul gambar mengikuti --label (default: "DA murni" untuk --method pure,
    # "DA-ILS" untuk --method ils), misalnya untuk hasil Skenario 3:
    python visualize_routes.py --method ils --label "Skenario 3 - DA-ILS akhir" \
        --routes_dir ../hasil/skenario3_DA-ILS_final/routes_ils \
        --out_dir ../hasil/skenario3_DA-ILS_final/gambar

Catatan: jika instance yang diminta BELUM pernah dijalankan lewat
`run experiment.py` (belum ada file JSON-nya di --routes_dir), script
ini tidak bisa menggambarnya - jalankan dulu `run experiment.py`
untuk instance tersebut (cukup sekali, hasilnya akan tersimpan).
======================================================================
"""

import argparse
import glob
import json
import os

from importlib import import_module

# "run experiment.py" punya spasi di namanya sehingga tidak bisa di-`import`
# langsung dengan sintaks biasa; kita muat modulnya lewat importlib.
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location(
    "run_experiment_mod", os.path.join(os.path.dirname(__file__), "run experiment.py")
)
_run_experiment_mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_run_experiment_mod)
plot_routes = _run_experiment_mod.plot_routes

from dragonfly_vrptw import load_instance, BKS_TABLE


def visualize(data_dir, routes_dir, out_dir, instances=None, label="DA murni"):
    os.makedirs(out_dir, exist_ok=True)

    if instances is None:
        files = sorted(glob.glob(os.path.join(routes_dir, "*.json")))
        instances = [os.path.basename(f).replace(".json", "") for f in files]

    if not instances:
        print(f"[!] Tidak ada file rute (.json) ditemukan di {routes_dir}. "
              f"Jalankan dulu 'run experiment.py' untuk instance yang diinginkan.")
        return

    for name in instances:
        json_path = os.path.join(routes_dir, name + ".json")
        csv_path = os.path.join(data_dir, name + ".csv")

        if not os.path.exists(json_path):
            print(f"[!] Lewati {name}: belum ada hasil tersimpan di {json_path} "
                  f"(jalankan 'run experiment.py' untuk instance ini dulu).")
            continue
        if not os.path.exists(csv_path):
            print(f"[!] Lewati {name}: dataset tidak ditemukan di {csv_path}")
            continue

        with open(json_path) as f:
            data = json.load(f)

        inst = load_instance(csv_path)
        bks = BKS_TABLE.get(name)
        gap = (round((data["total_distance"] - bks) / bks * 100, 2) + 0.0) if bks else None

        title = (
            f"Rute {name} ({label})\n"
            f"Kendaraan={data['n_vehicles']}, Jarak={data['total_distance']:.2f}"
            + (f", Gap thd BKS={gap:+.2f}%" if gap is not None else "")
        )
        save_path = os.path.join(out_dir, f"routes_{name}.png")
        plot_routes(inst, data["routes"], title, save_path)
        print(f"[OK] {name}: peta rute disimpan ke {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=_run_experiment_mod.DEFAULT_DATA_DIR,
                         help="Folder berisi file .csv dataset Solomon "
                              "(default: folder 'Datasets' yang satu paket dengan script ini)")
    parser.add_argument("--routes_dir", type=str, default=None,
                         help="Folder berisi file JSON hasil rute (dibuat otomatis oleh "
                              "run experiment.py). Default: 'hasil/routes' (metode pure) "
                              "atau 'hasil/routes_ils' (metode ils), tergantung --method.")
    parser.add_argument("--method", type=str, choices=["pure", "ils"], default="pure",
                         help="Menentukan folder default --routes_dir kalau tidak diisi manual.")
    parser.add_argument("--label", type=str, default=None,
                         help="Nama metode/skenario di judul gambar. Default: 'DA murni' "
                              "untuk --method pure, 'DA-ILS' untuk --method ils.")
    parser.add_argument("--out_dir", type=str, default="hasil",
                         help="Folder tujuan penyimpanan gambar PNG")
    parser.add_argument("--instances", type=str, nargs="*", default=None,
                         help="Daftar instance yang ingin digambar. Kosongkan untuk menggambar SEMUA "
                              "instance yang sudah ada file JSON rutenya di --routes_dir.")
    args = parser.parse_args()

    routes_dir = args.routes_dir or os.path.join(
        "hasil", "routes" if args.method == "pure" else "routes_ils"
    )
    label = args.label or ("DA murni" if args.method == "pure" else "DA-ILS")
    visualize(args.data_dir, routes_dir, args.out_dir, args.instances, label)
