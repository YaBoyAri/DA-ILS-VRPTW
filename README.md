# Proyek Skripsi: Hibridisasi Dragonfly Algorithm dan Iterated Local Search untuk VRPTW

Paket ini berisi kode akhir yang menghasilkan angka di BAB V, beserta hasil Skenario 1–3.
Kode algoritma dan pengendali eksperimen tidak diubah sedikit pun dari versi yang dipakai
untuk eksperimen. Satu-satunya perubahan ada di `visualize_routes.py` (judul gambar, lihat
Langkah 5), yang hanya menggambar dari JSON dan tidak memengaruhi angka hasil.

## 1. Isi paket

```
Proyek_Skripsi_DA-ILS_VRPTW/
├── README.md                  ← panduan ini
├── jalankan_skenario.bat      ← menjalankan Skenario 1, 2, 3 berurutan (Windows)
├── kode_final/                ← kode akhir: DA murni (Skenario 1) dan DA-ILS akhir (Skenario 3)
│   ├── dragonfly_vrptw.py     ← modul inti
│   ├── dragonfly_optimizer.py ← iterasi DA (Mirjalili, 2016)
│   ├── local_search.py        ← pencarian lokal, penghapusan rute, ILS
│   ├── run experiment.py      ← pengendali eksperimen (CLI)
│   ├── visualize_routes.py    ← gambar ulang peta rute dari JSON
│   └── Datasets/              ← 56 instance Solomon (CSV); yang dipakai C1, C2, R1
├── kode_inkremen2/            ← versi inkremen 2 (Skenario 2), tanpa penghapusan rute
└── hasil/
    ├── skenario1_DA_murni/            ← CSV ringkasan + rute JSON 29 instance
    ├── skenario2_DA-ILS_inkremen2/
    └── skenario3_DA-ILS_final/        ← kolom seed_terbaik = seed (42–46) yang menang
```

Perbedaan `kode_final` dan `kode_inkremen2` hanya ada di **satu baris** pada
`dragonfly_optimizer.py`. Lapisan bayangan (*shadow*) di inkremen 2 memanggil
`local_search()`, sedangkan versi final memanggil `reduce_vehicles_once()`.
Selain itu, `local_search.py` di inkremen 2 belum memiliki fungsi
`try_eliminate_route` dan `reduce_vehicles_once`. Inilah isi Inkremen 3 di Tabel IV-1.

## 2. Urutan membaca kode (disarankan)

Ikuti alur satu kali eksperimen (sama dengan Gambar IV-1):

### Langkah 1 — `run experiment.py` (pengendali)
| Bagian | Baris | Isi |
|---|---|---|
| `DEFAULT_CONFIG`, `get_config` | 60–80 | Jumlah capung dan iterasi per kelas: C1 30×150, C2 25×80, R 25×100 (Tabel III-4) |
| `run_dragonfly_best_of_n` | 146 | Menjalankan beberapa seed, mengambil hasil terbaik secara hierarkis (NV dulu, lalu jarak) |
| `run_all` | 184 | Loop seluruh instance: baca CSV → jalankan DA → validasi → simpan CSV/JSON/PNG |
| `plot_routes`, `save_routes_json` | 82, 131 | Keluaran peta rute dan berkas rute |

### Langkah 2 — `dragonfly_vrptw.py` (modul inti)
| Bagian | Baris | Isi | Di naskah |
|---|---|---|---|
| `load_instance` | 55 | Membaca CSV Solomon, membuat matriks jarak Euclidean | 4.2.2.2 |
| `vehicle_policy` | 69 | K_max: C1 = 10, C2 = 3, R1 = bebas | Batasan masalah |
| `decode` | 118 | Vektor posisi capung → rute. Mencoba dua konstruksi lalu ambil yang terbaik | Gambar IV-2 |
| `_decode_nn` | 150 | Konstruksi nearest neighbor dengan urgensi jendela waktu | Pers. IV-1 s.d. IV-3 |
| `_decode_savings` | 249 | Konstruksi savings (Clarke dan Wright) yang dibias gen capung | Pers. IV-4 (dasarnya Pers. II-10) |
| `fitness` | 478 | F = 5000·E + 1000·K + D (kelebihan kendaraan, jumlah kendaraan, jarak) | Pers. IV-5 |
| `validate_solution` | 488 | Memeriksa kapasitas, jendela waktu, dan setiap pelanggan dilayani sekali | 4.2.4.3 |
| `BKS_TABLE` | 540 | Nilai BKS dari SINTEF untuk menghitung gap (Pers. II-9) | 2.2.3 |

### Langkah 3 — `dragonfly_optimizer.py` (iterasi DA, inti skripsi)
`run_dragonfly` (baris 65) adalah implementasi Algoritma IV-1. Yang perlu diperhatikan:
- **Radius tetangga** membesar: r = (ub−lb)/4 + (ub−lb)·2t/T, dari 0,5 ke 4,5 (Pers. IV-6).
- **Tetangga** dihitung per dimensi: |X_i,d − X_j,d| ≤ r di setiap dimensi.
- **Lima perilaku**: separation, alignment, cohesion, food, enemy (Pers. II-11 s.d. II-15).
  Food dan enemy hanya berpengaruh bila berada di dalam radius.
- **Bobot**: w turun 0,9 → 0,4; m turun 0,1 → 0 pada T/2 (Tabel III-4).
- **Lévy flight**: `levy_mirjalili` (baris 54), dipakai untuk capung tanpa tetangga: X = X + Lévy·X.
- **use_ils=True**: setiap iterasi, solusi terbaik diperbaiki di lapisan bayangan
  (baris 9–10 Algoritma IV-1), lalu di akhir dipanggil `ils_refine` (baris 20).
- Atribut `result.gerak` menghitung berapa kali tiap jenis gerak terjadi. Ini berguna
  untuk melihat bahwa kawanan benar-benar bekerja.

### Langkah 4 — `local_search.py` (pasangan hibrid)
| Fungsi | Baris | Isi | Di naskah |
|---|---|---|---|
| `two_opt_route` | 53 | 2-opt di dalam satu rute | 2.2.7 |
| `or_opt_pass` | 81 | Memindah rantai 1–3 pelanggan | 2.2.7 |
| `exchange_pass` | 130 | Menukar pelanggan antarrute | 2.2.7 |
| `local_search` | 179 | Gabungan ketiganya, paling banyak 25 putaran | Gambar IV-6 |
| `try_eliminate_route` | 242 | Mencoba membubarkan satu rute dan menyisipkan pelanggannya ke rute lain | Gambar IV-5 |
| `reduce_vehicles_once` | 277 | Mencoba menghapus rute terpendek (dipakai di lapisan bayangan) | Inkremen 3 |
| `perturb_double_bridge` | 308 | Perturbasi double-bridge | 2.2.8 |
| `ils_refine` | 358 | ILS akhir: perturbasi → pencarian lokal → terima bila lebih baik | Gambar IV-4, Algoritma IV-3 |

### Langkah 5 — `visualize_routes.py`
Membaca `routes/*.json` dan menggambar ulang peta tanpa menjalankan algoritma.
Judul gambar diatur dengan `--label` (sebelumnya judulnya selalu "DA murni", apa pun
skenarionya). Contoh menggambar ulang hasil tiap skenario, dari folder `kode_final`:

```bash
python visualize_routes.py --method pure --label "Skenario 1 - DA murni" --routes_dir ../hasil/skenario1_DA_murni/routes --out_dir ../hasil/skenario1_DA_murni/gambar
python visualize_routes.py --method ils --label "Skenario 2 - DA-ILS inkremen 2" --routes_dir ../hasil/skenario2_DA-ILS_inkremen2/routes_ils --out_dir ../hasil/skenario2_DA-ILS_inkremen2/gambar
python visualize_routes.py --method ils --label "Skenario 3 - DA-ILS akhir" --routes_dir ../hasil/skenario3_DA-ILS_final/routes_ils --out_dir ../hasil/skenario3_DA-ILS_final/gambar
```

## 3. Cara menjalankan

Persiapan (sekali saja):
```bash
pip install numpy pandas matplotlib
```

Contoh cepat (satu instance, beberapa detik sampai menit):
```bash
cd kode_final
python "run experiment.py" --method pure --instances C101 --out_dir coba --plot C101
python "run experiment.py" --method ils  --instances C101 --out_dir coba --plot C101
```

Opsi `run experiment.py`:
| Opsi | Arti |
|---|---|
| `--method pure` / `ils` | DA murni atau DA-ILS |
| `--instances C101 R101 ...` | Hanya instance tertentu (kosong = semua C1, C2, R1) |
| `--seed 42` | Seed awal |
| `--n_seeds 5` | Jalankan seed 42…46 dan ambil yang terbaik (Skenario 3); hasil tiap seed disimpan di `hasil_per_seed_ils.csv` |
| `--ils_iters 30` | Jumlah iterasi ILS akhir |
| `--out_dir hasil` | Folder keluaran |
| `--plot all` atau `--plot C101 R101` | Simpan peta rute PNG |

Menjalankan seluruh skenario seperti di BAB V (Windows): klik dua kali
`jalankan_skenario.bat`. Proses ini makan waktu lama, sekitar 18–19 jam total
(Skenario 3 paling lama karena lima seed), dan PC sebaiknya tidak dipakai berat.

## 4. Hubungan dengan skenario di BAB V

| Skenario | Folder kode | Perintah | Hasil di paket |
|---|---|---|---|
| 1. DA murni | `kode_final` | `--method pure --seed 42` | `hasil/skenario1_DA_murni` |
| 2. DA-ILS inkremen 2 | `kode_inkremen2` | `--method ils --seed 42` | `hasil/skenario2_DA-ILS_inkremen2` |
| 3. DA-ILS akhir | `kode_final` | `--method ils --seed 42 --n_seeds 5` | `hasil/skenario3_DA-ILS_final` |
| 4. DA-VNS | — | Tidak dijalankan; angka diambil dari Yunita et al. (2026) | — |

Rata-rata gap: S1 C1 5,18% / C2 7,93% / R1 10,14%; S2 0,59% / 0,35% / 2,35%;
S3 0,07% / 0,16% / 1,41%.

## 5. Catatan saat membaca kode

- **Sisa istilah lama.** Beberapa komentar dan label grafik masih memakai istilah
  versi awal proyek: judul "Optimasi Rute Pengangkutan Sampah", "DA MURNI (belum
  dihibridkan dengan VNS)" di kepala berkas, serta label "TPS"/"Depot (TPA)" pada
  peta rute. Maksudnya pelanggan dan depot. Logika algoritma tidak terpengaruh.
- **`levy_flight` di `dragonfly_vrptw.py` (baris 552) tidak dipakai lagi.** Versi
  final memakai `levy_mirjalili` di `dragonfly_optimizer.py`.
- **Reprodusibilitas.** Dengan seed yang sama, hasilnya identik di komputer lain
  (sudah diuji, misalnya C104 = 889,40). Waktu komputasi tentu berbeda.

## 6. Aplikasi Streamlit (untuk sidang)

Aplikasi web untuk menampilkan hasil dan menjalankan algoritma secara langsung.
Aplikasi ini hanya **mengimpor** kode di `kode_final/` dan `kode_inkremen2/`; tidak ada
satu baris pun kode algoritma yang diubah.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi terbuka di browser (`http://localhost:8501`). Isinya empat halaman:

| Halaman | Isi |
|---|---|
| Ringkasan hasil | Rata-rata gap per kelas dan per instance untuk Skenario 1–3, total kendaraan, waktu komputasi. Dibaca dari `hasil/`. |
| Peta rute | Peta rute DA murni dan DA-ILS berdampingan untuk instance yang sama, dengan warna dan keterangan berbeda untuk tiap rute; satu rute bisa disorot beserta urutan kunjungannya. |
| Validasi solusi | Hasil `validate_solution`, muatan tiap rute, dan jadwal kunjungan terhadap jendela waktu tiap pelanggan. |
| Demo langsung | Menjalankan DA murni / DA-ILS inkremen 2 / DA-ILS akhir pada satu instance, lalu menampilkan kurva konvergensi, jenis gerak capung, dan peta rute. |

Pengaturan demo:
- **Cepat**: kawanan kecil, selesai dalam ±3–30 detik untuk C1 dan R1 (C2 pada Skenario 3 ±1 menit). Untuk dipakai saat sidang.
- **Sesuai naskah**: konfigurasi BAB V dengan seed 42. Hasilnya identik dengan angka di `hasil/` (misalnya C101 DA murni = 10 kendaraan, 852,95), tetapi butuh waktu menit sampai puluhan menit.
- **Atur sendiri**: jumlah capung, iterasi, iterasi ILS, seed, dan jumlah seed bebas diatur.

Halaman awal bisa langsung dibuka lewat alamat, misalnya `http://localhost:8501/?halaman=rute`
(`ringkasan`, `rute`, `validasi`, `demo`).
