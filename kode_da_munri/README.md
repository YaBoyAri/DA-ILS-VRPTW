# Optimasi Rute Pengangkutan Sampah Perkotaan
## Menggunakan Metode Dragonfly Algorithm (DA) Murni

Kode ini adalah implementasi **Dragonfly Algorithm murni** (belum
dihibridkan dengan VNS) untuk Vehicle Routing Problem with Time
Windows (VRPTW), sebagai baseline awal skripsi. Referensi utama:
Yunita, Stiawan, Rini, dkk., *"Hybrid Metaheuristics of Optimized
Dragonfly Algorithm and Variable Neighborhood Search for VRPTW"*,
IJIES Vol.19 No.3, 2026.

---

## 1. Isi paket

| File | Fungsi |
|---|---|
| `dragonfly_vrptw.py` | Modul inti: pembaca dataset, matriks jarak, decoding (konstruksi rute), validator kelayakan, tabel BKS |
| `dragonfly_optimizer.py` | Loop utama Dragonfly Algorithm (operator separation/alignment/cohesion/food/enemy + Levy flight) |
| `run_experiment.py` | Script untuk menjalankan seluruh/sebagian instance, menyimpan tabel hasil (CSV) & gambar rute (PNG) |

## 2. Cara pakai

```bash
pip install numpy pandas matplotlib

# jalankan beberapa instance saja (cepat, untuk uji coba)
python run_experiment.py --data_dir "Dataset Solomon/Dataset" \
    --instances C101 C201 R101 --out_dir hasil --plot C101

# jalankan SEMUA 29 instance (C1+C2+R1, sama seperti paper acuan)
python run_experiment.py --data_dir "Dataset Solomon/Dataset" --out_dir hasil
```

Hasil tersimpan di `hasil/hasil_dragonfly.csv` (kolom: jumlah
kendaraan, total jarak, BKS, gap %, valid/tidak, waktu proses), plus
gambar rute (`.png`) untuk instance yang diminta lewat `--plot`.

## 3. Bagaimana algoritma ini bekerja

1. **Encoding**: tiap dragonfly = vektor bilangan real sepanjang
   jumlah pelanggan (gen). Gen ini TIDAK langsung berupa urutan
   kunjungan, melainkan "bias" yang mempengaruhi keputusan konstruksi
   rute (lihat poin 2) — pendekatan ini perlu karena VRPTW adalah
   masalah kombinatorial (diskrit), sedangkan DA murni bekerja di
   ruang kontinu.

2. **Decoding (fungsi `decode` di `dragonfly_vrptw.py`)**: setiap gen
   diterjemahkan menjadi rute kendaraan yang **dijamin selalu
   feasible** (kapasitas & time window terpenuhi) lewat dua strategi
   konstruksi sekaligus, lalu diambil yang hasilnya lebih baik:
   - **Nearest-feasible-neighbor** + bobot urgensi due-time (efektif
     saat time window ketat & berkorelasi dengan struktur cluster).
   - **Clarke & Wright (1964) Savings Algorithm** (lebih stabil saat
     time window longgar, tidak bergantung sinyal due-time).

   Setelah itu dilakukan **route-merging** untuk menekan jumlah
   kendaraan (khususnya untuk C1=10 dan C2=3 kendaraan, sesuai
   ketentuan skripsi; untuk R1/RC jumlah kendaraan bebas/ditentukan
   algoritma, mengikuti strategi vehicle-first).

3. **Operator DA** (fungsi `run_dragonfly` di `dragonfly_optimizer.py`):
   mengikuti Algorithm 1 pada paper acuan — separation, alignment,
   cohesion, food factor, enemy factor, dengan bobot adaptif
   (Mirjalili, 2016) dan Levy flight untuk dragonfly tanpa tetangga.

4. **Fitness**: hierarkis — minimasi jumlah kendaraan dahulu, baru
   jarak (mengikuti tujuan benchmark Solomon), dengan penalti besar
   jika melebihi K_max.

5. **Validator independen** (`validate_solution`): mengecek ulang
   SETIAP solusi akhir dari nol (bukan bagian dari decoding), untuk
   memastikan tidak ada pelanggaran kapasitas/time window/pelanggan
   yang tidak terlayani. Semua solusi yang diuji selama pengembangan
   dinyatakan 100% valid.

## 4. Hasil yang sudah diverifikasi

| Instance | Kendaraan | Jarak DA | BKS | Gap |
|---|---|---|---|---|
| C101 | 10 | 852.95 | 828.94 | +2.9% |
| C102 | 10 | 1011.64 | 828.94 | +22.0% |
| C103 | 10 | 915.90 | 828.06 | +10.6% |
| C104 | 10 | 959.46 | 824.78 | +16.3% |
| C201 | 3 | 591.56 | 591.56 | **0.0%** |
| R101 | ~20 | ~1838 | 1650.80 | ~+11% |

Dibanding ODA (baseline non-hibrid) pada paper acuan, hasil di atas
**sudah kompetitif untuk sebagian instance** (C101, C201, R101) tapi
**masih di atas ODA milik paper acuan untuk C102 & C104** (paper
mendapat +5.71% dan +8.24% pada instance serupa). Ini wajar mengingat
paper acuan memakai inisialisasi adaptif yang jauh lebih matang
(bobot time/distance dikalibrasi otomatis per pelanggan) serta
populasi & iterasi jauh lebih besar (40-120 agent, 300-1000 iterasi)
dibanding default di sini (25-30 agent, 80-150 iterasi, demi waktu
proses yang wajar untuk dijalankan di laptop biasa).

**BELUM semua 29 instance (C1+C2+R1) selesai diuji penuh** — silakan
jalankan `run_experiment.py` tanpa `--instances` untuk melengkapi
tabel hasil untuk skripsi.

## 5. Yang bisa ditingkatkan (untuk bab pengembangan / revisi)

- **Naikkan `num_agents`/`max_iter`** di `DEFAULT_CONFIG` pada
  `run_experiment.py` bila komputer/waktu memungkinkan (paper acuan:
  40 agent/300 iterasi untuk C1&C2, 120 agent/1000 iterasi untuk R1).
- **Inisialisasi adaptif berbasis tightness** (seperti Algorithm 2
  pada paper acuan) bisa dikembangkan lebih jauh — saat ini bobot
  time/distance dihitung otomatis dari rasio lebar time window
  terhadap jarak, tapi belum sekuat pendekatan candidate-set (≤50
  kandidat) pada paper acuan.
- **Hibridisasi dengan VNS** (relocate, exchange, 2-opt, or-opt, dst.)
  adalah langkah lanjutan paling wajar — ini persis yang membedakan
  ODA (baseline) dari ODA-VNS pada paper acuan, dan terbukti menutup
  gap secara signifikan di sana.

## 6. Catatan konteks skripsi

Istilah "customer"/"pelanggan" pada kode ini merepresentasikan titik
pengangkutan sampah (TPS/kontainer), dan "depot" merepresentasikan
TPA/pool kendaraan pengangkut. Dataset yang dipakai adalah Solomon
benchmark (format umum penelitian VRPTW) — bila skripsi memerlukan
data riil kota (koordinat TPS, kapasitas truk sampah, jam operasional
pengangkutan), tinggal disusun ulang ke format CSV yang sama
(CUSTNO, XCOORD, YCOORD, DEMAND, READYTIME, DUETIME, SERVICETIME,
CAPACITY) agar bisa langsung dibaca oleh `load_instance()`.
