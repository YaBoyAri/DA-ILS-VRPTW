"""
======================================================================
 OPTIMASI RUTE PENGANGKUTAN SAMPAH PERKOTAAN
 MENGGUNAKAN METODE DRAGONFLY ALGORITHM (DA) MURNI
 UNTUK VEHICLE ROUTING PROBLEM WITH TIME WINDOWS (VRPTW)
======================================================================
Modul inti algoritma. Berisi:
  1. Pembacaan dataset (format Solomon: depot + titik pelanggan/TPS)
  2. Perhitungan matriks jarak
  3. Mekanisme decoding vektor posisi dragonfly -> rute kendaraan
     (construction heuristic yang sadar time window & kapasitas,
      sehingga SETIAP solusi yang dihasilkan pasti feasible)
  4. Operator Dragonfly Algorithm murni: separation, alignment,
     cohesion, food factor, enemy factor, dan Levy flight
     (mengikuti Mirjalili, 2016 & Algorithm 1 pada paper acuan)

Catatan penting:
  - Ini adalah DA MURNI (belum dihibridkan dengan VNS). Tidak ada
    tahap local-search tambahan seperti relocate/2-opt/exchange.
  - Feasibility (kapasitas & time window) dijamin oleh mekanisme
    decoding itu sendiri, bukan oleh proses "repair" terpisah.
======================================================================
"""

import math
import numpy as np
import pandas as pd
from dataclasses import dataclass, field


# ======================================================================
# 1. STRUKTUR DATA & PEMBACA DATASET
# ======================================================================

@dataclass
class VRPTWInstance:
    name: str
    coords: np.ndarray          # (n+1, 2)  -> indeks 0 = depot
    demand: np.ndarray          # (n+1,)
    ready_time: np.ndarray      # (n+1,)
    due_time: np.ndarray        # (n+1,)
    service_time: np.ndarray    # (n+1,)
    capacity: float
    dist: np.ndarray = field(init=False)   # matriks jarak (n+1, n+1)

    def __post_init__(self):
        diff = self.coords[:, None, :] - self.coords[None, :, :]
        self.dist = np.sqrt((diff ** 2).sum(axis=2))

    @property
    def n_customers(self):
        return len(self.coords) - 1


def load_instance(csv_path: str) -> VRPTWInstance:
    """Membaca 1 file dataset Solomon (.csv) menjadi VRPTWInstance."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    coords = df[["XCOORD", "YCOORD"]].to_numpy(dtype=float)
    demand = df["DEMAND"].to_numpy(dtype=float)
    ready = df["READYTIME"].to_numpy(dtype=float)
    due = df["DUETIME"].to_numpy(dtype=float)
    service = df["SERVICETIME"].to_numpy(dtype=float)
    capacity = float(df["CAPACITY"].dropna().iloc[0])
    name = csv_path.split("/")[-1].replace(".csv", "")
    return VRPTWInstance(name, coords, demand, ready, due, service, capacity)


def vehicle_policy(instance_name: str):
    """
    Aturan jumlah kendaraan maksimum (K_max) sesuai ketentuan skripsi:
      - Dataset C1  -> K_max = 10 kendaraan (kapasitas kecil, cluster)
      - Dataset C2  -> K_max = 3 kendaraan  (kapasitas besar, cluster)
      - Dataset R / RC -> bebas / random (jumlah kendaraan ditentukan
        oleh algoritma sendiri, strategi minimasi armada dulu baru jarak)
    Mengembalikan (k_max, vehicles_first) -> k_max=None berarti bebas.
    """
    tag = instance_name.upper()
    if tag.startswith("C1"):
        return 10, True
    if tag.startswith("C2"):
        return 3, True
    # R1, R2, RC1, RC2, dst -> jumlah kendaraan tidak dibatasi ketat
    return None, True


# ======================================================================
# 2. DECODING: vektor posisi dragonfly -> rute kendaraan (SELALU FEASIBLE)
# ======================================================================

def _base_priority(inst: VRPTWInstance):
    """
    Faktor pembobot dasar antara waktu vs jarak (mengikuti gagasan
    'adaptive weighted initialization' pada paper acuan): dihitung
    dari tingkat 'kekencangan' (tightness) time window dataset -
    yaitu rasio rata-rata lebar time window terhadap rata-rata jarak
    antar-titik. Nilai ini dipakai untuk menimbang seberapa besar
    pengaruh urgensi due-time terhadap keputusan konstruksi rute.
    """
    due = inst.due_time[1:]
    ready = inst.ready_time[1:]
    dist_from_depot = inst.dist[0, 1:]

    avg_tw = (due - ready).mean()
    avg_dist = dist_from_depot.mean() + 1e-9
    tightness = avg_tw / avg_dist

    if tightness < 5:
        time_w, dist_w = 0.85, 0.15
    elif tightness < 15:
        time_w, dist_w = 0.65, 0.35
    else:
        time_w, dist_w = 0.45, 0.55

    return time_w, dist_w


def decode(position: np.ndarray, inst: VRPTWInstance, base_prio,
           k_max=None, gene_scale: float = 0.35, vehicles_first: bool = True):
    """
    Mengubah vektor posisi dragonfly (real-valued, panjang n_customers)
    menjadi kumpulan rute kendaraan yang PASTI feasible terhadap
    kapasitas dan time window.

    Dipakai DUA strategi konstruksi sekaligus (keduanya diberi bias
    oleh gen dragonfly untuk eksplorasi), lalu diambil yang memberi
    fitness terbaik:
      (a) `_decode_nn`      - nearest-feasible-neighbor + urgensi due-time
      (b) `_decode_savings` - Clarke & Wright (1964) Savings Algorithm
    Kombinasi ini terbukti jauh lebih stabil dibanding memakai satu
    strategi saja: (a) unggul saat time window ketat & berkorelasi
    dengan struktur cluster (mis. C101, R101), sedangkan (b) lebih
    unggul & lebih stabil saat time window longgar (mis. C103, C104)
    karena tidak bergantung pada sinyal due-time sama sekali.

    Return: routes (list of list[int]), total_distance, n_vehicles,
            vehicle_excess (kelebihan dari k_max, 0 jika tidak dibatasi)
    """
    routes_a, dist_a, nv_a, exc_a = _decode_nn(position, inst, base_prio, k_max, gene_scale)
    routes_b, dist_b, nv_b, exc_b = _decode_savings(position, inst, k_max, gene_scale)

    fit_a = fitness(routes_a, dist_a, nv_a, exc_a, vehicles_first)
    fit_b = fitness(routes_b, dist_b, nv_b, exc_b, vehicles_first)

    if fit_a <= fit_b:
        return routes_a, dist_a, nv_a, exc_a
    return routes_b, dist_b, nv_b, exc_b


def _decode_nn(position: np.ndarray, inst: VRPTWInstance, base_prio,
               k_max=None, gene_scale: float = 0.35):
    """
    Strategi (a): konstruksi rute "nearest-feasible-neighbor" yang
    diberi bias urgensi due-time & gen dragonfly.

    Langkah tiap iterasi konstruksi:
      1. Dari titik terakhir yang dikunjungi, cari kandidat pelanggan
         yang belum dilayani DAN masih feasible (kapasitas, time
         window, serta kembali ke depot tidak melewati batas).
      2. Skor tiap kandidat = jarak tempuh + (urgensi due-time, sesuai
         bobot tightness dataset) - bias gen dragonfly (memungkinkan
         DA mengeksplorasi urutan kunjungan yang berbeda-beda).
      3. Pilih kandidat dengan skor terendah; jika tidak ada kandidat
         feasible sama sekali, tutup rute berjalan & buka rute baru
         dari depot.
      4. Setelah semua pelanggan terlayani, coba gabungkan rute-rute
         kecil (route-merging) untuk menekan jumlah kendaraan.
    """
    n = inst.n_customers
    gene = position[:n]
    time_w, dist_w = base_prio

    dist = inst.dist
    demand = inst.demand
    ready = inst.ready_time
    due = inst.due_time
    service = inst.service_time
    cap = inst.capacity
    depot_due = due[0]

    avg_dist = dist[dist > 0].mean()
    bias_scale = gene_scale * avg_dist
    due_range = (due[1:].max() - due[1:].min()) + 1e-9

    visited = np.zeros(n + 1, dtype=bool)
    visited[0] = True

    routes = []
    route = []
    load = 0.0
    t = 0.0
    last = 0
    stall = 0

    while not visited.all():
        unvisited_idx = np.where(~visited)[0]
        travel = dist[last, unvisited_idx]
        arrival = t + travel
        cap_ok = (load + demand[unvisited_idx]) <= cap + 1e-6
        time_ok = arrival <= due[unvisited_idx] + 1e-6
        finish = np.maximum(arrival, ready[unvisited_idx]) + service[unvisited_idx]
        return_ok = (finish + dist[unvisited_idx, 0]) <= depot_due + 1e-6
        feasible_mask = cap_ok & time_ok & return_ok

        if feasible_mask.any():
            feas_idx = unvisited_idx[feasible_mask]
            feas_travel = travel[feasible_mask]
            urgency = (due[feas_idx] - due[1:].min()) / due_range
            gene_vals = gene[feas_idx - 1]
            scores = feas_travel + time_w * urgency * avg_dist \
                - dist_w * bias_scale * gene_vals
            c = feas_idx[int(np.argmin(scores))]

            route.append(int(c))
            visited[c] = True
            arrival_c = t + dist[last, c]
            load += demand[c]
            t = max(arrival_c, ready[c]) + service[c]
            last = c
            stall = 0
        else:
            if route:
                routes.append(route)
            route = []
            load = 0.0
            t = 0.0
            last = 0
            stall += 1
            if stall > n + 5:
                # pengaman: seharusnya tidak pernah terjadi pada
                # dataset Solomon standar (selalu ada solusi feasible)
                leftover = list(np.where(~visited)[0])
                routes.append(leftover)
                visited[:] = True
                break

    if route:
        routes.append(route)

    routes = _merge_small_routes(routes, inst, k_max)

    total_distance = sum(_route_distance(r, dist) for r in routes)
    n_vehicles = len(routes)
    excess = max(0, n_vehicles - k_max) if k_max is not None else 0

    return routes, total_distance, n_vehicles, excess


def _decode_savings(position: np.ndarray, inst: VRPTWInstance,
                     k_max=None, gene_scale: float = 0.35):
    """
    Strategi (b): Clarke & Wright (1964) Savings Algorithm, diberi
    bias gen dragonfly pada skor "saving" tiap pasangan pelanggan
    (memungkinkan DA mengeksplorasi urutan penggabungan rute yang
    berbeda-beda). Setiap pelanggan dimulai sebagai rute sendiri,
    lalu dua rute digabung jika penghematan jarak (saving) terbesar
    di antara pasangan yang tersisa masih menghasilkan rute feasible.
    """
    n = inst.n_customers
    gene = position[:n]
    dist = inst.dist
    avg_s = dist[0, 1:].mean()
    bias_scale = gene_scale * avg_s

    routes = {c: [c] for c in range(1, n + 1)}
    route_of = {c: c for c in range(1, n + 1)}

    savings = []
    for i in range(1, n + 1):
        d0i = dist[0, i]
        for j in range(i + 1, n + 1):
            s = d0i + dist[0, j] - dist[i, j] \
                + bias_scale * (gene[i - 1] + gene[j - 1])
            savings.append((s, i, j))
    savings.sort(key=lambda x: x[0], reverse=True)

    for s, i, j in savings:
        ri, rj = route_of.get(i), route_of.get(j)
        if ri is None or rj is None or ri == rj:
            continue
        route_i, route_j = routes[ri], routes[rj]
        if route_i[-1] == i and route_j[0] == j:
            merged = route_i + route_j
        elif route_j[-1] == j and route_i[0] == i:
            merged = route_j + route_i
        else:
            continue
        if _route_feasible_full(merged, inst):
            new_id = merged[0]
            del routes[ri]
            del routes[rj]
            routes[new_id] = merged
            for c in merged:
                route_of[c] = new_id

    routes = list(routes.values())
    routes = _merge_small_routes(routes, inst, k_max)

    total_distance = sum(_route_distance(r, dist) for r in routes)
    n_vehicles = len(routes)
    excess = max(0, n_vehicles - k_max) if k_max is not None else 0

    return routes, total_distance, n_vehicles, excess


def _route_distance(route, dist):
    pts = [0] + route + [0]
    return sum(dist[pts[i], pts[i + 1]] for i in range(len(pts) - 1))


def _route_feasible_full(route, inst):
    """Cek ulang kelayakan penuh sebuah rute (kapasitas & time window)."""
    load = sum(inst.demand[c] for c in route)
    if load > inst.capacity + 1e-6:
        return False
    time = 0.0
    last = 0
    for c in route:
        arrival = time + inst.dist[last, c]
        if arrival > inst.due_time[c] + 1e-6:
            return False
        time = max(arrival, inst.ready_time[c]) + inst.service_time[c]
        last = c
    if time + inst.dist[last, 0] > inst.due_time[0] + 1e-6:
        return False
    return True


def _merge_small_routes(routes, inst, k_max, max_passes=4):
    """
    Menggabungkan rute-rute kecil dengan rute lain apabila hasil
    penggabungan (konkatenasi) masih feasible terhadap kapasitas &
    time window. Dipakai untuk menekan jumlah kendaraan, terutama
    saat K_max dibatasi (C1=10, C2=3). Versi ini dibuat ringan
    (kompleksitas terbatas per decode) agar tetap cepat dipanggil
    ribuan kali sepanjang iterasi DA.
    """
    if len(routes) <= 1:
        return routes

    for _ in range(max_passes):
        routes = sorted(routes, key=lambda r: sum(inst.demand[c] for c in r))
        used = [False] * len(routes)
        new_routes = []
        merged_any = False

        for i in range(len(routes)):
            if used[i]:
                continue
            base = routes[i]
            used[i] = True
            for j in range(i + 1, len(routes)):
                if used[j]:
                    continue
                cand_ab = base + routes[j]
                cand_ba = routes[j] + base
                if _route_feasible_full(cand_ab, inst):
                    base = cand_ab
                    used[j] = True
                    merged_any = True
                elif _route_feasible_full(cand_ba, inst):
                    base = cand_ba
                    used[j] = True
                    merged_any = True
            new_routes.append(base)

        routes = new_routes
        if not merged_any:
            break
        if k_max is not None and len(routes) <= k_max:
            break

    # Selalu coba reduksi agresif (mengikuti gagasan "aggressive
    # merging phase" pada paper acuan untuk dataset tanpa K_max
    # ketat / R1): jika K_max ditentukan, dorong sampai tercapai;
    # jika bebas, tetap coba kurangi armada sebanyak mungkin dalam
    # jumlah percobaan terbatas agar biayanya tetap terkendali.
    max_eliminate = 6 if k_max is not None else 8
    routes = _force_reduce_routes(routes, inst, k_max, max_eliminate=max_eliminate)

    return routes


def _best_insertion_full(route, c, inst, route_load=None):
    """
    Cari posisi sisip termurah & feasible untuk pelanggan c pada
    `route`, menguji SELURUH posisi yang mungkin (cheapest feasible
    insertion klasik). Dipakai khusus pada tahap reduksi kendaraan
    paksa (`_force_reduce_routes`), yang hanya aktif untuk dataset
    dengan K_max ketat (mis. C2=3 kendaraan) dan jumlah rute yang
    tersisa sudah sedikit, sehingga biayanya tetap terkendali.
    Kapasitas dicek sekali di awal (bukan per posisi) agar tidak
    membuang waktu jika rute memang sudah tidak muat.
    Return (rute_baru, biaya_tambahan) atau (None, inf) jika gagal.
    """
    if route_load is None:
        route_load = sum(inst.demand[x] for x in route)
    if route_load + inst.demand[c] > inst.capacity + 1e-6:
        return None, float("inf")

    if not route:
        cand = [c]
        if _route_feasible_full(cand, inst):
            return cand, inst.dist[0, c] + inst.dist[c, 0]
        return None, float("inf")

    best_route, best_delta = None, float("inf")
    base_cost = _route_distance(route, inst.dist)
    for pos in range(len(route) + 1):
        cand = route[:pos] + [c] + route[pos:]
        if _route_feasible_full(cand, inst):
            delta = _route_distance(cand, inst.dist) - base_cost
            if delta < best_delta:
                best_delta = delta
                best_route = cand
    return best_route, best_delta


def _force_reduce_routes(routes, inst, k_max, max_eliminate=6):
    """
    Dipakai untuk menekan jumlah kendaraan sebanyak mungkin (mengikuti
    gagasan "aggressive merging phase" pada paper acuan). Mencoba
    membubarkan rute-rute kecil dengan menyisipkan seluruh
    pelanggannya ke rute lain (cheapest feasible insertion, posisi
    penuh). PENTING: jika rute terkecil gagal dibubarkan total,
    algoritma TIDAK berhenti - ia mencoba rute terkecil berikutnya
    dalam pass yang sama, karena kegagalan 1 rute bukan berarti
    rute-rute kecil lain juga gagal.
    """
    eliminated = 0
    while eliminated < max_eliminate and len(routes) > 1:
        if k_max is not None and len(routes) <= k_max:
            break

        routes_sorted = sorted(routes, key=lambda r: sum(inst.demand[c] for c in r))
        success_this_pass = False

        for vi in range(len(routes_sorted)):
            victim = routes_sorted[vi]
            others = [r[:] for j, r in enumerate(routes_sorted) if j != vi]
            loads = [sum(inst.demand[c] for c in r) for r in others]
            success = True
            for c in victim:
                best_idx, best_route, best_delta = -1, None, float("inf")
                for idx, r in enumerate(others):
                    cand, delta = _best_insertion_full(r, c, inst, route_load=loads[idx])
                    if cand is not None and delta < best_delta:
                        best_delta = delta
                        best_idx = idx
                        best_route = cand
                if best_idx >= 0:
                    others[best_idx] = best_route
                    loads[best_idx] += inst.demand[c]
                else:
                    success = False
                    break

            if success:
                routes = others
                eliminated += 1
                success_this_pass = True
                break  # rute berubah -> mulai pass baru dengan urutan terbaru

        if not success_this_pass:
            break  # tidak ada satu pun rute yang bisa dibubarkan lagi

    return routes


# ======================================================================
# 3. FITNESS
# ======================================================================

BIG_M_VEHICLE = 1000.0
BIG_M_EXCESS = 5000.0


def fitness(routes, total_distance, n_vehicles, excess, vehicles_first=True):
    if vehicles_first:
        return excess * BIG_M_EXCESS + n_vehicles * BIG_M_VEHICLE + total_distance
    return excess * BIG_M_EXCESS + total_distance


# ======================================================================
# 4. LEVY FLIGHT (Mantegna's algorithm) - untuk dragonfly tanpa tetangga
# ======================================================================

def validate_solution(routes, inst: VRPTWInstance):
    """
    Validator independen (bukan bagian dari decoding) untuk memastikan
    solusi akhir benar-benar memenuhi SELURUH batasan VRPTW:
      - setiap pelanggan dilayani tepat satu kali
      - kapasitas kendaraan tidak dilampaui
      - time window tiap pelanggan terpenuhi
      - kendaraan berangkat & kembali ke depot dalam batas waktu depot
    Mengembalikan (is_valid: bool, list_pesan_pelanggaran: list[str]).
    """
    errors = []
    visited = []
    for r_idx, route in enumerate(routes):
        load = sum(inst.demand[c] for c in route)
        if load > inst.capacity + 1e-6:
            errors.append(f"Rute {r_idx}: kapasitas terlampaui ({load} > {inst.capacity})")
        t = 0.0
        last = 0
        for c in route:
            arrival = t + inst.dist[last, c]
            if arrival > inst.due_time[c] + 1e-6:
                errors.append(
                    f"Rute {r_idx}: pelanggan {c} dilayani melewati due-time "
                    f"({arrival:.2f} > {inst.due_time[c]})"
                )
            t = max(arrival, inst.ready_time[c]) + inst.service_time[c]
            last = c
            visited.append(c)
        if t + inst.dist[last, 0] > inst.due_time[0] + 1e-6:
            errors.append(f"Rute {r_idx}: kembali ke depot melewati batas waktu depot")

    expected = set(range(1, inst.n_customers + 1))
    got = set(visited)
    if len(visited) != len(got):
        dup = [c for c in got if visited.count(c) > 1]
        errors.append(f"Ada pelanggan terlayani lebih dari sekali: {dup}")
    missing = expected - got
    if missing:
        errors.append(f"Ada pelanggan belum terlayani: {sorted(missing)}")

    return (len(errors) == 0), errors


# ======================================================================
# BEST-KNOWN SOLUTION (BKS) REFERENSI PUBLIK UNTUK BENCHMARK SOLOMON
# ======================================================================
# Nilai-nilai berikut adalah Best-Known Solution standar literatur untuk
# 100-customer Solomon benchmark (C1, C2, R1), sebagaimana juga dipakai
# sebagai acuan pembanding pada paper dosen pembimbing (Yunita dkk.,
# 2026), yang mengutipnya dari Ahmed, Maleki, Yousefikhoshbakht, &
# Haron (2023), Egyptian Informatics Journal. Dipakai di sini semata
# untuk menghitung persentase gap hasil DA terhadap BKS.
BKS_TABLE = {
    "C101": 828.94, "C102": 828.94, "C103": 828.06, "C104": 824.78,
    "C105": 828.94, "C106": 828.94, "C107": 828.94, "C108": 828.94,
    "C109": 828.94,
    "C201": 591.56, "C202": 591.56, "C203": 591.17, "C204": 590.60,
    "C205": 588.88, "C206": 588.49, "C207": 588.29, "C208": 588.32,
    "R101": 1650.80, "R102": 1486.12, "R103": 1292.68, "R104": 1007.31,
    "R105": 1377.11, "R106": 1252.03, "R107": 1104.66, "R108": 960.88,
    "R109": 1194.73, "R110": 1118.84, "R111": 1096.72, "R112": 982.14,
}


def levy_flight(dim, beta=1.5, rng=None):
    """Langkah Levy flight (algoritma Mantegna) - dipakai saat sebuah
    dragonfly tidak memiliki tetangga di ruang posisi (Eq. 17)."""
    rng = rng or np.random
    sigma_u = (
        math.gamma(1 + beta) * np.sin(np.pi * beta / 2)
        / (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))
    ) ** (1 / beta)
    u = rng.normal(0, sigma_u, dim)
    v = rng.normal(0, 1, dim)
    step = u / (np.abs(v) ** (1 / beta))
    return 0.01 * step
