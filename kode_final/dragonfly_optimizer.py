"""
======================================================================
 DRAGONFLY ALGORITHM (DA) MURNI - OPTIMIZER UTAMA
======================================================================
Implementasi loop utama DA mengikuti Mirjalili (2016) beserta kode
acuannya (radius membesar, tetangga per dimensi, alignment dari langkah
tetangga, food/enemy sepanjang pencarian, Levy flight X + Levy * X):

    while kondisi berhenti belum terpenuhi:
        decode seluruh populasi -> evaluasi fitness
        perbarui food (terbaik) & enemy (terburuk) sepanjang pencarian
        untuk setiap dragonfly:
            cari tetangga dalam radius r
            hitung Separation (S), Alignment (A), Cohesion (C),
                    Food factor (F), Enemy factor (E)
            update vektor langkah  dX  dan posisi  X
            (jika tanpa tetangga -> Levy flight)
======================================================================
"""

import time
import math
import numpy as np

from dragonfly_vrptw import (
    VRPTWInstance, vehicle_policy, _base_priority, decode, fitness,
)
from local_search import ils_refine, reduce_vehicles_once, solution_fitness


class DragonflyResult:
    def __init__(self):
        self.best_routes = None
        self.best_distance = np.inf
        self.best_vehicles = None
        self.best_fitness = np.inf
        self.history = []          # (iterasi, best_fitness, best_distance, best_vehicles)
        self.runtime_sec = None
        self.ils_final_iters = 0   # jumlah iterasi ILS penuh yang dijalankan di akhir
        # Catatan perilaku DA (untuk analisis Bab V): jumlah langkah per jenis gerak
        #   'kawanan_penuh' : makanan dalam radius -> langkah S, A, C, F, E lengkap
        #   'kawanan'       : makanan di luar radius, punya > 1 tetangga -> S, A, C
        #   'levy'          : tidak punya tetangga -> Levy flight
        self.gerak = {"kawanan_penuh": 0, "kawanan": 0, "levy": 0}


# ----------------------------------------------------------------------
# Batas ruang pencarian. Populasi awal, langkah awal, dan pembatasan
# posisi memakai batas yang sama, seperti pada kode acuan Mirjalili (2016).
# ----------------------------------------------------------------------
LB, UB = -1.0, 1.0


def levy_mirjalili(dim, rng, beta=1.5):
    """Levy flight sesuai Mirjalili (2016), Persamaan 3.9-3.10:
    Levy(d) = 0,01 * r1 * sigma / |r2|^(1/beta), dengan r1 dan r2 bilangan
    acak seragam pada [0, 1]."""
    sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
             / (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    r1 = rng.random(dim) * sigma
    r2 = rng.random(dim)
    return 0.01 * r1 / np.abs(r2) ** (1 / beta)


def run_dragonfly(inst: VRPTWInstance, num_agents=40, max_iter=300,
                   seed=None, verbose=False, gene_scale=0.35,
                   use_ils=False, ils_final_iters=30):
    """
    Menjalankan Dragonfly Algorithm pada satu instance VRPTW.

    Loop DA mengikuti Mirjalili (2016) beserta kode acuannya:
      - radius tetangga MEMBESAR: r = (ub - lb)/4 + (ub - lb) * 2t/T
      - capung j tetangga capung i jika |X_i,d - X_j,d| <= r pada SETIAP dimensi d
      - alignment = rata-rata LANGKAH (delta X) tetangga
      - food = posisi terbaik sepanjang pencarian, enemy = posisi terburuk
        sepanjang pencarian; masing-masing hanya berpengaruh jika berada
        dalam radius
      - langkah dibatasi |delta X| <= delta_max = (ub - lb)/10
      - capung tanpa tetangga bergerak dengan X = X + Levy(d) * X, delta X = 0
    Satu-satunya adaptasi terhadap acuan adalah representasi: vektor posisi
    tidak langsung menjadi solusi, tetapi diterjemahkan menjadi rute oleh decode().

    use_ils=False -> DA MURNI (tanpa local search).

    use_ils=True -> HIBRIDISASI DA+ILS:
      1. Tiap kali DA menemukan food source baru, solusinya dirapikan
         dengan reduce_vehicles_once sebagai lapisan terpisah ("shadow
         best") yang tidak memengaruhi pergerakan kawanan.
      2. Setelah loop DA selesai, solusi terbaik diberi tahap ILS penuh
         (double-bridge -> local search -> terima jika lebih baik,
         diulang `ils_final_iters` kali).
    """
    rng = np.random.default_rng(seed)
    n = inst.n_customers
    k_max, vehicles_first = vehicle_policy(inst.name)
    base_prio = _base_priority(inst)

    # --- inisialisasi populasi dan langkah (acuan: keduanya acak pada [lb, ub]) ---
    X = rng.uniform(LB, UB, size=(num_agents, n))
    deltaX = rng.uniform(LB, UB, size=(num_agents, n))
    delta_max = (UB - LB) / 10

    food_pos, food_fit = None, np.inf      # posisi terbaik sepanjang pencarian
    enemy_pos, enemy_fit = None, -np.inf   # posisi terburuk sepanjang pencarian

    result = DragonflyResult()
    t0 = time.time()
    best_refined = None          # (routes, distance, vehicles) - lapisan terpisah,
    best_refined_fit = np.inf    # TIDAK memengaruhi pergerakan kawanan DA.

    for it in range(max_iter):
        t = it + 1                                   # iterasi 1..T seperti acuan
        # -- radius tetangga membesar (Mirjalili, 2016) -------------
        r = (UB - LB) / 4 + (UB - LB) * (t / max_iter) * 2

        # -- bobot adaptif (Mirjalili, 2016) --------------------------
        w = 0.9 - t * (0.9 - 0.4) / max_iter
        my_c = max(0.1 - t * (0.1 - 0.0) / (max_iter / 2), 0.0)
        s_w = 2 * rng.random() * my_c
        a_w = 2 * rng.random() * my_c
        c_w = 2 * rng.random() * my_c
        f_w = 2 * rng.random()
        e_w = my_c

        # -- decode & evaluasi seluruh populasi; perbarui food & enemy --
        for i in range(num_agents):
            routes, dist_, nv, excess = decode(
                X[i], inst, base_prio, k_max=k_max, gene_scale=gene_scale,
                vehicles_first=vehicles_first,
            )
            fit = fitness(routes, dist_, nv, excess, vehicles_first)

            if fit < food_fit:
                food_fit, food_pos = fit, X[i].copy()
                result.best_fitness = fit
                result.best_routes = routes
                result.best_distance = dist_
                result.best_vehicles = nv
                if use_ils:
                    refined = reduce_vehicles_once(routes, inst)
                    r_fit, r_dist, r_nv = solution_fitness(refined, inst, k_max, vehicles_first)
                    if r_fit < best_refined_fit:
                        best_refined_fit = r_fit
                        best_refined = (refined, r_dist, r_nv)
            if fit > enemy_fit:
                enemy_fit, enemy_pos = fit, X[i].copy()

        result.history.append(
            (it, result.best_fitness, result.best_distance, result.best_vehicles)
        )

        # -- perbarui posisi tiap capung (berurutan, seperti acuan) ----
        for i in range(num_agents):
            jarak = np.abs(X - X[i])                          # jarak per dimensi
            tetangga = np.all(jarak <= r, axis=1) & np.all(jarak != 0, axis=1)
            idx = np.where(tetangga)[0]
            k = len(idx)

            if k > 1:
                S = -(X[idx] - X[i]).sum(axis=0)              # separation
                A = deltaX[idx].mean(axis=0)                  # alignment
                C = X[idx].mean(axis=0) - X[i]                # cohesion
            else:
                S = np.zeros(n)
                A = deltaX[i].copy()
                C = np.zeros(n)

            ke_food = np.abs(food_pos - X[i])
            F = food_pos - X[i] if np.all(ke_food <= r) else np.zeros(n)
            ke_enemy = np.abs(enemy_pos - X[i])
            E = enemy_pos + X[i] if np.all(ke_enemy <= r) else np.zeros(n)

            if np.any(ke_food > r):
                if k > 1:
                    step = (w * deltaX[i] + rng.random(n) * A
                            + rng.random(n) * C + rng.random(n) * S)
                    step = np.clip(step, -delta_max, delta_max)
                    X[i] = X[i] + step
                    deltaX[i] = step
                    result.gerak["kawanan"] += 1
                else:
                    X[i] = X[i] + levy_mirjalili(n, rng) * X[i]
                    deltaX[i] = 0.0
                    result.gerak["levy"] += 1
            else:
                step = (s_w * S + a_w * A + c_w * C + f_w * F + e_w * E) + w * deltaX[i]
                step = np.clip(step, -delta_max, delta_max)
                X[i] = X[i] + step
                deltaX[i] = step
                result.gerak["kawanan_penuh"] += 1

            X[i] = np.clip(X[i], LB, UB)

        if verbose and (it % 20 == 0 or it == max_iter - 1):
            print(f"  iter {it:4d}  best_fit={result.best_fitness:10.2f}  "
                  f"vehicles={result.best_vehicles}  dist={result.best_distance:8.2f}")

    result.runtime_sec = time.time() - t0

    if use_ils and result.best_routes is not None:
        t1 = time.time()
        # Bandingkan solusi terbaik MENTAH dari DA (identik dg jalur DA murni)
        # vs shadow-best hasil local search sepanjang run -> pakai yang lebih
        # baik sebagai titik awal tahap intensifikasi ILS penuh.
        raw_fit, raw_dist, raw_nv = solution_fitness(result.best_routes, inst, k_max, vehicles_first)
        if best_refined is not None and best_refined_fit < raw_fit:
            start_routes = best_refined[0]
        else:
            start_routes = result.best_routes

        refined_routes, refined_dist, refined_nv = ils_refine(
            start_routes, inst, rng, k_max=k_max,
            vehicles_first=vehicles_first, n_iters=ils_final_iters,
        )
        result.best_routes = refined_routes
        result.best_distance = refined_dist
        result.best_vehicles = refined_nv
        result.best_fitness, _, _ = solution_fitness(refined_routes, inst, k_max, vehicles_first)
        result.ils_final_iters = ils_final_iters
        result.runtime_sec += time.time() - t1

    return result
