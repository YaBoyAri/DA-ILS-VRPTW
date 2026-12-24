"""
======================================================================
 DRAGONFLY ALGORITHM (DA) MURNI - OPTIMIZER UTAMA
======================================================================
Implementasi loop utama Algorithm 1 (pure DA) mengikuti Mirjalili
(2016) dan paper acuan (tanpa tahap hibridisasi VNS):

    while kondisi berhenti belum terpenuhi:
        untuk setiap dragonfly:
            hitung Separation (S), Alignment (A), Cohesion (C),
                    Food factor (F), Enemy factor (E)
            update vektor langkah  ΔX  dan posisi  X
            (jika tanpa tetangga -> Levy flight)
        decode seluruh populasi -> evaluasi fitness
        perbarui food source (solusi terbaik) & enemy (solusi terburuk)
======================================================================
"""

import time
import numpy as np

from dragonfly_vrptw import (
    VRPTWInstance, vehicle_policy, _base_priority, decode, fitness,
    levy_flight,
)


class DragonflyResult:
    def __init__(self):
        self.best_routes = None
        self.best_distance = np.inf
        self.best_vehicles = None
        self.best_fitness = np.inf
        self.history = []          # (iterasi, best_fitness, best_distance, best_vehicles)
        self.runtime_sec = None


def run_dragonfly(inst: VRPTWInstance, num_agents=40, max_iter=300,
                   seed=None, verbose=False, gene_scale=0.35):
    """
    Menjalankan Dragonfly Algorithm murni pada satu instance VRPTW.
    """
    rng = np.random.default_rng(seed)
    n = inst.n_customers
    k_max, vehicles_first = vehicle_policy(inst.name)
    base_prio = _base_priority(inst)

    # --- inisialisasi populasi -----------------------------------
    X = rng.uniform(-1, 1, size=(num_agents, n))
    deltaX = np.zeros_like(X)

    result = DragonflyResult()
    t0 = time.time()

    for it in range(max_iter):
        # -- update bobot adaptif (skema klasik Mirjalili, 2016) --
        w = 0.9 - it * (0.9 - 0.4) / max_iter
        my_c = 0.1 - it * (0.1 - 0.0) / (max_iter / 2)
        my_c = max(my_c, 0.0)
        s_w = 2 * rng.random() * my_c
        a_w = 2 * rng.random() * my_c
        c_w = 2 * rng.random() * my_c
        f_w = 2 * rng.random()
        e_w = my_c

        # -- decode & evaluasi seluruh populasi --------------------
        fits = np.empty(num_agents)
        decoded = []
        for i in range(num_agents):
            routes, dist_, nv, excess = decode(
                X[i], inst, base_prio, k_max=k_max, gene_scale=gene_scale,
                vehicles_first=vehicles_first,
            )
            fit = fitness(routes, dist_, nv, excess, vehicles_first)
            fits[i] = fit
            decoded.append((routes, dist_, nv, excess))

        food_idx = int(np.argmin(fits))
        enemy_idx = int(np.argmax(fits))
        food_pos = X[food_idx]
        enemy_pos = X[enemy_idx]

        if fits[food_idx] < result.best_fitness:
            result.best_fitness = fits[food_idx]
            result.best_routes = decoded[food_idx][0]
            result.best_distance = decoded[food_idx][1]
            result.best_vehicles = decoded[food_idx][2]

        result.history.append(
            (it, result.best_fitness, result.best_distance, result.best_vehicles)
        )

        # -- radius tetangga menyusut secara adaptif ---------------
        radius = (0.1 + 0.3 * (1 - it / max_iter)) * np.sqrt(n)

        # -- hitung jarak antar-agen di ruang posisi ---------------
        diff = X[:, None, :] - X[None, :, :]
        pdist = np.sqrt((diff ** 2).sum(axis=2))

        X_new = np.empty_like(X)
        deltaX_new = np.empty_like(deltaX)

        for i in range(num_agents):
            neighbor_mask = (pdist[i] > 0) & (pdist[i] <= radius)
            neighbor_idx = np.where(neighbor_mask)[0]

            if len(neighbor_idx) > 0:
                Xj = X[neighbor_idx]
                S = -(Xj - X[i]).sum(axis=0)
                A = Xj.mean(axis=0)
                Cc = Xj.mean(axis=0) - X[i]
                F = food_pos - X[i]
                E = enemy_pos + X[i]

                step = (s_w * S + a_w * A + c_w * Cc + f_w * F + e_w * E) \
                    + w * deltaX[i]
                new_pos = X[i] + step
            else:
                step = levy_flight(n, rng=rng)
                new_pos = X[i] + step

            new_pos = np.clip(new_pos, -5.0, 5.0)
            X_new[i] = new_pos
            deltaX_new[i] = step

        X, deltaX = X_new, deltaX_new

        if verbose and (it % 20 == 0 or it == max_iter - 1):
            print(f"  iter {it:4d}  best_fit={result.best_fitness:10.2f}  "
                  f"vehicles={result.best_vehicles}  dist={result.best_distance:8.2f}")

    result.runtime_sec = time.time() - t0
    return result
