"""
======================================================================
 LOCAL SEARCH & ILS (ITERATED LOCAL SEARCH) UNTUK HIBRIDISASI DA+ILS
======================================================================
Modul ini TERPISAH dari dragonfly_optimizer.py (DA murni) supaya
baseline DA murni yang sudah diverifikasi tidak berubah sama sekali.
Dipakai oleh dragonfly_optimizer.run_dragonfly() saat use_ils=True.

Operator neighborhood yang dipakai (standar VRPTW local search):
  1. 2-opt (intra-rute)       - balik segmen dalam satu rute
  2. Or-opt (rantai 1-3)      - pindahkan 1-3 pelanggan berurutan ke
                                 posisi lain (rute sama / beda)
  3. Exchange                 - tukar posisi 2 pelanggan (rute sama / beda)

Perturbasi ILS: double-bridge move (Lourenco, Martin & Stutzle, 2003;
umum dipakai pada ILS untuk VRP, mis. Prins 2009) - diadaptasi untuk
multi-rute: potong 2 rute berbeda lalu sambung silang; kalau tidak ada
2 rute yang cukup panjang, jatuh ke double-bridge 4-titik dalam 1 rute.

Semua move HANYA diterima kalau solusi hasilnya tetap feasible
(kapasitas & time window) - dicek ulang lewat `_route_feasible_full`
dari dragonfly_vrptw.py, modul yang sama dipakai validator akhir.
Local search TIDAK PERNAH menambah jumlah kendaraan (rute baru tidak
pernah dibuat, hanya rute yang sudah ada yang diisi ulang / dikosongkan),
sehingga aman dipakai bersama kebijakan K_max (C1=10, C2=3).
======================================================================
"""

import numpy as np

from dragonfly_vrptw import _route_feasible_full, _route_distance, fitness


def _total_distance(routes, dist):
    return sum(_route_distance(r, dist) for r in routes)


def _load(route, inst):
    return sum(inst.demand[c] for c in route)


def solution_fitness(routes, inst, k_max=None, vehicles_first=True):
    total = _total_distance(routes, inst.dist)
    nv = len(routes)
    excess = max(0, nv - k_max) if k_max is not None else 0
    return fitness(routes, total, nv, excess, vehicles_first), total, nv


# ----------------------------------------------------------------------
# 1. 2-OPT (intra-rute)
# ----------------------------------------------------------------------

def two_opt_route(route, inst):
    """Perbaiki satu rute dengan 2-opt (first-improvement), berhenti kalau
    tidak ada lagi segmen yang bisa dibalik untuk memperpendek jarak."""
    if len(route) < 3:
        return route
    best = route[:]
    improved = True
    while improved:
        improved = False
        n = len(best)
        base_dist = _route_distance(best, inst.dist)
        for i in range(n - 1):
            for j in range(i + 1, n):
                cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                if _route_distance(cand, inst.dist) < base_dist - 1e-9 \
                        and _route_feasible_full(cand, inst):
                    best = cand
                    improved = True
                    break
            if improved:
                break
    return best


# ----------------------------------------------------------------------
# 2. OR-OPT (pindahkan rantai 1-3 pelanggan)
# ----------------------------------------------------------------------

def or_opt_pass(routes, inst, seg_lens=(1, 2, 3)):
    """Satu pass first-improvement Or-opt di seluruh solusi.
    Return (routes_baru, ada_perbaikan: bool)."""
    dist = inst.dist
    base_total = _total_distance(routes, dist)
    n_routes = len(routes)

    for L in seg_lens:
        for ri in range(n_routes):
            route = routes[ri]
            if len(route) < L:
                continue
            for start in range(len(route) - L + 1):
                seg = route[start:start + L]
                remainder = route[:start] + route[start + L:]

                for rj in range(n_routes):
                    target_base = remainder if rj == ri else routes[rj]
                    for pos in range(len(target_base) + 1):
                        if rj == ri and start <= pos <= start + L:
                            continue  # posisi tumpang tindih dengan segmen asal, percuma
                        cand_target = target_base[:pos] + seg + target_base[pos:]

                        if rj == ri:
                            if not _route_feasible_full(cand_target, inst):
                                continue
                            new_routes = list(routes)
                            new_routes[ri] = cand_target
                        else:
                            if _load(cand_target, inst) > inst.capacity + 1e-6:
                                continue
                            if not _route_feasible_full(cand_target, inst) or \
                                    not _route_feasible_full(remainder, inst):
                                continue
                            new_routes = list(routes)
                            new_routes[ri] = remainder
                            new_routes[rj] = cand_target

                        new_routes = [r for r in new_routes if r]
                        new_total = _total_distance(new_routes, dist)
                        if new_total < base_total - 1e-6:
                            return new_routes, True
    return routes, False


# ----------------------------------------------------------------------
# 3. EXCHANGE (tukar posisi 2 pelanggan)
# ----------------------------------------------------------------------

def exchange_pass(routes, inst):
    """Satu pass first-improvement exchange (swap 2 pelanggan).
    Return (routes_baru, ada_perbaikan: bool)."""
    dist = inst.dist
    base_total = _total_distance(routes, dist)
    n_routes = len(routes)

    for ri in range(n_routes):
        route_i = routes[ri]
        for i, ci in enumerate(route_i):
            for rj in range(ri, n_routes):
                route_j = routes[rj]
                start_j = i + 1 if rj == ri else 0
                for j in range(start_j, len(route_j)):
                    if rj == ri and j == i:
                        continue
                    cj = route_j[j]

                    new_i = list(route_i)
                    new_j = list(route_j) if rj != ri else new_i
                    new_i[i] = cj
                    new_j[j] = ci

                    if rj == ri:
                        check_routes = [new_i]
                        cand_all = list(routes)
                        cand_all[ri] = new_i
                    else:
                        if _load(new_i, inst) > inst.capacity + 1e-6 or \
                                _load(new_j, inst) > inst.capacity + 1e-6:
                            continue
                        check_routes = [new_i, new_j]
                        cand_all = list(routes)
                        cand_all[ri] = new_i
                        cand_all[rj] = new_j

                    if not all(_route_feasible_full(r, inst) for r in check_routes):
                        continue
                    new_total = _total_distance(cand_all, dist)
                    if new_total < base_total - 1e-6:
                        return cand_all, True
    return routes, False


# ----------------------------------------------------------------------
# LOCAL SEARCH GABUNGAN (2-opt + Or-opt + Exchange, sampai tidak ada
# perbaikan lagi dari ketiganya)
# ----------------------------------------------------------------------

def local_search(routes, inst, max_rounds=25):
    routes = [r[:] for r in routes]
    dist = inst.dist
    for _ in range(max_rounds):
        changed = False

        new_routes = [two_opt_route(r, inst) for r in routes]
        if _total_distance(new_routes, dist) < _total_distance(routes, dist) - 1e-6:
            routes = new_routes
            changed = True

        routes, imp = or_opt_pass(routes, inst)
        changed = changed or imp

        routes, imp = exchange_pass(routes, inst)
        changed = changed or imp

        routes = [r for r in routes if r]
        if not changed:
            break
    return routes


# ----------------------------------------------------------------------
# PERTURBASI: DOUBLE-BRIDGE (diadaptasi untuk multi-rute)
# ----------------------------------------------------------------------

def perturb_double_bridge(routes, inst, rng):
    """
    Double-bridge move (Lourenco, Martin & Stutzle 2003), standar untuk
    perturbation di ILS supaya keluar dari local optimum tanpa merusak
    struktur solusi terlalu parah.

    Untuk VRP multi-rute: pilih 2 rute acak, potong masing-masing di
    satu titik, lalu sambung silang (ekor rute A -> rute B, ekor rute
    B -> rute A). Kalau tidak ada 2 rute yang cukup panjang untuk
    dipotong, jatuh ke double-bridge klasik 4-titik dalam 1 rute.
    Kalau hasilnya infeasible, kembalikan solusi asal (tidak dipaksakan).
    """
    routes = [r[:] for r in routes]
    eligible = [i for i, r in enumerate(routes) if len(r) >= 2]

    if len(eligible) >= 2:
        ri, rj = rng.choice(eligible, size=2, replace=False)
        r1, r2 = routes[ri], routes[rj]
        cut1 = int(rng.integers(1, len(r1)))
        cut2 = int(rng.integers(1, len(r2)))
        new_r1 = r1[:cut1] + r2[cut2:]
        new_r2 = r2[:cut2] + r1[cut1:]

        if _load(new_r1, inst) <= inst.capacity + 1e-6 and \
                _load(new_r2, inst) <= inst.capacity + 1e-6 and \
                _route_feasible_full(new_r1, inst) and _route_feasible_full(new_r2, inst):
            routes[ri] = new_r1
            routes[rj] = new_r2
            return [r for r in routes if r]

    # fallback: double-bridge klasik dalam 1 rute (butuh >= 4 pelanggan)
    long_routes = [i for i, r in enumerate(routes) if len(r) >= 4]
    if long_routes:
        ri = int(rng.choice(long_routes))
        r = routes[ri]
        n = len(r)
        cuts = sorted(rng.choice(np.arange(1, n), size=3, replace=False).tolist())
        a, b, c = cuts
        new_r = r[:a] + r[b:c] + r[a:b] + r[c:]
        if _route_feasible_full(new_r, inst):
            routes[ri] = new_r

    return [r for r in routes if r]


# ----------------------------------------------------------------------
# ILS PENUH: local_search -> (perturb -> local_search -> terima jika
# lebih baik) diulang n_iters kali
# ----------------------------------------------------------------------

def ils_refine(routes, inst, rng, k_max=None, vehicles_first=True, n_iters=20):
    """
    Jalankan ILS penuh dari sebuah solusi awal. Return (best_routes,
    best_total_distance, best_n_vehicles) - hanya solusi yang SAMA
    ATAU LEBIH BAIK dari solusi awal yang akan dikembalikan (ILS di sini
    tidak pernah memperburuk solusi awal, karena tujuannya intensifikasi).
    """
    best_routes = local_search(routes, inst)
    best_fit, best_dist, best_nv = solution_fitness(best_routes, inst, k_max, vehicles_first)
    current = best_routes

    for _ in range(n_iters):
        perturbed = perturb_double_bridge(current, inst, rng)
        candidate = local_search(perturbed, inst)
        cand_fit, cand_dist, cand_nv = solution_fitness(candidate, inst, k_max, vehicles_first)

        if cand_fit < best_fit - 1e-6:
            best_routes, best_fit, best_dist, best_nv = candidate, cand_fit, cand_dist, cand_nv
            current = candidate
        else:
            current = best_routes  # kriteria akseptansi "better": restart dari yang terbaik

    return best_routes, best_dist, best_nv
