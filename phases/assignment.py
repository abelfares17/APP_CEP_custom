"""Phase 3 — Assignation sous contraintes (Tessellation + Features -> Assignment).

Référence : Section "Phase 3" de `guide_theorique_pipeline.md`.
"""

from __future__ import annotations

import math
import numpy as np
from numba import njit

from data_types import Assignment, Features, Tessellation


def assign_greedy(tessellation: Tessellation, features: Features, cfg: dict) -> Assignment:
    """[Baseline] Assignation gloutonne par couleur moyenne respectant n_redu et N_r(l)."""
    d = tessellation.num_cells
    n = features.num_tiles
    n_redu = int(cfg.get("n_redu", 5))
    order_r = int(cfg.get("neighbor_order", 1))

    tile_means = features.tile_proxies_lab.mean(axis=(1, 2))
    cell_means = np.empty((d, 3), dtype=np.float32)
    for l in range(d):
        mask = features.cell_masks_proxy[l]
        cell_means[l] = features.cell_proxies_lab[l][mask].mean(axis=0)

    tile_indices = np.full(d, -1, dtype=np.int32)
    cell_fitness = np.zeros(d, dtype=np.float32)
    counts = np.zeros(n, dtype=np.int32)

    visit_order = sorted(range(d), key=lambda l: tessellation.cells[l].saliency, reverse=True)
    for l in visit_order:
        candidates = np.argsort(np.linalg.norm(tile_means - cell_means[l], axis=1))
        forbidden = {
            int(tile_indices[m])
            for m in tessellation.neighbors(l, order_r)
            if tile_indices[m] >= 0
        }
        chosen = -1
        for k in candidates:
            ki = int(k)
            if counts[ki] < n_redu and ki not in forbidden:
                chosen = ki
                break
        if chosen == -1:
            chosen = int(candidates[0])

        tile_indices[l] = chosen
        counts[chosen] += 1
        cell_fitness[l] = features.fitness_fn(l, chosen)

    return Assignment(tile_indices=tile_indices, cell_fitness=cell_fitness)


def _flatten_csr(groups: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    M = len(groups)
    offsets = np.zeros(M+1, dtype=np.int32)
    for i, g in enumerate(groups):
        offsets[i + 1] = offsets[i] + len(g)
    if offsets[-1] == 0:
        return np.empty(0, dtype=np.int32), offsets
    data = np.concatenate([g for g in groups if len(g) > 0]).astype(np.int32, copy=False)
    return data, offsets

def _init_assignment(
    d: int,
    n: int,
    n_redu: int,
    nbr_data: np.ndarray,
    nbr_offsets: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Initialisation aléatoire respectant n_redu et le voisinage N_r(l)."""
    if n >= d:
        # Cas standard : chaque tuile au plus 1 fois -> 0 violation globale ni locale
        x = rng.permutation(n)[:d].astype(np.int32)
        counts = np.bincount(x, minlength=n).astype(np.int32)
        return x, counts
    # Cas rare (n < D) : tirage glouton aléatoire sous contraintes
    x = np.full(d, -1, dtype=np.int32)
    counts = np.zeros(n, dtype=np.int32)
    for l in range(d):
        forbidden = {
            int(x[nbr_data[idx]])
            for idx in range(nbr_offsets[l], nbr_offsets[l + 1])
            if x[nbr_data[idx]] >= 0
        }
        chosen = -1
        for k in rng.permutation(n):
            ki = int(k)
            if counts[ki] < n_redu and ki not in forbidden:
                chosen = ki
                break
        if chosen == -1:
            # Repli si contraintes mathématiquement impossibles
            valid = np.flatnonzero(counts < n_redu)
            chosen = int(rng.choice(valid)) if len(valid) > 0 else int(rng.integers(0, n))
        x[l] = chosen
        counts[chosen] += 1
    return x, counts

@njit(cache=True)
def _fitness_njit(l, k, cell_lab, tile_lab, cell_mask, cell_grad, tile_grad, omega_g):
    """Calcule fitness(l, k) masquée (MAE LAB + norme L2 des gradients Sobel)."""
    s = cell_lab.shape[1]
    sum_col = 0.0
    sum_grad = 0.0
    nb_px = 0
    for y in range(s):
        for x in range(s):
            if cell_mask[l, y, x]:
                nb_px += 1
                sum_col += (
                    abs(cell_lab[l, y, x, 0] - tile_lab[k, y, x, 0])
                    + abs(cell_lab[l, y, x, 1] - tile_lab[k, y, x, 1])
                    + abs(cell_lab[l, y, x, 2] - tile_lab[k, y, x, 2])
                )
                if omega_g > 0.0:
                    dgx = cell_grad[l, y, x, 0] - tile_grad[k, y, x, 0]
                    dgy = cell_grad[l, y, x, 1] - tile_grad[k, y, x, 1]
                    sum_grad += math.sqrt(dgx * dgx + dgy * dgy)
    if nb_px == 0:
        return 0.0
    e_col = sum_col / (3.0 * nb_px)
    if omega_g <= 0.0:
        return e_col
    e_grad = sum_grad / nb_px
    return (1.0 - omega_g) * e_col + omega_g * e_grad

@njit(cache=True)
def _cep_loop_njit(
    x,
    counts,
    w,
    nbr_data,
    nbr_offsets,
    cluster_ids,
    clu_data,
    clu_offsets,
    cell_lab,
    tile_lab,
    cell_mask,
    cell_grad,
    tile_grad,
    omega_g,
    n_redu,
    alpha,
    max_evals,
    seed,
):
    """Boucle principale du CEP étendu compilée en code natif via Numba."""
    np.random.seed(seed)
    d = x.shape[0]
    n = counts.shape[0]
    # 1. Fitness initiales et sommes courantes (float64 pour éviter la dérive numérique)
    f = np.empty(d, dtype=np.float32)
    wf = np.empty(d, dtype=np.float64)
    sum_f = 0.0
    sum_wf = 0.0
    for l in range(d):
        fl = _fitness_njit(l, x[l], cell_lab, tile_lab, cell_mask, cell_grad, tile_grad, omega_g)
        f[l] = fl
        wfl = w[l] * fl
        wf[l] = wfl
        sum_f += fl
        sum_wf += wfl
    # Pré-allocation du journal de convergence (~200 points)
    log_step = max(1, max_evals // 200)
    max_logs = (max_evals // log_step) + 3
    hist_evals = np.empty(max_logs, dtype=np.int64)
    hist_costs = np.empty(max_logs, dtype=np.float64)
    log_idx = 0
    hist_evals[log_idx] = 0
    hist_costs[log_idx] = sum_wf / d
    log_idx += 1
    # 2. Boucle évolutive
    for ev in range(1, max_evals + 1):
        # (a) Sélection roulette biaisée : P(g) = (w_g * f_g) / sum_wf
        if sum_wf <= 0.0:
            g = np.random.randint(0, d)
        else:
            r = np.random.random() * sum_wf
            cumul = 0.0
            g = d - 1
            for l in range(d):
                cumul += wf[l]
                if cumul >= r:
                    g = l
                    break
        # (b) Arbitrage intra-cluster (alpha) vs hors-cluster (1 - alpha)
        f_bar = sum_f / d
        th = alpha if f[g] < f_bar else (1.0 - alpha)
        # (c) Tirage du candidat k
        c = cluster_ids[x[g]]
        start_c = clu_offsets[c]
        end_c = clu_offsets[c + 1]
        size_c = end_c - start_c
        if np.random.random() < th and size_c > 0:
            k = clu_data[np.random.randint(start_c, end_c)]
        elif size_c < n:
            while True:
                k = np.random.randint(0, n)
                if cluster_ids[k] != c:
                    break
        else:
            k = np.random.randint(0, n)
        # (d) Vérification des contraintes AVANT d'évaluer la fitness
        if k != x[g] and counts[k] < n_redu:
            collision = False
            for idx in range(nbr_offsets[g], nbr_offsets[g + 1]):
                if x[nbr_data[idx]] == k:
                    collision = True
                    break
            # (e) Évaluation et acceptation élitiste + mise à jour O(1)
            if not collision:
                f_new = _fitness_njit(
                    g, k, cell_lab, tile_lab, cell_mask, cell_grad, tile_grad, omega_g
                )
                if f_new < f[g]:
                    old_k = x[g]
                    counts[old_k] -= 1
                    counts[k] += 1
                    x[g] = k
                    new_wf = w[g] * f_new
                    sum_f += f_new - f[g]
                    sum_wf += new_wf - wf[g]
                    f[g] = f_new
                    wf[g] = new_wf
        # (f) Journal de convergence
        if (ev % log_step == 0 or ev == max_evals) and log_idx < max_logs:
            hist_evals[log_idx] = ev
            hist_costs[log_idx] = sum_wf / d
            log_idx += 1
    return x, f, hist_evals[:log_idx], hist_costs[:log_idx]

def assign_cep(tessellation: Tessellation, features: Features, cfg: dict) -> Assignment:
    """Clustering-based Evolutionary Programming (CEP) étendu."""
    d = tessellation.num_cells
    n = features.num_tiles
    n_redu = int(cfg.get("n_redu", 5))
    order_r = int(cfg.get("neighbor_order", 1))
    alpha = float(cfg.get("alpha", 0.75))
    eta = float(cfg.get("saliency_weight", 1.0))
    max_evals = int(cfg.get("max_evaluations", 100000))
    seed = int(cfg.get("seed", 42))
    # 1. Poids de saillance w_l = 1 + eta * S_bar_l
    w = np.array([1.0 + eta * cell.saliency for cell in tessellation.cells], dtype=np.float64)
    # 2. Mise à plat CSR des voisinages N_r(l) et des clusters C_c
    nbr_data, nbr_offsets = _flatten_csr(tessellation.neighbor_table(order_r))
    k_clusters = int(features.cluster_ids.max()) + 1 if n > 0 else 1
    empty = np.empty(0, dtype=np.int32)
    cluster_groups = [features.clusters.get(c, empty) for c in range(k_clusters)]
    clu_data, clu_offsets = _flatten_csr(cluster_groups)
    # 3. Initialisation admissible
    rng = np.random.default_rng(seed)
    x_init, counts_init = _init_assignment(d, n, n_redu, nbr_data, nbr_offsets, rng)
    # 4. Gestion propre du cas sans gradients (ex: --extractor basic)
    has_grads = features.tile_grads is not None and features.cell_grads is not None
    omega_g = float(getattr(features, "grad_weight", 0.0)) if has_grads else 0.0
    dummy_grad = np.zeros((1, 1, 1, 2), dtype=np.float32)
    cell_grads = features.cell_grads if has_grads else dummy_grad
    tile_grads = features.tile_grads if has_grads else dummy_grad
    # 5. Boucle CEP compilée
    x, f, hist_evals, hist_costs = _cep_loop_njit(
        x_init,
        counts_init,
        w,
        nbr_data,
        nbr_offsets,
        features.cluster_ids.astype(np.int32, copy=False),
        clu_data,
        clu_offsets,
        features.cell_proxies_lab,
        features.tile_proxies_lab,
        features.cell_masks_proxy,
        cell_grads,
        tile_grads,
        omega_g,
        n_redu,
        alpha,
        max_evals,
        seed,
    )
    history = [(int(ev), float(cost)) for ev, cost in zip(hist_evals, hist_costs)]
    return Assignment(tile_indices=x, cell_fitness=f, history=history)
    
# Table de sélection des méthodes de Phase 3
ASSIGNERS = {
    "greedy": assign_greedy,
    "cep": assign_cep,
}
