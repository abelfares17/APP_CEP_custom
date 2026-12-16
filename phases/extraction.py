"""Phase 2 — Extraction de descripteurs, clustering K-means et fonction de coût.

Référence : Section "Phase 2" de `guide_theorique_pipeline.md`.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import cv2
from sklearn.cluster import MiniBatchKMeans

from data_types import Features, TargetImage, Tessellation
from utils.image import center_crop_and_resize, normalize_lab, resize_mask, rgb_to_lab


def _lab_histogram(lab_norm: np.ndarray, bins: int) -> np.ndarray:
    """Histogramme normalisé concaténé sur les 3 canaux CIELAB [0, 1] -> (3*bins,)."""
    parts = []
    for c in range(3):
        h, _ = np.histogram(lab_norm[..., c], bins=bins, range=(0.0, 1.0))
        h = h.astype(np.float32)
        s = float(h.sum())
        if s > 0:
            h /= s
        parts.append(h)
    return np.concatenate(parts, axis=0)


def extract_basic(
    target: TargetImage,
    tessellation: Tessellation,
    tiles: Sequence[np.ndarray],
    cfg: dict,
) -> Features:
    """[Baseline] Proxies s x s en CIELAB normalisé + K-means + MAE masquée."""
    s = int(cfg.get("proxy_size", 16))
    bins = int(cfg.get("hist_bins", 15))
    num_clusters = int(cfg.get("num_clusters", 90))
    seed = int(cfg.get("seed", 42))

    n = len(tiles)
    tile_proxies = np.empty((n, s, s, 3), dtype=np.float32)
    histograms = np.empty((n, 3 * bins), dtype=np.float32)

    for k in range(n):
        proxy_rgb = center_crop_and_resize(tiles[k], s, s)
        proxy_lab = normalize_lab(rgb_to_lab(proxy_rgb))
        tile_proxies[k] = proxy_lab
        histograms[k] = _lab_histogram(proxy_lab, bins)

    k_clusters = max(1, min(num_clusters, n))
    if k_clusters == 1:
        cluster_ids = np.zeros(n, dtype=np.int32)
    else:
        km = MiniBatchKMeans(n_clusters=k_clusters, random_state=seed, n_init="auto")
        cluster_ids = km.fit_predict(histograms).astype(np.int32)

    clusters = {
        int(cid): np.flatnonzero(cluster_ids == cid).astype(np.int32)
        for cid in np.unique(cluster_ids)
    }

    d = tessellation.num_cells
    cell_proxies = np.empty((d, s, s, 3), dtype=np.float32)
    cell_masks = np.empty((d, s, s), dtype=bool)
    for cell in tessellation.cells:
        y0, y1, x0, x1 = cell.bbox
        cell_proxies[cell.cell_id] = center_crop_and_resize(target.lab_norm[y0:y1, x0:x1], s, s)
        cell_masks[cell.cell_id] = resize_mask(cell.mask, s, s)

    def fitness_fn(cell_id: int, tile_id: int) -> float:
        mask = cell_masks[cell_id]
        return float(np.mean(np.abs(cell_proxies[cell_id][mask] - tile_proxies[tile_id][mask])))

    return Features(
        tiles=tiles,
        tile_proxies_lab=tile_proxies,
        histograms=histograms,
        cluster_ids=cluster_ids,
        clusters=clusters,
        cell_proxies_lab=cell_proxies,
        cell_masks_proxy=cell_masks,
        fitness_fn=fitness_fn,
    )


def extract_lab_gradient(
    target: TargetImage,
    tessellation: Tessellation,
    tiles: Sequence[np.ndarray],
    cfg: dict,
) -> Features:
    """[À implémenter] Extraction CIELAB + gradients Sobel (L*) + K-means.

    Paramètres dans `cfg` (section `extraction` de `config.yaml`) :
    - proxy_size (s), hist_bins (B), num_clusters (K), grad_weight (omega_g), seed

    Étapes (Section 2.2 - 2.3 du guide) :
    1. Calculer les proxies CIELAB normalisés (s x s) et gradients Sobel (dx, dy) sur L*
       pour les n tuiles (`tiles[k]`) et les D cellules (`tessellation.cells`).
    2. Calculer les histogrammes LAB (3*B) et partitionner par K-means en K clusters.
    3. Définir `fitness_fn(l, k) = (1 - omega_g) * E_col(l, k) + omega_g * E_grad(l, k)`
       sur les pixels à l'intérieur du masque `cell_masks[l]`.
    4. Retourner un objet `Features(...)`.
    """
    # Lecture des param de config
    s = cfg.get("proxy_size",16)
    B = cfg.get("hist_bins",15)
    K = cfg.get("num_clusters",90)
    omega_g = cfg.get("grad_weight",0.2)
    seed = cfg.get("seed",42)
    n = len(tiles)

    # pré-allocation des tableaux pour les tuile
    tile_proxies = np.empty((n, s, s, 3),dtype=np.float32)
    tile_grads = np.empty((n, s, s, 2), dtype=np.float32)
    histograms = np.empty((n, 3 * B),dtype=np.float32)

    for k in range(0, n):
        proxy_rgb = center_crop_and_resize(tiles[k], s, s)
        proxy_lab = normalize_lab(rgb_to_lab(proxy_rgb))
        tile_proxies[k] = proxy_lab
        tile_grads[k] = _compute_sobel_grad(proxy_lab[...,0])
        histograms[k] = _lab_histogram(proxy_lab, B)

    # Clustering K-means sur les histogrammes

    k_clusters = max(1, min(K,n))

    if k_clusters == 1:
        cluster_ids = np.zeros(n,dtype=np.float32)
    else:
        km = MiniBatchKMeans(n_clusters=k_clusters,random_state=seed,n_init="auto")
        cluster_ids = km.fit_predict(histograms)

    clusters = {}
    for cid in np.unique(cluster_ids):
        clusters[int(cid)] = np.flatnonzero(cluster_ids==cid).astype(np.int32)

    # pré-allocations des tableaux pour les D cellules
    D = tessellation.num_cells
    cell_proxies = np.empty((D, s, s, 3), dtype=np.float32)
    cell_masks = np.empty((D, s, s), dtype=np.bool)
    cell_grads = np.empty((D, s, s, 2), dtype=np.float32)

    for cell in tessellation.cells:
        y0,y1,x0,x1 = cell.bbox
        crop_lab = target.lab_norm[y0:y1, x0:x1]
        # redimensionner la box au format (s, s)
        interp = cv2.INTER_AREA if (s < y1-y0 or s < x1-x0) else cv2.INTER_LINEAR
        proxy_cell = cv2.resize(crop_lab, (s, s), interpolation=interp)
        cell_proxies[cell.cell_id] = proxy_cell
        cell_masks[cell.cell_id] = resize_mask(cell.mask, s, s)
        cell_grads[cell.cell_id] = _compute_sobel_grad(proxy_cell[...,0])

    # Définir la fonction de coût masquée
    def fitness_fn(cell_id: int, tile_id: int) -> float:
        mask = cell_masks[cell_id]
        e_col = np.mean(np.abs(cell_proxies[cell_id][mask] - tile_proxies[tile_id][mask]))
        if omega_g <= 0.0:
            return float(e_col)
        diff_g = cell_grads[cell_id][mask] - tile_grads[tile_id][mask]
        e_grad = np.mean(np.hypot(diff_g[:,0], diff_g[:,1]))
        return float((1.0 - omega_g) * e_col + omega_g * e_grad)
    
    return Features(
        tiles=tiles,
        tile_proxies_lab=tile_proxies,
        histograms=histograms,
        cluster_ids=cluster_ids,
        clusters=clusters,
        cell_proxies_lab=cell_proxies,
        cell_masks_proxy=cell_masks,
        fitness_fn=fitness_fn,
        tile_grads=tile_grads,
        cell_grads=cell_grads,
        grad_weight=omega_g
    )


def _compute_sobel_grad(L : np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(L, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=3, scale=0.25, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.Sobel(L, ddepth=cv2.CV_32F, dx=0, dy=1, ksize=3, scale=0.25, borderType=cv2.BORDER_REPLICATE)
    return np.stack((gx,gy), axis=-1)


# Table de sélection des méthodes de Phase 2
EXTRACTORS = {
    "basic": extract_basic,
    "lab_gradient": extract_lab_gradient,
}
