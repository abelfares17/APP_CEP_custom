"""Phase 1 — Découpage de l'image cible (TargetImage -> Tessellation).

Référence : Section "Phase 1" de `guide_theorique_pipeline.md`.
"""

from __future__ import annotations

import math

import numpy as np
import cv2
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans

from data_types import TargetImage, Tessellation


def tile_grid(target: TargetImage, cfg: dict) -> Tessellation:
    """[Baseline] Découpe l'image en une grille rectangulaire d'environ `num_cells` blocs."""
    h, w = target.shape
    num_cells = int(cfg.get("num_cells", 400))
    aspect = w / max(h, 1)
    n_rows = max(1, int(round(math.sqrt(num_cells / max(aspect, 1e-6)))))
    n_cols = max(1, int(round(num_cells / n_rows)))

    y_edges = np.linspace(0, h, n_rows + 1, dtype=int)
    x_edges = np.linspace(0, w, n_cols + 1, dtype=int)

    label_map = np.zeros((h, w), dtype=np.int32)
    cell_id = 0
    for r in range(n_rows):
        for c in range(n_cols):
            label_map[y_edges[r] : y_edges[r + 1], x_edges[c] : x_edges[c + 1]] = cell_id
            cell_id += 1

    return Tessellation.from_label_map(label_map)


def tile_voronoi_cvt(target: TargetImage, cfg: dict) -> Tessellation:
    """Diagramme de Voronoï Centroïdal (CVT) guidé par contours + saillance.
    """
    num_cells = int(cfg.get("num_cells", 400))
    rho_0 = float(cfg.get("rho_0", 0.2))
    beta_edge = float(cfg.get("beta_edge", 1.0))
    beta_saliency = float(cfg.get("beta_saliency", 1.5))
    sigma_edge = float(cfg.get("sigma_edge", 5.0))
    lloyd_iters = int(cfg.get("lloyd_iters", 20))
    lloyd_tol = float(cfg.get("lloyd_tol", 0.5))
    seed = int(cfg.get("seed", 42))

    edge_map = compute_edge_map(target, sigma_edge)
    saliency_map = compute_saliency_map(target, seed)
    density_map = compute_density_map(edge_map, saliency_map, rho_0, beta_edge, beta_saliency)
    initial_centers = sample_initial_centers(density_map, num_cells, seed)
    label_map, centers = run_weighted_lloyd(initial_centers, density_map, lloyd_iters, lloyd_tol)

    return Tessellation.from_label_map(
        label_map=label_map,
        centers=centers,
        edge_map=edge_map,
        saliency_map=saliency_map,
        density_map=density_map,
    )

def compute_edge_map(target: TargetImage, sigma_edge: float) -> np.ndarray:
    """Entrées : target (contient la luminance L dans [0, 1]), sigma_edge
        Sortie : edge_map (H, W) float32 dans [0, 1]
    """
    L_u8 = np.clip(target.lab_norm[..., 0] * 255.0, 0, 255).astype(np.uint8)
    L_blurred = cv2.GaussianBlur(L_u8, ksize=(5, 5), sigmaX=0)
    edges = cv2.Canny(L_blurred, 50, 150)

    if not np.any(edges):
        return np.zeros(target.shape, dtype=np.float32)

    dist = cv2.distanceTransform(255 - edges,cv2.DIST_L2, 5)

    E = np.exp(- dist ** 2 / (2 * sigma_edge ** 2))
    return E.astype(np.float32)


def _norm01(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(arr.min()), float(arr.max())
    return ((arr - lo) / (hi - lo + 1e-8)).astype(np.float32)


def compute_saliency_map(target: TargetImage, seed: int) -> np.ndarray:
    """Saillance combinée : Cheng HC (2011) + Boundary Prior (2014) + DoG (Itti 1998)."""
    h, w = target.shape
    lab_blur = cv2.GaussianBlur(target.lab, ksize=(5, 5), sigmaX=0)
    flat_lab = lab_blur.reshape(-1, 3)

    # 1. Global Contrast HC
    k_colors = 32
    km = MiniBatchKMeans(n_clusters=k_colors, random_state=seed, n_init="auto")
    labels = km.fit_predict(flat_lab)
    centers = km.cluster_centers_                                
    freqs = np.bincount(labels, minlength=k_colors) / len(labels)
    dist_mat = cdist(centers, centers, metric="euclidean")
    color_sal = dist_mat @ freqs
    s_hc = _norm01(color_sal[labels].reshape(h, w))

    # 2. Boundary Prior (constraste vs couleur des bords)
    bw = max(4, min(h, w) // 40)
    border_pixels = np.concatenate([
        lab_blur[:bw, :, :].reshape(-1, 3),
        lab_blur[-bw:, :, :].reshape(-1, 3),
        lab_blur[:, :bw, :].reshape(-1, 3),
        lab_blur[:, -bw:, :].reshape(-1, 3),
    ], axis=0)
    km_b = MiniBatchKMeans(n_clusters=8, random_state=42, n_init="auto").fit(border_pixels)
    # Distance minimale de chaque couleur quantifiée aux couleurs de bord
    bnd_dist = cdist(centers, km_b.cluster_centers_, metric="euclidean").min(axis=1)
    s_bnd = _norm01(bnd_dist[labels].reshape(h, w))

    # 3. Contraste local centre-entourage DoG
    sigma_large = max(7.0, min(h, w) / 20.0)
    lab_coarse = cv2.GaussianBlur(target.lab, ksize=(0, 0), sigmaX=sigma_large)
    s_dog = _norm01(np.linalg.norm(lab_blur - lab_coarse, axis=-1))

    # Combinaison normalisée
    S = 0.35 * s_hc + 0.45 * s_bnd + 0.20 * s_dog
    return _norm01(S)




def compute_density_map(
    edge_map: np.ndarray, saliency_map: np.ndarray,
    rho_0: float, beta_edge: float, beta_saliency: float,
) -> np.ndarray:
    """Retourne rho : (H, W) float32 positive."""
    rho = (rho_0 + beta_edge * edge_map + beta_saliency * saliency_map) ** 2
    return np.maximum(rho.astype(np.float32), 1e-6)

def sample_initial_centers(
    density_map: np.ndarray, num_cells: int, seed: int,
) -> np.ndarray:
    """Retourne centers : (D, 2) float32 en coordonnées (y, x)."""
    h, w = density_map.shape
    rng = np.random.default_rng(seed)
    flat_rho = density_map.ravel().astype(np.float64)
    probs = flat_rho / np.sum(flat_rho)
    idx = rng.choice(np.size(flat_rho), size=min(num_cells, flat_rho.size), replace=False, p=probs)
    ys, xs = np.divmod(idx, w)
    centers = np.column_stack([ys,xs]).astype(np.float32)
    return centers


def run_weighted_lloyd(
    initial_centers: np.ndarray, density_map: np.ndarray,
    max_iters: int, tol: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Retourne (label_map (H, W) int32, centers (D, 2) float32)."""
    h, w = density_map.shape
    grid_y, grid_x = np.indices((h,w), dtype=np.float32)
    flat_rho = density_map.ravel()
    flat_y = grid_y.ravel()
    flat_x = grid_x.ravel()
    pixel_coords = np.column_stack((flat_y, flat_x))
    centers = initial_centers.copy()
    D = len(centers)

    for iter in range(max_iters):
        _, flat_labels = cKDTree(centers).query(pixel_coords, workers=-1)
        w_sum = np.bincount(flat_labels, weights=flat_rho, minlength=D)
        y_sum = np.bincount(flat_labels, weights=flat_y * flat_rho, minlength=D)
        x_sum = np.bincount(flat_labels, weights=flat_x * flat_rho, minlength=D)
        new_centers = centers.copy()
        mask = (w_sum > 0)
        new_centers[mask, 0] = y_sum[mask] / w_sum[mask]
        new_centers[mask, 1] = x_sum[mask] / w_sum[mask]
        max_shift = float(np.linalg.norm(new_centers - centers, axis=1).max())
        centers = new_centers

        if max_shift < tol:
            break

    _, flat_labels = cKDTree(centers).query(pixel_coords, workers=-1)
    label_map = flat_labels.reshape(h, w).astype(np.int32)

    return (label_map, centers)

def _norm01(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(arr.min()), float(arr.max())
    return ((arr - lo) / (hi - lo + 1e-8)).astype(np.float32)

# Table de sélection des méthodes de Phase 1
TILERS = {
    "grid": tile_grid,
    "voronoi_cvt": tile_voronoi_cvt,
}
