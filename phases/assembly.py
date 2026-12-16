"""Phase 4 — Assemblage haute résolution & Harmonisation colorimétrique.

Référence : Section "Phase 4" de `guide_theorique_pipeline.md`.
"""

from __future__ import annotations

import numpy as np

from utils.image import center_crop_and_resize, lab_to_rgb, rgb_to_lab

from data_types import Assignment, Features, TargetImage, Tessellation
from utils.image import center_crop_and_resize
from utils.metrics import draw_borders


def assemble_direct(
    target: TargetImage,
    tessellation: Tessellation,
    features: Features,
    assignment: Assignment,
    cfg: dict,
) -> np.ndarray:
    """[Baseline] Projette chaque tuile STL-10 dans son polygone V_l sans correction couleur."""
    canvas = np.zeros_like(target.rgb, dtype=np.float32)
    for cell in tessellation.cells:
        y0, y1, x0, x1 = cell.bbox
        tile_rgb = features.tiles[int(assignment.tile_indices[cell.cell_id])]
        projected = center_crop_and_resize(tile_rgb, cell.height, cell.width)
        canvas[y0:y1, x0:x1][cell.mask] = projected[cell.mask]

    if cfg.get("draw_borders", False):
        canvas = draw_borders(canvas, tessellation.label_map)
    return canvas

def _sym_mat_pow(mat, power):
    eigvals, eigvecs = np.linalg.eigh(mat)
    # Sécurité numérique : empêcher les valeurs propres <= 0 dues aux arrondis
    eigvals = np.maximum(eigvals, 1e-12)
    return (eigvecs * (eigvals ** power)) @ eigvecs.T

def _compute_mk_matrix(cov_u, cov_v):
    """
    Entrees : 
        cov_u : 3x3 float64
        cov_v : 3x3 float64
    Sortie :
        matrice 3x3 float64
    """
    sqrt_u = _sym_mat_pow(cov_u, 0.5)
    inv_sqrt_u = _sym_mat_pow(cov_u, -0.5)

    M = sqrt_u @ cov_v @ sqrt_u
    # Garantir la symétrie
    M = 0.5 * (M + M.T)

    sqrt_M = _sym_mat_pow(M,0.5)

    return inv_sqrt_u @ sqrt_M @ inv_sqrt_u

def _transfer_monge_kantorovitch(u, v, eps, gamma):
    """
    Entrees : 
        u     : pixels CIELAB de la tuile masquée, shape (N, 3) float32,
        v     : pixels CIELAB de la cellule cible, shape (N, 3) float32,
        eps   : régularisation (défaut 1e-5),
        gamma : facteur de dosage dans [0, 1] (défaut 0.75)
    Sortie :
        pixels harmonisés (N, 3) float32 
    """
    N,_ = u.shape
    # Cas dégénéré : cellule d'un seul pixel (covariance impossible car N - 1 = 0)
    if N < 2:
        u_out = (1.0 - gamma) * u + gamma * v
        return u_out.astype(np.float32)

    # Passer en float64 pour la stabilité de l'algèbre linéaire 3x3
    u64 = u.astype(np.float64)
    v64 = v.astype(np.float64)

    # 1. Moyennes (vecteurs de taille 3)
    mu_u = np.mean(u64, axis=0)
    mu_v = np.mean(v64, axis=0)

    # 2. Covariances 3x3 régularisées (+ eps * I_3)
    cov_u = np.cov(u64, rowvar=False) + eps * np.eye(3, dtype=np.float64)
    cov_v = np.cov(v64, rowvar=False) + eps * np.eye(3, dtype=np.float64)

    # 3. Matrice optimale T_MK (3x3)
    T_mk = _compute_mk_matrix(cov_u, cov_v)

    # 4. Transformation affine
    t_u = (u64 - mu_u) @ T_mk.T + mu_v

    # 5. Mélange dosé par gamma
    u_out = (1.0 - gamma) * u64 + gamma * t_u

    # 6. Bornage dans le domaine CIELAB valide avant reconversion RGB
    u_out[:, 0] = np.clip(u_out[:, 0], 0.0,100.0)
    u_out[:, 1:] = np.clip(u_out[:, 1:], -128.0, 127.0)

    return u_out.astype(np.float32)

def assemble_monge_kantorovitch(
    target: TargetImage,
    tessellation: Tessellation,
    features: Features,
    assignment: Assignment,
    cfg: dict,
) -> np.ndarray:
    """Transfert linéaire de Monge-Kantorovitch (Pitié & Kokaram, 2007)."""
    eps = cfg.get("mk_reg_eps",1e-5)
    gamma = cfg.get("color_strength",0.75)
    borders = cfg.get("draw_borders", False)

    canvas_lab = np.zeros(target.lab.shape)

    for cell in tessellation.cells:
        y0, y1, x0, x1 = cell.bbox
        tile_rgb = features.tiles[assignment.tile_indices[cell.cell_id]]
        projected_rgb = center_crop_and_resize(tile_rgb, cell.height, cell.width)
        projected_lab = rgb_to_lab(projected_rgb)
        u = projected_lab[cell.mask]
        v = target.lab[y0:y1, x0:x1][cell.mask]
        u_out = _transfer_monge_kantorovitch(u, v, eps, gamma)
        canvas_lab[y0:y1, x0:x1][cell.mask] = u_out

    # Convert to RGB
    mosaic_rgb = lab_to_rgb(canvas_lab)
    if borders:
        mosaic_rgb = draw_borders(mosaic_rgb, tessellation.label_map)

    return mosaic_rgb

def assemble_gradient_preserving(
    target: TargetImage,
    tessellation: Tessellation,
    features: Features,
    assignment: Assignment,
    cfg: dict,
) -> np.ndarray:
    """[À implémenter — Option B] Gradient-Preserving Color Transfer (Xiao & Ma, 2009).

    Paramètres dans `cfg` (section `assembly` de `config.yaml`) :
    - gpct_lambda (1.0), draw_borders

    Formules (Section 4.2 du guide) :
    Pour chaque cellule V_l (patch source s, patch référence r) :
    1. Transfert intermédiaire `f` (histogram matching ou Monge-Kantorovitch).
    2. Résoudre canal par canal le système linéaire creux symétrique défini positif :
       [I + lambda * (Dx^T Dx + Dy^T Dy)] o = f + lambda * (Dx^T Dx + Dy^T Dy) s
       via `scipy.sparse.linalg.spsolve` ou `cg`.
    """
    raise NotImplementedError(
        "Implémenter `assemble_gradient_preserving` dans phases/assembly.py (Phase 4.2)."
    )


# Table de sélection des méthodes de Phase 4
ASSEMBLERS = {
    "direct": assemble_direct,
    "monge_kantorovitch": assemble_monge_kantorovitch,
    "gradient_preserving": assemble_gradient_preserving,
}
