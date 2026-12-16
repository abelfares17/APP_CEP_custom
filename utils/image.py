"""Utilitaires images : I/O, conversions RGB <-> CIELAB, recadrage et voisinage de cellules."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


# --- I/O images (convention unique : RGB float32 dans [0, 1]) ---

def load_rgb(path: str | Path, max_side: int | None = None) -> np.ndarray:
    """Charge une image en RGB float32 [0, 1] (optionnellement redimensionnée si > max_side)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Image introuvable : {p}")
    with Image.open(p) as img:
        img = img.convert("RGB")
        if max_side is not None and max(img.size) > max_side:
            scale = max_side / max(img.size)
            img = img.resize(
                (max(1, int(round(img.width * scale))), max(1, int(round(img.height * scale)))),
                Image.Resampling.LANCZOS,
            )
        return np.asarray(img, dtype=np.float32) / 255.0


def save_rgb(rgb: np.ndarray, path: str | Path) -> Path:
    """Sauvegarde une image RGB float32 [0, 1] en PNG/JPG."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr_u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(arr_u8, mode="RGB").save(p)
    return p


# --- Conversions colorimétriques ---

def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """RGB float32 [0, 1] -> CIELAB standard (L* in [0,100], a*,b* in [-128,127])."""
    return cv2.cvtColor(np.clip(rgb, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2LAB).astype(np.float32)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """CIELAB standard -> RGB float32 [0, 1]."""
    return np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB), 0.0, 1.0).astype(np.float32)


def normalize_lab(lab: np.ndarray) -> np.ndarray:
    """CIELAB standard -> [0, 1]^3 (pour MAE et histogrammes)."""
    out = np.empty_like(lab, dtype=np.float32)
    out[..., 0] = lab[..., 0] / 100.0
    out[..., 1] = (lab[..., 1] + 128.0) / 255.0
    out[..., 2] = (lab[..., 2] + 128.0) / 255.0
    return np.clip(out, 0.0, 1.0)


def denormalize_lab(lab_norm: np.ndarray) -> np.ndarray:
    """[0, 1]^3 -> CIELAB standard."""
    out = np.empty_like(lab_norm, dtype=np.float32)
    out[..., 0] = lab_norm[..., 0] * 100.0
    out[..., 1] = lab_norm[..., 1] * 255.0 - 128.0
    out[..., 2] = lab_norm[..., 2] * 255.0 - 128.0
    return out


# --- Géométrie & voisinage ---

def center_crop_and_resize(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Recadre au centre au ratio (target_h / target_w) puis redimensionne sans déformation."""
    src_h, src_w = img.shape[:2]
    target_ratio = target_w / max(target_h, 1)
    src_ratio = src_w / max(src_h, 1)

    if src_ratio > target_ratio:
        new_w = max(1, int(round(src_h * target_ratio)))
        x0 = (src_w - new_w) // 2
        cropped = img[:, x0 : x0 + new_w]
    else:
        new_h = max(1, int(round(src_w / target_ratio)))
        y0 = (src_h - new_h) // 2
        cropped = img[y0 : y0 + new_h, :]

    interp = cv2.INTER_AREA if (target_h < cropped.shape[0] or target_w < cropped.shape[1]) else cv2.INTER_LINEAR
    return cv2.resize(cropped, (target_w, target_h), interpolation=interp).astype(img.dtype, copy=False)


def resize_mask(mask: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Redimensionne un masque booléen 2D par plus proche voisin."""
    out = cv2.resize(mask.astype(np.uint8), (target_w, target_h), interpolation=cv2.INTER_NEAREST).astype(bool)
    if not np.any(out):
        out[target_h // 2, target_w // 2] = True
    return out


def build_adjacency(label_map: np.ndarray, num_cells: int) -> dict[int, set[int]]:
    """Graphe d'adjacence d'ordre 1 (4-connexité) depuis une label_map (H, W)."""
    adj: dict[int, set[int]] = {i: set() for i in range(num_cells)}
    for a_arr, b_arr in (
        (label_map[:, :-1], label_map[:, 1:]),
        (label_map[:-1, :], label_map[1:, :]),
    ):
        ys, xs = np.nonzero(a_arr != b_arr)
        for a, b in zip(a_arr[ys, xs], b_arr[ys, xs]):
            ai, bi = int(a), int(b)
            adj[ai].add(bi)
            adj[bi].add(ai)
    return adj


def k_hop_neighbors(adjacency: dict[int, set[int]], cell_id: int, order: int) -> set[int]:
    """Retourne le voisinage d'ordre `order` (N_r(l)) autour de `cell_id`."""
    if order <= 0:
        return set()
    visited = {cell_id}
    queue: deque[tuple[int, int]] = deque([(cell_id, 0)])
    result: set[int] = set()
    while queue:
        curr, dist = queue.popleft()
        if dist == order:
            continue
        for nxt in adjacency.get(curr, ()):
            if nxt not in visited:
                visited.add(nxt)
                result.add(nxt)
                queue.append((nxt, dist + 1))
    return result
