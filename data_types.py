"""Structures de données partagées entre les 4 phases (équivalent d'un `types.hpp`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from utils.image import build_adjacency, k_hop_neighbors, normalize_lab, rgb_to_lab


@dataclass
class TargetImage:
    """Image cible dans les 3 représentations utilisées par le pipeline."""

    rgb: np.ndarray        # (H, W, 3) float32 [0, 1]
    lab: np.ndarray        # (H, W, 3) float32 CIELAB standard
    lab_norm: np.ndarray   # (H, W, 3) float32 CIELAB normalisé [0, 1]

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.rgb.shape[0]), int(self.rgb.shape[1]))

    @classmethod
    def from_rgb(cls, rgb: np.ndarray) -> TargetImage:
        rgb_f32 = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
        lab = rgb_to_lab(rgb_f32)
        return cls(rgb=rgb_f32, lab=lab, lab_norm=normalize_lab(lab))


@dataclass
class Cell:
    """Une cellule V_l issue du découpage."""

    cell_id: int
    center: tuple[float, float]          # (y, x)
    bbox: tuple[int, int, int, int]      # (y_min, y_max, x_min, x_max)
    mask: np.ndarray                     # (h_l, w_l) bool dans bbox
    area: int
    saliency: float = 0.0                # Saillance moyenne S_bar_l dans [0, 1]

    @property
    def height(self) -> int:
        return self.bbox[1] - self.bbox[0]

    @property
    def width(self) -> int:
        return self.bbox[3] - self.bbox[2]


@dataclass
class Tessellation:
    """Sortie de la Phase 1 : partition en D cellules + graphe d'adjacence."""

    label_map: np.ndarray                # (H, W) int32 dans [0, D-1]
    cells: list[Cell]
    adjacency: dict[int, set[int]]       # Voisinage d'ordre 1 : N_1(l)
    edge_map: np.ndarray | None = None
    saliency_map: np.ndarray | None = None
    density_map: np.ndarray | None = None

    @property
    def num_cells(self) -> int:
        return len(self.cells)

    def neighbors(self, cell_id: int, order: int = 1) -> set[int]:
        if order <= 0:
            return set()
        if order == 1:
            return set(self.adjacency.get(cell_id, ()))
        return k_hop_neighbors(self.adjacency, cell_id, order)

    def neighbor_table(self, order: int = 1) -> list[np.ndarray]:
        """Pré-calcule N_r(l) en tableaux int32 (pratique pour Numba en Phase 3)."""
        return [
            np.array(sorted(self.neighbors(l, order)), dtype=np.int32)
            for l in range(self.num_cells)
        ]

    @classmethod
    def from_label_map(
        cls,
        label_map: np.ndarray,
        centers: np.ndarray | None = None,
        edge_map: np.ndarray | None = None,
        saliency_map: np.ndarray | None = None,
        density_map: np.ndarray | None = None,
    ) -> Tessellation:
        """Construit automatiquement cells + adjacency depuis une label_map (H, W)."""
        raw = np.asarray(label_map, dtype=np.int32)
        unique_ids = np.unique(raw)
        if np.array_equal(unique_ids, np.arange(len(unique_ids), dtype=np.int32)):
            compact = raw
            remapped_centers = centers
        else:
            remap = np.full(int(unique_ids.max()) + 1, -1, dtype=np.int32)
            remap[unique_ids] = np.arange(len(unique_ids), dtype=np.int32)
            compact = remap[raw]
            remapped_centers = centers[unique_ids] if centers is not None else None

        num_cells = len(unique_ids)
        h, w = compact.shape
        ys, xs = np.indices((h, w))
        flat = compact.ravel()
        order = np.argsort(flat, kind="mergesort")
        s_labels = flat[order]
        s_y = ys.ravel()[order]
        s_x = xs.ravel()[order]
        splits = np.flatnonzero(np.diff(s_labels)) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [len(s_labels)]))

        cells: list[Cell] = []
        for l in range(num_cells):
            sy = s_y[starts[l] : ends[l]]
            sx = s_x[starts[l] : ends[l]]
            y0, y1 = int(sy.min()), int(sy.max()) + 1
            x0, x1 = int(sx.min()), int(sx.max()) + 1
            mask = compact[y0:y1, x0:x1] == l
            cy, cx = (
                (float(remapped_centers[l, 0]), float(remapped_centers[l, 1]))
                if remapped_centers is not None
                else (float(sy.mean()), float(sx.mean()))
            )
            sal = float(saliency_map[sy, sx].mean()) if saliency_map is not None else 0.0
            cells.append(Cell(l, (cy, cx), (y0, y1, x0, x1), mask, int(len(sy)), sal))

        return cls(
            label_map=compact,
            cells=cells,
            adjacency=build_adjacency(compact, num_cells),
            edge_map=edge_map,
            saliency_map=saliency_map,
            density_map=density_map,
        )


@dataclass
class Features:
    """Sortie de la Phase 2 : proxies s x s, clusters K-means et fonction fitness(l, k)."""

    tiles: Sequence[np.ndarray]              # STL10Dataset (memmap) ou liste de tuiles RGB
    tile_proxies_lab: np.ndarray             # (n, s, s, 3) float32 normalisé [0, 1]
    histograms: np.ndarray                   # (n, 3*B) float32
    cluster_ids: np.ndarray                  # (n,) int32 dans [0, K-1]
    clusters: dict[int, np.ndarray]          # cluster_id -> indices de tuiles (int32)
    cell_proxies_lab: np.ndarray             # (D, s, s, 3) float32 normalisé [0, 1]
    cell_masks_proxy: np.ndarray             # (D, s, s) bool
    fitness_fn: Callable[[int, int], float]  # fitness(cell_id, tile_id) -> float
    tile_grads: np.ndarray | None = None     # (n, s, s, 2) optionnel
    cell_grads: np.ndarray | None = None     # (D, s, s, 2) optionnel
    grad_weight: float = 0.0

    @property
    def num_tiles(self) -> int:
        return int(self.tile_proxies_lab.shape[0])


@dataclass
class Assignment:
    """Sortie de la Phase 3 : vecteur d'assignation x = (x_1, ..., x_D)."""

    tile_indices: np.ndarray                 # (D,) int32 dans [0, n-1]
    cell_fitness: np.ndarray                 # (D,) float32
    history: list[tuple[int, float]] = field(default_factory=list)  # Courbe (eval, F(x))


@dataclass
class MosaicResult:
    """Résultat complet d'un run du pipeline."""

    mosaic_rgb: np.ndarray
    tessellation: Tessellation
    assignment: Assignment
    metrics: dict[str, float]
    timings: dict[str, float]
