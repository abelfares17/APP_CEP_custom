"""Métriques d'évaluation quantitative et sauvegarde des images debug."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from data_types import Assignment, TargetImage, Tessellation  # noqa: E402
from utils.image import rgb_to_lab  # noqa: E402


def evaluate_mosaic(
    target: TargetImage,
    mosaic_rgb: np.ndarray,
    tessellation: Tessellation,
    assignment: Assignment,
    num_tiles: int,
    n_redu: int,
    neighbor_order: int,
) -> dict[str, float]:
    """Calcule MAE RGB, Delta E, PSNR, diversité et violations de contraintes."""
    mae_rgb = float(np.mean(np.abs(target.rgb - mosaic_rgb)))
    mse = float(np.mean((target.rgb - mosaic_rgb) ** 2))
    psnr_db = float("inf") if mse <= 1e-12 else float(10.0 * np.log10(1.0 / mse))
    delta_e = float(np.mean(np.linalg.norm(target.lab - rgb_to_lab(mosaic_rgb), axis=-1)))

    counts = np.bincount(assignment.tile_indices, minlength=num_tiles)
    unique_used = int(np.sum(counts > 0))
    global_violations = int(np.sum(counts > n_redu))

    local_collisions = 0
    if neighbor_order > 0:
        for l in range(tessellation.num_cells):
            xl = int(assignment.tile_indices[l])
            for m in tessellation.neighbors(l, neighbor_order):
                if m > l and int(assignment.tile_indices[m]) == xl:
                    local_collisions += 1

    return {
        "mae_rgb": mae_rgb,
        "mean_delta_e": delta_e,
        "psnr_db": psnr_db,
        "mean_cell_fitness": float(np.mean(assignment.cell_fitness)),
        "unique_tiles_used": float(unique_used),
        "uniqueness_ratio": float(unique_used / max(tessellation.num_cells, 1)),
        "max_tile_usage": float(counts.max()),
        "global_violations": float(global_violations),
        "local_collisions": float(local_collisions),
    }


def draw_borders(rgb: np.ndarray, label_map: np.ndarray) -> np.ndarray:
    """Superpose en rouge les frontières entre cellules."""
    out = rgb.copy()
    edges = np.zeros(label_map.shape, dtype=bool)
    edges[:, :-1] |= label_map[:, :-1] != label_map[:, 1:]
    edges[:-1, :] |= label_map[:-1, :] != label_map[1:, :]
    out[edges] = np.array([1.0, 0.15, 0.15], dtype=np.float32)
    return out


def save_debug_plots(
    output_dir: str | Path,
    target_rgb: np.ndarray,
    mosaic_rgb: np.ndarray,
    tessellation: Tessellation,
    assignment: Assignment,
) -> None:
    """Sauvegarde comparaison cible/découpage/mosaïque, cartes de densité et courbe CEP."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(np.clip(target_rgb, 0, 1))
    axes[0].set_title("Cible")
    axes[0].axis("off")

    axes[1].imshow(draw_borders(target_rgb, tessellation.label_map))
    axes[1].set_title(f"Découpage ({tessellation.num_cells} cellules)")
    axes[1].axis("off")

    axes[2].imshow(np.clip(mosaic_rgb, 0, 1))
    axes[2].set_title("Photomosaïque")
    axes[2].axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "debug_overview.png", dpi=150)
    plt.close(fig)

    maps = [
        ("Contours E(p)", tessellation.edge_map),
        ("Saillance S(p)", tessellation.saliency_map),
        ("Densité rho(p)", tessellation.density_map),
    ]
    available = [(t, m) for t, m in maps if m is not None]
    if available:
        fig, axes = plt.subplots(1, len(available), figsize=(5 * len(available), 4))
        if len(available) == 1:
            axes = [axes]
        for ax, (title, data) in zip(axes, available):
            im = ax.imshow(data, cmap="inferno")
            ax.set_title(title)
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(out_dir / "debug_density_maps.png", dpi=150)
        plt.close(fig)

    if assignment.history:
        steps, scores = zip(*assignment.history)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(steps, scores, linewidth=1.8)
        ax.set_xlabel("Évaluations")
        ax.set_ylabel("Fitness globale F(x)")
        ax.set_title("Convergence Phase 3")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "debug_convergence.png", dpi=150)
        plt.close(fig)
