"""Orchestrateur du pipeline : enchaîne simplement Phase 1 -> Phase 2 -> Phase 3 -> Phase 4."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from data_types import MosaicResult, TargetImage
from phases.assembly import ASSEMBLERS
from phases.assignment import ASSIGNERS
from phases.extraction import EXTRACTORS
from phases.tiling import TILERS
from utils.image import load_rgb, save_rgb
from utils.metrics import evaluate_mosaic, save_debug_plots
from utils.stl10 import STL10Dataset


def _pick(table: dict, name: str, label: str):
    if name not in table:
        raise KeyError(f"{label} inconnu : '{name}'. Choix : {sorted(table.keys())}")
    return table[name]


def run_pipeline(
    cfg: dict,
    target_rgb: np.ndarray | None = None,
    tiles: Sequence[np.ndarray] | None = None,
    output_dir: str | Path | None = None,
) -> MosaicResult:
    """Exécute les 4 phases du pipeline, mesure les temps et calcule les métriques."""
    tiler_fn = _pick(TILERS, cfg["tiler"], "tiler")
    extractor_fn = _pick(EXTRACTORS, cfg["extractor"], "extractor")
    assigner_fn = _pick(ASSIGNERS, cfg["assigner"], "assigner")
    assembler_fn = _pick(ASSEMBLERS, cfg["assembler"], "assembler")

    if target_rgb is None:
        target_rgb = load_rgb(cfg["target_path"], max_side=cfg.get("target_max_side"))
    if tiles is None:
        tiles = STL10Dataset(cfg["stl10_bin"], max_tiles=cfg.get("max_tiles"))

    target = TargetImage.from_rgb(target_rgb)
    timings: dict[str, float] = {}

    # Phase 1 — Découpage
    t0 = time.perf_counter()
    tessellation = tiler_fn(target, cfg.get("tiling", {}))
    timings["phase1_tiling_s"] = time.perf_counter() - t0

    # Phase 2 — Extraction & Clustering
    t0 = time.perf_counter()
    features = extractor_fn(target, tessellation, tiles, cfg.get("extraction", {}))
    timings["phase2_extraction_s"] = time.perf_counter() - t0

    # Phase 3 — Assignation sous contraintes
    t0 = time.perf_counter()
    assignment = assigner_fn(tessellation, features, cfg.get("assignment", {}))
    timings["phase3_assignment_s"] = time.perf_counter() - t0

    # Phase 4 — Assemblage & Post-traitement
    t0 = time.perf_counter()
    mosaic_rgb = assembler_fn(target, tessellation, features, assignment, cfg.get("assembly", {}))
    mosaic_rgb = np.clip(mosaic_rgb, 0.0, 1.0).astype(np.float32)
    timings["phase4_assembly_s"] = time.perf_counter() - t0
    timings["total_s"] = sum(timings.values())

    # Évaluation
    assign_cfg = cfg.get("assignment", {})
    metrics = evaluate_mosaic(
        target=target,
        mosaic_rgb=mosaic_rgb,
        tessellation=tessellation,
        assignment=assignment,
        num_tiles=features.num_tiles,
        n_redu=int(assign_cfg.get("n_redu", 5)),
        neighbor_order=int(assign_cfg.get("neighbor_order", 1)),
    )

    # Sauvegardes
    out = output_dir if output_dir is not None else cfg.get("output_dir")
    if out is not None:
        out_path = Path(out)
        out_path.mkdir(parents=True, exist_ok=True)
        save_rgb(mosaic_rgb, out_path / "mosaic.png")
        report = {
            "methods": {
                "tiler": cfg["tiler"],
                "extractor": cfg["extractor"],
                "assigner": cfg["assigner"],
                "assembler": cfg["assembler"],
            },
            "num_cells": tessellation.num_cells,
            "num_tiles": features.num_tiles,
            "metrics": metrics,
            "timings": timings,
        }
        (out_path / "report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if cfg.get("save_debug", True):
            save_debug_plots(out_path, target.rgb, mosaic_rgb, tessellation, assignment)

    return MosaicResult(
        mosaic_rgb=mosaic_rgb,
        tessellation=tessellation,
        assignment=assignment,
        metrics=metrics,
        timings=timings,
    )
