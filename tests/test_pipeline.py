"""Tests simples des contrats entre les 4 phases (lancer avec `pytest`)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Permet d'importer les modules depuis la racine du dépôt sans packaging
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_types import TargetImage  # noqa: E402
from phases.assembly import ASSEMBLERS  # noqa: E402
from phases.assignment import ASSIGNERS  # noqa: E402
from phases.extraction import EXTRACTORS  # noqa: E402
from phases.tiling import TILERS  # noqa: E402
from pipeline import run_pipeline  # noqa: E402
from utils.image import denormalize_lab, lab_to_rgb, normalize_lab, rgb_to_lab  # noqa: E402
from utils.stl10 import STL10Dataset  # noqa: E402


@pytest.fixture
def dummy_target() -> TargetImage:
    h, w = 64, 80
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    rgb[..., 0] = xx / (w - 1)
    rgb[..., 1] = yy / (h - 1)
    rgb[..., 2] = 0.5
    rgb[16:48, 24:56] = np.array([0.9, 0.2, 0.1], dtype=np.float32)
    return TargetImage.from_rgb(rgb)


@pytest.fixture
def dummy_tiles() -> list[np.ndarray]:
    rng = np.random.default_rng(123)
    return [
        np.clip(
            rng.uniform(0.0, 1.0, (1, 1, 3)) + rng.uniform(-0.1, 0.1, (24, 24, 3)), 0.0, 1.0
        ).astype(np.float32)
        for _ in range(40)
    ]


def _skip_if_todo(fn):
    try:
        return fn()
    except NotImplementedError as exc:
        pytest.skip(f"Pas encore implémenté : {exc}")


def test_lab_roundtrip(dummy_target):
    lab_norm = normalize_lab(rgb_to_lab(dummy_target.rgb))
    assert 0.0 <= lab_norm.min() <= lab_norm.max() <= 1.0
    rec = lab_to_rgb(denormalize_lab(lab_norm))
    assert np.allclose(dummy_target.rgb, rec, atol=2e-2)


def test_stl10_memmap(tmp_path):
    rng = np.random.default_rng(7)
    imgs = rng.integers(0, 256, size=(4, 96, 96, 3), dtype=np.uint8)
    raw = np.ascontiguousarray(imgs.transpose(0, 3, 2, 1))
    bin_path = tmp_path / "mini.bin"
    raw.tofile(bin_path)

    ds = STL10Dataset(bin_path, max_tiles=3)
    assert len(ds) == 3
    assert ds[0].shape == (96, 96, 3) and ds[0].dtype == np.float32
    assert np.allclose(ds[0], imgs[0].astype(np.float32) / 255.0)


def test_pipeline_end_to_end(dummy_target, dummy_tiles, tmp_path):
    cfg = {
        "tiler": "grid",
        "extractor": "basic",
        "assigner": "greedy",
        "assembler": "direct",
        "save_debug": True,
        "tiling": {"num_cells": 25},
        "extraction": {"proxy_size": 8, "hist_bins": 8, "num_clusters": 6},
        "assignment": {"n_redu": 3, "neighbor_order": 1},
        "assembly": {"draw_borders": False},
    }
    res = run_pipeline(cfg, target_rgb=dummy_target.rgb, tiles=dummy_tiles, output_dir=tmp_path)
    assert res.mosaic_rgb.shape == dummy_target.rgb.shape
    assert res.metrics["global_violations"] == 0.0
    assert res.metrics["local_collisions"] == 0.0
    assert (tmp_path / "mosaic.png").is_file()
    assert (tmp_path / "report.json").is_file()


@pytest.mark.parametrize("name", sorted(TILERS))
def test_tiler(name, dummy_target):
    tess = _skip_if_todo(lambda: TILERS[name](dummy_target, {"num_cells": 20, "lloyd_iters": 5}))
    assert tess.label_map.shape == dummy_target.shape
    assert sum(c.area for c in tess.cells) == dummy_target.shape[0] * dummy_target.shape[1]


@pytest.mark.parametrize("name", sorted(EXTRACTORS))
def test_extractor(name, dummy_target, dummy_tiles):
    tess = TILERS["grid"](dummy_target, {"num_cells": 16})
    feats = _skip_if_todo(
        lambda: EXTRACTORS[name](
            dummy_target, tess, dummy_tiles, {"proxy_size": 8, "hist_bins": 8, "num_clusters": 5}
        )
    )
    assert feats.num_tiles == len(dummy_tiles)
    assert np.isfinite(feats.fitness_fn(0, 0))


@pytest.mark.parametrize("name", sorted(ASSIGNERS))
def test_assigner(name, dummy_target, dummy_tiles):
    tess = TILERS["grid"](dummy_target, {"num_cells": 20})
    feats = EXTRACTORS["basic"](dummy_target, tess, dummy_tiles, {"proxy_size": 8, "num_clusters": 5})
    assign = _skip_if_todo(
        lambda: ASSIGNERS[name](tess, feats, {"n_redu": 3, "neighbor_order": 1, "max_evaluations": 500})
    )
    assert assign.tile_indices.shape == (tess.num_cells,)


@pytest.mark.parametrize("name", sorted(ASSEMBLERS))
def test_assembler(name, dummy_target, dummy_tiles):
    tess = TILERS["grid"](dummy_target, {"num_cells": 16})
    feats = EXTRACTORS["basic"](dummy_target, tess, dummy_tiles, {"proxy_size": 8, "num_clusters": 5})
    assign = ASSIGNERS["greedy"](tess, feats, {"n_redu": 3, "neighbor_order": 1})
    out = _skip_if_todo(lambda: ASSEMBLERS[name](dummy_target, tess, feats, assign, {}))
    assert out.shape == dummy_target.rgb.shape
    assert 0.0 <= float(out.min()) <= float(out.max()) <= 1.0
