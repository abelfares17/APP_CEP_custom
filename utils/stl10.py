"""Lecture directe des fichiers binaires STL-10 via np.memmap (sans extraction sur disque)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

STL10_H, STL10_W, STL10_C = 96, 96, 3
STL10_IMAGE_BYTES = STL10_H * STL10_W * STL10_C


class STL10Dataset:
    """Accès indexé O(1) aux images 96x96 RGB d'un fichier `.bin` STL-10.

    Utilisation :
        tiles = STL10Dataset("data/stl10_binary/train_X.bin", max_tiles=5000)
        img = tiles[0]  # np.ndarray (96, 96, 3) float32 RGB dans [0, 1]
    """

    def __init__(self, bin_path: str | Path, max_tiles: int | None = None) -> None:
        self.path = Path(bin_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Fichier STL-10 introuvable : {self.path}")

        n_bytes = self.path.stat().st_size
        if n_bytes == 0 or n_bytes % STL10_IMAGE_BYTES != 0:
            raise ValueError(f"Fichier binaire STL-10 invalide : {self.path} ({n_bytes} octets)")

        total = n_bytes // STL10_IMAGE_BYTES
        self.num_tiles = min(total, max_tiles) if max_tiles is not None else total
        self._memmap = np.memmap(
            self.path,
            dtype=np.uint8,
            mode="r",
            shape=(total, STL10_C, STL10_H, STL10_W),
        )

    def __len__(self) -> int:
        return self.num_tiles

    def __getitem__(self, idx: int) -> np.ndarray:
        """Retourne l'image `idx` en RGB float32 [0, 1] de shape (96, 96, 3)."""
        if idx < 0:
            idx += self.num_tiles
        if idx < 0 or idx >= self.num_tiles:
            raise IndexError(f"Indice {idx} hors bornes [0, {self.num_tiles - 1}]")
        # Format STL-10 column-major (C, W, H) -> (H, W, C)
        img = np.ascontiguousarray(self._memmap[idx].transpose(2, 1, 0))
        return img.astype(np.float32) / 255.0
