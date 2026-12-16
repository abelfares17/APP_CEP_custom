"""Point d'entrée principal : `python main.py [options]`."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from phases.assembly import ASSEMBLERS
from phases.assignment import ASSIGNERS
from phases.extraction import EXTRACTORS
from phases.tiling import TILERS
from pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pipeline modulaire de photomosaïque (STL-10).")
    p.add_argument("--config", type=Path, default=Path("config.yaml"), help="Fichier YAML de config.")
    p.add_argument("--list", action="store_true", help="Affiche les méthodes disponibles par phase.")
    p.add_argument("--target", type=str, default=None, help="Chemin de l'image cible.")
    p.add_argument("--stl10", type=str, default=None, help="Fichier binaire STL-10 (.bin).")
    p.add_argument("--max-tiles", type=int, default=None, help="Nombre max de tuiles STL-10.")
    p.add_argument("--output", type=str, default=None, help="Dossier de sortie (ex: outputs/exp1).")
    p.add_argument("--tiler", type=str, default=None, choices=sorted(TILERS.keys()))
    p.add_argument("--extractor", type=str, default=None, choices=sorted(EXTRACTORS.keys()))
    p.add_argument("--assigner", type=str, default=None, choices=sorted(ASSIGNERS.keys()))
    p.add_argument("--assembler", type=str, default=None, choices=sorted(ASSEMBLERS.keys()))
    p.add_argument("--num-cells", type=int, default=None, help="Nombre de cellules D.")
    p.add_argument("--n-redu", type=int, default=None, help="Quota global max par tuile.")
    p.add_argument("--max-evals", type=int, default=None, help="Itérations max du CEP.")
    p.add_argument("--no-debug", action="store_true", help="Désactive les figures debug.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.list:
        print("Méthodes disponibles :")
        print(f"  - tiler     : {', '.join(sorted(TILERS))}")
        print(f"  - extractor : {', '.join(sorted(EXTRACTORS))}")
        print(f"  - assigner  : {', '.join(sorted(ASSIGNERS))}")
        print(f"  - assembler : {', '.join(sorted(ASSEMBLERS))}")
        return

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    # Surcharges CLI
    if args.target is not None:
        cfg["target_path"] = args.target
    if args.stl10 is not None:
        cfg["stl10_bin"] = args.stl10
    if args.max_tiles is not None:
        cfg["max_tiles"] = args.max_tiles
    if args.output is not None:
        cfg["output_dir"] = args.output
    if args.no_debug:
        cfg["save_debug"] = False

    for key in ("tiler", "extractor", "assigner", "assembler"):
        val = getattr(args, key)
        if val is not None:
            cfg[key] = val

    if args.num_cells is not None:
        cfg["tiling"]["num_cells"] = args.num_cells
    if args.n_redu is not None:
        cfg["assignment"]["n_redu"] = args.n_redu
    if args.max_evals is not None:
        cfg["assignment"]["max_evaluations"] = args.max_evals

    result = run_pipeline(cfg)

    print("\n=== Résumé ===")
    print(
        f"Méthodes : {cfg['tiler']} -> {cfg['extractor']} -> {cfg['assigner']} -> {cfg['assembler']}"
    )
    print(f"Cellules : {result.tessellation.num_cells}")
    print("Temps    :")
    for k, v in result.timings.items():
        print(f"  - {k:20s}: {v:.3f} s")
    print("Métriques:")
    for k, v in result.metrics.items():
        print(f"  - {k:20s}: {v:.4f}")
    print(f"Sortie   : {Path(cfg['output_dir']).resolve() / 'mosaic.png'}")


if __name__ == "__main__":
    main()
