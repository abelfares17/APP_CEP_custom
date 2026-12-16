# Photomosaic — Pipeline modulaire (STL-10)

Projet d'implémentation d'un pipeline de création de photomosaïques en **4 phases** (détails théoriques et formules dans [guide_theorique_pipeline.md](./guide_theorique_pipeline.md)).

## Structure du projet

```text
APP/
├── main.py                      # Point d'entrée CLI (`python main.py ...`)
├── pipeline.py                  # Enchaînement des 4 phases + chronométrage + métriques
├── data_types.py                # Structures de données partagées (TargetImage, Tessellation, Features, Assignment)
├── config.yaml                  # Tous les hyperparamètres du pipeline
├── requirements.txt             # Dépendances Python
├── phases/
│   ├── tiling.py                # Phase 1 : `tile_grid` (baseline) + `tile_voronoi_cvt` (à implémenter)
│   ├── extraction.py            # Phase 2 : `extract_basic` (baseline) + `extract_lab_gradient` (à implémenter)
│   ├── assignment.py            # Phase 3 : `assign_greedy` (baseline) + `assign_cep` (à implémenter)
│   └── assembly.py              # Phase 4 : `assemble_direct` + `assemble_monge_kantorovitch` + `assemble_gradient_preserving`
├── utils/
│   ├── stl10.py                 # Lecture directe des `.bin` STL-10 via `np.memmap`
│   ├── image.py                 # Load/save RGB, conversions LAB, center-crop, graphe d'adjacence
│   └── metrics.py               # MAE, Delta E, PSNR, diversité + sauvegarde des figures debug
├── tests/
│   └── test_pipeline.py         # Tests de contrat par phase (`pytest`)
├── data/
│   ├── targets/                 # Tes images cibles
│   └── stl10_binary/            # Binaires STL-10 (`train_X.bin`, `test_X.bin`, `unlabeled_X.bin`)
└── outputs/                     # Résultats générés (`mosaic.png`, `report.json`, figures debug)
```

### Conventions uniques
- **Images RGB** : toujours `float32` dans `[0, 1]`, shape `(H, W, 3)` en ordre `(R, G, B)`.
- **CIELAB** : `rgb_to_lab` donne le CIELAB standard (`L* ∈ [0,100], a*,b* ∈ [-128,127]`) ; `normalize_lab` ramène dans `[0, 1]^3`.
- **Sélection d'une méthode** : chaque fichier dans `phases/` expose un simple dictionnaire en bas de fichier (`TILERS`, `EXTRACTORS`, `ASSIGNERS`, `ASSEMBLERS`). Pour ajouter une nouvelle variante, il suffit d'ajouter une fonction et une ligne dans ce dictionnaire.

---

## Environnement virtuel (`.venv`)

```bash
# Activer l'environnement déjà créé (Python 3.13)
source .venv/bin/activate

# (Uniquement si tu recrées le venv de zéro)
/opt/homebrew/bin/python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Commandes pour lancer & benchmarker

```bash
# Lister les méthodes disponibles
python main.py --list

# Lancer avec la config par défaut (baselines sur data/stl10_binary/train_X.bin)
python main.py

# Lancer sur une photo cible précise avec 10 000 tuiles de unlabeled_X.bin
python main.py \
  --target data/targets/ma_photo.jpg \
  --stl10 data/stl10_binary/unlabeled_X.bin \
  --max-tiles 10000 \
  --num-cells 800

# Tester une méthode spécifique et isoler son résultat pour benchmarker
python main.py --tiler voronoi_cvt --output outputs/bench_voronoi
python main.py --assigner cep --max-evals 100000 --output outputs/bench_cep
python main.py --assembler monge_kantorovitch --output outputs/bench_mk

# Lancer les tests de contrat après avoir codé une phase
pytest
```

Chaque exécution produit dans `--output` :
- `mosaic.png` : la photomosaïque générée
- `report.json` : les méthodes utilisées, les temps par phase et toutes les métriques (MAE, $\Delta E$, PSNR, unicité, collisions) — facile à comparer d'une expérience à l'autre
- `debug_overview.png`, `debug_density_maps.png`, `debug_convergence.png` *(désactivables avec `--no-debug`)*
