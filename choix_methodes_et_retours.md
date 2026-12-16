# Choix des méthodes par phase & retour d'expérience (Phase 1 — Achanta 2009)

Ce document synthétise les choix algorithmiques et bibliographiques retenus pour chaque phase du pipeline de photomosaïque, ainsi que l'analyse détaillée de la défaillance rencontrée avec la saillance d'Achanta (2009) lors de l'implémentation du découpage adaptatif.

---

## 1. Synthèse des choix par phase

| Phase | Méthode retenue | Références principales | Justification |
|---|---|---|---|
| **Phase 1 — Découpage** | Voronoï Centroïdal pondéré (Weighted CVT / Lloyd) guidé par contours + saillance composite | **Suzuki & Koike (2013)**, **Lee (2016)**, **Cheng et al. (2011)**, **Wei et al. (2012) / Zhu et al. (2014)**, **Itti et al. (1998)** | Adapte automatiquement la taille des polygones : cellules fines sur le sujet et les contours, grandes cellules sur le fond uniforme, sans casser les lignes structurelles. |
| **Phase 2 — Extraction** | Espace CIELAB normalisé + histogrammes $3B$ + `MiniBatchKMeans` + fitness masquée (MAE couleur + gradients Sobel $L^*$) | **He et al. (2018)**, **Pitié & Kokaram (2007)**, **Xiao & Ma (2009)**, **Ma et al. (2020)** | Espace perceptuellement uniforme ; le clustering structure les 100 000 tuiles STL-10 pour accélérer la Phase 3 ; les gradients favorisent l'alignement des micro-contours internes. |
| **Phase 3 — Assignation** | CEP étendu (*Clustering-based Evolutionary Programming*) avec contrainte globale $n_{\text{redu}}$, voisinage local $\mathcal{N}_r(l)$ et pondération par saillance $w_l$ (compilé via Numba `@njit`) | **He et al. (2018)**, **Lee (2016)**, **Seo & Kang (2015)**, **Suzuki & Koike (2013)** | Optimise la vraie fitness pixel-à-pixel sur masques polygonaux, garantit 0 répétition locale et une forte diversité globale, tout en concentrant le budget d'itérations sur les zones saillantes (3M d'évals en ~5,6 s). |
| **Phase 4 — Assemblage** | **Option A (défaut)** : Transfert linéaire de Monge-Kantorovitch en CIELAB<br>**Option B (alternative)** : *Gradient-Preserving Color Transfer* | **Pitié & Kokaram (2007)**<br>**Xiao & Ma (2009)** | Aligne moyenne et covariance couleur de chaque tuile sur sa cellule cible (transport optimal monotone) pour garantir la lisibilité globale tout en préservant les textures internes des tuiles. |

---

## 2. Détail des choix par phase

### Phase 1 — Découpage adaptatif (`phases/tiling.py`)
- **Pourquoi un Voronoï pondéré (CVT) plutôt qu'une grille régulière ?** Une grille uniforme alloue le même budget de cellules au fond vide et aux zones critiques (yeux, bouche, contours). Le CVT pondéré par une carte de densité $\rho(p)$ (*Suzuki & Koike, 2013* ; principe adaptatif de *Lee, 2016*) minimise l'énergie de quantification $\sum_l \sum_{p \in V_l} \rho(p) \|p - c_l\|_2^2$ par l'algorithme de Lloyd pondéré.
- **Construction de la densité $\rho(p)$** :
  $$\rho(p) = \big(\rho_0 + \beta_e E(p) + \beta_s S(p)\big)^2$$
  - **$E(p)$** : détection de contours Canny sur la luminance $L^*$, transformée de distance euclidienne $d(p, \mathcal{E})$ puis décroissance gaussienne $\exp(-d^2 / 2\sigma_e^2)$ pour créer un halo doux attirant les germes près des frontières.
  - **$S(p)$** : carte de saillance composite (Cheng HC + Boundary Prior + DoG, détaillée en Section 3).
  - **Calibrage de $\rho_0$** : un $\rho_0$ trop faible (`0.03` élevé au carré) engendre un ratio $\rho_{\max}/\rho_{\min} \approx 40\,000\times$ qui vide complètement le fond blanc et étire les cellules périphériques en longues lanières radiales (« toile d'araignée »). Remonter $\rho_0 \in [0.35, 0.40]$ ramène le contraste à ~60–100×, donnant des polygones compacts partout.

### Phase 2 — Extraction & structuration de la base (`phases/extraction.py`)
- **CIELAB** : contrairement à RGB, les distances en CIELAB reflètent la perception chromatique humaine (*Pitié & Kokaram, 2007* ; *Lv et al., 2024*).
- **Clustering K-means (`MiniBatchKMeans`)** : directement repris de *He et al. (2018)* — chaque tuile est représentée par son histogramme concaténé sur les 3 canaux CIELAB normalisés ($3B = 45$ bins) et affectée à l'un des $K$ clusters (90 pour 10k tuiles, 300 pour 100k tuiles STL-10).
- **Fitness masquée couleur + gradients** : chaque cellule polygonale et chaque tuile sont pré-calculées en proxies $s \times s$ ($s = 16$). La fitness combine la MAE couleur masquée $E_{\text{col}}$ (*He et al., 2018* étendue aux masques Voronoï) et la norme $L_2$ des écarts de gradients Sobel normalisés sur $L^*$ (*Xiao & Ma, 2009* ; *Ma et al., 2020*) avec $\omega_g \approx 0.15$.

### Phase 3 — Assignation sous contraintes (`phases/assignment.py`)
- **CEP (*He et al., 2018*)** : algorithme évolutif sans population qui sélectionne à chaque itération une cellule $g$ à muter (roulette proportionnelle à l'erreur) puis arbitre entre **exploitation intra-cluster** (probabilité $\alpha = 0.75$ si $f_g < \bar{f}$) et **exploration hors-cluster** ($1 - \alpha = 0.25$ si $f_g \ge \bar{f}$), avec acceptation strictement élitiste.
- **Deux extensions clés apportées au CEP original** :
  1. **Anti-redondance locale sur le graphe Voronoï** (*Lee, 2016* ; *Seo & Kang, 2015*) : une tuile candidate $k$ est rejetée si elle apparaît déjà dans le voisinage d'ordre $r$ ($\mathcal{N}_r(g)$, $r \in \{1, 2\}$), éliminant les effets de « tampon » dans les zones homogènes.
  2. **Pondération par saillance** (*Suzuki & Koike, 2013*) : chaque cellule reçoit un poids $w_l = 1 + \eta \bar{S}_l$, biaisant la sélection roulette vers les zones importantes (visage).
- **Implémentation** : les voisinages et clusters sont aplatis au format CSR (*Compressed Sparse Row*) pour exécuter la boucle en code natif compilé (`@numba.njit`), atteignant 3 millions d'évaluations en ~5,6 s.

### Phase 4 — Assemblage & harmonisation colorimétrique (`phases/assembly.py`)
- **Option A — Monge-Kantorovitch linéaire (*Pitié & Kokaram, 2007*)** : modélise les pixels CIELAB de la tuile et de la cellule cible par deux gaussiennes $\mathcal{N}(\mu_u, \Sigma_u)$ et $\mathcal{N}(\mu_v, \Sigma_v)$ (régularisées par $\epsilon I_3$) et applique l'unique transformation affine optimale $T_{\text{MK}} = \Sigma_u^{-1/2}(\Sigma_u^{1/2}\Sigma_v\Sigma_u^{1/2})^{1/2}\Sigma_u^{-1/2}$ dosée par $\gamma \in [0, 1]$. Simple, analytique, rapide et monotone.
- **Option B — *Gradient-Preserving Color Transfer* (*Xiao & Ma, 2009*)** : raffine un premier transfert couleur en résolvant un système linéaire creux symétrique défini positif qui force les gradients de sortie à rester proches de ceux de la tuile source (préservation maximale des micro-textures).

---

## 3. Retour d'expérience : le problème d'Achanta (2009) en Phase 1

### 3.1. Méthode testée initialement
Pour calculer la carte de saillance $S(p)$ rapidement et sans réseau de neurones, la première implémentation s'appuyait sur la méthode *Frequency-Tuned Salient Region Detection* (**Achanta et al., 2009**) :

$$S_{\text{Achanta}}(p) = \left\| \bar{I}_{\text{Lab}} - I_{\text{Lab}}^{\text{blur}}(p) \right\|_2$$

où $\bar{I}_{\text{Lab}}$ est la **couleur CIELAB moyenne globale** de toute l'image et $I_{\text{Lab}}^{\text{blur}}$ une version légèrement floutée de l'image.

### 3.2. Symptôme observé sur le cas test (portrait sur fond blanc)
Lors des premiers tests sur un portrait (`target_glucks.jpg` : fond blanc uniforme, visage au centre, veste bleu marine sombre en bas) :
- Sur `debug_density_maps.png`, **le visage apparaissait presque entièrement noir ($S \approx 0$)** ;
- À l'inverse, **la veste sombre** (et même certaines zones de bord) obtenait la **saillance maximale ($S \approx 1$)** ;
- Conséquence directe dans le CVT de Lloyd : les cellules étaient **grossières et peu nombreuses sur le visage**, et **très fines sur la veste**, soit l'exact opposé de l'effet recherché.

### 3.3. Explication mathématique de l'échec
La formule d'Achanta repose sur une hypothèse implicite forte : **la moyenne globale $\bar{I}_{\text{Lab}}$ est supposée proche de la couleur du fond**.

Or, sur une image **bimodale** combinant deux grandes régions de luminances opposées :
- un grand fond blanc pur ($L^* \approx 100,\ a^* \approx 0,\ b^* \approx 0$),
- une veste sombre occupant le tiers inférieur ($L^* \approx 20$),

la moyenne arithmétique globale tombe autour de **$L^* \approx 65\text{–}75$, teinte neutre** — ce qui coïncide presque exactement avec la **luminance et la chrominance moyennes de la peau du visage** ! La distance $\|I_{\text{visage}} - \bar{I}\|_2$ s'effondre donc vers 0, rendant le sujet principal invisible pour le détecteur, tandis que les extrêmes (veste sombre et blanc pur) maximisent l'écart à la moyenne.

### 3.4. Solution retenue et validation
Pour corriger ce défaut structurel sans recourir à du deep learning, la saillance a été remplacée par une **combinaison pondérée de trois a priori classiques et complémentaires** (`compute_saliency_map` dans [phases/tiling.py](file:///Users/mhandfares/Desktop/N7/3A/APP/phases/tiling.py#L88-L125)) :

$$S(p) = \text{norm}_{[0,1]}\!\Big(0.35\, S_{\text{HC}}(p) + 0.45\, S_{\text{bnd}}(p) + 0.20\, S_{\text{DoG}}(p)\Big)$$

1. **Contraste global par histogramme — HC (*Cheng et al., 2011*, poids `0.35`)** : quantifie l'image en 32 couleurs représentatives (`MiniBatchKMeans`) et mesure la distance pondérée de chaque couleur à **l'ensemble des autres couleurs** $\sum_j f_j \|c_i - c_j\|_2$ plutôt qu'à une unique moyenne globale. Une couleur intermédiaire n'est plus annulée par la présence simultanée de noir et de blanc.
2. **A priori de bordure — *Boundary Prior* (*Wei et al., 2012* ; *Zhu et al., 2014*, poids `0.45`)** : extrait les pixels de la bande périphérique de l'image (quantifiés en 8 couleurs de fond) et calcule la distance minimale de chaque pixel à ces couleurs de bord. Le fond blanc reçoit automatiquement une saillance nulle, tandis que le sujet central ressort nettement.
3. **Contraste local centre-entourage — DoG (*Itti et al., 1998*, poids `0.20`)** : norme de la différence entre un flou fin et un flou large en CIELAB, mettant en valeur les micro-structures saillantes du visage (yeux, sourcils, bouche).

**Résultat** : après remplacement, le fond blanc tombe à $S \approx 0$, l'intégralité du visage et des traits ressort entre `0.5` et `0.95`, et la veste reste modérée (`~0.35`), produisant un maillage Voronoï dense sur le visage et régulier sur l'arrière-plan.

---

## 4. Références principales

- **Achanta et al. (2009)** — *Frequency-Tuned Salient Region Detection*, CVPR.
- **Cheng et al. (2011)** — *Global Contrast Based Salient Region Detection*, CVPR (HC).
- **He et al. (2018)** — *Clustering-Based Evolutionary Programming for Photomosaic Generation*.
- **Itti, Koch & Niebur (1998)** — *A Model of Saliency-Based Visual Attention for Rapid Scene Analysis*, IEEE TPAMI.
- **Lee (2016)** — *Adaptive Tiling for Photomosaic Generation*.
- **Ma et al. (2020)** — *Image Matching from Handcrafted to Deep Features: A Survey*, IJCV.
- **Pitié & Kokaram (2007)** — *The Linear Monge-Kantorovitch Linear Colour Mapping for Example-Based Colour Transfer*, CVMP.
- **Seo & Kang (2015)** — *A Photomosaic Generation Method for Social Network Services*.
- **Suzuki & Koike (2013)** — *MultiMosaic: Generating Photomosaics with Visual Saliency and Adaptive Tessellation*.
- **Wei et al. (2012) / Zhu et al. (2014)** — *Geodesic Saliency Using Background Priors* (ECCV) / *Saliency Optimization from Robust Background Detection* (CVPR).
- **Xiao & Ma (2009)** — *Gradient-Preserving Color Transfer*, Computer Graphics Forum.
