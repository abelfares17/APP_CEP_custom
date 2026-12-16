# Guide théorique d'implémentation — Pipeline de photomosaïque (Voronoï adaptatif + CEP + Transfert de couleur)

Ce document formalise les objectifs, les équations mathématiques et les choix algorithmiques d'un pipeline complet de génération de photomosaïques en **4 phases**, combinant :
1. Un découpage par **Diagramme de Voronoï Centroïdal (CVT)** guidé par les contours et la saillance (*Suzuki & Koike, 2013*).
2. Une extraction de descripteurs perceptuels en **CIELAB** et un clustering de la base de tuiles (*He et al., 2018* ; *Ma et al., 2020* ; *Lv et al., 2024*).
3. Une assignation par **Clustering-based Evolutionary Programming (CEP)** (*He et al., 2018*) enrichie d'une contrainte anti-redondance locale sur le graphe de Voronoï (*Lee, 2016* ; *Seo & Kang, 2015*) et pondérée par la saillance.
4. Un assemblage avec harmonisation colorimétrique par **Monge-Kantorovitch linéaire** (*Pitié & Kokaram, 2007*) ou **Gradient-Preserving Color Transfer** (*Xiao & Ma, 2009*).

---

## Architecture globale et notations

```mermaid
flowchart LR
    I["Image cible I"] --> P1["Phase 1: Découpage CVT (Contours + Saillance)"]
    P1 --> P2["Phase 2: Extraction CIELAB & Clustering K-means"]
    DB["Base de n tuiles T"] --> P2
    P2 --> P3["Phase 3: Assignation CEP (Contraintes globale + locale)"]
    P3 --> P4["Phase 4: Assemblage & Transfert de couleur (MK / GPCT)"]
    P4 --> Out["Photomosaïque finale"]
```

### Notations principales
| Symbole | Signification |
| --- | --- |
| $I \in [0, 1]^{H \times W \times 3}$ | Image cible de domaine spatial $\Omega = \{1,\dots,H\} \times \{1,\dots,W\}$ |
| $\mathcal{T} = \{T_1, \dots, T_n\}$ | Base de $n$ images candidates (tuiles) |
| $D$ | Nombre total de cellules de Voronoï (tuiles dans la mosaïque finale) |
| $V_l \subset \Omega$ | $l$-ème cellule de Voronoï ($l \in \{1,\dots,D\}$), de centre $c_l \in \mathbb{R}^2$ et d'aire $\lvert V_l \rvert$ |
| $M_l \in \{0,1\}^{h_l \times w_l}$ | Masque binaire de la cellule $V_l$ dans sa boîte englobante (*bounding box*) $B_l$ |
| $\mathcal{N}_r(l)$ | Voisinage d'ordre $r$ de la cellule $V_l$ dans le graphe dual de Delaunay |
| $\vec{x} = (x_1, \dots, x_D)$ | Vecteur d'assignation ($x_l \in \{1,\dots,n\}$ : indice de la tuile placée en $V_l$) |

---

## Phase 1 — Découpage : Voronoï Centroïdal guidé par contours et saillance

### But
Remplacer la grille rectangulaire rigide par un pavage polygonal adaptatif dont :
- les cellules sont **plus petites et plus denses** sur les objets importants (forte saillance) et le long des contours ;
- les frontières des cellules **suivent naturellement les silhouettes** de l'image cible ;
- la topologie fournit directement un **graphe d'adjacence** $\mathcal{N}_r(l)$ exploitable en Phase 3.

### 1.1. Construction de la carte de densité $\rho(p)$
Pour chaque pixel $p = (y, x) \in \Omega$, on combine deux informations normalisées dans $[0, 1]$ :

1. **Carte de contours $E(p)$** :
   - On calcule le module du gradient (ex. opérateur de Sobel sur la luminance $I_L$) :
     $$G(p) = \sqrt{\left(\frac{\partial I_L}{\partial x}(p)\right)^2 + \left(\frac{\partial I_L}{\partial y}(p)\right)^2}$$
   - Soit on utilise directement $E(p) = \frac{G(p)}{\max_q G(q)}$, soit (pour une attraction plus douce autour des contours extraits par Canny $\mathcal{E}$) une décroissance gaussienne de la transformée en distance $d_{\mathcal{E}}(p) = \min_{q \in \mathcal{E}} \|p - q\|_2$ :
     $$E(p) = \exp\left(-\frac{d_{\mathcal{E}}(p)^2}{2\sigma_e^2}\right)$$

2. **Carte de saillance $S(p) \in [0, 1]$** (*Suzuki & Koike, 2013*) :
   - Calculée par contraste global en CIELAB (ex. méthode de Cheng et al. ou résidu spectral) : les pixels appartenant au sujet principal ont une valeur proche de $1$, le fond proche de $0$.

3. **Densité composite $\rho(p)$** :
   $$\rho(p) = \rho_0 + \beta_e \, E(p) + \beta_s \, S(p)$$
   où $\rho_0 > 0$ garantit une densité strictement positive partout (évite les cellules de taille infinie ou dégénérées), et $\beta_e, \beta_s \ge 0$ règlent l'influence relative des contours et de la saillance.

### 1.2. Diagramme de Voronoï Centroïdal pondéré (Weighted CVT)
Étant donné $D$ germes (sites) $\{c_1, \dots, c_D\} \subset \Omega$, la partition de Voronoï est définie par :
$$V_l = \left\{ p \in \Omega \;\middle|\; \|p - c_l\|_2 \le \|p - c_m\|_2,\ \forall m \in \{1,\dots,D\} \right\}$$

On cherche à minimiser l'**énergie de quantification pondérée** :
$$\mathcal{E}(c_1, \dots, c_D) = \sum_{l=1}^{D} \sum_{p \in V_l} \rho(p) \, \|p - c_l\|_2^2$$

Cette énergie est minimisée itérativement par l'**algorithme de Lloyd pondéré** :
1. **Initialisation** : échantillonner $D$ germes $c_1^{(0)}, \dots, c_D^{(0)}$ selon la distribution de probabilité $P(p) = \frac{\rho(p)}{\sum_{q \in \Omega} \rho(q)}$ (échantillonnage par rejet ou tirage multinomial), ce qui accélère nettement la convergence.
2. **Assignation Voronoï** : pour chaque pixel $p \in \Omega$, assigner $p$ au germe le plus proche $l^*(p) = \arg\min_l \|p - c_l^{(t)}\|_2$ (calculable rapidement par arbre KD ou transformée de distance euclidienne).
3. **Mise à jour des centroïdes** (barycentre pondéré par $\rho$) :
   $$c_l^{(t+1)} = \frac{\sum_{p \in V_l^{(t)}} p \cdot \rho(p)}{\sum_{p \in V_l^{(t)}} \rho(p)}$$
4. **Critère d'arrêt** : répéter les étapes 2 et 3 jusqu'à $\max_{1 \le l \le D} \|c_l^{(t+1)} - c_l^{(t)}\|_2 < \varepsilon$ (ou un nombre fixe d'itérations $T_{\text{Lloyd}}$, typiquement $15\text{--}30$).

> **Variante *edge-preserving*** : si l'on souhaite empêcher strictement une cellule de traverser un contour majeur $\mathcal{E}$, on peut remplacer la distance euclidienne par une distance géodésique (coût élevé pour traverser $\mathcal{E}$), ou forcer les germes de part et d'autre des contours lors de l'initialisation.

### 1.3. Extraction des métadonnées géométriques et topologiques
À l'issue de la convergence, pour chaque cellule $V_l$ :
- **Boîte englobante** $B_l = [y_{\min}^{(l)}, y_{\max}^{(l)}] \times [x_{\min}^{(l)}, x_{\max}^{(l)}]$ et **masque binaire** $M_l(p) = \mathbb{I}(p \in V_l)$.
- **Saillance moyenne de la cellule** :
  $$\bar{S}_l = \frac{1}{|V_l|} \sum_{p \in V_l} S(p) \in [0, 1]$$
- **Graphe d'adjacence (dual de Delaunay)** : deux cellules $V_l$ et $V_m$ sont voisines d'ordre $1$ ($m \in \mathcal{N}_1(l)$) si elles possèdent au moins deux pixels 4-connexes adjacents (ou une arête commune dans la triangulation de Delaunay des $\{c_l\}$). Le voisinage d'ordre $r$ ($\mathcal{N}_r(l)$) est obtenu par parcours en largeur de profondeur $r$ sur ce graphe.

---

## Phase 2 — Extraction (Feature & Context) et structuration de la base

### But
1. Placer l'image et les tuiles dans un espace perceptuellement homogène (**CIELAB**).
2. Regrouper les $n$ tuiles par similarité visuelle (**K-means**) afin de guider les mutations du CEP (*He et al., 2018*).
3. Définir une fonction de coût $\text{fitness}(l, k)$ cohérente entre une **cellule polygonale** $V_l$ et une **tuile rectangulaire** $T_k$.

### 2.1. Conversion en espace perceptuel CIELAB
Contrairement à RGB où la distance euclidienne ne reflète pas la perception humaine, l'espace **CIELAB** $(L^*, a^*, b^*)$ est recommandé par *Pitié & Kokaram (2007)*, *Suzuki & Koike (2013)* et *Lv et al. (2024)* :
1. Linéarisation sRGB $\to$ CIE XYZ (matrice standard $M_{\text{sRGB}\to\text{XYZ}}$, illuminant de référence D65 $(X_n, Y_n, Z_n)$).
2. Transformation non linéaire :
   $$L^* = 116\, f\!\left(\frac{Y}{Y_n}\right) - 16, \qquad a^* = 500\left[f\!\left(\frac{X}{X_n}\right) - f\!\left(\frac{Y}{Y_n}\right)\right], \qquad b^* = 200\left[f\!\left(\frac{Y}{Y_n}\right) - f\!\left(\frac{Z}{Z_n}\right)\right]$$
   avec $f(t) = t^{1/3}$ si $t > \delta^3$ et $f(t) = \frac{t}{3\delta^2} + \frac{4}{29}$ sinon ($\delta = \frac{6}{29}$).

Pour le calcul de fitness normalisée dans $[0, 1]$, on peut ramener les trois canaux dans $[0, 1]$ :
$$\tilde{L} = \frac{L^*}{100}, \qquad \tilde{a} = \frac{a^* + 128}{255}, \qquad \tilde{b} = \frac{b^* + 128}{255}$$

### 2.2. Clustering de la base de tuiles (pré-calcul CEP — *He et al., 2018*)
Pour chaque tuile candidate $T_k \in \mathcal{T}$ ($k = 1, \dots, n$) :
1. Calculer un **histogramme de couleur normalisé** $h_k \in \mathbb{R}^{3B}$ en concaténant les histogrammes à $B$ bins (ex. $B = 15$ comme dans *He et al., 2018*) de chacun des 3 canaux CIELAB normalisés, tels que $\sum_{b=1}^{B} h_k^{(c)}(b) = 1$ pour $c \in \{\tilde{L}, \tilde{a}, \tilde{b}\}$.
2. Appliquer l'algorithme **K-means** sur $\{h_1, \dots, h_n\}$ en $K$ clusters $\mathcal{C}_1, \dots, \mathcal{C}_K$ (ex. $K = 90$ pour $n = 10\,000$) :
   $$\min_{\{\mathcal{C}_c,\, \mu_c\}} \sum_{c=1}^{K} \sum_{k \in \mathcal{C}_c} \|h_k - \mu_c\|_2^2$$
3. Mémoriser l'appartenance $\text{cluster}(k) \in \{1, \dots, K\}$ de chaque tuile.

### 2.3. Interface géométrique et fonction de coût masquée $\text{fitness}(l, k)$
Pour comparer une tuile rectangulaire $T_k$ à une cellule polygonale $V_l$ de boîte englobante $B_l$ ($h_l \times w_l$) :
1. **Projection géométrique** : recadrer $T_k$ au centre au ratio $h_l / w_l$ (*center-crop*, sans déformation d'aspect), puis la redimensionner aux dimensions de $B_l$. On note $\tilde{T}_k^{(l)}$ cette tuile projetée sur $B_l$.
2. **Coût colorimétrique masqué** (extension de la MAE de *He et al., 2018* aux polygones en CIELAB) :
   $$E_{\text{col}}(l, k) = \frac{1}{3 |V_l|} \sum_{p \in V_l} \left\| I_{\text{Lab}}(p) - \tilde{T}_{k,\text{Lab}}^{(l)}(p) \right\|_1$$
   *(Alternative perceptuelle stricte : distance euclidienne moyenne $\Delta E_{76}(l, k) = \frac{1}{|V_l|} \sum_{p \in V_l} \|I_{\text{Lab}}(p) - \tilde{T}_{k,\text{Lab}}^{(l)}(p)\|_2$, normalisée par la valeur maximale.)*
3. **Coût structurel / gradients (optionnel, inspiré de *Ma et al., 2020* et *Xiao & Ma, 2009*)** : pour encourager l'alignement des contours internes de la tuile avec ceux de la cellule cible :
   $$E_{\text{grad}}(l, k) = \frac{1}{|V_l|} \sum_{p \in V_l} \left\| \nabla I_{\tilde{L}}(p) - \nabla \tilde{T}_{k,\tilde{L}}^{(l)}(p) \right\|_2$$
4. **Fonction de fitness composite** :
   $$\text{fitness}(l, k) = (1 - \omega_g) \, E_{\text{col}}(l, k) + \omega_g \, E_{\text{grad}}(l, k), \qquad \omega_g \in [0, 1]$$

> **Optimisation d'implémentation** : afin d'évaluer $\text{fitness}(l, k)$ très rapidement pendant la Phase 3 (potentiellement $10^5\text{--}10^6$ évaluations), on pré-redimensionne toutes les tuiles $T_k$ et toutes les boîtes englobantes $B_l$ (ainsi que leurs masques $M_l$) à une petite taille canonique fixe $s \times s$ (ex. $s = 16$ ou $32$) dédiée au calcul de fitness. La pleine résolution n'est utilisée qu'en Phase 4.

---

## Phase 3 — Assignation sous contraintes : CEP étendu

### But
Résoudre le problème d'optimisation combinatoire consistant à choisir une tuile $x_l \in \{1,\dots,n\}$ pour chaque cellule $V_l$ afin de minimiser l'erreur globale pondérée par la saillance, sous **double contrainte** :
- **diversité globale** (*He et al., 2018*) : aucune tuile n'est utilisée plus de $n_{\text{redu}}$ fois ;
- **diversité locale** (inspirée de *Lee, 2016* et *Seo & Kang, 2015*) : deux cellules voisines dans le diagramme de Voronoï ne reçoivent jamais la même tuile.

### 3.1. Formulation mathématique
On définit le poids d'importance de chaque cellule à partir de sa saillance moyenne $\bar{S}_l$ :
$$w_l = 1 + \eta \, \bar{S}_l, \qquad \eta \ge 0$$
*(Poser $\eta = 0$ revient exactement à la pondération uniforme de He et al., 2018.)*

On cherche la solution $\vec{x}^* = (x_1^*, \dots, x_D^*)$ telle que :
$$\vec{x}^* = \arg\min_{\vec{x} \in \{1,\dots,n\}^D} \; F(\vec{x}) = \frac{1}{D} \sum_{l=1}^{D} w_l \, \text{fitness}(l, x_l)$$
sous les contraintes :
$$\begin{cases}
\text{count}(\vec{x}, k) = \displaystyle\sum_{l=1}^{D} \mathbb{I}(x_l = k) \le n_{\text{redu}}, & \forall k \in \{1, \dots, n\} \quad \text{(contrainte globale)} \\[8pt]
x_l \neq x_m, & \forall l \in \{1,\dots,D\},\ \forall m \in \mathcal{N}_r(l) \quad \text{(contrainte locale)}
\end{cases}$$

### 3.2. Règles probabilistes de l'algorithme CEP étendu
À chaque itération $t = 1, \dots, \text{Max\_evaluation}$ :

1. **Sélection de la cellule $g$ à muter** (biaisée vers les cellules à forte erreur et forte saillance) :
   $$P(g) = \frac{w_g \, \text{fitness}(g, x_g)}{\sum_{l=1}^{D} w_l \, \text{fitness}(l, x_l)}$$
2. **Arbitrage exploitation (intra-cluster) vs exploration (hors-cluster)** :
   On calcule la fitness moyenne courante $\bar{f} = \frac{1}{D} \sum_{l=1}^{D} \text{fitness}(l, x_l)$ et on définit la probabilité $th$ de muter dans le même cluster que $x_g$ :
   $$th = \begin{cases}
   \alpha & \text{si } \text{fitness}(g, x_g) < \bar{f} \quad (\text{la tuile est déjà bonne} \Rightarrow \text{raffinement local}) \\
   1 - \alpha & \text{si } \text{fitness}(g, x_g) \ge \bar{f} \quad (\text{la tuile est mauvaise} \Rightarrow \text{saut hors-cluster})
   \end{cases}$$
   avec $\alpha = 0.75$ (*He et al., 2018*).
3. **Tirage d'une tuile candidate $k$** :
   On tire $u \sim \mathcal{U}(0, 1)$ :
   - si $u < th$ : $k \sim \mathcal{U}\!\left(\mathcal{C}_{\text{cluster}(x_g)}\right)$ ;
   - sinon : $k \sim \mathcal{U}\!\left(\{1,\dots,n\} \setminus \mathcal{C}_{\text{cluster}(x_g)}\right)$.
4. **Acceptation élitiste sous contraintes** :
   La mutation $x_g \leftarrow k$ est acceptée si et seulement si les 3 conditions sont réunies :
   $$\text{count}(\vec{x}, k) < n_{\text{redu}} \quad \land \quad \left(\forall m \in \mathcal{N}_r(g),\ x_m \neq k\right) \quad \land \quad \text{fitness}(g, k) < \text{fitness}(g, x_g)$$

### 3.3. Pseudo-code de la Phase 3
```text
Entrées : D cellules, n tuiles, clusters C_1..C_K, voisinages N_r(l),
          poids w_l, n_redu, alpha = 0.75, Max_evaluation
Sortie  : vecteur d'assignation x = (x_1, ..., x_D)

1. Initialiser x aléatoirement en respectant les contraintes globale et locale
   (si n >= D, une permutation aléatoire sans répétition satisfait tout d'emblée).
2. Calculer f_l = fitness(l, x_l) pour tout l = 1..D, et count[k] pour tout k = 1..n.
3. Pour eval = 1 à Max_evaluation :
     a. Tirer un indice g dans {1..D} avec probabilité P(g) = (w_g * f_g) / sum_l(w_l * f_l).
     b. f_bar = (1 / D) * sum_l(f_l).
     c. th = alpha si f_g < f_bar sinon (1 - alpha).
     d. Tirer u ~ U(0, 1).
        Si u < th : tirer k aléatoirement dans le cluster de x_g.
        Sinon     : tirer k aléatoirement hors du cluster de x_g.
     e. Si k != x_g ET count[k] < n_redu ET (k n'est pas dans {x_m | m in N_r(g)}) :
          f_new = fitness(g, k)
          Si f_new < f_g :
              count[x_g] -= 1
              count[k]   += 1
              x_g = k
              f_g = f_new
4. Retourner x.
```

---

## Phase 4 — Assemblage & Harmonisation colorimétrique (Post-traitement)

### But
Composer les tuiles haute résolution dans leurs polygones de Voronoï et **aligner leur colorimétrie** sur celle des cellules cibles pour garantir la lisibilité globale de la photomosaïque vue de loin, tout en préservant les détails visuels des tuiles vues de près.

Deux méthodes complémentaires issues de la littérature sont détaillées ci-dessous (implémenter **l'Option A par défaut**, ou **l'Option B** si l'on souhaite préserver encore plus fidèlement les micro-contrastes internes des tuiles).

---

### 4.1. Option A (Recommandée) — Transfert linéaire de Monge-Kantorovitch (*Pitié & Kokaram, 2007*)

#### Principe
Dans l'espace **CIELAB**, on modélise la distribution des pixels de la tuile projetée (masquée par $V_l$) par une gaussienne multivariée $\mathcal{N}(\mu_u, \Sigma_u)$ et celle des pixels de la cellule cible $V_l$ par $\mathcal{N}(\mu_v, \Sigma_v)$.
Parmi toutes les transformations affines $t(u) = T(u - \mu_u) + \mu_v$ vérifiant $T \Sigma_u T^T = \Sigma_v$, la solution de **Monge-Kantorovitch** est l'unique transformation qui minimise le coût de transport (déplacement total des couleurs) :
$$\min_{t} \int \|t(u) - u\|_2^2 \, f(u)\, du$$
Elle garantit la **monotonicité** (les zones claires restent claires, les sombres restent sombres) et l'invariance aux rotations orthogonales de l'espace couleur.

#### Formules (pour chaque cellule $V_l$)
Soit $u(p) \in \mathbb{R}^3$ le vecteur CIELAB du pixel $p \in V_l$ dans la tuile assignée $\tilde{T}_{x_l}^{(l)}$, et $v(p) \in \mathbb{R}^3$ celui du pixel $p \in V_l$ dans l'image cible $I$.

1. **Moments d'ordre 1 et 2** (avec régularisation $\epsilon I_3$, ex. $\epsilon = 10^{-5}$, indispensable en pratique pour éviter une matrice singulière sur une zone quasi uniforme) :
   $$\mu_u = \frac{1}{|V_l|} \sum_{p \in V_l} u(p), \qquad \Sigma_u = \frac{1}{|V_l| - 1} \sum_{p \in V_l} \big(u(p) - \mu_u\big)\big(u(p) - \mu_u\big)^T + \epsilon I_3$$
   $$\mu_v = \frac{1}{|V_l|} \sum_{p \in V_l} v(p), \qquad \Sigma_v = \frac{1}{|V_l| - 1} \sum_{p \in V_l} \big(v(p) - \mu_v\big)\big(v(p) - \mu_v\big)^T + \epsilon I_3$$

2. **Matrice de transfert optimale $T_{\text{MK}} \in \mathbb{R}^{3 \times 3}$** :
   $$T_{\text{MK}} = \Sigma_u^{-1/2} \left( \Sigma_u^{1/2} \, \Sigma_v \, \Sigma_u^{1/2} \right)^{1/2} \Sigma_u^{-1/2}$$
   La racine carrée symétrique définie positive d'une matrice symétrique $A = P^T D P$ (décomposition spectrale) se calcule directement par :
   $$A^{1/2} = P^T D^{1/2} P, \qquad A^{-1/2} = P^T D^{-1/2} P$$

3. **Application pixel par pixel (avec facteur de dosage $\gamma \in [0, 1]$)** :
   $$t(u(p)) = T_{\text{MK}} \big(u(p) - \mu_u\big) + \mu_v$$
   $$u_{\text{out}}(p) = (1 - \gamma)\, u(p) + \gamma\, t(u(p))$$
   *(Un réglage $\gamma \in [0.6, 0.9]$ offre souvent le meilleur compromis entre fidélité globale et naturel des tuiles.)*

---

### 4.2. Option B (Alternative haute fidélité) — Gradient-Preserving Color Transfer (*Xiao & Ma, 2009*)

#### Principe
Aligne précisément la distribution de couleur de la tuile source $s$ sur la cellule de référence $r$ tout en préservant explicitement les **gradients** (contours et textures internes) de $s$, ce qui évite l'amplification de bruit et les faux contours.

#### Formulation en deux étapes (appliquée canal par canal sur chaque boîte $B_l$, ou globalement)
1. **Étape 1 (Transfert couleur intermédiaire)** : calculer une image intermédiaire $f$ ayant la distribution colorimétrique cible (par *histogram matching* ou via l'Option A ci-dessus).
2. **Étape 2 (Optimisation préservant les gradients)** : résoudre pour chaque canal :
   $$\min_{o} \; \sum_{i} (o_i - f_i)^2 + \lambda \sum_{j} \left[ \left(\frac{\partial o_j}{\partial x} - \frac{\partial s_j}{\partial x}\right)^2 + \left(\frac{\partial o_j}{\partial y} - \frac{\partial s_j}{\partial y}\right)^2 \right]$$
   En notation matricielle (vecteurs colonnes $o, f, s$ de taille $h_l w_l$), l'optimum est solution du **système linéaire creux symétrique défini positif** :
   $$\Big[ I + \lambda \big(D_x^T D_x + D_y^T D_y\big) \Big] o = f + \lambda \big(D_x^T D_x + D_y^T D_y\big) s$$
   où :
   - $D_x$ et $D_y$ sont les matrices des opérateurs de différences finies (Sobel avant) selon $x$ et $y$ ;
   - $D_x^T$ et $D_y^T$ sont les opérateurs transposés (Sobel arrière) ;
   - $\lambda \approx 1$ (*Xiao & Ma, 2009*) contrôle le compromis entre fidélité couleur ($\lambda \to 0$) et préservation des gradients ($\lambda$ grand).
   - Comme chaque cellule $B_l$ est de petite taille (ex. $64 \times 64$ ou $128 \times 128$), ce système creux se résout très rapidement par **gradient conjugué** ou factorisation creuse (`scipy.sparse.linalg.spsolve` / `cg`).

---

### 4.3. Composition finale
1. Copier les pixels harmonisés $u_{\text{out}}(p)$ pour $p \in V_l$ (masque $M_l$) dans le canevas final $I_{\text{mosaic}}$.
2. *(Optionnel — gestion des joints)* : appliquer un léger anti-aliasing sur la bordure d'1 pixel de chaque masque $M_l$, ou un adoucissement sur les zones de faible saillance (*Suzuki & Koike, 2013*).
3. Reconvertir $I_{\text{mosaic}}$ de **CIELAB $\to$ XYZ $\to$ sRGB** et borner (*clipping*) les valeurs dans $[0, 1]$ (ou $[0, 255]$).

---

## 5. Métriques d'évaluation quantitative

Pour comparer différentes configurations d'hyperparamètres lors du développement :

1. **Erreur globale (MAE)** (*He et al., 2018*) — en RGB normalisé $[0, 1]$ ou en CIELAB ($\Delta E_{76}$) :
   $$\text{MAE} = \frac{1}{3HW} \sum_{p \in \Omega} \left\| I(p) - I_{\text{mosaic}}(p) \right\|_1$$

2. **Fidélité couleur + structure** (*Xiao & Ma, 2009*) — évaluée cellule par cellule entre chaque tuile avant ($s$) et après transfert ($o$) vis-à-vis de la cellule cible ($r$) :
   $$\text{MSE}_{\text{fid}} = \frac{1}{M}\sum_{k=1}^{M} \big[H_k(o) - H_k(r)\big]^2 + \lambda \cdot \frac{1}{N}\sum_{j=1}^{N} \big[G(o_j) - G(s_j)\big]^2$$
   *(Plus $\text{MSE}_{\text{fid}}$ est faible, meilleur est l'équilibre entre couleur cible et détails conservés.)*

3. **Indicateurs de diversité** :
   - Ratio d'unicité : $U = \frac{|\{x_1, \dots, x_D\}|}{D} \in (0, 1]$.
   - Contrôle strict des contraintes : $\max_k \text{count}(\vec{x}, k) \le n_{\text{redu}}$ et $0$ collision sur $\mathcal{N}_r(l)$.

---

## 6. Récapitulatif des hyperparamètres recommandés pour démarrer

| Phase | Paramètre | Valeur de départ conseillée | Rôle |
| --- | --- | --- | --- |
| **1. Découpage** | $D$ | $800 \text{ à } 3000$ | Nombre de cellules de Voronoï |
| | $\rho_0,\, \beta_e,\, \beta_s$ | $0.2,\ 1.0,\ 1.5$ | Contraste de densité fond / contours / saillance |
| | $T_{\text{Lloyd}}$ | $20$ itérations | Convergence des centroïdes pondérés |
| **2. Extraction** | $B$ (bins/canal) | $15$ (*He et al., 2018*) | Granularité de l'histogramme pour K-means |
| | $K$ (clusters) | $\approx \sqrt{n}$ (ex. $90$ pour $n=10\,000$) | Nombre de clusters de tuiles |
| | $\omega_g$ | $0.0$ puis $0.15\text{--}0.25$ | Poids du terme de gradient dans la fitness |
| | Résolution proxy $s$ | $16 \times 16$ ou $32 \times 32$ | Résolution rapide utilisée pendant le CEP |
| **3. Assignation** | $n_{\text{redu}}$ | $3 \text{ à } 5$ (*He et al., 2018*) | Répétitions maximales globales d'une tuile |
| | $r$ (voisinage $\mathcal{N}_r$) | $1$ ou $2$ | Rayon d'exclusion locale sur le graphe Voronoï |
| | $\alpha$ | $0.75$ (*He et al., 2018*) | Probabilité d'exploitation intra-cluster |
| | $\eta$ | $1.0$ | Pondération de la saillance dans le CEP |
| | $\text{Max\_evaluation}$ | $100 \cdot D \text{ à } 200 \cdot D$ | Budget d'itérations du CEP |
| **4. Assemblage** | $\epsilon$ | $10^{-5}$ | Régularisation des matrices de covariance (MK) |
| | $\gamma$ | $0.75$ | Intensité du transfert Monge-Kantorovitch |
| | $\lambda$ (Option B) | $1.0$ (*Xiao & Ma, 2009*) | Poids de préservation des gradients (GPCT) |
