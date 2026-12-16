# Photomosaïque résumé des articles

## Table des matières
- [Image Mosaics (Finkelstein & Range, 1998)](#image-mosaics-finkelstein--range-1998)
- [MultiMosaic (Suzuki & Koike, 2013)](#multimosaic-suzuki--koike-2013)
- [Automatic Photomosaic Through Adaptive Tiling and Block Matching (Lee, 2016)](#automatic-photomosaic-through-adaptive-tiling-and-block-matching-lee-2016)
- [Composing Photomosaic Images Using Clustering Based Evolutionary Programming (He et al., 2018)](#composing-photomosaic-images-using-clustering-based-evolutionary-programming-he-et-al-2018)
- [Convolutional Photomosaic Generation via Multi-Scale Perceptual Losses (Tesfaldet et al., 2018)](#convolutional-photomosaic-generation-via-multi-scale-perceptual-losses-tesfaldet-et-al-2018)
- [Generative Phomosaic with Structure-Aligned and Personalized Diffusion (Chung et al., 2026)](#generative-phomosaic-with-structure-aligned-and-personalized-diffusion-chung-et-al-2026)
- [The Linear Monge-Kantorovitch Linear Colour Mapping (Pitié & Kokaram, 2007)](#the-linear-monge-kantorovitch-linear-colour-mapping-pitié--kokaram-2007)
- [Gradient-Preserving Color Transfer (Xiao & Ma, 2009)](#gradient-preserving-color-transfer-xiao--ma-2009)
- [MultiMosaic : Visualisation simultanée par mosaïque et saillance (Suzuki & Koike, 2013)](#multimosaic--visualisation-simultanée-par-mosaïque-et-saillance-suzuki--koike-2013)
- [Deep Photo Style Transfer (Luan et al., 2017)](#deep-photo-style-transfer-luan-et-al-2017)
- [Image Matching from Handcrafted to Deep Features: A Survey (Ma et al., 2020/2021)](#image-matching-from-handcrafted-to-deep-features-a-survey-ma-et-al-20202021)
- [Color Transfer for Images: A Survey (Lv et al., 2024)](#color-transfer-for-images-a-survey-lv-et-al-2024)

## Image Mosaics (Finkelstein & Range, 1998)

### 1. Découpage (de l'image d'origine)
- Grille de pavage rectangulaire semi-régulière choisie manuellement (horizontale/verticale ou inclinée à 45°).
- Toutes les tuiles sont recadrées ou étirées au même aspect ratio.

### 2. Extraction (Feature & Context)
- **Couleur moyenne** par tuile/région, ou **signature multi-résolution par ondelettes** (algorithme de Jacobs et al.) capturant à la fois les grandes formes et la colorimétrie.

### 3. Assignation (Matching sous contrainte)
- Plusieurs modes : tuile unique, aléatoire, manuel, matching par couleur moyenne, ou recherche rapide par similarité de signatures en ondelettes (~20 000 images interrogées en < 1 s).
- Option permettant d'autoriser ou d'interdire la répétition des tuiles.

### 4. Assemblage (Blending & Upscaling / post-traitement)
- Correction colorimétrique automatique pixel par pixel généralisant le *halftoning* via une règle **shift-and-scale** (décalage d'histogramme puis mise à l'échelle si dépassement de plage) pour aligner la tuile sur la couleur cible.
- Appliquée canal par canal, de préférence en **YIQ** (couleurs plus vives) ou sur la luminance $Y$ seule en conservant la chrominance $(I, Q)$ originale des tuiles.

## Photomosaic Image Generation Using Photo Annotation in Social Networks (Seo & Kang, 2015)

### 1. Découpage (de l'image d'origine)
- Division de l'image cible en blocs réguliers de taille fixe (ex. $64 \times 64$ px sur $4096 \times 4096$ px, soit un ratio optimal de $1/50$ à $1/60$ de la taille de l'image).

### 2. Extraction (Feature & Context)
- **Visuel** : sous-échantillonnage normalisé (ex. $4 \times 4$ px RGB) des blocs cibles et des photos issues des albums du réseau social.
- **Contexte social** : extraction des annotations (tags) via une indicatrice $F_3(I|x)$ et un ratio d'annotations croisées $F_4(I^y|x)$ mesurant la proximité relationnelle entre l'utilisateur $x$ et ses amis $y$.

### 3. Assignation (Matching sous contrainte)
- Maximisation d'un score combiné $F = F_1 + w_1 F_2$, associant similarité RGB ($F_1$) et affinité sociale ($F_2$, favorisant les amis proches et ceux tagués sur l'image d'entrée).
- **Contrainte anti-redondance** : interdiction de réutiliser une tuile déjà placée dans les blocs adjacents (ex. les 3 voisins immédiats).

### 4. Assemblage (Blending & Upscaling / post-traitement)
- Remplacement direct de chaque bloc par la photo sélectionnée, sans blending ni correction colorimétrique.

## Automatic Photomosaic Through Adaptive Tiling and Block Matching (Lee, 2016)

### 1. Découpage (de l'image d'origine)
- Partitionnement initial en blocs carrés fixes (ex. $64 \times 64$ px), suivi d'un **tiling adaptatif** : en parcourant l'image, un bloc est fusionné avec ses voisins par niveaux concentriques si l'écart de leurs descripteurs reste dans $\pm 10$, doublant ainsi la taille sur $X$ et $Y$ (jusqu'à une limite de niveaux).

### 2. Extraction (Feature & Context)
- Chaque bloc (et chaque tuile de la base) est subdivisé en $4 \times 4 = 16$ sous-zones dont on calcule la moyenne RGB, formant un vecteur de **48 valeurs**.

### 3. Assignation (Matching sous contrainte)
- *Block matching* minimisant la distance euclidienne au carré sur les 48 descripteurs.
- **Contraintes anti-redondance** : vérification des voisins dans un angle de $45\text{--}180^\circ$ jusqu'à une profondeur de 3 ($\max(|i-k|, |j-l|) \le 3$) et plafonnement du nombre total d'utilisations par tuile (ex: 5 ou 10).

### 4. Assemblage (Blending & Upscaling / post-traitement)
- Ajustement d'intensité dans l'espace **HSI** : remplacement de la composante d'intensité $I$ de la tuile par celle du bloc d'origine, puis reconversion en RGB (sans fusion pixel à pixel afin de garder les tuiles nettes).

## Composing Photomosaic Images Using Clustering Based Evolutionary Programming (He et al., 2018)

### 1. Découpage (de l'image d'origine)
- Grille régulière fixe de $n_r \times n_c$ blocs de taille $m_b \times n_b$ (ex: $80 \times 100$ blocs de $32 \times 32$ px sur une image $2560 \times 3200$).

### 2. Extraction (Feature & Context)
- **Structuration de la base** : histogramme de couleurs normalisé ($B = 15$ bins) par tuile, regroupé par **K-means** ($K = 90$ clusters).
- **Adéquation bloc-tuile** : calcul direct de la **MAE** (*Mean Absolute Error*) pixel à pixel sur les intensités normalisées dans $[0, 1]$.

### 3. Assignation (Matching sous contrainte)
- Optimisation combinatoire sous contrainte de redondance globale (chaque tuile utilisée au plus $n_{redu}$ fois, ex. 5) par **programmation évolutionnaire basée sur le clustering (CEP)**.
- Après initialisation aléatoire sans répétition, un bloc $g$ est tiré proportionnellement à sa MAE ; la mutation privilégie ($\alpha = 0.75$) une tuile du *même* cluster si la MAE de $g$ est meilleure que la moyenne, et *hors* cluster sinon. La mutation est validée si le quota $n_{redu}$ est respecté et la MAE réduite.

### 4. Assemblage (Blending & Upscaling / post-traitement)
- Remplacement direct de chaque bloc par la tuile assignée, sans ajustement colorimétrique ni blending.

## Convolutional Photomosaic Generation via Multi-Scale Perceptual Losses (Tesfaldet et al., 2018)

### 1. Découpage (de l'image d'origine)
- Grille régulière non chevauchante de taille fixe $H_T \times W_T$ égale à la résolution des tuiles/templates (ex. $8 \times 8$ ou $32 \times 32$).

### 2. Extraction (Feature & Context)
- Encodeur **VGG-16** pré-entraîné sur ImageNet (poids figés jusqu'à `pool3`), extrayant des représentations structurelles et sémantiques de l'image cible.

### 3. Assignation (Matching sous contrainte)
- Décodeur convolutif (conv $1\times 1$ + ReLU, conv $3\times 3$ pour la cohérence entre voisins, LayerNorm, softmax par canal) prédisant une distribution de poids sur les $N_T$ templates.
- **Entraînement** : relaxation différentiable du `argmax` par recuit de température sur le softmax ($\tau : 1 \to 0.067$), optimisée via une **perte perceptuelle multi-échelle** (MSE sur `conv1_1` à `conv5_1` de VGG-16 sur pyramide gaussienne). Aucune contrainte explicite de non-répétition.
- **Inférence** : sélection discrète par `argmax`.

### 4. Assemblage (Blending & Upscaling / post-traitement)
- Pendant l'entraînement : combinaison linéaire des templates selon les poids softmax (avec floutage avant calcul de la perte).
- À l'inférence : juxtaposition directe des templates choisis par `argmax`, sans post-traitement colorimétrique.

## Generative Phomosaic with Structure-Aligned and Personalized Diffusion (Chung et al., 2026)

### 1. Découpage (de l'image d'origine)
- Partitionnement de l'image de référence $I^{\text{ref}}$ en patchs non chevauchants selon une grille régulière de $2^L \times 2^L$ tuiles (ex. $L=3 \Rightarrow 8 \times 8$ tuiles de $96 \times 96$ sur $768 \times 768$).

### 2. Extraction (Feature & Context)
- **Statistiques de couleur** d'ordre 1 et 2 (moyenne $\mu_k^r$ et écart-type $\sigma_k^r$) par bloc de référence $B_k$.
- **Structure basse fréquence** extraite via un filtre passe-bas gaussien $\mathcal{G}_\sigma(B_k(t))$.
- **Contexte sémantique** : prompt textuel local et personnalisation *few-shot* optionnelle (ED-LoRA / Mix-of-Show sur ~15 images).

### 3. Assignation (Matching sous contrainte)
- Remplace la recherche dans une base d'images par une **synthèse directe** de chaque tuile via un modèle de diffusion (Stable Diffusion 2.1 / DiT) contraint par le bloc cible :
  - *Initialisation* par sous-échantillonnage intégral du bruit (*Integral-Noise Subsampling*) depuis le bruit global pour assurer la cohérence inter-tuiles.
  - *Guidage structurel* à chaque pas de débruitage par descente de gradient sur le latent minimisant $\|\mathcal{G}_\sigma(I_k^{\text{tile}}(t)) - \mathcal{G}_\sigma(B_k(t))\|_2^2$ (avec décroissance exponentielle du poids).

### 4. Assemblage (Blending & Upscaling / post-traitement)
- Alignement colorimétrique inspiré d'**AdaIN** à chaque pas de débruitage ($\hat{I}_k^{\text{tile}} = \mu_k^r + \sigma_k^r \odot \frac{I_k^{\text{tile}} - \mu_k^t}{\sigma_k^t}$) pour harmoniser les teintes et éviter les coutures.
- Chaque tuile est générée à haute résolution ($768 \times 768$ en débruitage) puis redimensionnée et assemblée dans la mosaïque finale.

## The Linear Monge-Kantorovitch Linear Colour Mapping (Pitié & Kokaram, 2007)

### Apport principal
- Unifie les transformations linéaires de couleur $t(u) = T(u - \mu_u) + \mu_v$ transférant moyenne et covariance (modèle gaussien multivarié) d'une distribution source vers une cible.
- Propose la solution optimale issue du transport optimal de **Monge-Kantorovitch (MK)** :
  $$T = \Sigma_u^{-1/2} (\Sigma_u^{1/2} \Sigma_v \Sigma_u^{1/2})^{1/2} \Sigma_u^{-1/2}$$
- Cette transformation est unique, minimise le déplacement global des couleurs, préserve la monotonie (clairs/sombres) et est invariante aux rotations de l'espace couleur (CIELAB recommandé).

### Intégration dans un pipeline de photomosaïque
- **Phase 4 (Assemblage / post-traitement)** : permet d'harmoniser la colorimétrie de chaque tuile appariée sur la moyenne et la covariance du bloc cible correspondant, tout en minimisant l'altération visuelle de la tuile et en évitant les dérives chromatiques d'un transfert indépendant canal par canal.

## Gradient-Preserving Color Transfer (Xiao & Ma, 2009)

### Apport principal
- Évite la perte de détails et les faux contours lors du transfert de couleur via une optimisation en deux étapes :
  1. *Histogram matching* produisant une image intermédiaire $f$ alignée sur la distribution de couleur cible.
  2. Résolution d'un système linéaire creux $[I + \lambda(D_x^T D_x + D_y^T D_y)]o = f + \lambda(D_x^T D_x + D_y^T D_y)s$ qui conserve les couleurs de $f$ tout en préservant les gradients (détails locaux) de l'image source $s$.
- Définit une métrique combinée ($MSE = MSE_{\text{hist}} + \lambda \cdot MSE_{\text{grad}}$) et supporte le transfert local par masques.

### Intégration dans un pipeline de photomosaïque
- **Phase 4 (Assemblage / post-traitement)** : ajuste l'histogramme de chaque tuile sur celui du bloc cible sans détruire ses textures et contours internes ni introduire de bruit.
- **Évaluation** : la métrique proposée peut mesurer quantitativement le compromis entre fidélité colorimétrique globale et préservation des détails des tuiles.

## MultiMosaic : Visualisation simultanée par mosaïque et saillance (Suzuki & Koike, 2013)

### Apport principal
- Résout le compromis de lisibilité entre une image vue de loin (*far-image* convertie en mosaïque de tuiles $12 \times 12$ px) et des images haute résolution vues de près (*near-images*) :
  1. **Placement par priorité** : découpage de la *far-image* en grille, calcul de saillance par case, et assignation des *near-images* par similarité L\*a\*b\*.
  2. **Optimisation automatique du taux $\alpha \in [5\%, 95\%]$** : minimise l'écart perceptuel $|D_{F(i,\alpha)} - D_{N(i,\alpha)}|$ sur une grille $3 \times 3$ L\*a\*b\*.
  3. **Biais par saillance** : augmente la transparence dans les zones peu saillantes des *near-images* pour réduire les discontinuités.
  4. **Lissage des bords** : adoucit les transitions entre tuiles de la *far-image* sous les zones saillantes des *near-images*.

### Intégration dans un pipeline de photomosaïque
- **Phase 4 (Assemblage / blending)** : fournit des mécanismes de *blending* adaptatif guidés par cartes de saillance (transparence locale, lissage des coutures) pour préserver la lisibilité des détails fins tout en conservant la structure globale vue de loin.

## Deep Photo Style Transfer (Luan et al., 2017)

### Apport principal
- Étend le *Neural Style Transfer* (VGG-19) aux photographies réelles en évitant les distorsions de type peinture grâce à deux mécanismes :
  1. **Régularisation de photoréalisme ($\mathcal{L}_m$)** : contraint la transformation entrée/sortie à être localement affine en RGB via le *Matting Laplacian* de Levin et al., préservant les contours nets.
  2. **Perte de style guidée par segmentation sémantique ($\mathcal{L}_{s+}^\ell$)** : calcule les matrices de Gram par région sémantique (via DilatedNet) afin d'éviter les transferts de style aberrants entre régions distinctes (ex. ciel vers bâtiment).

### Intégration dans un pipeline de photomosaïque
- **Phase 4 (Assemblage / post-traitement)** ou pré-traitement des tuiles : permet d'harmoniser l'ambiance lumineuse et colorimétrique des tuiles (ou de la mosaïque assemblée) avec l'image cible tout en conservant le photoréalisme et la géométrie des tuiles, sans débordement sémantique.


## Image Matching from Handcrafted to Deep Features: A Survey (Ma et al., 2020/2021)

### Apport principal
- Panorama complet de la mise en correspondance d'images, des méthodes artisanales au *deep learning*, structuré en trois volets :
  1. **Détection** : coins (Harris, ORB), blobs (SIFT, SURF), détecteurs apprenables (SuperPoint, Key.Net, LIFT).
  2. **Description** : gradients (SIFT, DAISY), descripteurs binaires (BRIEF, BRISK), descripteurs profonds (HardNet, SOSNet, D2-Net).
  3. **Appariement & filtrage** : méthodes par zones, *graph matching* (QAP), recalage (ICP), filtrage des faux appariements (RANSAC, MAGSAC++, GMS) et appariement neuronal (SuperGlue).

### Intégration dans un pipeline de photomosaïque
- **Phase 2 (Extraction)** : guide le choix de descripteurs locaux ou profonds robustes aux variations d'échelle, d'illumination et de structure pour représenter cellules et tuiles.
- **Phase 3 (Assignation)** : fournit des formulations d'appariement structurel (*graph matching*, correspondance sous contraintes géométriques ou sémantiques).
- **Phase 4 (Assemblage)** : utile si les tuiles nécessitent un recalage géométrique (*image stitching* / alignement de bords).

## Color Transfer for Images: A Survey (Lv et al., 2024)

### Apport principal
- Synthétise les méthodes automatiques de transfert de couleur en trois familles :
  1. **Transfert statistique** : global (Reinhard en CIELab, transport optimal N-D de Pitié), spécification d'histogrammes, et mapping local (palettes, PCA, GMM).
  2. **Transfert sémantique** : correspondance éparse/dense (SIFT flow, PatchMatch) et caractéristiques profondes (CNN/VGG, Transformers comme COTR).
  3. **Transfert pour cibles spécifiques** : amélioration d'éclairage/contraste (Retinex, Zero-DCE) et domaines dédiés (portraits, sous-marin, *dehazing*).
- Compare les approches sur trois régimes (correspondance sémantique proche, éparse, faible luminosité) avec des métriques IQA et identifie deux limites majeures : l'instabilité sans correspondance sémantique et les scènes sous-exposées.

### Intégration dans un pipeline de photomosaïque
- **Phase 4 (Assemblage / post-traitement)** : boîte à outils pour adapter la teinte, la luminance et le contraste des tuiles aux cellules cibles (du transfert statistique rapide en CIELab au transfert guidé par la sémantique) afin d'assurer la cohérence chromatique globale de la mosaïque.
