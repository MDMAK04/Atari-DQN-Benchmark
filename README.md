# 🎮 Deep Q-Learning Benchmark sur Atari (`ALE/Breakout-v5`)
### Étude Comparative : CNN vs ResNet (Dueling + Double DQL) vs Vision Transformer (ViT)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-ALE%2FBreakout--v5-green)](https://gymnasium.farama.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

Ce projet présente l'implémentation de bout en bout, l'entraînement et l'évaluation comparative de trois architectures de réseaux de neurones profonds appliquées au **Deep Q-Learning (DQL / DQN)** sur l'environnement Atari **`ALE/Breakout-v5`**, accompagnés d'une **application web interactive sous Streamlit** permettant de tester les agents en temps réel et de visualiser leurs métriques.

---

## 📌 Table des Matières
1. [Aperçu du Projet & Architectures](#1-aperçu-du-projet--architectures)
2. [Résultats Expérimentaux & Courbes d'Apprentissage](#2-résultats-expérimentaux--courbes-dapprentissage)
3. [Interprétabilité Visuelle : Cartes d'Attention (ViT)](#3-interprétabilité-visuelle--cartes-dattention-vit)
4. [Application Interactive Streamlit & Vidéos](#4-application-interactive-streamlit--vidéos)
5. [Structure du Dépôt](#5-structure-du-dépôt)
6. [Installation et Utilisation](#6-installation-et-utilisation)
7. [Auteur & Encadrement](#7-auteur--encadrement)

---

## 1. Aperçu du Projet & Architectures

L'objectif de ce benchmark est de mesurer l'impact du biais inductif spatial et de la décomposition de la fonction de valeur sous un budget contraint de **$250\,000$ pas d'entraînement** (*timesteps*) sur GPU NVIDIA T4 :

* **CNN (`Nature-CNN` — Baseline DeepMind) :** Extracteur convolutif à 3 couches sans pooling (`Conv2d(4,32)` $\rightarrow$ `Conv2d(32,64)` $\rightarrow$ `Conv2d(64,64)`) préservant la localisation spatiale fine de la balle ($2 \times 4$ pixels), entraîné avec l'algorithme **DQL standard**.
* **ResNet (`Dueling-ResNet` + `Double DQL`) :** Extracteur résiduel inspiré d'IMPALA avec connexions résiduelles ($x + \mathcal{F}(x)$), couplé à une architecture **Dueling** séparant la valeur de l'état $V(s)$ de l'avantage des actions $A(s,a)$, et entraîné par **Double DQL** pour éliminer le biais de surestimation des $Q$-values.
* **ViT (`Atari-ViT` — Vision Transformer) :** Découpage des observations empilées $(4, 84, 84)$ en $14 \times 14 = 196$ patchs de taille $6 \times 6$, projetés dans un espace latent ($d_{\text{model}} = 128$) avec token global `[CLS]` et encodage positionnel apprenable, traités par $3$ blocs *Multi-Head Self-Attention* ($4$ têtes).

### Pipeline de Prétraitement (`AtariPreprocessing` + `FrameStackObservation`)
* **Action Repeat (`frame_skip=4`) :** Chaque décision est maintenue sur $4$ trames natives de l'émulateur ($60\text{ FPS} \rightarrow 15\text{ pas/sec}$).
* **Niveaux de gris & Redimensionnement :** Conversion monocanal en $84 \times 84$ pixels normalisés dans $[0.0, 1.0]$.
* **Empilement temporel (`FrameStack(4)`) :** Tenseur d'entrée de forme $(4, 84, 84)$ permettant aux réseaux d'inférer la trajectoire et la vitesse de la balle.

---

## 2. Résultats Expérimentaux & Courbes d'Apprentissage

### Tableau Récapitulatif des Performances ($250\,000$ pas)

| Architecture | Algorithme | Score Direct ($\varepsilon = 0$) | Pas Survécus | Pic Entraînement (Moy. 20 ép.) | Convergence |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **ResNet (`Dueling-ResNet`)** | **Double DQL** | **26 pts** | **904 pas** | **25.0 pts** (dès $107\text{k}$) | **Très rapide** |
| **CNN (`Nature-CNN`)** | DQL Standard | $12$ pts | $566$ pas | $12.0 - 15.0$ pts | Modérée |
| **ViT (`Atari-ViT`)** | DQL Standard | $2 - 5$ pts | $\approx 210$ pas | $6.0 - 8.0$ pts | Lente (*data-hungry*) |

---

### 2.1 Benchmark Global des Trois Architectures (`benchmark_3_models.png`)
Le **ResNet (Dueling + Double DQL)** surpasse nettement les deux autres modèles dès $100\,000$ pas : dans Breakout, lorsque la balle remonte vers les briques, l'action de la raquette n'influence pas immédiatement la survie ; la branche $V(s)$ évalue efficacement la valeur de l'état global sans devoir tester chaque action séparément.

<p align="center">
  <img src="results/plots/benchmark_3_models.png" alt="Benchmark Global CNN vs ResNet vs ViT" width="88%">
</p>

### 2.2 Courbe d'Apprentissage du CNN & Décroissance d'Exploration $\varepsilon$ (`breakout_cnn_curve.png`)
On observe la corrélation directe entre la décroissance linéaire du taux d'exploration $\varepsilon$ (de $1.0$ à $0.05$ sur $120\,000$ pas, en rouge) et le décollage du score moyen mobile sur $20$ épisodes (en bleu foncé), atteignant un palier de $14$ à $15$ points avec des pics individuels dépassant $30$ points.

<p align="center">
  <img src="results/plots/breakout_cnn_curve.png" alt="Courbe d'apprentissage CNN" width="88%">
</p>

### 2.3 Comparaison Directe : CNN vs ViT (`comparaison_cnn_vs_vit.png`)
Grâce à son biais inductif spatial natif (localité des convolutions), le **CNN** converge beaucoup plus vite sur un budget de $250\,000$ pas que le **ViT**, qui doit apprendre par auto-attention globale les relations spatiales entre les $196$ patchs de l'écran.

<p align="center">
  <img src="results/plots/comparaison_cnn_vs_vit.png" alt="Comparaison CNN vs ViT" width="88%">
</p>

---

## 3. Interprétabilité Visuelle : Cartes d'Attention (`breakout_vit_attention.png`)

Contrairement aux architectures convolutives qui fonctionnent comme des boîtes noires, l'extraction des poids de *Self-Attention* du token `[CLS]` du **ViT** permet de visualiser en temps réel les patchs de l'écran sur lesquels l'agent focalise sa décision (`COLORMAP_JET`) :
* **Bleu foncé :** Fond noir ignoré par l'agent.
* **Rouge / Jaune :** Patchs critiques verrouillés par l'attention (impact de la balle sur les bords du mur de briques, trajectoire descendante et position de la raquette).

<p align="center">
  <img src="results/plots/breakout_vit_attention.png" alt="Carte d'attention ViT" width="88%">
</p>

---

## 4. Application Interactive Streamlit & Vidéos

Le projet intègre une interface web complète (`app.py`) permettant de :
1. **Exécuter les 3 agents entraînés en direct** dans l'émulateur `ALE/Breakout-v5` avec contrôle de la vitesse (`ms / frame`).
2. **Visualiser en temps réel les $Q$-values** $Q(s, a)$ prédites pour chacune des $4$ actions (`NOOP (0)`, `FIRE (1)`, `RIGHT (2)`, `LEFT (3)`).
3. **Superposer la carte d'attention** en direct lors de l'exécution du modèle **ViT**.
4. **Explorer les courbes d'apprentissage** directement depuis les journaux CSV (`results/logs/*.csv`).

### Captures de l'Interface Streamlit

| Simulation en Direct : ResNet (`26 pts` en `904 pas`) | Onglet Courbes d'Apprentissage : CNN (`streamlit_cnn_curve.png`) |
| :---: | :---: |
| <img src="results/plots/streamlit_dueling_resnet.png" alt="Interface Streamlit Dueling-ResNet" width="100%"> | <img src="results/plots/streamlit_cnn_curve.png" alt="Interface Streamlit Courbes CNN" width="100%"> |

### Enregistrements Vidéo des Agents ($\varepsilon = 0$)
* 🎬 **ResNet (`Dueling-ResNet`) :** [`results/videos/agent_resnet_play-episode-0.mp4`](results/videos/agent_resnet_play-episode-0.mp4)
* 🎬 **CNN (`Nature-CNN`) :** [`results/videos/agent_cnn_play-episode-0.mp4`](results/videos/agent_cnn_play-episode-0.mp4)
* 🎬 **ViT (`Atari-ViT`) :** [`results/videos/agent_vit_play-episode-0.mp4`](results/videos/agent_vit_play-episode-0.mp4)

---

## 5. Structure du Dépôt

```text
ATARI-DQL-BENCHMARK/
├── app.py                              # Application interactive Streamlit (inférence & visualisation)
├── requirements.txt                    # Dépendances Python (PyTorch, Gymnasium, ALE-py, Streamlit)
├── README.md                           # Documentation complète du projet
├── src/
│   ├── __init__.py
│   └── models.py                       # Définitions PyTorch : NatureCNN, AtariViT, DuelingResNet
├── saved_models/
│   ├── breakout_cnn.pt                 # Poids entraînés du modèle CNN (250k steps)
│   ├── breakout_dueling_resnet.pt      # Poids entraînés du modèle ResNet (250k steps)
│   └── breakout_vit.pt                 # Poids entraînés du modèle ViT (250k steps)
└── results/
    ├── logs/                           # Historiques d'entraînement bruts (épisode, pas, score, epsilon)
    │   ├── breakout_cnn.csv
    │   ├── breakout_dueling_resnet.csv
    │   └── breakout_vit.csv
    ├── plots/                          # Figures de benchmark, cartes d'attention et captures UI
    │   ├── benchmark_3_models.png
    │   ├── breakout_cnn_curve.png
    │   ├── breakout_vit_attention.png
    │   ├── comparaison_cnn_vs_vit.png
    │   ├── streamlit_cnn_curve.png
    │   └── streamlit_dueling_resnet.png
    └── videos/                         # Enregistrements vidéo MP4 des agents en évaluation (ε = 0)
        ├── agent_cnn_play-episode-0.mp4
        ├── agent_resnet_play-episode-0.mp4
        └── agent_vit_play-episode-0.mp4
```

---

## 6. Installation et Utilisation

### 1. Cloner le dépôt et installer les dépendances
```bash
git clone https://github.com/MDMAK04/atari-dqn-benchmark.git
cd atari-dqn-benchmark

# Créer et activer un environnement virtuel
python -m venv .venv
source .venv/bin/activate        # Sur Linux / macOS
# .venv\Scripts\activate         # Sur Windows

# Installer les bibliothèques requises
pip install -r requirements.txt
```

### 2. Lancer l'application interactive Streamlit
```bash
streamlit run app.py
```
L'application s'ouvrira automatiquement dans votre navigateur à l'adresse `http://localhost:8501`.

---

## 7. Auteur & Encadrement

* **Réalisé par :** EL MAKHLOUFI MOHAMMED
* **Encadré par :** Pr. Jamall Riffi
* **Formation :** Master *Advanced Machine Learning and Multimedia Intelligence*
* **Établissement :** Faculté des Sciences Dhar El Mahraz (FSDM) — Université Sidi Mohamed Ben Abdellah, Fès