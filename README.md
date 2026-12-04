# Atari Deep Q-Learning Benchmark (`ALE/Breakout-v5`)

Implémentation et étude comparative de trois architectures de réseaux de neurones entraînées par **Deep Q-Learning (DQN)** sur l'environnement Atari `ALE/Breakout-v5` sur un budget fixe de **250 000 pas d'interaction** :

1. **Nature-CNN** : Architecture convolutive de référence (Mnih et al., 2015).
2. **Atari-ViT** : Vision Transformer découpant les frames empilées ($4 \times 84 \times 84$) en 49 patchs de $12 \times 12$ avec *Self-Attention* globale et extraction de cartes d'attention.
3. **Dueling-ResNet** : Extracteur résiduel couplé à une tête Dueling ($Q(s,a) = V(s) + A(s,a) - \bar{A}$) et Double DQN.

## Structure du projet

- `src/models.py` : Définitions PyTorch des architectures `NatureCNN`, `AtariViT` et `DuelingResNet`.
- `app.py` : Application interactive Streamlit permettant d'observer les agents jouer en temps réel et de comparer leurs courbes d'apprentissage.
- `saved_models/` : Poids entraînés (`.pt`).
- `results/logs/` : Historiques d'entraînement (`.csv`).
- `results/plots/` : Courbes d'apprentissage et cartes d'attention (`.png`).