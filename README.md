# Reconnaissance d'émotions faciales : FER2013

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Fourkhoub/fer2013-emotion-logreg/blob/main/Projet_LogReg_BoukherroufRayane.ipynb)

Projet de Machine Learning (B3). Classification des émotions faciales du jeu de données **FER2013** avec un pipeline classique : **prétraitement PyTorch → standardisation → PCA → régression logistique**.

**Groupe 4 :** Boukherrouf Rayane · Tahtat Moussa · Djenad Lounes · Tebib Mehdi · Khenniche Idir

---

## Objectif

Prédire l'émotion exprimée par un visage parmi **7 classes** (colère, dégoût, peur, joie, neutre, tristesse, surprise) à partir d'images **48 × 48 en niveaux de gris**.

## Démarche

| Étape | Outil | Détail |
|---|---|---|
| 1. Prétraitement | PyTorch / torchvision | Grayscale → Resize 48×48 → ToTensor → Normalize(0,5 ; 0,5) |
| 2. Découpage | scikit-learn | Train / validation 85 / 15 stratifié, test officiel conservé |
| 3. Standardisation | `StandardScaler` | Ajusté sur le train uniquement (pas de fuite de données) |
| 4. Réduction | `PCA` | 2 304 → 150 composantes (91,8 % de variance conservée) |
| 5. Classification | `LogisticRegression` | C réglé par `GridSearchCV` (grille large puis fine, CV à 3 plis) |
| 6. Évaluation | scikit-learn | Accuracy, macro-F1, classification report, matrice de confusion |

## Résultats (jeu de test, 7 178 images)

| Modèle | Accuracy | Macro-F1 |
|---|---|---|
| **Régression logistique (C = 0,000562)** | **0,381** | 0,288 |
| k-NN (k = 7) | 0,341 | **0,318** |
| Baseline (toujours « happy ») | 0,247 | 0,057 |

**À retenir :**
- La régression logistique bat nettement la baseline (+13 points), mais reste limitée par les pixels bruts et le modèle linéaire.
- Le modèle prédit « happy » dans environ 40 % des cas et ne prédit jamais « disgust » (classe à 1,5 % des données).
- Le k-NN a le meilleur macro-F1 : il traite un peu mieux les classes rares.

## Exécuter le notebook

1. Cliquer sur le badge **Open in Colab** ci-dessus.
2. **Exécution → Tout exécuter**.

Aucune clé API n'est nécessaire : le dataset public est téléchargé automatiquement avec [`kagglehub`](https://github.com/Kaggle/kagglehub) depuis [Kaggle (msambare/fer2013)](https://www.kaggle.com/datasets/msambare/fer2013).

## Structure du dépôt

```
├── Projet_LogReg_BoukherroufRayane.ipynb   # notebook complet (parties A à E)
├── Presentation_MachineLearning_Groupe4.pptx       # support de soutenance
└── README.md
```

## Bibliothèques

`torch`, `torchvision`, `scikit-learn`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `kagglehub`

## Pistes d'amélioration

- Rééquilibrage des classes (sur-échantillonnage, pondération)
- Augmentation de données (rotations, retournements)
