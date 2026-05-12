# Projet de Synthèse — Estimation du Prix des Voitures d'Occasion au Québec

**Cours** : INF4173 : Projet de synthèse  
**Session** : Hiver 2026  
**Étudiants** : Cheick Dit Papa Diarra, Mouhamadou Thiam  
**Superviseur** : De Lima Sobreira Péricles

---

## Description

Application de prédiction du prix des véhicules d'occasion au Québec basée sur
l'apprentissage automatique. Le projet couvre l'ensemble du pipeline : collecte,
nettoyage, modélisation, interprétabilité et déploiement d'une interface interactive.

---

## Structure du projet

```
projet_synthese_voitures/
├── app.py                        # Application Streamlit
├── requirements.txt              # Dépendances Python
├── data/
│   ├── raw/                      # Données brutes (426 881 véhicules, ~1.4 GB)
│   └── processed/                # Données nettoyées (~54 MB)
├── models/
│   └── best_model.joblib         # Modèle LightGBM entraîné
├── notebooks/
│   ├── 01_exploration_donnees.ipynb
│   ├── 02_nettoyage_pretraitement.ipynb
│   ├── 03_modelisation_RAPIDE.ipynb
│   └── 04_SHAP_FINAL_COMPATIBLE.ipynb
├── src/
│   └── utils.py                  # Fonctions utilitaires
├── results/                      # Résultats et prédictions
└── docs/                         # Documentation complémentaire
```

---

## Installation

### Prérequis

- Python 3.11.9

### Mise en place de l'environnement

```bash
# Créer l'environnement virtuel
python -m venv venv

# Activer l'environnement virtuel
# Windows
venv\Scripts\activate
# Linux / Mac
source venv/bin/activate

# Installer les dépendances
pip install -r requirements.txt
```

---

## Utilisation

### Lancer l'application

```bash
cd projet_synthese_voitures
venv\Scripts\activate
streamlit run app.py
```

L'application s'ouvre automatiquement sur `http://localhost:8501`.

### Notebooks d'analyse

```bash
jupyter notebook
```

| Notebook | Description |
|---|---|
| `01_exploration_donnees.ipynb` | Analyse exploratoire du dataset |
| `02_nettoyage_pretraitement.ipynb` | Nettoyage et préparation des données |
| `03_modelisation_RAPIDE.ipynb` | Entraînement et comparaison des modèles |
| `04_SHAP_FINAL_COMPATIBLE.ipynb` | Interprétabilité avec SHAP |

### Scripts d'analyse des données brutes

```bash
python analyse_rapide.py          # Analyse rapide (<100 MB)
python analyse_par_chunks.py      # Traitement par morceaux
python analyse_gros_fichier.py    # Optimisé pour gros fichiers (>100 MB)
```

---

## Performance du modèle

| Modèle | MAE | RMSE | R² |
|---|---|---|---|
| **LightGBM** (retenu) | **3 667 $** | **5 619 $** | **0.824** |
| XGBoost | 3 806 $ | 5 827 $ | 0.811 |
| Random Forest | 5 008 $ | 7 222 $ | 0.710 |
| Régression Linéaire | 5 620 $ | 7 971 $ | 0.647 |

Entraînement sur 50 000 véhicules échantillonnés aléatoirement depuis le dataset complet.

---

## Technologies utilisées

| Catégorie | Bibliothèques |
|---|---|
| Données | pandas 2.1.4, numpy 1.26.2 |
| Machine Learning | scikit-learn 1.8.0, lightgbm 4.6.0, xgboost 2.0.3 |
| Visualisation | matplotlib 3.8.2, seaborn 0.13.0, plotly 5.18.0 |
| Interprétabilité | shap 0.44.0 |
| Application web | streamlit 1.29.0 |
| Notebooks | jupyter 1.0.0, ipykernel 6.27.1 |

---

## Métriques d'évaluation

- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R² Score

---

## Notes techniques

- Le modèle a été réentraîné dans l'environnement final du projet afin d'assurer une compatibilité complète avec les bibliothèques utilisées.

---

## Licence

Projet académique — Université du Québec en Outaouais (UQO)

---

## Contributeurs

- Cheick Dit Papa Diarra
- Mouhamadou Thiam
