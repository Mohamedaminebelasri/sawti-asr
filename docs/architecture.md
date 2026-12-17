# Architecture

Le projet relie six briques : le poste de développement, GitHub, Kaggle, Hugging Face, MLflow sur DagsHub et la
démo. Aucune ne contient à la fois le code, les données et les jetons (D021).

## Vue d'ensemble

```mermaid
flowchart TB
    DEV[Poste de développement<br/>VS Code, tests CPU]
    GH[GitHub public<br/>code, configs, docs]
    KG[Kaggle<br/>GPU T4, notebooks privés]
    HF[(Hugging Face<br/>dataset privé)]
    ML[(MLflow sur DagsHub<br/>runs, artefacts,<br/>Model Registry)]
    DEMO[Démo HITL sur le PC<br/>FastAPI + Gradio + SQLite]

    DEV -- git push --> GH
    DEV -- API Kaggle :<br/>push du notebook --> KG
    GH -- clone de main<br/>au démarrage --> KG
    HF -- données préparées --> KG
    KG -- paramètres, métriques,<br/>prédictions, modèle --> ML
    ML -- modèle E4c<br/>du Registry --> DEMO
```

| Brique | Rôle | Ce qu'elle ne contient jamais |
|---|---|---|
| Poste de développement | écrire le code, lancer les tests CPU, piloter Kaggle par son API, faire tourner la démo (D045) | aucun entraînement E1-E5 |
| GitHub (public) | code, configs YAML, tests, documentation, empreintes des jeux d'évaluation | audio, transcriptions, modèles, jetons |
| Kaggle | entraînements et évaluations sur GPU T4 (un seul GPU utilisé, D037) ; préparation des données sur CPU | code modifié à la main : le lanceur clone `main` |
| Hugging Face | dataset préparé, **privé** : `BELASRI/sawti-asr-data` | rien de public (licences, D006) |
| MLflow sur DagsHub | runs (paramètres, métriques, IC, coûts), prédictions et analyses en artefacts, Model Registry | jetons |
| Démo HITL | transcription avec relecture humaine, base d'erreurs SQLite (D058) | modèle ou base dans Git (`models/`, `demo_data/` ignorés) |

## Le cycle d'une expérience

```mermaid
sequenceDiagram
    participant Dev as Poste de développement
    participant GH as GitHub
    participant KG as Kaggle (T4)
    participant HF as Hugging Face
    participant ML as MLflow (DagsHub)
    Dev->>GH: commit + push (config de l'expérience)
    Dev->>KG: make_kernel.py puis kaggle_watch.py lancer
    KG->>GH: clone de main
    KG->>HF: chargement du dataset privé
    KG->>KG: tests, puis entraînement (évaluation tous les 200 pas)
    KG->>ML: métriques en continu, commit Git en tag
    KG->>KG: réévaluation des 3 meilleurs checkpoints sur la validation
    KG->>ML: test (une seule fois), prédictions, Model Registry
    Dev->>ML: lecture des résultats, décision écrite (Dxxx)
```

La file d'attente de Kaggle est gérée par `scripts/kaggle/kaggle_watch.py` (D049) : une version restée plus de
15 min en file est annulée puis relancée à l'identique (au plus 8 relances, abandon à t + 2 h) ; une fois
démarrée, elle n'est plus jamais annulée.

## La stack

| Domaine | Outils et versions | Source |
|---|---|---|
| Modèle et entraînement | torch 2.11.0, transformers 4.57.6, peft 0.21.2 (LoRA), accelerate | `requirements.txt` (D029) |
| Données et audio | datasets 3.6.0, huggingface_hub 0.36.2, librosa 0.11.0, soundfile 0.14.0, soxr 0.5.0.post1, numpy 2.1.3, scipy 1.16.3 | `requirements.txt` (D029) |
| Augmentation | audiomentations 0.43.1 (vitesse, pitch), SpecAugment maison sur les features log-Mel | `requirements.txt`, `src/sawti_asr/augment/` |
| Évaluation | jiwer (WER, CER), bootstrap maison pour les IC | `src/sawti_asr/evaluate/metrics.py` (D028) |
| Suivi | mlflow 3.18.0, serveur MLflow de DagsHub | D021 |
| Démo | FastAPI 0.168.1, uvicorn 0.46.0, pydantic 2.14.4, Gradio 6.17.3, SQLite, Docker Compose | `demo/api/requirements.txt`, `demo/ui/requirements.txt` (D058) |
| Tests | pytest | `tests/` |
| Documentation | MkDocs 1.6.1, Material 9.8.2, mkdocstrings-python 2.0.11 | `requirements-docs.txt` (D062) |

Les versions d'accelerate, jiwer, pyyaml, pandas et pytest ne sont pas encore figées dans `requirements.txt`
(absentes du relevé de Kaggle, D029).

## Gestion des jetons

Trois jetons sont nécessaires : `HF_TOKEN` (dataset privé), et `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`,
`MLFLOW_TRACKING_PASSWORD` (serveur MLflow de DagsHub). Ils ne sont **jamais** dans le code, dans Git ni dans les
journaux.

```mermaid
flowchart TB
    S[secrets.env<br/>lignes NOM=valeur]
    S --> K[Dataset Kaggle PRIVÉ<br/>sawti-secrets]
    S --> P[PC : ~/.kaggle/sawti-secrets/secrets.env<br/>hors du dépôt]
    K --> NB[Notebook Kaggle : lu dans /kaggle/input,<br/>mis dans l'environnement]
    P --> DM[Démo et scripts : load_secrets,<br/>sans écraser l'environnement]
    NB --> ENV[Variables d'environnement<br/>lues par MLflow et Hugging Face]
    DM --> ENV
```

- **Sur Kaggle** : le notebook cherche `secrets.env` dans le dataset privé `sawti-secrets` et met les valeurs dans
  l'environnement. Les « Secrets » de Kaggle ont été rejetés : ils se détachent à chaque push par l'API (D021).
- **Sur le PC** : `sawti_asr.hitl.secrets.load_secrets` lit `~/.kaggle/sawti-secrets/secrets.env` (hors du dépôt)
  et ne garde que les variables `MLFLOW_*` et `HF_*` ; une variable déjà présente n'est pas remplacée.
- **Dans Git** : `.gitignore` exclut `secrets.env`, `*.env` et `sawti-secrets/`. Avant la réécriture de
  l'historique (D061), une recherche dans toutes les versions de tous les fichiers et dans les messages n'a trouvé
  aucun jeton.
- **Dans MLflow** : l'adresse et les identifiants passent par les variables d'environnement
  (`sawti_asr.tracking.mlflow_utils`), jamais par la config.
