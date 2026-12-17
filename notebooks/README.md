# Notebooks

Notebooks Jupyter du projet, rangés selon leur usage. Ils tournent sur Kaggle : chaque dossier contient le
notebook et son `kernel-metadata.json` (identifiant Kaggle, fichier de code, GPU ou non, dataset de secrets
`sawti-secrets`), utilisé par `kaggle kernels push`. Le lanceur des expériences, lui, est dans `kaggle/`.

| Dossier | Contenu |
|---|---|
| `resultats/` | `sawti_resultats.ipynb` : vitrine des résultats, déjà exécutée (tableaux WER/CER, gains sur E1 v2, graphiques, augmentation, français, calibration HITL, liens MLflow et Kaggle) ; chiffres lus dans MLflow et le dépôt ; sur CPU en local, et aussi en notebook Kaggle PRIVÉ sans GPU ([sawti-resultats](https://www.kaggle.com/code/mohamedaminebelasri7/sawti-resultats), `kaggle kernels push -p notebooks/resultats`) : il y clone le dépôt (main) et lit les identifiants MLflow dans le dataset privé sawti-secrets |
| `reproductibles/` | notebooks qui refont une étape du projet de bout en bout (D046) ; vide pour l'instant |
| `exploration/ecoute/` | `sawti_ecoute.ipynb` : écoute et contrôle qualité des données |
| `exploration/analyse/` | `sawti_analyse.ipynb` : analyse des écritures des transcriptions, sur CPU |
| `exploration/preview/` | `sawti_preview.ipynb` : extraits du train avant et après augmentation, à écouter |
| `archive/presentation/` | `sawti_presentation.ipynb` : point d'étape de fin de semaine 1 (archive, non maintenu) |
