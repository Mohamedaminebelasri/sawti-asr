# Lanceur Kaggle

Lanceur des expériences sur Kaggle (GPU T4). Seule la session « Kaggle » touche ce dossier (consignes de l'agent, règle 3).

| Fichier | Rôle |
|---|---|
| `sawti_run.ipynb` | notebook lanceur : charge les secrets, clone `main`, installe, lance les tests puis l'expérience |
| `kernel-metadata.json` | métadonnées Kaggle du lanceur (JSON, sans commentaire possible) : identifiant `sawti-run`, fichier de code `sawti_run.ipynb`, privé, GPU et Internet activés, dataset de secrets `sawti-secrets` |

Un notebook séparé par expérience se prépare avec `scripts/kaggle/make_kernel.py` (copie dans `kaggle/output/`, hors
Git) et se lance avec `scripts/kaggle/kaggle_watch.py` (file d'attente, D049). Les notebooks d'exploration sont dans
`notebooks/`.
