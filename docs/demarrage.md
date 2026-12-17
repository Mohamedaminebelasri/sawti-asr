# Démarrage rapide

## Installation

Python 3.10 ou plus. Depuis un clone du dépôt :

```bash
git clone https://github.com/Mohamedaminebelasri/sawti-asr.git && cd sawti-asr
pip install -r requirements.txt && pip install -e .
```

`requirements.txt` fige les versions utilisées pour les expériences (torch 2.11.0, transformers 4.57.6, peft 0.21.2,
datasets 3.6.0, mlflow 3.18.0…).

## Tests

```bash
pytest -q
```

Les tests sont rapides et tournent sur CPU, sans GPU ni téléchargement.

## Lancer la démo HITL

La démo tourne sur CPU. Préparation, une seule fois :

```powershell
$env:PYTHONPATH="src"; $env:PYTHONUTF8="1"
python scripts/hitl/fetch_e4c.py          # télécharge le modèle E4c dans models/e4c-v1
python scripts/hitl/hitl_e2e.py export    # 3 audios d'exemple dans demo_data/e2e
```

=== "Avec Docker"

    ```powershell
    docker compose up --build -d
    # interface : http://127.0.0.1:7860 ; API et Swagger : http://127.0.0.1:8000/docs
    docker compose down
    ```

=== "Sans Docker"

    Dans deux terminaux :

    ```powershell
    $env:PYTHONPATH="src"; $env:PYTHONUTF8="1"; python -m uvicorn demo.api.app:app --port 8000
    ```

    ```powershell
    $env:PYTHONPATH="src"; $env:PYTHONUTF8="1"; python demo/ui/app.py
    ```

Les deux modes utilisent le même modèle, la même configuration (`configs/hitl.yaml`) et la même base
`demo_data/hitl.sqlite`. Vérification de bout en bout, démo arrêtée (elle s'exécute sur une base temporaire) :

```powershell
python scripts/hitl/hitl_e2e.py local     # ou : docker
```

Mode d'emploi : [Démo HITL](hitl.md).

## Lancer une expérience sur Kaggle

Les entraînements tournent sur Kaggle (GPU T4). Une expérience est décrite par un fichier YAML de
`configs/experiments/` ; le notebook Kaggle clone la branche `main`, installe le projet, lance les tests, puis
l'entraînement.

```bash
# 1. préparer le notebook de l'expérience (rien n'est envoyé)
python scripts/kaggle/make_kernel.py --slug sawti-run-e4c --exp configs/experiments/e4c_lora_augdouce.yaml
# 2. l'envoyer et suivre la file d'attente de Kaggle
python scripts/kaggle/kaggle_watch.py lancer --kernel <owner>/<slug> \
    --kernel-dir kaggle/output/<slug> --state-dir kaggle/output/attente-<slug>
```

Les jetons (Hugging Face et MLflow) sont lus dans un dataset Kaggle privé contenant un fichier `secrets.env` ; ils ne
sont jamais écrits dans le dépôt. Un entraînement interrompu reprend à partir du dernier checkpoint quand on relance la
même commande.

## Suivi MLflow sur DagsHub

Chaque expérience enregistre dans MLflow ses paramètres, ses métriques (WER, CER, intervalles de confiance, coûts), ses
prédictions et le commit Git utilisé ; le modèle retenu est versionné dans le Model Registry. La connexion passe par
trois variables d'environnement :

```bash
export MLFLOW_TRACKING_URI=https://dagshub.com/<user>/sawti-asr.mlflow
export MLFLOW_TRACKING_USERNAME=<user>
export MLFLOW_TRACKING_PASSWORD=<jeton DagsHub>
```

## Construire cette documentation

```bash
pip install -r requirements-docs.txt
mkdocs build --strict
```
