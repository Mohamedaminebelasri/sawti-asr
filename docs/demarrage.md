# Démarrage rapide

## Installer

Python 3.10 ou plus (`pyproject.toml`) ; les images Docker de la démo utilisent Python 3.11. Depuis un clone du dépôt :

```bash
git clone https://github.com/Mohamedaminebelasri/sawti-asr.git && cd sawti-asr
pip install -r requirements.txt && pip install -e .
```

`requirements.txt` fige les versions relevées sur Kaggle (D029) : torch 2.11.0, transformers 4.57.6,
datasets 3.6.0, peft 0.21.2, librosa 0.11.0, mlflow 3.18.0, audiomentations 0.43.1, numpy 2.1.3.

Pour les données et le suivi, il faut aussi :

- le dépôt ESC-50 (bruits) : `git clone https://github.com/karolpiczak/ESC-50 data/ESC-50` ;
- un accès au dataset privé `BELASRI/sawti-asr-data` sur Hugging Face, et les conditions de DODa et de
  Casablanca acceptées sur le Hub ;
- les jetons dans l'environnement (voir [Architecture, gestion des jetons](architecture.md#gestion-des-jetons)).

Recharger les données préparées depuis le Hub privé et reconstruire les jeux bruités (CPU) :

```bash
python scripts/data/fetch_data.py
```

Ce script vérifie aussi les empreintes des jeux d'évaluation et s'arrête si un jeu a changé (D028).

## Lancer un entraînement (Kaggle)

Les entraînements E1 à E5 tournent sur Kaggle (GPU T4), jamais sur le PC (D045). Le lanceur
`kaggle/sawti_run.ipynb` charge les jetons depuis le dataset Kaggle privé `sawti-secrets`, clone la branche
`main`, installe, lance les tests, puis exécute l'expérience.

1. Préparer un notebook séparé pour l'expérience (rien n'est poussé) :

    ```bash
    python scripts/kaggle/make_kernel.py --slug sawti-run-e4c --exp configs/experiments/e4c_lora_augdouce.yaml
    ```

    Le dossier `kaggle/output/<slug>/` (hors Git) contient le notebook et son `kernel-metadata.json`
    (privé, GPU, dataset `sawti-secrets`).

2. Le lancer en gérant la file d'attente de Kaggle (D049) :

    ```bash
    python scripts/kaggle/kaggle_watch.py lancer --kernel <owner>/<slug> \
        --kernel-dir kaggle/output/<slug> --state-dir kaggle/output/attente-<slug>
    ```

Sur le GPU, le notebook exécute `scripts/train/train.py --exp <config>`. Options utiles pour un essai :
`--trial` (run « essai », sans test ni Model Registry), `--max-steps`, `--max-train-samples`, `--eval-steps`,
`--stop-after N` (coupure simulée pour tester la reprise), `--no-tracking` (sans MLflow).

E0 (Whisper sans fine-tuning) se lance avec :

```bash
python scripts/train/run_e0.py --model openai/whisper-base
```

## Lancer la démo HITL

La démo tourne sur le PC, sur CPU (D045, D058). Préparation, une seule fois :

```powershell
$env:PYTHONPATH="src"; $env:PYTHONUTF8="1"
python scripts/hitl/fetch_e4c.py          # modèle E4c -> models/e4c-v1 (hors Git)
python scripts/hitl/hitl_e2e.py export    # 3 audios de validation -> demo_data/e2e (hors Git)
```

La calibration (`scripts/hitl/calibrate_hitl.py`, environ 20 min sur CPU) est déjà faite : la température est
dans `configs/hitl.yaml`.

=== "Avec Docker"

    Docker Desktop démarré (mémoire de WSL limitée à 4 Go par `%USERPROFILE%\.wslconfig`) :

    ```powershell
    docker compose up --build -d
    # API et Swagger : http://127.0.0.1:8000/docs ; interface : http://127.0.0.1:7860
    docker compose down
    ```

=== "Sans Docker"

    Même modèle, même configuration, même base `demo_data/hitl.sqlite`, dans deux terminaux :

    ```powershell
    $env:PYTHONPATH="src"; $env:PYTHONUTF8="1"; python -m uvicorn demo.api.app:app --port 8000
    ```

    ```powershell
    $env:PYTHONPATH="src"; $env:PYTHONUTF8="1"; python demo/ui/app.py
    ```

Sous Windows, préférer `127.0.0.1` à `localhost` (environ 2 s de moins par requête, mesuré, voir
[Démo HITL](hitl.md)).

Test de bout en bout (démo arrêtée d'abord : ports 8000 et 7860 libres). Le test lance la démo sur une base
temporaire, envoie les 3 audios, puis l'arrête ; `demo_data/hitl.sqlite` n'est pas touchée :

```powershell
python scripts/hitl/hitl_e2e.py local     # sans Docker
python scripts/hitl/hitl_e2e.py docker    # avec Docker
```

## Lancer les tests

```bash
pytest -q
```

Les tests sont rapides, sans GPU ni téléchargement ; les GPU sont masqués pendant les tests (`tests/conftest.py`).
Dernier passage noté : 134 tests réussis le 17/12/2026 (D061).

## Construire cette documentation

```bash
pip install -r requirements-docs.txt
mkdocs serve            # aperçu sur http://127.0.0.1:8000
mkdocs build --strict   # construction, échoue au moindre avertissement
```

Les dépendances de la documentation sont séparées de `requirements.txt` : la référence du code est produite
par analyse statique, sans installer torch (D062).
