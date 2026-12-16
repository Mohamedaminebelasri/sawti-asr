# Sawti-ASR-FineTuner & Data-Augmenter

Pipeline ASR & MLOps pour la Darija marocaine et le code-switching français–arabe :
augmentation audio, fine-tuning de Whisper (full FT et LoRA), évaluation sur 3 jeux
de test (propre, bruité, code-switching), suivi et registre de modèles avec MLflow.

Projet d'initiation 4A, filière IA, ENSAM Meknès. Encadrants : Pr. Hosni, Pr. Menaoui.

## État : semaine 1

| Étape | Script | Sortie |
|---|---|---|
| 1. Préparer les données | `scripts/prepare_data.py` | `data/processed/` |
| 2. Construire les tests bruités | `scripts/build_test_sets.py` | `data/test_noisy/` |
| 3. E0 Whisper zero-shot | `scripts/run_e0.py` | `results/e0/` + run MLflow |

## Données

| Source | Rôle | Licence |
|---|---|---|
| atlasia/DODa-audio-dataset | entraînement + test propre (split par locuteur) | MIT |
| atlasia/MoulSot-Full | entraînement (≈20 h) + test spontané (split par chaîne) + test code-switching (extraits arabe + latin, transcriptions Gemini) | non déclarée |
| UBC-NLP/Casablanca (Morocco) | test externe uniquement (le français y est translittéré en arabe) | CC BY-NC-ND 4.0 |
| ESC-50 | bruits : folds 1–4 entraînement, fold 5 test | CC BY-NC 3.0 |

Convention d'écriture (validée) : Darija en alphabet arabe, mots français en latin, **pas d'Arabizi**. Les extraits d'entraînement et de validation sans aucune lettre arabe (Arabizi ou langue étrangère, ≈1,4 % du train) sont retirés par `drop_latin_only_train: true` dans `configs/data.yaml`. Dans `test_moulsot` uniquement, les extraits dont la référence ne contient aucune lettre arabe (≈9 sur 1962) sont aussi retirés par `drop_latin_only_test: true` : une référence en Arabizi ne peut pas être comparée à une sortie en alphabet arabe, le WER mesurerait l'écriture et non la reconnaissance. Les autres jeux de test ne sont jamais filtrés.
**Aucun audio n'est versionné dans ce dépôt.**

## Installation (Kaggle ou Colab)

```bash
git clone https://github.com/<user>/sawti-asr.git && cd sawti-asr
pip install -r requirements.txt && pip install -e .
git clone https://github.com/karolpiczak/ESC-50 data/ESC-50
huggingface-cli login     # accepter d'abord les conditions de DODa et Casablanca sur le Hub
```

Variables d'environnement pour MLflow (serveur DagsHub, à mettre dans les secrets) :

```bash
export MLFLOW_TRACKING_URI=https://dagshub.com/<user>/sawti-asr.mlflow
export MLFLOW_TRACKING_USERNAME=<user>
export MLFLOW_TRACKING_PASSWORD=<jeton DagsHub>
```

## Lancer la semaine 1

```bash
pytest -q                                              # tests rapides
python scripts/prepare_data.py --no-moulsot            # 1er essai avec DODa seul
python scripts/prepare_data.py                         # version complète
python scripts/build_test_sets.py
python scripts/run_e0.py --model openai/whisper-tiny --max-samples 50   # essai
python scripts/run_e0.py --model openai/whisper-base                    # E0 complet
```

## À faire avant les vraies expériences

- Remplir `doda.speaker_ranges`, `test_speakers` et `val_speakers` dans
  `configs/data.yaml` à partir de la carte de DODa (sinon le split est aléatoire).
- Vérifier le nom du split de test de MoulSot (`moulsot.test_split`).
- Vérifier que Casablanca contient bien du latin (jeu code-switching).

## Démo HITL

Transcription de la Darija avec relecture humaine (D058) : E4c (Whisper-base + LoRA, Model Registry
`sawti-whisper-base-e4c` v1), décodage **glouton** sur **CPU**, confiance par mot calibrée par
température, alertes (boucle, longueur anormale, mot latin), base d'erreurs SQLite. Réglages :
`configs/hitl.yaml`. Les jetons restent dans `secrets.env` hors du dépôt ; aucun audio ni modèle dans Git.

Préparation (une fois, sur le PC) :

```powershell
$env:PYTHONPATH="src"; $env:PYTHONUTF8="1"
python scripts/fetch_e4c.py                  # modèle -> models/e4c-v1, validation -> data/hitl
python scripts/calibrate_hitl.py             # T sur 600 extraits de validation (~20 min CPU), déjà fait
python scripts/hitl_e2e.py export            # 3 audios de validation -> demo_data/e2e (tests)
```

Avec Docker (Docker Desktop démarré ; mémoire de WSL limitée à 4 Go par `%USERPROFILE%\.wslconfig`) :

```powershell
docker compose up --build -d                 # API : http://127.0.0.1:8000/docs ; interface : http://127.0.0.1:7860
docker compose down
```

Sans Docker (plan de secours : même modèle, même config, même base `demo_data/hitl.sqlite`), deux terminaux :

```powershell
$env:PYTHONPATH="src"; $env:PYTHONUTF8="1"; python -m uvicorn demo.api.app:app --port 8000
$env:PYTHONPATH="src"; $env:PYTHONUTF8="1"; python demo/ui/app.py
```

Vérifier la démo (API, base SQLite et interface) sur les 3 audios :

```powershell
python scripts/hitl_e2e.py run --api http://127.0.0.1:8000 --ui http://127.0.0.1:7860
```

Mots : vert (confiance ≥ 0,80), orange (0,50 à 0,80), rouge (< 0,50). Une phrase est « à revoir » si son
score (minimum des mots) est sous 0,50 ou s'il y a une alerte. À chaque « Valider », la base enregistre
date, version du modèle, empreinte de l'audio, texte du modèle, score, alertes, texte corrigé et WER.
L'onglet « Historique » montre les 20 dernières lignes (route GET /history ; l'interface ne lit jamais la base).
Swagger : routes groupées « Transcription », « Relecture humaine », « Santé ».

Sans Internet : Swagger UI et les polices (Inter, IBM Plex Sans Arabic) sont dans `demo/static/` avec leurs
licences (Apache 2.0, OFL) ; aucun CDN. Sous Windows, préférer `127.0.0.1` à `localhost` (environ 2 s de moins
par requête).
