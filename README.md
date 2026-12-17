# Sawti-ASR-FineTuner & Data-Augmenter

Pipeline ASR & MLOps pour la Darija marocaine et le code-switching français–arabe :
augmentation audio, fine-tuning de Whisper (full FT et LoRA), évaluation sur 3 jeux
de test (propre, bruité, code-switching), suivi et registre de modèles avec MLflow.

Projet d'initiation 4A, filière IA, ENSAM Meknès. Encadrants : Pr. Hosni, Pr. Menaoui.

**Documentation :** https://sawti-asr.readthedocs.io (adresse à confirmer après l'import sur Read the Docs ;
sources dans `docs/`, configuration `mkdocs.yml`, construction locale : `pip install -r requirements-docs.txt` puis
`mkdocs build --strict`, D062).

## Résultats (jeux de test, WER)

Modèle « production » : **E4c** (Whisper-base + LoRA + augmentation douce, D055), choisi sur la validation (D025).
Référence : E1 v2 (full fine-tuning). Le gain se lit par rapport à E1, avec son intervalle de confiance (D034).

| Jeu de test | E0 zero-shot | E1 v2 (glouton) | E4c (glouton) | E4c (faisceau 5, 225 jetons) | Gain E4c faisceau sur E1 v2 [IC 95 %] |
|---|---|---|---|---|---|
| Propre (DODa) | 1,336 | 0,481 | 0,390 | 0,364 | +24,3 % [+22,0 ; +26,8] |
| Spontané (MoulSot) | 1,189 | 0,609 | 0,544 | 0,514 | +15,6 % [+14,0 ; +17,3] |
| Code-switching | 1,405 | 0,619 | 0,564 | 0,541 | +12,6 % [+9,5 ; +16,3] |
| Externe (Casablanca) | 1,461 | 0,741 | 0,705 | 0,655 | +11,5 % [+10,3 ; +13,1] |
| Bruité 20 / 10 / 5 / 0 dB | 1,530 / 1,668 / 1,784 / 2,190 | 0,532 / 0,616 / 0,699 / 0,794 | 0,436 / 0,497 / 0,574 / 0,680 | 0,394 / 0,455 / 0,524 / 0,624 | +25,8 / +26,1 / +25,1 / +21,4 % |

Le gain sur E1 v2 mélange modèle et décodage (E1 v2 est en glouton). Sources, CER et détails :
`docs/rapport/NOTES_RAPPORT.md` (sections E0, E1 v2, D055, D056) et `docs/suivi/ETAT.md`.

## Carte du dépôt

| Dossier | Contenu |
|---|---|
| `src/sawti_asr/` | le code du paquet : données, augmentation, évaluation, entraînement, suivi MLflow, démo HITL |
| `configs/` | réglages YAML : `base.yaml`, `data.yaml`, `hitl.yaml`, `augment/` (forte, douce), `experiments/` (E0 à E5) |
| `scripts/` | points d'entrée : `data/`, `train/`, `eval/`, `augment/`, `kaggle/`, `hitl/` |
| `kaggle/` | lanceur Kaggle des expériences : `sawti_run.ipynb` + `kernel-metadata.json` |
| `notebooks/` | `resultats/` (vitrine des résultats), `reproductibles/` (à venir, D046), `exploration/` (écoute, analyse, preview), `archive/` (présentation semaine 1) |
| `demo/` | démo HITL : API FastAPI, interface Gradio, polices et Swagger UI en local |
| `eval/` | empreintes versionnées des jeux d'évaluation (`manifests/`) et tableau de la démo (`hitl/`) |
| `tests/` | tests rapides, sans GPU ni téléchargement : `pytest -q` |
| `docs/` | index (`docs/README.md`), décisions, suivi (état, écoute), rapport |

Non suivis par Git : `data/`, `models/`, `results/`, `demo_data/`, `checkpoints/`, `kaggle/output/`.

## Pipeline de données (étapes 1 à 3, semaine 1)

| Étape | Script | Sortie |
|---|---|---|
| 1. Préparer les données | `scripts/data/prepare_data.py` | `data/processed/` |
| 2. Construire les tests bruités | `scripts/data/build_test_sets.py` | `data/test_noisy/` |
| 3. E0 Whisper zero-shot | `scripts/train/run_e0.py` | `results/e0/` + run MLflow |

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

## Lancer le pipeline de données et E0

```bash
pytest -q                                              # tests rapides
python scripts/data/prepare_data.py --no-moulsot            # 1er essai avec DODa seul
python scripts/data/prepare_data.py                         # version complète
python scripts/data/build_test_sets.py
python scripts/train/run_e0.py --model openai/whisper-tiny --max-samples 50   # essai
python scripts/train/run_e0.py --model openai/whisper-base                    # E0 complet
```

## Lancer une expérience sur Kaggle (E1 à E5)

Les entraînements tournent sur Kaggle (GPU T4), jamais sur le PC (D045). Le lanceur clone `main` au démarrage.

```bash
python scripts/kaggle/make_kernel.py --slug sawti-run-e3b --exp configs/experiments/e3b_lora_lr5e-4.yaml
python scripts/kaggle/kaggle_watch.py lancer --kernel <owner>/<slug> --kernel-dir kaggle/output/<slug> \
    --state-dir kaggle/output/attente-<slug>       # file d'attente gérée selon D049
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
python scripts/hitl/fetch_e4c.py                  # modèle -> models/e4c-v1, validation -> data/hitl
python scripts/hitl/calibrate_hitl.py             # T sur 600 extraits de validation (~20 min CPU), déjà fait
python scripts/hitl/hitl_e2e.py export            # 3 audios de validation -> demo_data/e2e (tests)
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

Vérifier la démo (API, base SQLite et interface) sur les 3 audios. Démo arrêtée d'abord (ports 8000 et 7860
libres) : le test la lance lui-même sur une base temporaire, puis l'arrête ; `demo_data/hitl.sqlite` n'est pas touchée.

```powershell
python scripts/hitl/hitl_e2e.py local      # sans Docker
python scripts/hitl/hitl_e2e.py docker     # avec Docker (images reconstruites si besoin)
```

Sauvegardes de la base de démo : `demo_data/backup/` (hors Git).

Mots : vert (confiance ≥ 0,80), orange (0,50 à 0,80), rouge (< 0,50). Une phrase est « à revoir » si son
score (minimum des mots) est sous 0,50 ou s'il y a une alerte. À chaque « Valider », la base enregistre
date, version du modèle, empreinte de l'audio, texte du modèle, score, alertes, texte corrigé et WER.
L'onglet « Historique » montre les 20 dernières lignes (route GET /history ; l'interface ne lit jamais la base).
Swagger : routes groupées « Transcription », « Relecture humaine », « Santé ».

Sans Internet : Swagger UI et les polices (Inter, IBM Plex Sans Arabic) sont dans `demo/static/` avec leurs
licences (Apache 2.0, OFL) ; aucun CDN. Sous Windows, préférer `127.0.0.1` à `localhost` (environ 2 s de moins
par requête).
