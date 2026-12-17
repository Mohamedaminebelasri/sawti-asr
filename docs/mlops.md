# MLOps

Code : [`sawti_asr.tracking`](reference/tracking.md), [`sawti_asr.train`](reference/train.md),
[`sawti_asr.evaluate`](reference/evaluate.md).

## MLflow

Toutes les expériences sont suivies dans MLflow, sur le serveur de DagsHub (expérience `sawti-asr`, D021). Les
identifiants passent par des variables d'environnement (voir [Architecture](architecture.md#gestion-des-jetons)).

| Ce qui est enregistré | Exemples | Décision |
|---|---|---|
| Paramètres | config complète aplatie, options de la ligne de commande comprises | D037 |
| Commit Git exact | tag `mlflow.source.git.commit` | — |
| Métriques d'entraînement | perte, WER du sous-ensemble tous les 200 pas ; temps par pas envoyé tous les 25 pas | D037, D048 |
| Métriques de test | WER et CER par jeu, bornes d'IC (`<jeu>/wer_ci_low`, `<jeu>/wer_ci_high`, idem CER) | D028 |
| Coûts | `cost/params_trained`, `cost/params_trained_pct`, `cost/train_seconds`, `cost/eval_seconds`, `cost/gpu_peak_gb` | D028 |
| Artefacts | prédictions des 8 jeux de test, tableaux d'analyse (boucles, latin, code-switching, décodage) | D050 |

Envoyer les métriques à chaque pas ralentissait l'entraînement (2,0 s par pas au lieu de 0,65 s, envoi synchrone à
DagsHub) : le temps par pas est envoyé tous les 25 pas, d'où 0,68 s par pas (D048).

Exemples de runs (identifiant MLflow et commit, d'après `NOTES_RAPPORT.md`, section 8) :

| Run | Run MLflow | Commit (ancien hash) |
|---|---|---|
| E0 v15 | `440665a4cfb348a0ab6aa139841c0ba8` | c0f7093 |
| E1 v1 (v19) | `8b4be50ad1a544489de8f105771c9da1` | 4384c38 |
| E1 v2 (v29) | `4a70b166567f4e35899abe3ad8d62567` | efe8a1d |

!!! note "Hash de commit"
    L'historique Git a été réécrit le 17/12/2026 (D061). Les hash cités par MLflow et par les anciens documents
    sont les anciens : leur correspondance avec les nouveaux est dans
    [`decisions/correspondance_commits.tsv`](decisions/correspondance_commits.tsv).

## Model Registry

À la fin d'un entraînement, le checkpoint retenu sur la validation est enregistré dans le Model Registry de
MLflow, sous un nom par expérience (`registry.name` dans la config). Les modèles restent **privés** (D006).

| Nom | Versions | Contenu |
|---|---|---|
| `sawti-whisper-base-e1` | 1 (E1 v1), 2 (E1 v2, référence) | full fine-tuning |
| `sawti-whisper-base-e2` | 1 | full fine-tuning + augmentation forte |
| `sawti-whisper-base-e3`, `-e3b`, `-e3c` | 1 chacun | LoRA |
| `sawti-whisper-base-e4`, `-e4b` | 1 chacun | LoRA + augmentation forte |
| `sawti-whisper-base-e4c` | 1 | **modèle « production »**, poids LoRA fusionnés, utilisé par la démo |
| `sawti-whisper-base-e5` | 1 | phase 2 depuis E3b |

La démo télécharge `sawti-whisper-base-e4c` version 1 avec `scripts/hitl/fetch_e4c.py` et vérifie qu'il redonne le
WER mesuré pendant l'entraînement : 0,512 sur le sous-ensemble de 600, comme au pas 7400 (D058).

## Reproductibilité

| Élément | Comment | Décision |
|---|---|---|
| Graine | `seed: 42` dans `configs/base.yaml` ; validation bruitée avec la graine + 1000 ; graine de l'augmentation par époque | D017, D053 |
| Versions | `requirements.txt` fige les versions relevées sur Kaggle (torch 2.11.0, transformers 4.57.6, peft 0.21.2…) | D029 |
| Code | le notebook Kaggle clone `main` ; le commit exact est noté dans MLflow | — |
| Config | une expérience = un YAML versionné ; la config complète est enregistrée dans le run | D037 |
| Données | empreintes SHA-256 des jeux d'évaluation, vérifiées à chaque session | D028 |
| Matériel | toujours un seul GPU T4 (`CUDA_VISIBLE_DEVICES=0`) ; l'entraînement refuse de démarrer si plusieurs GPU sont visibles | D037, D049 |

Limite : une seule graine par expérience, faute de temps GPU (D040). L'image Kaggle contient torchao 0.10.0, refusé
par peft 0.21.2 : le notebook le désinstalle avant les tests (D029).

## Tests

```bash
pytest -q
```

Tests rapides, sans GPU ni téléchargement, dans `tests/` ; ils tournent aussi au début de chaque notebook Kaggle,
avant l'entraînement. Dernier passage noté : 134 tests réussis le 17/12/2026 (D061).

| Fichier | Ce qui est testé |
|---|---|
| `test_basics.py` | mélange au SNR, normalisation du texte, locuteurs DODa, métriques et gain relatif |
| `test_filters.py` | filtre Arabizi : seul test_moulsot est filtré parmi les jeux de test |
| `test_hub.py` | rechargement des données depuis le Hub, sans téléchargement |
| `test_augment.py`, `test_noise_bank.py`, `test_noisy_sets.py` | augmentation du train, SNR exact et jamais de mélange sans bruit, pli de test jamais utilisé par la validation bruitée |
| `test_train.py` | quelques pas d'entraînement sur CPU avec un Whisper minuscule, et la reprise |
| `test_eval_tools.py` | empreintes des jeux, IC par bootstrap, coûts |
| `test_decoding.py`, `test_cs_leaderboard.py` | décodage amélioré (D056), code-switching (D040), WER « leaderboard » (D042) |
| `test_kaggle_watch.py` | décisions et journal de la file d'attente Kaggle, sans réseau (D049) |
| `test_hitl_confidence.py`, `test_hitl_alerts.py`, `test_hitl_ui.py` | démo HITL : confiance, calibration, ECE, base d'erreurs, alertes, fonctions de l'interface |
| `test_hitl_e2e.py` | démo HITL de bout en bout dans le même processus (API + vrai modèle E4c sur CPU), sur 3 audios de validation |

`tests/conftest.py` masque les GPU pendant les tests.

## Reprise après coupure

Une session Kaggle peut s'arrêter avant la fin. Relancer **la même commande** reprend le travail (D037) :

```mermaid
flowchart LR
    C[Coupure] --> R[Même commande relancée]
    R --> K[Dernier checkpoint<br/>du dossier de sortie]
    R --> M[Même run MLflow<br/>mlflow_run_id.txt]
    R --> T[Temps cumulé<br/>cout.json]
    K & M & T --> S[Entraînement repris]
    S --> F[termine.json :<br/>empêche une 2e mesure du test]
```

- Sur le disque : les 3 meilleurs checkpoints (WER du sous-ensemble) **et le dernier**, pour la reprise, soit au
  plus 4.
- Le dossier de sortie Kaggle (`/kaggle/working/...`) est gardé entre les sessions.
- `--stop-after N` (avec `--trial`) simule une coupure pour tester la reprise ; `--no-resume` repart de zéro.
- La file d'attente de Kaggle est gérée par `scripts/kaggle/kaggle_watch.py` : configuration figée au premier
  lancement, empreinte SHA-256 vérifiée avant chaque relance, journal des tentatives (D049).
