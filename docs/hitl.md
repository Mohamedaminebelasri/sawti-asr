# Démo HITL

Démo « Human-in-the-Loop » (D041, D058) : le modèle transcrit, signale les mots et les phrases dont il doute, un
humain corrige, et chaque correction est enregistrée dans une base d'erreurs. Code :
[`sawti_asr.hitl`](reference/hitl.md) et [`demo`](reference/demo.md). Réglages :
[`configs/hitl.yaml`](https://github.com/Mohamedaminebelasri/sawti-asr/blob/main/configs/hitl.yaml).

```mermaid
flowchart LR
    U[Utilisateur] -- audio --> UI[Interface Gradio<br/>port 7860]
    UI -- POST /transcribe --> API[API FastAPI<br/>port 8000]
    API --> M[E4c glouton sur CPU<br/>probabilité de chaque jeton]
    M --> C[Confiance calibrée<br/>mots, phrase, couleurs]
    C --> AL[Alertes<br/>boucle, longueur, latin]
    AL --> UI
    U -- correction --> UI
    UI -- POST /validate --> API
    API --> DB[(SQLite<br/>demo_data/hitl.sqlite)]
    UI -- GET /history --> API
```

L'interface n'accède jamais à la base : elle passe toujours par l'API.

## Modèle

- E4c, Model Registry `sawti-whisper-base-e4c` version 1, poids LoRA fusionnés (277 Mo), téléchargé dans
  `models/e4c-v1/` (hors Git) par `scripts/hitl/fetch_e4c.py`.
- Décodage **glouton** seulement (pas le faisceau de D056), CPU, fp32, langue « ar », plafond de 225 jetons.
- Contrôle : WER glouton sur CPU 0,512 sur le sous-ensemble de 600 extraits de validation, égal au WER d'E4c au pas
  7400 pendant l'entraînement.

## Confiance

| Niveau | Calcul |
|---|---|
| Jeton | probabilité calibrée du jeton choisi : softmax des logits divisés par la température T |
| Mot | **minimum** des confiances de ses jetons |
| Phrase (score) | **minimum** des confiances de ses mots |

## Calibration

La température T minimise la NLL des jetons de référence (passage forcé) sur le sous-ensemble fixe de 600 extraits
de validation, jamais sur le test (D025). Résultat : **T = 0,982** (`scripts/hitl/calibrate_hitl.py`, run MLflow
« HITL-calibration » `d5c416498e5045099016f03812b6fdf8`).

| Mesure (600 extraits de validation) | Avant (T = 1) | Après (T = 0,982) |
|---|---|---|
| NLL des jetons de référence (17 312 jetons) | 0,7224 | 0,7219 |
| ECE de la confiance par mot (6 271 mots, 15 cases) | 0,132 | 0,140 |
| Confiance moyenne par mot | 0,674 | 0,682 |
| Précision des mots | 0,542 | 0,542 |

!!! warning "Limite"
    T est presque égale à 1 : au niveau des jetons, E4c est déjà bien calibré. La confiance **par mot** reste trop
    haute (0,68 contre 0,54 de mots justes) et la température ne la corrige pas (ECE 0,132 → 0,140). L'écart vient du
    passage jeton → mot et des sorties gloutonnes, pas de l'échelle des logits. T est gardée, comme prévu par la
    règle fixée avant la mesure.

## Couleurs

Seuils fixés avant la mesure et non réglés ensuite. La légende de l'interface lit la précision par couleur dans
[`eval/hitl/calibration_couleurs.csv`](https://github.com/Mohamedaminebelasri/sawti-asr/blob/main/eval/hitl/calibration_couleurs.csv),
par la route `GET /health`.

| Couleur | Seuil | Mots (validation) | Mots justes | Confiance moyenne |
|---|---|---|---|---|
| Vert | ≥ 0,80 | 2 674 | 82,9 % | 0,937 |
| Orange | 0,50 à 0,80 | 1 828 | 46,6 % | 0,645 |
| Rouge | < 0,50 | 1 769 | 18,5 % | 0,334 |

Les couleurs trient bien les mots, même si la confiance est trop haute dans chaque couleur.

## Alertes

Une phrase est **« à revoir »** si son score est sous 0,50 **ou** s'il y a au moins une alerte.

| Alerte | Règle | Réglage (`configs/hitl.yaml`) |
|---|---|---|
| Boucle | même groupe de 1 à 4 mots répété au moins 4 fois de suite, ou plafond de jetons atteint sans fin | `loop_min_repeats: 4`, `loop_max_ngram: 4` |
| Longueur anormale | texte vide, plus de 5 mots/s, ou moins de 0,3 mot/s pour un audio de plus de 2 s (médiane de la validation : 1,86 mot/s) | `max_words_per_second: 5.0`, `min_words_per_second: 0.3` |
| Latin | au moins un mot en lettres latines (faiblesse connue sur le français, D057) | `latin: true` |

Sur les 600 extraits de validation : 414 phrases « à revoir » (69 %) ; alertes boucle 3, longueur 0, latin 72.

## Base d'erreurs

Chaque clic sur « Valider » ajoute une ligne dans `demo_data/hitl.sqlite` (hors Git ; volume partagé dans Docker),
table `corrections` :

| Colonne | Contenu |
|---|---|
| `id`, `date` | numéro et date de la correction |
| `model_version` | version du modèle (`sawti-whisper-base-e4c v1`) |
| `audio_sha256` | empreinte du signal (PCM 16 bits, 16 kHz), jamais l'audio lui-même |
| `model_text`, `score`, `alerts` | texte du modèle, score de la phrase, alertes |
| `corrected_text` | texte corrigé par l'humain |
| `wer` | WER du texte du modèle face au texte corrigé (vide si la correction est vide) |

Les sauvegardes de la base vont dans `demo_data/backup/` (hors Git).

## API

API FastAPI (`demo/api/app.py`). La documentation interactive (Swagger UI, servi en local) est sur
`http://127.0.0.1:8000/docs`.

| Méthode | Route | Groupe | Rôle |
|---|---|---|---|
| `POST` | `/transcribe` | Transcription | reçoit un fichier audio (wav, flac, ogg ou mp3, 30 s au plus) ; renvoie le texte, chaque mot avec sa confiance et sa couleur, le score, les alertes, la décision « à revoir », l'empreinte de l'audio et le temps de calcul ; erreur 400 si l'audio est illisible, trop court (< 0,1 s) ou trop long |
| `POST` | `/validate` | Relecture humaine | enregistre une correction dans la base et renvoie la ligne créée, avec le WER |
| `GET` | `/history?limit=20` | Relecture humaine | les dernières corrections, de la plus récente à la plus ancienne (1 à 200 lignes), en lecture seule |
| `GET` | `/health` | Santé | modèle chargé, température, décodage, nombre de corrections, seuils et précision par couleur |
| `GET` | `/docs` | — | Swagger UI, hors du schéma |

## Interface

Interface Gradio (`demo/ui/app.py`) en thème sombre, l'arabe écrit de droite à gauche (police IBM Plex Sans Arabic) :

- à gauche : l'audio, trois exemples (« Propre », « Bruité 10 dB », « Code-switching », lus dans `demo_data/e2e`,
  hors Git ; un exemple absent cache son bouton) et le bouton Transcrire ;
- à droite : la légende des couleurs, le résultat (mots en pastilles colorées, confiance au survol, jauge du score,
  badge « Accepté » ou « À revoir », alertes), la correction et le bouton Valider ;
- un indicateur d'étapes ① Audio → ② Résultat → ③ Correction ; après Valider, « ✓ Enregistré · WER … » et les mots
  changés par l'humain mis en évidence (`demo/ui/ui_helpers.py`) ;
- un onglet « Historique » avec les 20 dernières corrections.

Tout est servi en local, sans CDN : Swagger UI et les polices (Inter, IBM Plex Sans Arabic) sont dans `demo/static/`
avec leurs licences.

## Docker

`docker-compose.yml` lance deux conteneurs (images Python 3.11) :

| Service | Port | Volumes |
|---|---|---|
| `api` | 8000 | `./models` en lecture seule (modèle hors de l'image) ; `./demo_data` (base partagée) |
| `ui` | 7860 | `./demo_data` en lecture seule (exemples) ; appelle l'API sur `http://api:8000` |

L'interface attend que l'API soit en bonne santé (`/health`) avant de démarrer. La mémoire de WSL est limitée à
4 Go. Le même code tourne sans Docker (uvicorn + python), avec le même modèle, la même config et la même base : voir
[Démarrage rapide](demarrage.md#lancer-la-demo-hitl).

Mesures (16/12/2026, PC Ryzen 5 5600H, CPU) sur 3 audios de validation, avec l'adresse 127.0.0.1 :

| Mode | Temps de réponse par audio | RAM au pic |
|---|---|---|
| Sans Docker | 1,49 à 2,13 s | non mesurée cette fois |
| Docker, CDN bloqués dans les conteneurs | 1,41 à 2,18 s | API 463 Mo, Gradio 130 Mo |

Images : API 1,7 Go, Gradio 672 Mo. Le test de bout en bout (`scripts/hitl/hitl_e2e.py local` ou `docker`)
vérifie l'API, la base et l'interface sur une base temporaire.

## Limites

- Confiance par mot trop haute (ECE 0,14).
- 69 % des phrases de validation sont « à revoir » (WER d'environ 0,5, et toutes les phrases avec du latin).
- Le faisceau, meilleur sur la validation (D056), n'est pas dans la démo.
- Une seule langue forcée, « ar ».
