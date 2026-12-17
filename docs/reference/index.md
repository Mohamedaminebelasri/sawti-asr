# Référence du code

Ces pages sont générées automatiquement à partir des docstrings du paquet `sawti_asr` (dossier `src/`) et de la démo
(`demo/`), par [mkdocstrings](https://mkdocstrings.github.io/) en **analyse statique** : le code est lu, jamais
importé, donc la construction de la documentation n'a besoin ni de torch ni de transformers.

| Sous-paquet | Rôle |
|---|---|
| [`sawti_asr.data`](data.md) | préparation des sources, normalisation du texte (D009), Hub privé, sous-ensemble de validation (D037) |
| [`sawti_asr.augment`](augment.md) | augmentation du train (D020, D043, D055), bruits ESC-50, jeux bruités figés (D015, D016, D017) |
| [`sawti_asr.train`](train.md) | entraînement commun à E1-E5 : modèle, LoRA, arrêt, checkpoints (D023, D037, D047, D055) |
| [`sawti_asr.evaluate`](evaluate.md) | WER, CER, IC par bootstrap (D028), décodage (D056), code-switching (D040), leaderboard (D042), empreintes |
| [`sawti_asr.tracking`](tracking.md) | MLflow sur DagsHub |
| [`sawti_asr.hitl`](hitl.md) | démo Human-in-the-Loop (D058) |
| [`sawti_asr.config`](config.md) | chargement des YAML de `configs/` |
| [`demo`](demo.md) | API FastAPI et aide de l'interface Gradio |

Le sous-paquet `sawti_asr.models` est réservé et vide : les modèles sont construits dans `sawti_asr.train.model`.
Les scripts (`scripts/`) ne sont pas un paquet : ils sont décrits dans [Démarrage rapide](../demarrage.md).
