# Référence du code

Ces pages sont générées automatiquement à partir des docstrings du paquet `sawti_asr` (dossier `src/`) et de la démo
(`demo/`), par [mkdocstrings](https://mkdocstrings.github.io/) en **analyse statique** : le code est lu, jamais
importé, donc la construction de la documentation n'a besoin ni de torch ni de transformers.

| Sous-paquet | Rôle |
|---|---|
| [`sawti_asr.data`](data.md) | préparation des sources, normalisation du texte, Hub privé, sous-ensemble de validation |
| [`sawti_asr.augment`](augment.md) | augmentation du train, bruits ESC-50, jeux bruités |
| [`sawti_asr.train`](train.md) | entraînement : modèle, LoRA, arrêt anticipé, checkpoints |
| [`sawti_asr.evaluate`](evaluate.md) | WER, CER, intervalles de confiance, code-switching, empreintes des jeux |
| [`sawti_asr.tracking`](tracking.md) | suivi MLflow sur DagsHub |
| [`sawti_asr.hitl`](hitl.md) | démo Human-in-the-Loop : transcription, confiance, alertes, base d'erreurs |
| [`sawti_asr.config`](config.md) | chargement des YAML de `configs/` |
| [`demo`](demo.md) | API FastAPI et fonctions d'aide de l'interface Gradio |

Le sous-paquet `sawti_asr.models` est réservé et vide : les modèles sont construits dans `sawti_asr.train.model`.
