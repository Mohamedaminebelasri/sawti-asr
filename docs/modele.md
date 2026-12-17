# Modèle et entraînement

Code : [`sawti_asr.train`](reference/train.md). Script commun à E1-E5 : `scripts/train/train.py`.

## Whisper

Le projet utilise **Whisper-base** (`openai/whisper-base`, environ 74 M de paramètres), un modèle
encodeur-décodeur. Il est assez petit pour les GPU T4 gratuits de Kaggle ; Whisper small est prévu ensuite, sur E0
et la meilleure configuration (D003, D033).

```mermaid
flowchart LR
    AUD[Audio 16 kHz<br/>jusqu'à 30 s] --> MEL[Spectrogramme log-Mel<br/>80 bandes × 3 000 trames de 10 ms]
    MEL --> ENC[Encodeur<br/>6 blocs Transformer]
    ENC -- attention croisée --> DEC[Décodeur<br/>6 blocs Transformer]
    TOK[Jetons spéciaux :<br/>langue « ar », transcrire] --> DEC
    DEC --> TXT[Texte, jeton par jeton]
```

- **Log-Mel** : l'audio (mono, 16 kHz, D008) est découpé en trames de 10 ms et transformé en 80 bandes Mel en échelle
  logarithmique, sur une fenêtre fixe de 30 s (3 000 trames). SpecAugment agit sur cette représentation.
- **Encodeur** : il transforme le spectrogramme en une suite de vecteurs.
- **Décodeur** : il écrit le texte jeton par jeton, en regardant l'encodeur par l'attention croisée. Les étiquettes
  sont limitées à 448 jetons (limite du décodeur) ; à l'évaluation, le plafond est de 225 nouveaux jetons.
- **Langue forcée « ar »** (D007) : Whisper n'a pas de code Darija, et la détection automatique risque de basculer
  en français ou de traduire. La convention d'écriture (Darija en arabe, français en latin, D002) est apprise par le
  fine-tuning : en E0, seuls 3 extraits sur 194 du test code-switching contiennent du latin.

## Full fine-tuning

E1 (référence) et E2 entraînent **tous** les poids : 71 825 920 paramètres sur 72 593 920 (98,94 %). Les positions de
l'encodeur (1 500 × 512 = 768 000) restent gelées dans Whisper.

| Réglage | Valeur | Décision |
|---|---|---|
| Taux d'apprentissage | 1e-5 | D004 |
| Batch effectif | 16 | D004 |
| Montée du lr (warmup) | 200 pas, linéaire | D037 |
| Précision | fp16 | D004 |
| Gradient checkpointing | oui | D004 |
| Époques | 5 au plus | D023 |

## LoRA

E3, E3b, E3c, E4, E4b, E4c et E5 gèlent Whisper et n'entraînent que de petites matrices de rang faible ajoutées à
certaines couches (bibliothèque peft 0.21.2).

| Réglage | Valeur | Décision |
|---|---|---|
| Couches | q_proj, k_proj, v_proj, out_proj, fc1, fc2, dans l'encodeur ET le décodeur (auto-attention et attention croisée) | D051 |
| Rang r / alpha / dropout | 16 / 32 / 0,05 | D004, D051 |
| Paramètres entraînés | 2 162 688 sur 74 756 608 (**2,89 %**) : encodeur 884 736, décodeur 1 277 952 | D051 |
| Taux d'apprentissage | 1e-3 (E3), 5e-4 (E3b, **retenu**), 2e-4 (E3c) | D052 |

Pourquoi toutes les couches linéaires et pas seulement q et v (D035, devenu bonus) : LoRA sur l'attention seule fait
moins bien, même avec peu de données (sources citées dans D051). LoRA a été vérifié avec le gradient checkpointing :
gradients présents dans l'encodeur et le décodeur, mêmes pertes avec et sans checkpointing.

Pour la démo, les poids LoRA d'E4c sont **fusionnés** dans le modèle enregistré au Model Registry (D058).

## Règles d'arrêt

L'évaluation se fait pendant l'entraînement, tous les 200 pas, sur un **sous-ensemble fixe de 600 extraits** de
validation (D037). Un checkpoint est écrit à chaque évaluation ; les 3 meilleurs et le dernier sont gardés.

| Règle | Expériences | Détail | Décision |
|---|---|---|---|
| Patience 2 | E1 v1 | arrêt après 2 évaluations sans progrès du WER | D023 |
| **Patience 4** | E1 v2, E2, E3, E3b, E3c, E4, E4b | arrêt après 4 évaluations sans progrès du WER ; 5 époques au plus | D047 |
| **WER lissé** | E4c | moyenne des 3 dernières évaluations ; pas d'arrêt avant 3 époques ; arrêt après 1,5 époque sans progrès du WER lissé | D055 |
| Durée fixe | E5 | 2 époques depuis les poids LoRA d'E3b, sans arrêt anticipé | D055 |

Pourquoi la patience est passée de 2 à 4 (D047) : dans E1 v1, le WER des 600 extraits variait beaucoup d'une
évaluation à l'autre (0,637 → 0,713 → 0,650) alors que la perte de validation baissait sans arrêt ; l'entraînement
s'est arrêté à 1,13 époque.

Après l'arrêt, les 3 meilleurs checkpoints sont réévalués sur la validation propre **complète** (1 361) et sur la
validation bruitée (4 × 1 361). Le checkpoint retenu est le meilleur sur la validation propre complète (D025, D037).
Le test est ensuite mesuré une seule fois.

## Configs YAML

Une expérience = un fichier de `configs/experiments/`. Les fichiers sont chargés dans cet ordre, chacun complétant
le précédent :

```mermaid
flowchart LR
    B[base.yaml<br/>graine, chemins,<br/>validation, Hub, MLflow] --> D[data.yaml<br/>sources, découpage,<br/>texte, bruit]
    D --> A[augment/forte.yaml<br/>ou augment/douce.yaml]
    A --> E[experiments/eXX.yaml<br/>modèle, LoRA, train,<br/>eval, registry]
```

| Fichier | Expérience |
|---|---|
| `e0_zeroshot.yaml` | E0 : Whisper-base sans fine-tuning |
| `e1_fullft.yaml` | E1 : full fine-tuning, sans augmentation (référence) |
| `e2_fullft_aug.yaml` | E2 : full fine-tuning + augmentation forte |
| `e3_lora.yaml`, `e3b_lora_lr5e-4.yaml`, `e3c_lora_lr2e-4.yaml` | E3, E3b, E3c : LoRA, lr 1e-3, 5e-4, 2e-4 |
| `e4_lora_aug.yaml`, `e4b_lora_aug_lr2e-4.yaml` | E4, E4b : LoRA + augmentation forte |
| `e4c_lora_augdouce.yaml` | E4c : LoRA + augmentation douce, arrêt sur le WER lissé |
| `e5_phase2.yaml` | E5 : phase 2 depuis les poids LoRA d'E3b |
| `e4c_beam5.yaml`, `e4c_beam5_cap225.yaml` | évaluation d'E4c avec un décodage en faisceau (D056) |

Extrait de `configs/experiments/e4c_lora_augdouce.yaml` :

```yaml
augment_config: configs/augment/douce.yaml
lora:
  r: 16
  alpha: 32
  dropout: 0.05
  target_modules: [q_proj, k_proj, v_proj, out_proj, fc1, fc2]
train:
  learning_rate: 5.0e-4
  per_device_train_batch_size: 16
  warmup_steps: 200
  num_train_epochs: 5
  eval_steps: 200
  smoothed_stopping:
    window: 3
    min_epochs: 3
    patience_epochs: 1.5
registry:
  name: sawti-whisper-base-e4c
```

Code de lecture des YAML : [`sawti_asr.config`](reference/config.md).
