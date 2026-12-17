# Sawti-ASR

**Reconnaissance automatique de la parole (ASR) pour la Darija marocaine et le code-switching français-arabe**,
avec un pipeline MLOps complet : données, augmentation audio, fine-tuning de Whisper (complet et LoRA), évaluation,
suivi des expériences et démo avec relecture humaine.

Projet n° 6 du module d'initiation 4A, filière IA, ENSAM Meknès. Encadrants : Pr. Hosni et Pr. Menaoui.
Code : [github.com/Mohamedaminebelasri/sawti-asr](https://github.com/Mohamedaminebelasri/sawti-asr).

## Le projet en une page

| Question | Réponse | Décision |
|---|---|---|
| Quel modèle ? | Whisper-base (74 M de paramètres), langue forcée « ar » | D003, D007, D033 |
| Quelle référence ? | E1 : full fine-tuning de Whisper-base, sans augmentation ni LoRA (version E1 v2) | D001, D047 |
| Quelle métrique ? | gain relatif de WER par rapport à E1, avec son intervalle de confiance à 95 %, sans seuil fixé à l'avance | D034 |
| Quelles données ? | DODa et MoulSot-Full (entraînement et tests), Casablanca (test externe), ESC-50 (bruits) | D006 |
| Quelle écriture ? | Darija en lettres arabes, mots français en lettres latines, pas d'Arabizi | D002, D057 |
| Comment choisir ? | sur la validation seulement ; le test n'est mesuré qu'une fois, pour le rapport | D025 |
| Où entraîner ? | Kaggle (GPU T4 gratuit) ; le PC sert à la démo et aux tests | D021, D045 |
| Où suivre ? | MLflow sur DagsHub (paramètres, métriques, prédictions, Model Registry) | D021, D050 |
| Modèle retenu | **E4c** : Whisper-base + LoRA + augmentation douce | D055 |

## Résultats clés

WER sur les jeux de test (plus bas = mieux). Le modèle « production » E4c a été choisi sur la validation (D025) ;
la référence est E1 v2. Source : `docs/rapport/NOTES_RAPPORT.md` (sections E0, E1 v2, E4c et D056) et le
[README](https://github.com/Mohamedaminebelasri/sawti-asr#r%C3%A9sultats-jeux-de-test-wer).

| Jeu de test | E0 zero-shot | E1 v2 (glouton) | E4c (glouton) | E4c (faisceau 5, 225 jetons) | Gain E4c faisceau sur E1 v2 [IC 95 %] |
|---|---|---|---|---|---|
| Propre (DODa) | 1,336 | 0,481 | 0,390 | 0,364 | +24,3 % [+22,0 ; +26,8] |
| Spontané (MoulSot) | 1,189 | 0,609 | 0,544 | 0,514 | +15,6 % [+14,0 ; +17,3] |
| Code-switching | 1,405 | 0,619 | 0,564 | 0,541 | +12,6 % [+9,5 ; +16,3] |
| Externe (Casablanca) | 1,461 | 0,741 | 0,705 | 0,655 | +11,5 % [+10,3 ; +13,1] |
| Bruité 20 / 10 / 5 / 0 dB | 1,530 / 1,668 / 1,784 / 2,190 | 0,532 / 0,616 / 0,699 / 0,794 | 0,436 / 0,497 / 0,574 / 0,680 | 0,394 / 0,455 / 0,524 / 0,624 | +25,8 / +26,1 / +25,1 / +21,4 % |

!!! note "Lire ce tableau"
    Le gain d'E4c en faisceau sur E1 v2 mélange l'effet du modèle et celui du décodage (E1 v2 est mesuré en glouton).
    Pour comparer les modèles entre eux, utiliser les colonnes en glouton : voir [Expériences et résultats](resultats.md).
    Un WER au-dessus de 1 (E0) vient surtout des boucles et des insertions du modèle non adapté.

- LoRA n'entraîne que **2,89 %** des paramètres (2 162 688 sur 74 756 608) et fait mieux que le full fine-tuning
  dès que son taux d'apprentissage est bien réglé (E3b, D052).
- Limite principale : les **mots français**. Le PIER (erreur sur les mots latins) reste autour de 0,88 à 0,89 pour
  tous les modèles, bien au-dessus du WER (voir [Limites](resultats.md#limites)).

## Schéma global

```mermaid
flowchart TB
    subgraph Sources
        DODa[DODa<br/>parole lue]
        MS[MoulSot-Full<br/>parole spontanée]
        CA[Casablanca<br/>test externe]
        ESC[ESC-50<br/>bruits]
    end
    Sources --> PREP[Préparation sur CPU<br/>découpage par locuteur et par chaîne]
    PREP --> HUB[(Dataset Hugging Face<br/>privé)]
    PREP --> MAN[Empreintes SHA-256<br/>eval/manifests]
    HUB --> TRAIN[Entraînement Kaggle T4<br/>E1 à E5, augmentation]
    TRAIN --> EVAL[Évaluation<br/>WER, CER, IC]
    EVAL --> MLF[(MLflow sur DagsHub<br/>runs et Model Registry)]
    MLF --> DEMO[Démo HITL<br/>FastAPI + Gradio + SQLite]
    DEMO --> HUMAIN((Relecteur<br/>humain))
    HUMAIN --> DB[(Base d'erreurs)]
```

## Pour aller plus loin

- [Démarrage rapide](demarrage.md) : installer, lancer un entraînement, la démo et les tests.
- [Architecture](architecture.md) : comment GitHub, Kaggle, Hugging Face, MLflow et la démo s'articulent.
- [Journal des décisions](decisions/DECISIONS_INDEX.md) : chaque choix du projet, avec ses raisons et ses mesures.

!!! info "Licences et confidentialité"
    Aucun audio ni aucune transcription des jeux de données n'est publié, ni dans le dépôt ni dans cette
    documentation : la licence de MoulSot-Full n'est pas déclarée et celle de Casablanca (CC BY-NC-ND) interdit
    la republication. Le dataset Hugging Face et le modèle restent privés (D006, D028).
