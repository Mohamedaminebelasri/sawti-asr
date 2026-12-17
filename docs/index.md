# Sawti-ASR

Sawti-ASR est un pipeline de reconnaissance automatique de la parole (ASR) pour la **Darija marocaine** et le
**code-switching français-arabe**. Il adapte le modèle Whisper-base à la Darija par fine-tuning complet et par LoRA,
ajoute une augmentation audio pour la robustesse au bruit, mesure les résultats avec des intervalles de confiance, suit
toutes les expériences dans MLflow, et propose une démo où un humain relit et corrige les transcriptions.

Réalisé par Mohamed Amine Belasri et Yahya Amajane.
Encadrants : Pr. Hosni et Pr. Menaoui (module d'initiation 4A, filière IA, ENSAM Meknès).
Code source : [github.com/Mohamedaminebelasri/sawti-asr](https://github.com/Mohamedaminebelasri/sawti-asr).

## Résultats clés

WER (taux d'erreur sur les mots, plus bas = mieux) sur les jeux de test. **E1** est la référence : fine-tuning complet
de Whisper-base, sans augmentation. **E4c** est le modèle final : Whisper-base + LoRA + augmentation douce, choisi sur
la validation, en décodage glouton. Le gain est relatif à E1, avec son intervalle de confiance à 95 %.

| Jeu de test | E0 zero-shot | E1 | E4c | Gain d'E4c sur E1 [IC 95 %] |
|---|---|---|---|---|
| Propre (DODa) | 1,336 | 0,481 | 0,390 | |
| Spontané (MoulSot) | 1,189 | 0,609 | 0,544 | |
| Code-switching | 1,405 | 0,619 | 0,564 | +8,8 % [+5,6 ; +12,8] |
| Externe (Casablanca) | 1,461 | 0,741 | 0,705 | +4,8 % (IC non disponible) |
| Bruité 20 dB | 1,530 | 0,532 | 0,436 | +18,0 % [+12,3 ; +22,2] |
| Bruité 10 dB | 1,668 | 0,616 | 0,497 | +19,3 % [+17,2 ; +21,4] |
| Bruité 5 dB | 1,784 | 0,699 | 0,574 | +18,0 % [+14,5 ; +21,5] |
| Bruité 0 dB | 2,190 | 0,794 | 0,680 | +14,4 % [+11,2 ; +18,3] |

Les cases vides correspondent à des gains qui n'ont pas été mesurés avec leur intervalle de confiance. Un WER
supérieur à 1 (E0) vient des répétitions et des insertions du modèle non adapté. Détails :
[Modèle et résultats](modele.md).

## La chaîne complète

```mermaid
flowchart TB
    subgraph Sources
        DODa[DODa<br/>parole lue]
        MS[MoulSot-Full<br/>parole spontanée]
        CA[Casablanca<br/>test externe]
        ESC[ESC-50<br/>bruits]
    end
    Sources --> PREP[Préparation<br/>découpage par locuteur et par chaîne]
    PREP --> HUB[(Dataset Hugging Face<br/>privé)]
    HUB --> TRAIN[Entraînement sur Kaggle<br/>GPU T4, augmentation]
    TRAIN --> EVAL[Évaluation<br/>WER, CER, intervalles de confiance]
    EVAL --> MLF[(MLflow sur DagsHub<br/>expériences et Model Registry)]
    MLF --> DEMO[Démo HITL<br/>FastAPI + Gradio + SQLite]
    DEMO --> HUMAIN((Relecture<br/>humaine))
```

## Pour commencer

- [Démarrage rapide](demarrage.md) : installer, tester, lancer la démo et une expérience.
- [Données](donnees.md) : sources, découpage et augmentation.
- [Démo HITL](hitl.md) : transcrire et corriger avec un score de confiance.

!!! info "Licences"
    Aucun audio ni aucune transcription des jeux de données n'est publié, ni dans le dépôt ni dans cette
    documentation. Le dataset préparé et les modèles restent privés.
