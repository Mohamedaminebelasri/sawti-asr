# Augmentation

L'augmentation transforme les extraits d'entraînement **à la volée**, pour rendre le modèle plus robuste au bruit,
au débit et au volume. Elle est appliquée **uniquement au train**, jamais à la validation ni au test (D020, D043).
Code : [`sawti_asr.augment`](reference/augment.md).

## Les 4 méthodes audio et SpecAugment

| Méthode | Effet | Outil | Source citée |
|---|---|---|---|
| Vitesse | parole plus lente ou plus rapide, sans changer la hauteur | `audiomentations.TimeStretch` | Ko et al. 2015 |
| Pitch | voix plus aiguë ou plus grave, sans changer la durée | `audiomentations.PitchShift` | « No Pitch Left Behind » 2023 |
| Gain | volume plus faible ou plus fort ; pic ramené à 1 s'il dépasse (pas d'écrêtage) | code du projet | niveaux mesurés des locuteurs (D043) |
| Bruit ESC-50 | bruit d'environnement ajouté à un SNR tiré au hasard, plis 1-4 seulement | `src/sawti_asr/augment/noise_bank.py` | Audiomentations ; Pranida et al. 2025 |
| SpecAugment | masques en fréquence et en temps sur les features log-Mel (80 × 3 000) | code du projet | Park et al. 2019 (politique LD) |

Le gain va jusqu'à −20 dB parce que les niveaux des locuteurs sont très différents : de −14,7 dBFS (F1, train) à
−40,9 dBFS (F2, validation), mesurés à l'écoute le 29/11/2026 (`docs/suivi/ECOUTE.md`, D043).

```mermaid
flowchart TB
    A[Extrait du train] --> V[Vitesse] --> P[Pitch] --> G[Gain] --> B[Bruit ESC-50<br/>plis 1-4]
    B --> F[Features log-Mel<br/>80 × 3 000]
    F --> S[SpecAugment] --> W[Whisper]
    VAL[Validation et test] -. jamais augmentés .-> F2[Features log-Mel] --> W
```

## Augmentation forte (E2, E4, E4b)

Fichier [`configs/augment/forte.yaml`](https://github.com/Mohamedaminebelasri/sawti-asr/blob/main/configs/augment/forte.yaml).
Chaque transformation est tirée indépendamment, dans l'ordre vitesse → pitch → gain → bruit.

| Étape | Probabilité | Réglage |
|---|---|---|
| Vitesse | 0,3 | × 0,9 à × 1,1 |
| Pitch | 0,3 | ± 2 demi-tons |
| Gain | 0,5 | −20 à +6 dB |
| Bruit ESC-50 | 0,5 | SNR uniforme de 0 à 20 dB |
| SpecAugment | toujours | 2 masques en fréquence (F = 27), 2 masques en temps (≤ 0,5 s, au plus 10 % de la partie parlée) |

Environ 88 % des extraits sont modifiés (1 − 0,7 × 0,7 × 0,5 × 0,5, sans compter SpecAugment).
Rejetés : SNR 5-20 et 0-30 dB, vitesse × 0,8-1,2, time warping (D020).

Court test avant E2 et E4 (D053, 300 extraits du train) : 0 erreur ; parts observées vitesse 0,297, pitch 0,277,
gain 0,503, bruit 0,490 ; validation identique aux features brutes (20/20) ; aucune perte de vitesse. Le pic
final pouvait monter jusqu'à 2,08 après la vitesse ou le pitch : il est désormais ramené à 1, sans écrêtage.

## Augmentation douce (E4c, E5)

Fichier [`configs/augment/douce.yaml`](https://github.com/Mohamedaminebelasri/sawti-asr/blob/main/configs/augment/douce.yaml)
(D055). L'augmentation forte rendait les modèles moins bons sur la parole propre (E2 et E4, voir
[Résultats](resultats.md)) ; la recette douce touche beaucoup moins d'extraits :

| Réglage | Valeur |
|---|---|
| Mode | **au plus une** transformation audio par extrait |
| Probabilité qu'un extrait soit transformé | 0,3 |
| Choix | bruit, vitesse ou gain, à parts égales (0,1 chacun) ; **pas de pitch** |
| Bruit | ESC-50 plis 1-4, SNR uniforme de 5 à 20 dB, sauf 0 dB dans 10 % des cas bruités |
| Vitesse | × 0,9 à × 1,1 |
| Gain | ± 6 dB |
| SpecAugment | réduit : 1 masque en fréquence (F = 15), 1 masque en temps (0,5 s) |

Justification citée (D055) : chez Balam et al. 2020, une faible probabilité d'augmentation limite la perte sur la
parole propre sans l'annuler (p = 0,1 à 0,2 dans leurs modèles finaux).

## Sur quelles données

| Expérience | Augmentation | Données augmentées |
|---|---|---|
| E0, E1, E3, E3b, E3c | aucune | — |
| E2, E4, E4b | forte | train seulement |
| E4c, E5 | douce | train seulement |

- La validation (propre et bruitée) et les tests ne passent jamais par l'augmentation ; leurs bruits viennent de
  jeux **figés** construits à part (voir [Données](donnees.md#la-preparation)).
- La graine de l'augmentation change à chaque époque et diffère entre processus de lecture (D053).
- Pendant les vrais runs, l'augmenteur compte ses transformations et les envoie à MLflow (`augment/extraits`,
  `augment/vitesse_ou_pitch`, `augment/vitesse_pitch_depasse_1`). Exemple : E4c, 127 425 extraits présentés en
  5 époques.
