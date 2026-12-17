# Modèle et résultats

## Whisper-base

Le projet adapte **Whisper-base** (`openai/whisper-base`, environ 74 M de paramètres), un modèle
encodeur-décodeur : l'audio (mono, 16 kHz, 30 s au plus) est converti en spectrogramme log-Mel, l'encodeur en extrait
une représentation, et le décodeur écrit le texte jeton par jeton. Whisper n'ayant pas de code de langue pour la
Darija, la langue est forcée à l'arabe (« ar ») ; l'écriture du français en lettres latines est apprise par le
fine-tuning.

## Fine-tuning complet contre LoRA

| | Fine-tuning complet | LoRA |
|---|---|---|
| Principe | tous les poids sont entraînés | Whisper est gelé ; seules de petites matrices de rang faible ajoutées aux couches d'attention et MLP sont entraînées |
| Paramètres entraînés | 71,8 M (98,9 %) | 2,16 M (2,89 %) |
| Taux d'apprentissage | 1e-5 | 5e-4 (meilleur de trois valeurs testées sur la validation) |
| Mémoire GPU au pic | 3,09 Go | 2,46 Go |

Réglages communs : batch de 16, précision fp16, 5 époques au plus, évaluation régulière sur la validation et arrêt
anticipé quand le WER ne progresse plus. Chaque expérience est décrite par un fichier YAML de `configs/experiments/`.

## Les expériences

| Expérience | Description |
|---|---|
| E0 | Whisper-base sans fine-tuning (zero-shot) |
| E1 | fine-tuning complet, sans augmentation : **référence** |
| E2 | fine-tuning complet + augmentation forte |
| E3 | LoRA sans augmentation (le taux d'apprentissage 5e-4 est retenu) |
| E4 | LoRA + augmentation forte |
| E4c | LoRA + augmentation douce : **modèle final** |

Le modèle final est choisi sur la validation : meilleur WER sur la validation bruitée, avec au plus 1 point de perte
sur la validation propre. E4c obtient le meilleur WER sur les deux (0,504 en propre, 0,690 en moyenne sur les quatre niveaux de bruit).

## Résultats

WER sur les jeux de test, en décodage glouton :

| Modèle | Propre | Spontané | Code-switching | Externe | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|---|---|---|
| E0 | 1,336 | 1,189 | 1,405 | 1,461 | 1,530 | 1,668 | 1,784 | 2,190 |
| E1 | 0,481 | 0,609 | 0,619 | 0,741 | 0,532 | 0,616 | 0,699 | 0,794 |
| E2 | 0,511 | 0,661 | 0,710 | 0,767 | 0,531 | 0,598 | 0,657 | 0,735 |
| E3 (lr 5e-4) | 0,420 | 0,564 | 0,597 | 0,716 | 0,479 | 0,555 | 0,635 | 0,792 |
| E4 | 0,497 | 0,667 | 0,660 | 0,775 | 0,517 | 0,577 | 0,632 | 0,749 |
| **E4c** | **0,390** | **0,544** | **0,564** | **0,705** | **0,436** | **0,497** | **0,574** | **0,680** |

Gain relatif de WER d'E4c sur E1 [IC 95 %], par bootstrap apparié sur les mêmes extraits :

| Jeu | Gain |
|---|---|
| Propre | |
| Spontané | |
| Code-switching | +8,8 % [+5,6 ; +12,8] |
| Externe | +4,8 % (IC non disponible) |
| Bruité 20 dB | +18,0 % [+12,3 ; +22,2] |
| Bruité 10 dB | +19,3 % [+17,2 ; +21,4] |
| Bruité 5 dB | +18,0 % [+14,5 ; +21,5] |
| Bruité 0 dB | +14,4 % [+11,2 ; +18,3] |

Les cases vides correspondent à des gains qui n'ont pas été mesurés avec leur intervalle de confiance.

À retenir :

- le fine-tuning réduit fortement le WER : E1 gagne de 49 % à 65 % sur E0 selon le jeu ;
- avec un taux d'apprentissage bien réglé, LoRA (2,89 % des paramètres) fait mieux que le fine-tuning complet sur la
  plupart des jeux ;
- l'augmentation forte aide en fort bruit mais dégrade la parole propre ; avec l'augmentation douce, E4c est le
  meilleur modèle à la fois sur la parole propre et en bruit.

## Limites

- **Le français** : les mots français sont bien plus souvent faux que le reste. Sur le test code-switching, l'erreur
  sur les mots en lettres latines (PIER) vaut 0,892 pour E1 et 0,885 pour E4c, contre un WER de 0,619 et 0,564. La
  convention (Darija en lettres arabes, français en lettres latines) est gardée, et cette faiblesse est une limite du
  projet.
- **Le français écrit en lettres arabes** : le test externe Casablanca écrit les mots français en lettres arabes,
  alors que le modèle les écrit en lettres latines ; il y est donc pénalisé. Ce décalage est gardé comme limite, et le
  CER y est plus parlant que le WER.
- Les références de MoulSot sont des transcriptions automatiques, et le test code-switching est petit (194 extraits).
- Une seule graine par expérience, faute de temps GPU.
- E4c a une règle d'arrêt différente de celle d'E3 : l'écart entre les deux mélange l'effet de l'augmentation douce et
  celui de l'arrêt.
