# Données

Aucun audio ni aucune transcription n'est publié : le dépôt ne contient que du code, des réglages et des empreintes
SHA-256 des jeux d'évaluation.

## Sources et licences

| Source | Contenu | Usage | Licence |
|---|---|---|---|
| [DODa](https://huggingface.co/datasets/atlasia/DODa-audio-dataset) | parole lue, environ 9 h 46, 7 locuteurs | entraînement + test propre | MIT |
| [MoulSot-Full](https://huggingface.co/datasets/atlasia/MoulSot-Full) | parole spontanée (YouTube), environ 20 h utilisées, transcriptions automatiques | entraînement + tests spontané et code-switching | aucune déclarée |
| Casablanca, partie Maroc (UBC-NLP) | parole transcrite par des humains | test externe seulement | CC BY-NC-ND 4.0 |
| [ESC-50](https://github.com/karolpiczak/ESC-50) | bruits d'environnement | bruit pour l'augmentation et les jeux bruités | CC BY-NC 3.0 |

Comme la licence de MoulSot-Full n'est pas déclarée et que celle de Casablanca interdit la republication, le dataset
préparé et les modèles restent privés.

Convention d'écriture : la Darija en lettres arabes, les mots français en lettres latines, sans Arabizi. Le texte est
normalisé de la même façon pour les références et les prédictions (diacritiques et ponctuation retirés, variantes de
l'alef unifiées, latin en minuscules).

## Découpage train / validation / test

Le découpage empêche qu'une même voix ou une même chaîne se retrouve à la fois à l'entraînement et au test :

- **DODa** est découpé par locuteur : 4 locuteurs pour l'entraînement, 1 pour la validation, 2 pour le test ;
- **MoulSot** est découpé par chaîne YouTube : les chaînes du test officiel sont exclues de l'entraînement, et une
  partie des autres chaînes forme la validation ;
- **Casablanca** ne sert qu'au test externe.

| Jeu | Extraits |
|---|---|
| Entraînement | 25 485 (27,07 h) |
| Validation | 1 361 |
| Test propre (DODa) | 2 000 |
| Test spontané (MoulSot) | 1 953 |
| Test code-switching (extraits MoulSot avec de l'arabe et du latin) | 194 |
| Test externe (Casablanca) | 2 090 |

Tous les choix (meilleur checkpoint, meilleur modèle, réglages) se font sur la validation ; chaque jeu de test n'est
mesuré qu'une fois par modèle. Les empreintes SHA-256 des jeux d'évaluation sont vérifiées à chaque chargement des
données, pour qu'un jeu de test ne change jamais sans qu'on le sache.

## Jeux bruités

Pour mesurer la robustesse, le test propre est mélangé à des bruits ESC-50 à quatre niveaux de rapport signal sur bruit
(SNR) : 20, 10, 5 et 0 dB (4 × 2 000 extraits). La validation est bruitée de la même façon pour choisir le modèle sans
toucher au test. Les bruits du test (pli 5 d'ESC-50) ne sont jamais utilisés à l'entraînement ni à la validation
(plis 1 à 4).

## Augmentation

L'augmentation transforme les extraits d'**entraînement** à la volée ; la validation et les tests ne sont jamais
augmentés. Deux recettes existent :

| | Augmentation forte | Augmentation douce |
|---|---|---|
| Transformations | vitesse, hauteur (pitch), volume (gain), bruit ESC-50, chacune tirée indépendamment | au plus une transformation par extrait : bruit, vitesse ou gain |
| Part des extraits modifiés | environ 88 % | 30 % |
| Bruit | SNR de 0 à 20 dB | SNR de 5 à 20 dB (0 dB dans 10 % des cas bruités) |
| SpecAugment (masques sur le spectrogramme) | 2 masques en fréquence, 2 en temps | 1 masque en fréquence, 1 en temps |
| Fichier | `configs/augment/forte.yaml` | `configs/augment/douce.yaml` |
| Expériences | E2, E4 | E4c |

La recette forte rend le modèle plus robuste au fort bruit mais moins bon sur la parole propre ; avec la recette douce,
E4c est le meilleur modèle à la fois sur la parole propre et en bruit (voir [Modèle et résultats](modele.md)).
