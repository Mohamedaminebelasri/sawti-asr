# Expériences et résultats

Tous les chiffres viennent de `docs/rapport/NOTES_RAPPORT.md` (section 5), eux-mêmes lus dans les runs MLflow.
Conventions (D009, D028) :

- WER et CER sont calculés après la normalisation du projet ;
- IC = intervalle de confiance à 95 % par bootstrap sur les extraits (1 000 tirages, graine fixe) ;
- gain relatif = (WER de la référence − WER du modèle) / WER de la référence, avec un IC par bootstrap apparié ;
- un gain positif veut dire que le modèle fait mieux que la référence.

## Le plan d'expériences

| Exp. | Description | Run Kaggle | Statut |
|---|---|---|---|
| E0 | Whisper-base sans fine-tuning (zero-shot) | sawti-run v15 | fait |
| E1 v1 | full fine-tuning, patience 2 | sawti-run v19 | fait, remplacé par E1 v2 (D047) |
| **E1 v2** | full fine-tuning, patience 4 : **référence** | sawti-run v29 | fait |
| E2 | full fine-tuning + augmentation forte | sawti-run-e2 v2 | fait |
| E3 | LoRA, lr 1e-3 | sawti-run-e3 v1 | fait |
| E3b, E3c | LoRA, lr 5e-4 et 2e-4 | sawti-run-e3b, -e3c v1 | faits ; **lr 5e-4 retenu** |
| E4 | LoRA lr 5e-4 + augmentation forte | sawti-run-e4 v1 | fait |
| E4b | LoRA lr 2e-4 + augmentation forte | sawti-run-e4b v5 | fait ; E4 retenu |
| **E4c** | LoRA lr 5e-4 + augmentation douce, arrêt sur le WER lissé | sawti-run-e4c v2 | fait ; **modèle « production »** |
| E5 | phase 2 : poids LoRA d'E3b, 2 époques d'augmentation douce, lr 1e-4 | sawti-run-e5 v3 | fait |
| E4c faisceau | E4c évalué en faisceau 5, plafond 225 jetons, sans entraînement | sawti-eval-beam5-cap225 | fait ; retenu (D056) |

## Les décisions à chaque étape

```mermaid
flowchart TB
    E0[E0 zero-shot<br/>WER propre 1,336] --> E1v1[E1 v1 full FT<br/>arrêt trop tôt, 1,13 époque]
    E1v1 -- D047 : patience 4 --> E1v2[E1 v2 = référence<br/>propre 0,481]
    E1v2 --> E3[E3 LoRA lr 1e-3<br/>moins bon qu'E1 v2]
    E3 -- D052 : revoir le lr --> E3bc[E3b lr 5e-4, E3c lr 2e-4<br/>E3b retenu sur la validation]
    E3bc --> E4[E4 LoRA + aug. forte<br/>E4b lr 2e-4 : E4 retenu]
    E1v2 --> E2[E2 full FT + aug. forte<br/>meilleur en fort bruit seulement]
    E4 -- D055 : aug. douce,<br/>arrêt lissé --> E4c[E4c<br/>modèle production]
    E3bc -- D055 : phase 2 --> E5[E5]
    E4c -- D056 : décodage --> BEAM[E4c en faisceau 5<br/>plafond 225 jetons]
```

| Étape | Constat (sur la validation, sauf mention) | Décision |
|---|---|---|
| E0 | WER au-dessus de 1 partout ; 32 boucles sur 2 000 au test propre | point de départ ; la référence imposée est le full fine-tuning E1 (D001) |
| E1 v1 | arrêt à 1,13 époque : le WER des 600 extraits oscille alors que la perte baisse | patience 4 ; E1 v2 devient la référence (D047) |
| E3 | lr 1e-3 instable, arrêt à 1,76 époque ; validation propre 0,632 contre 0,567 pour E1 v2 | tester lr 5e-4 et 2e-4, même règle d'arrêt (D052) |
| E3b / E3c | validation propre 0,524 (E3b) contre 0,555 (E3c) | lr 5e-4 retenu pour E4 (D052) |
| E2 / E4 | l'augmentation forte aide en fort bruit mais dégrade la parole propre ; E4 arrêté à 1,76 époque | E4b avec lr 2e-4 (D054) |
| E4b | validation propre 0,709 contre 0,640 pour E4 ; sous-entraîné (1,13 époque) | E4 retenu ; augmentation douce et arrêt lissé (D055) |
| E4c / E5 | E4c : validation propre 0,504, bruitée 0,690 (meilleur des deux) | **E4c = modèle « production »** (D025, D055) |
| Faisceau, 1er essai | plafond de 5 jetons/s + 10 : propre 0,529 > 0,504 en glouton | non retenu, test non mesuré (D056) |
| Faisceau, 2e essai | plafond de 225 jetons : propre 0,470, bruitée 0,609 | retenu ; test mesuré une fois (D056) |

## Choix du modèle « production » (sur la validation)

Règle D025 : meilleur WER moyen sur la validation bruitée, avec au plus 1 point de perte sur la validation propre.
Le test n'a servi à aucun choix.

| Expérience | Validation propre | Validation bruitée (moyenne) |
|---|---|---|
| E1 v2 | 0,567 | 0,766 |
| E2 | 0,598 | 0,762 |
| E3 | 0,632 | 0,825 |
| E3b | 0,524 | 0,734 |
| E3c | 0,555 | 0,751 |
| E4 | 0,640 | 0,826 |
| E4b | 0,709 | 0,828 |
| E5 | 0,518 | 0,698 |
| **E4c** | **0,504** | **0,690** |

## WER sur les tests (décodage glouton)

Chaque modèle n'a été mesuré qu'une fois sur le test, après son choix.

| Modèle | Propre | Spontané | CS | Externe | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|---|---|---|
| E0 | 1,336 | 1,189 | 1,405 | 1,461 | 1,530 | 1,668 | 1,784 | 2,190 |
| E1 v1 | 0,542 | 0,645 | 0,698 | 0,776 | 0,603 | 0,672 | 0,745 | 0,875 |
| **E1 v2** | 0,481 | 0,609 | 0,619 | 0,741 | 0,532 | 0,616 | 0,699 | 0,794 |
| E2 | 0,511 | 0,661 | 0,710 | 0,767 | 0,531 | 0,598 | 0,657 | 0,735 |
| E3 | 0,517 | 0,646 | 0,660 | 0,771 | 0,569 | 0,644 | 0,714 | 0,799 |
| E3b | 0,420 | 0,564 | 0,597 | 0,716 | 0,479 | 0,555 | 0,635 | 0,792 |
| E3c | 0,458 | 0,598 | 0,620 | 0,743 | 0,505 | 0,585 | 0,678 | 0,771 |
| E4 | 0,497 | 0,667 | 0,660 | 0,775 | 0,517 | 0,577 | 0,632 | 0,749 |
| E4b | 0,588 | 0,695 | 0,712 | 0,804 | 0,617 | 0,667 | 0,735 | 0,788 |
| **E4c** | **0,390** | **0,544** | **0,564** | 0,705 | **0,436** | **0,497** | **0,574** | **0,680** |
| E5 | 0,416 | 0,556 | 0,584 | **0,701** | 0,442 | 0,542 | 0,598 | 0,711 |

Taille des jeux : propre 2 000, spontané 1 953, CS 194, externe 2 090, bruités 2 000 chacun. Les IC de chaque
WER et les CER sont dans `NOTES_RAPPORT.md` et dans les runs MLflow.

## Gains face à la référence E1 v2

Gain relatif de WER sur E1 v2 [IC 95 %], bootstrap apparié sur les mêmes extraits.

| Jeu | E2 | E3 | E3b | E3c | E4 | E4c faisceau-225 |
|---|---|---|---|---|---|---|
| Propre | −6,3 % [−9,0 ; −3,6] | −7,5 % [−10,4 ; −4,4] | +12,6 % [+10,2 ; +15,1] | +4,7 % [+2,1 ; +7,0] | −3,4 % [−6,2 ; −0,7] | +24,3 % [+22,0 ; +26,8] |
| Spontané | −8,6 % [−11,8 ; −5,8] | −6,0 % [−8,5 ; −3,8] | +7,4 % [+5,2 ; +9,5] | +1,9 % [−0,9 ; +4,4] | −9,4 % [−13,3 ; −5,7] | +15,6 % [+14,0 ; +17,3] |
| CS | −14,6 % [−33,4 ; −3,5] | −6,6 % [−10,3 ; −1,6] | +3,6 % [−4,7 ; +9,8] | −0,2 % [−7,9 ; +5,6] | −6,7 % [−15,1 ; −0,0] | +12,6 % [+9,5 ; +16,3] |
| Externe | −3,5 % [−5,5 ; −1,5] | −4,1 % [−5,9 ; −2,0] | +3,4 % [+1,7 ; +5,1] | −0,3 % [−2,5 ; +2,0] | −4,7 % [−8,2 ; −2,0] | +11,5 % [+10,3 ; +13,1] |
| 20 dB | +0,1 % [−2,1 ; +2,3] | −7,1 % [−9,6 ; −4,2] | +9,9 % [+4,1 ; +14,1] | +5,0 % [+2,8 ; +7,2] | +2,9 % [+0,6 ; +5,1] | +25,8 % [+23,7 ; +28,0] |
| 10 dB | +2,9 % [+0,9 ; +4,8] | −4,6 % [−6,9 ; −2,3] | +10,0 % [+7,8 ; +12,0] | +5,0 % [+3,2 ; +6,8] | +6,3 % [+4,3 ; +8,6] | +26,1 % [+24,0 ; +28,3] |
| 5 dB | +6,1 % [+3,0 ; +9,6] | −2,0 % [−6,3 ; +2,2] | +9,1 % [+5,9 ; +12,7] | +3,1 % [−1,8 ; +7,5] | +9,7 % [+6,9 ; +13,2] | +25,1 % [+22,3 ; +28,2] |
| 0 dB | +7,5 % [+3,5 ; +12,6] | −0,6 % [−5,4 ; +4,9] | +0,3 % [−6,0 ; +6,2] | +2,9 % [−2,2 ; +7,9] | +5,7 % [−1,8 ; +12,0] | +21,4 % [+18,1 ; +25,6] |

Gains sur E1 v2 rapportés seulement en fourchette dans les notes (pas de détail par jeu) :

- **E4c glouton** : de +4,8 % (externe) à +19,3 % (10 dB) ;
- **E5** : de +5,3 % (externe) à +16,9 % (20 dB), non significatif sur le CS ;
- **E4b** : de −22,3 % (propre) à +0,8 % (0 dB).

!!! warning "Ce que ces gains ne disent pas"
    - Le gain d'E4c en faisceau mélange l'effet du modèle et celui du décodage : E1 v2 est mesuré en glouton. À
      décodage égal (glouton), le gain d'E4c sur E1 v2 va de +4,8 % à +19,3 %.
    - L'écart E4c / E3b mélange l'augmentation douce et la nouvelle règle d'arrêt : E4c a fait 5 époques, E3b
      s'est arrêté à 4,65.
    - LoRA a eu 3 taux d'apprentissage essayés, le full fine-tuning un seul : la comparaison avantage un peu LoRA.
    - Une seule graine par expérience (coût GPU, D040).

## Décodage en faisceau (D056)

E4c réévalué sans réentraînement : faisceau 5 et anti-répétition des 4-grammes. Premier essai avec un plafond de
5 jetons par seconde d'audio + 10 : **non retenu** (validation propre 0,529 contre 0,504), car le plafond coupait la
Darija parlée vite. Second essai avec le plafond du glouton (225 jetons) : **retenu**.

| Validation complète | Glouton | Faisceau-225 | Gain WER [IC] |
|---|---|---|---|
| Propre | 0,504 | 0,470 | +6,8 % [+5,2 ; +8,4] |
| Bruité 20 dB | 0,549 | 0,508 | +7,4 % [+5,1 ; +10,2] |
| Bruité 10 dB | 0,644 | 0,575 | +10,7 % [+6,7 ; +15,5] |
| Bruité 5 dB | 0,728 | 0,637 | +12,6 % [+8,7 ; +16,8] |
| Bruité 0 dB | 0,837 | 0,715 | +14,6 % [+10,6 ; +19,1] |

Sur le test, le faisceau gagne de +4,1 % (CS) à +9,6 % (20 dB) sur E4c glouton, sur les 8 jeux. Il coûte environ
2,1 fois le temps du glouton (1 484 s contre 710 s pour les tests). La démo HITL reste en glouton (D058).

## Qualité et coût

| Expérience | Paramètres entraînés | WER propre | WER CS | WER 0 dB | Entraînement | s/pas | Pic GPU |
|---|---|---|---|---|---|---|---|
| E0 | 0 | 1,336 | 1,405 | 2,190 | — | — | 0,51 Go |
| E1 v2 | 71,8 M (98,9 %) | 0,481 | 0,619 | 0,794 | 4 740 s (4 600 pas) | 0,69 | 3,09 Go |
| E2 | 71,8 M (98,9 %) | 0,511 | 0,710 | 0,735 | 4 048 s (4 000 pas) | 0,70 | 3,09 Go |
| E3b | 2,16 M (2,89 %) | 0,420 | 0,597 | 0,792 | 10 579 s (7 400 pas) | 1,00 | 2,46 Go |
| E4 | 2,16 M (2,89 %) | 0,497 | 0,660 | 0,749 | 3 881 s (2 800 pas) | 0,96 | 2,46 Go |
| **E4c** | 2,16 M (2,89 %) | 0,390 | 0,564 | 0,680 | 11 918 s (7 965 pas) | 0,99 | 2,46 Go |
| E5 | 2,16 M (2,89 %) | 0,416 | 0,584 | 0,711 | 3 838 s (3 186 pas, après ceux d'E3b) | 0,94 | 2,46 Go |

LoRA utilise moins de mémoire GPU (2,46 Go contre 3,09 Go) mais chaque pas est plus lent (environ 1,0 s contre
0,69 s). Coût en argent : 0 $ sur Kaggle (D028). Tableau complet : `NOTES_RAPPORT.md`, section « Tableau qualité /
coût ».

## Limites

### Le français (D057)

La convention reste : Darija en lettres arabes, français en lettres latines (D002). Les modèles se trompent
nettement plus sur les mots français que sur le reste. Mesures sur test_cs_moulsot (194 extraits, 4 626 mots dont
399 latins, soit 8,6 %) :

| Mesure (test CS) | E1 v2 (glouton) | E4c glouton | E4c faisceau-225 |
|---|---|---|---|
| WER du jeu | 0,619 [0,593–0,652] | 0,564 [0,543–0,585] | 0,541 [0,519–0,563] |
| PIER (erreur sur les mots latins) | 0,892 [0,832–0,949] | 0,885 [0,822–0,939] | 0,877 [0,813–0,938] |
| Mots latins produits / mots latins de la référence | 147 / 399 | 189 / 399 | 134 / 399 |
| Latin produit correct | 59 / 147 = 40,1 % | 68 / 189 = 36,0 % | 68 / 134 = 50,7 % |
| Erreur aux bascules / ailleurs | 0,736 / 0,598 | 0,717 / 0,537 | 0,723 / 0,508 |

Le PIER reste autour de 0,88 à 0,89, bien au-dessus du WER : ni LoRA, ni l'augmentation, ni le faisceau n'ont
amélioré la reconnaissance des mots français (les IC se chevauchent). L'erreur aux bascules arabe ↔ latin reste plus
haute qu'ailleurs. Changer la convention obligerait à refaire les données, les tests figés et tous les
entraînements : la faiblesse est gardée comme limite chiffrée (D057).

### Autres limites

- Licence de MoulSot-Full non déclarée : rien n'est publié, modèle et dataset privés (D006).
- Références de MoulSot produites par Gemini, pas par des humains ; test CS petit (194 extraits) (D013).
- Casablanca écrit le français en arabe : le modèle y est pénalisé ; regarder surtout le CER (D014).
- Arrêt anticipé sur le WER du sous-ensemble de 600 : E3, E4 et E4b se sont arrêtés tôt alors que la perte
  baissait encore (D047, D052, D054).
- E5 compare 8 checkpoints sur la même validation (biais de sélection) et a reçu plus de pas qu'E3b.
- Défauts de données gardés et documentés (D019) ; niveaux très différents selon les locuteurs (D043, D044).
