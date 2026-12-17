# Notes pour le rapport — Sawti-ASR

Matière brute pour le rapport final (D050). Complété après chaque expérience, analyse ou
décision : chiffres, tableaux, sources. Les détails et les raisons sont dans
`docs/decisions/DECISIONS.md` (numéros Dxxx) ; l'avancement dans `docs/suivi/ETAT.md`.
Dernière mise à jour : 30/11/2026.

Conventions : WER et CER sur notre normalisation (D009) ; IC = intervalle de confiance à
95 % par bootstrap sur les extraits (1 000 tirages, graine fixe, D028) ; gain relatif =
(WER_référence − WER_modèle) / WER_référence, IC par bootstrap apparié.

---

## 1. Contexte et cahier des charges

- Projet n° 6 de la liste du module 4A Initiation (ENSAM Meknès, Pr. Hosni et Pr. Menaoui) :
  « Sawti-ASR-FineTuner & Data-Augmenter ». Pipeline ASR et MLOps pour la Darija marocaine et
  le code-switching français-arabe (D001).
- Seule contrainte obligatoire : le fichier Excel du prof (`4A-Initiation.xlsx`, projet n° 6 +
  feuille « Directives »). Le cahier des charges est un document de travail généré par l'assistant,
  modifiable avec une raison écrite (D030).
- Baseline imposée : full fine-tuning de Whisper sans augmentation ni PEFT (E1). Métrique : gain
  relatif de WER par rapport à E1, rapporté avec son IC, sans seuil (D034 remplace les seuils
  10 % / 5 % / 1 point de D001).
- Directives du prof : documentation (README, docstrings, diagrammes) et Human-in-the-Loop
  (score de confiance, interface de correction, registre d'erreurs, conteneur) obligatoires
  (D026, D036, D041).
- Convention d'écriture : Darija en alphabet arabe, mots français en latin, pas d'Arabizi (D002,
  à confirmer par les encadrants). Langue forcée « ar » au décodage (D007).
- Modèle : Whisper-base (74 M de paramètres) pour E0–E4 sur Kaggle T4 gratuit ; Whisper small
  ensuite sur E0 + la meilleure configuration, sur Colab Pro (D003, D031, D032, D033).
- Planning : rendu et présentation en semaine 13 ; travail à deux (D026, D036).

## 2. Données

Sources (D006) :

| Source | Contenu | Usage | Licence |
|---|---|---|---|
| DODa (atlasia) | parole lue, ≈ 9 h 46, 7 locuteurs | train + test propre | MIT |
| MoulSot-Full (atlasia) | YouTube, ≈ 20 h prises sur ≈ 80 h transcrites (Gemini 2.5 Pro) | train + tests spontané et code-switching | **aucune déclarée** (vérifié le 30/11/2026) |
| Casablanca-Maroc (UBC-NLP) | transcrit par des humains | test externe seulement | CC BY-NC-ND |
| ESC-50 | bruits d'environnement | bruit (folds 1-4 train/validation, fold 5 test) | CC BY-NC 3.0 |

Rejetés : corpus Sawti (jamais reçu), NOISEX-92, MGB-5, DVoice, MDVC, Common Voice (D006).

Jeux (Hub privé `BELASRI/sawti-asr-data`, ETAT) :

| Jeu | Extraits | Remarque |
|---|---|---|
| train | 25 485 (27,07 h) | filtres D011 (latin seul, −372) et D018 (transcriptions décalées, −5) |
| validation | 1 361 | DODa 731 (locutrice F2) + MoulSot 630 |
| test_clean_doda | 2 000 | locuteurs F4 + M3 |
| test_moulsot (spontané) | 1 953 | 9 extraits en latin seul retirés (D012) |
| test_cs_moulsot | 194 (0,43 h) | extraits avec arabe ET latin (D013) |
| test_casablanca_all | 2 090 | test externe ; français écrit en arabe (D014) |
| test bruités | 4 × 2 000 | test propre + ESC-50 fold 5, SNR 20/10/5/0 dB (D015, D016) |
| validation bruitée | 4 × 1 361 | ESC-50 folds 1-4 (D017) |
| sous-ensemble de validation | 600 | DODa 322 + MoulSot 278, graine 42, évaluation pendant l'entraînement (D037) |

- Découpage sans voix ni chaîne partagée entre train et test (D010).
- Préparation : mono, 16 kHz, 0,3 à 30 s (D008) ; normalisation du texte (D009).
- Empreintes SHA-256 de tous les jeux d'évaluation, vérifiées à chaque session (D028, D037).
- Défauts gardés et documentés : 13 paires de doublons dans test_moulsot, 768 extraits < 1 s,
  saturation de F1 (415 extraits), 140 textes DODa communs train/test avec voix différentes (D019).
- Écoute humaine (Amine, 29/11/2026, `docs/suivi/ECOUTE.md`) : niveaux très différents selon le
  locuteur, F1 (train) −14,7 dBFS avec 32 % d'extraits au pic ≥ 0,99 ; F2 (validation)
  −40,9 dBFS ; M3 (test) −22,9 dBFS.
- Analyse du train (D002) : 85,5 % en arabe seul, 13,1 % arabe + latin, 1,4 % latin seul (retiré).

## 3. Bruit et augmentations

- Jeux bruités : mélange au SNR exact ; si le mélange dépasse 1, tout l'extrait est divisé par
  son pic (D044). À 0 dB, 20 % des extraits du test bruité et 26 % de la validation bruitée sont
  ainsi rendus plus faibles (jusqu'à environ 20 dB).
- Augmentation (E2, E4, E5 ; train seulement, D020, D043) :

| Étape | Réglage | Source |
|---|---|---|
| Vitesse | p = 0,3, ×0,9 à ×1,1 | Ko et al. 2015 |
| Pitch | p = 0,3, ±2 demi-tons | « No Pitch Left Behind » 2023 |
| Gain | p = 0,5, −20 à +6 dB | niveaux mesurés des locuteurs (D043) |
| Bruit ESC-50 | p = 0,5, SNR uniforme 0-20 dB | Audiomentations (p = 0,5) ; Pranida et al. 2025 |
| SpecAugment | 2 masques fréquence (F = 27), 2 masques temps (≤ 0,5 s) | Park et al. 2019 (politique LD) |

  Ordre : vitesse → pitch → gain → bruit. Rejetés : SNR 5-20 et 0-30, vitesse ×0,8-1,2, time warping.

- Court test avant E2 et E4 (D053, Kaggle version 30) : 300 extraits du train, 0 erreur ; parts
  observées vitesse 0,297, pitch 0,277, gain 0,503, bruit 0,490, SpecAugment 1,0 ; bruits des plis 1-4
  seulement ; pic après le gain jamais au-dessus de 1 ; features différentes d'une époque à l'autre et
  entre processus de lecture (après correction de la graine) ; validation identique aux features brutes
  (20/20) ; aucune perte de vitesse (E2 0,60 s, E4 0,90 s par pas, attente des données ≤ 0,009 s).
  Constat : pic final jusqu'à 2,08 (vitesse ou pitch sur un extrait sans bruit) ; corrigé : pic
  ramené à 1 après la vitesse et le pitch, sans écrêtage (D053). Comptés pendant les vrais runs : E2,
  64 074 extraits augmentés (4 000 pas × 16), dont 32 637 avec vitesse ou pitch et parmi eux 4 825
  (14,8 %) au-dessus de 1 avant correction ; E4 : 44 877, 22 904 et 3 385 (14,8 %).
- Point à surveiller : la vitesse et le bruit peuvent faire baisser le résultat sur le test propre.
  Huh et al. 2023 (S3PRL) : modèles fine-tunés sur des données entièrement augmentées (vitesse ×0,5 à
  ×1,5, bruit gaussien) nettement moins bons sur le test d'origine (HuBERT, WER 6,84 → 23,14 % avec la
  vitesse), alors que SpecAugment l'améliore un peu (6,37 %). Notre cadre est plus doux (p = 0,3 à 0,5,
  vitesse ×0,9 à ×1,1, vrais bruits) : à vérifier sur le test propre d'E2 et d'E4.

### Augmentation douce (E4c, E5, D055)

La recette d'E2 et E4 modifie environ 88 % des extraits (1 − 0,7 × 0,7 × 0,5 × 0,5, sans SpecAugment).
L'augmentation douce tire au plus une transformation par extrait, avec une probabilité totale de 0,3 :
bruit ESC-50 plis 1–4 (SNR 5–20 dB, 0 dB dans 10 % des cas bruités), vitesse ×0,9–1,1 ou gain ±6 dB, à
parts égales ; pas de pitch ; SpecAugment réduit (1 masque F = 15, 1 masque de temps). Balam et al. 2020 :
à p = 0,3, WER propre 3,86 → 4,03 % ; p = 0,1 à 0,2 dans leurs modèles finaux : une faible probabilité
limite la perte sur le propre, sans l'annuler. Ils partent d'un modèle entraîné sur du propre puis le
fine-tunent avec bruit : c'est le schéma d'E5.

## 4. Méthode (E0–E5)

| Expérience | Description | Statut |
|---|---|---|
| E0 | Whisper-base zero-shot | fait (v15) |
| E1 | full fine-tuning, sans augmentation (baseline) | v1 fait (v19) ; **v2 fait (v29) = référence** (D047) |
| E2 | full fine-tuning + augmentation (lr 1e-5) : seule l'augmentation diffère d'E1 | fait (sawti-run-e2 v2, 01/12/2026) |
| E3 | LoRA sans augmentation : q, k, v, out_proj, fc1, fc2 (encodeur et décodeur), r = 16, alpha 32, lr 1e-3 ; 2 162 688 paramètres entraînés sur 74 756 608 (2,89 %) | fait (sawti-run-e3 v1) |
| E3b, E3c | comme E3, lr 5e-4 et 2e-4 (D052) | faits (sawti-run-e3b et -e3c v1, 30/11/2026 23 h 55) ; **lr 5e-4 retenu** sur la validation |
| E4 | LoRA + augmentation, r = 16, lr 5e-4 (meilleur des E3, D052) ; seule l'augmentation diffère d'E3b (bonus r = 8 et 32) | fait (sawti-run-e4 v1, 01/12/2026) |
| E4b | comme E4, lr 2e-4 (D054) : E4 s'était arrêté à 1,76 époque avec un WER instable | fait (sawti-run-e4b v5, 01/12/2026) ; E4 retenu sur la validation |
| E4c | E3b + augmentation douce, arrêt sur le WER lissé (D055) | fait (sawti-run-e4c v2, 02/12/2026) ; **modèle « production » (D025)** |
| E5 | phase 2 : poids LoRA d'E3b continués 2 époques avec l'augmentation douce, lr 1e-4 (D055, remplace le dosage du bruit) | fait (sawti-run-e5 v3, 02/12/2026) |

Ordre : E1 → E3 → E4 → E2, une par nuit, lancées vers 18 h (D005, D038).

LoRA d'E3 (D051) : toutes les couches linéaires de l'attention et du MLP plutôt que q et v seulement (D035, devenu bonus), car LoRA sur l'attention seule fait moins bien, même avec peu de données (Thinking Machines 2025 ; Biderman et al. 2024) ; même choix de couches et lr 1e-3 sur Whisper chez Xu et al. 2024. Paramètres entraînés calculés exactement sur l'architecture de whisper-base : encodeur 6 × (4 attention + fc1 + fc2) = 884 736, décodeur 6 × (8 attention + fc1 + fc2) = 1 277 952. LoRA vérifié avec le gradient checkpointing (gradients dans l'encodeur et le décodeur, perte qui baisse, mêmes pertes avec et sans checkpointing).

- Hyperparamètres (D004, D037) : full FT lr 1e-5 ; LoRA q_proj, v_proj, r = 16, alpha 32,
  dropout 0,05, lr 1e-3 ; batch effectif 16 ; fp16 ; gradient checkpointing ; warmup 200 pas.
- Entraînement (D023, D037, D047) : au plus 5 époques ; évaluation et checkpoint tous les 200 pas
  sur le sous-ensemble de 600 ; arrêt anticipé après 4 évaluations sans progrès (2 dans E1 v1) ;
  les 3 meilleurs checkpoints réévalués sur la validation complète propre et bruitée ; checkpoint
  retenu = meilleur WER sur la validation propre complète (D025) ; test mesuré une seule fois.
- Un seul GPU T4 (CUDA_VISIBLE_DEVICES=0), même pour toutes les expériences (D037, D049).
- Pas d'anti-répétition au décodage : E1 v1 a 0 boucle sur le test propre contre 32 pour E0 (D024).
- Sélection « production » : meilleur WER sur la validation bruitée, avec ≤ 1 point de perte sur
  la validation propre (D025). Jamais de choix sur le test (Lones 2021).

## 5. Résultats

### E0 — Whisper-base zero-shot (sawti-run v15, run MLflow `440665a4cfb348a0ab6aa139841c0ba8`)

| Jeu | n | WER [IC] | CER [IC] |
|---|---|---|---|
| Propre (DODa) | 2 000 | 1,336 [1,216–1,473] | 0,799 [0,703–0,912] |
| Spontané (MoulSot) | 1 953 | 1,189 [1,146–1,235] | 0,691 [0,657–0,727] |
| Code-switching | 194 | 1,405 [1,232–1,587] | 0,905 [0,782–1,034] |
| Externe (Casablanca) | 2 090 | 1,461 [1,380–1,543] | 0,977 [0,908–1,047] |
| Bruité 20 dB | 2 000 | 1,530 [1,384–1,691] | 0,977 [0,855–1,108] |
| Bruité 10 dB | 2 000 | 1,668 [1,513–1,852] | 1,106 [0,986–1,256] |
| Bruité 5 dB | 2 000 | 1,784 [1,604–1,963] | 1,252 [1,109–1,397] |
| Bruité 0 dB | 2 000 | 2,190 [1,958–2,410] | 1,568 [1,397–1,750] |

Coûts : 0 paramètre entraîné sur 72 593 920 ; transcription des tests 1 249 s ; pic GPU 0,51 Go.
Boucles (prédiction plus de 3 fois plus longue que la référence) sur le test propre : 32 / 2 000.
Latin dans les prédictions du test CS : 3 / 194.

### E1 v1 — full fine-tuning, patience 2, arrêté au pas 1800 (sawti-run v19, run MLflow `8b4be50ad1a544489de8f105771c9da1`, Model Registry `sawti-whisper-base-e1` version 1)

Remplacé comme référence par E1 v2 (D047), gardé pour la transparence.

Évaluation pendant l'entraînement (WER, sous-ensemble de 600) :

| Pas | 200 | 400 | 600 | 800 | 1000 | 1200 | 1400 | 1600 | 1800 |
|---|---|---|---|---|---|---|---|---|---|
| WER | 0,986 | 0,790 | 0,749 | 0,668 | 0,689 | 0,653 | 0,637 | 0,713 | 0,650 |
| Perte de validation | 1,095 | 0,908 | 0,824 | 0,774 | 0,734 | 0,712 | 0,686 | 0,662 | 0,653 |

Arrêt à 1,13 époque sur 5. Choix sur la validation complète (1 361) : checkpoint 1400 → 0,641 ;
**1800 → 0,632 (retenu)** ; 1200 → 0,650. Validation bruitée moyenne du retenu : 0,839.

| Jeu | n | WER [IC] | Gain WER sur E0 [IC] | CER [IC] | Gain CER sur E0 [IC] |
|---|---|---|---|---|---|
| Propre | 2 000 | 0,542 [0,527–0,558] | 59,4 % [55,3–63,4] | 0,199 [0,191–0,207] | 75,1 % [71,6–78,4] |
| Spontané | 1 953 | 0,645 [0,632–0,660] | 45,8 % [43,5–48,0] | 0,252 [0,243–0,261] | 63,6 % [61,4–65,6] |
| Code-switching | 194 | 0,698 [0,642–0,798] | 50,3 % [42,1–57,6] | 0,307 [0,275–0,364] | 66,1 % [59,4–71,5] |
| Externe | 2 090 | 0,776 [0,762–0,793] | 46,9 % [43,6–49,7] | 0,344 [0,330–0,362] | 64,8 % [61,8–67,4] |
| Bruité 20 dB | 2 000 | 0,603 [0,574–0,637] | 60,6 % [55,9–64,9] | 0,236 [0,215–0,263] | 75,9 % [71,3–79,6] |
| Bruité 10 dB | 2 000 | 0,672 [0,650–0,699] | 59,7 % [54,9–64,1] | 0,289 [0,270–0,316] | 73,9 % [70,0–77,4] |
| Bruité 5 dB | 2 000 | 0,745 [0,718–0,782] | 58,2 % [53,2–62,4] | 0,355 [0,330–0,388] | 71,7 % [67,3–75,2] |
| Bruité 0 dB | 2 000 | 0,875 [0,827–0,934] | 60,1 % [54,8–64,3] | 0,500 [0,454–0,555] | 68,1 % [63,0–72,3] |

Coûts : 71 825 920 paramètres entraînés sur 72 593 920 (98,94 % ; les positions de l'encodeur,
1 500 × 512 = 768 000, restent gelées dans Whisper) ; entraînement 4 239 s (avec les évaluations
périodiques) ; réévaluation finale des 3 checkpoints 1 613 s ; transcription des tests 863 s ;
pic GPU 3,09 Go ; environ 2,0 s par pas (avant D048).

### E1 v2 — full fine-tuning, patience 4 : RÉFÉRENCE (sawti-run v29, run MLflow `4a70b166567f4e35899abe3ad8d62567`, commit efe8a1d, Model Registry `sawti-whisper-base-e1` version 2)

Lancé le 30/11/2026 (6 tentatives à cause de la file Kaggle, D049 ; RUNNING à 17 h 09).
Lien : https://dagshub.com/Mohamedaminebelasri/sawti-asr.mlflow/#/experiments/0/runs/4a70b166567f4e35899abe3ad8d62567

Évaluation pendant l'entraînement (WER sur le sous-ensemble de 600 ; perte de validation) :

| Pas | 200 | 400 | 600 | 800 | 1000 | 1200 | 1400 | 1600 | 1800 | 2000 | 2200 | 2400 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| WER | 0,984 | 0,800 | 0,739 | 0,677 | 0,658 | 0,654 | 0,668 | 0,683 | 0,620 | 0,609 | 0,597 | 0,600 |
| Perte | 1,095 | 0,908 | 0,824 | 0,774 | 0,734 | 0,711 | 0,686 | 0,662 | 0,652 | 0,646 | 0,635 | 0,631 |

| Pas | 2600 | 2800 | 3000 | 3200 | 3400 | 3600 | **3800** | 4000 | 4200 | 4400 | 4600 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| WER | 0,609 | 0,608 | 0,576 | 0,577 | 0,590 | 0,570 | **0,558** | 0,583 | 0,582 | 0,584 | 0,579 |
| Perte | 0,620 | 0,612 | 0,606 | 0,597 | 0,605 | 0,604 | 0,596 | 0,591 | 0,593 | 0,587 | 0,581 |

Arrêt anticipé au pas 4600 (2,89 époques sur 5) : 4 évaluations sans progrès après le pas 3800.
Avec la patience 2 d'E1 v1, il se serait arrêté au pas 1600. Choix sur la validation complète (1 361) :
3800 → 0,573 ; **3600 → 0,567 (retenu)** ; 3000 → 0,581. Validation bruitée moyenne du retenu : 0,766.

| Jeu | n | WER [IC] | CER [IC] | Gain WER sur E0 [IC] | Gain WER sur E1 v1 [IC] |
|---|---|---|---|---|---|
| Propre | 2 000 | 0,481 [0,465–0,498] | 0,179 [0,168–0,195] | 64,0 % [60,2–67,5] | 11,3 % [9,3–13,1] |
| Spontané | 1 953 | 0,609 [0,597–0,623] | 0,238 [0,230–0,247] | 48,7 % [46,4–50,8] | 5,5 % [3,3–7,9] |
| Code-switching | 194 | 0,619 [0,593–0,652] | 0,278 [0,255–0,311] | 55,9 % [49,3–61,1] | 11,3 % [2,7–23,0] |
| Externe | 2 090 | 0,741 [0,730–0,754] | 0,319 [0,308–0,334] | 49,3 % [46,2–52,1] | 4,6 % [2,7–6,4] |
| Bruité 20 dB | 2 000 | 0,532 [0,516–0,547] | 0,202 [0,191–0,219] | 65,2 % [61,4–68,7] | 11,8 % [7,6–16,3] |
| Bruité 10 dB | 2 000 | 0,616 [0,600–0,632] | 0,259 [0,246–0,276] | 63,1 % [58,9–67,0] | 8,4 % [5,8–11,4] |
| Bruité 5 dB | 2 000 | 0,699 [0,674–0,729] | 0,331 [0,308–0,358] | 60,8 % [56,3–64,7] | 6,2 % [1,2–10,9] |
| Bruité 0 dB | 2 000 | 0,794 [0,761–0,838] | 0,453 [0,414–0,498] | 63,7 % [59,0–67,4] | 9,2 % [4,0–14,4] |

Gain CER sur E0 : 77,6 / 65,5 / 69,3 / 67,3 / 79,3 / 76,6 / 73,6 / 71,1 % (mêmes jeux, dans l'ordre).
Coûts : 71 825 920 paramètres entraînés (98,94 %) ; entraînement 4 740 s (4 600 pas, 23 évaluations
d'environ 1 min comprises) ; 0,69 s par pas de calcul (D048) ; réévaluation finale 1 647 s ;
transcription des tests 913 s ; commande complète 7 466 s (2 h 04) ; pic GPU 3,09 Go.

### E3 — LoRA (attention + MLP), sans augmentation (sawti-run-e3 v1, run MLflow `7a158576a6674e93acdcdd6f861a0fd7`, commit 84454e4, Model Registry `sawti-whisper-base-e3` version 1)

Lancé le 30/11/2026 à 17 h 47, en parallèle d'E1 v2 dans un notebook séparé (Kaggle accepte 2 sessions
GPU à la fois) ; RUNNING tout de suite.
Lien : https://dagshub.com/Mohamedaminebelasri/sawti-asr.mlflow/#/experiments/0/runs/7a158576a6674e93acdcdd6f861a0fd7

| Pas | 200 | 400 | 600 | 800 | 1000 | 1200 | 1400 | 1600 | 1800 | **2000** | 2200 | 2400 | 2600 | 2800 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| WER | 0,790 | 0,825 | 0,819 | 0,744 | 0,805 | 0,713 | 0,749 | 0,685 | 0,644 | **0,636** | 0,690 | 0,638 | 0,762 | 0,649 |
| Perte | 1,051 | 0,943 | 0,876 | 0,874 | 0,817 | 0,798 | 0,780 | 0,749 | 0,754 | 0,740 | 0,744 | 0,733 | 0,715 | 0,699 |

Arrêt anticipé au pas 2800 (1,76 époque sur 5) : 4 évaluations sans progrès après le pas 2000.
Le WER du sous-ensemble varie beaucoup (0,638 → 0,762 → 0,649) alors que la perte baisse encore.
Choix sur la validation complète : 2000 → 0,654 ; **2400 → 0,632 (retenu)** ; 1800 → 0,644.
Validation bruitée moyenne du retenu : 0,825.

| Jeu | n | WER [IC] | CER [IC] | Gain WER sur E0 [IC] | Gain WER sur E1 v2 [IC] |
|---|---|---|---|---|---|
| Propre | 2 000 | 0,517 [0,501–0,533] | 0,188 [0,181–0,196] | 61,3 % [57,3–65,1] | −7,5 % [−10,4 ; −4,4] |
| Spontané | 1 953 | 0,646 [0,636–0,657] | 0,255 [0,249–0,262] | 45,7 % [43,3–47,8] | −6,0 % [−8,5 ; −3,8] |
| Code-switching | 194 | 0,660 [0,639–0,681] | 0,295 [0,281–0,310] | 53,0 % [46,3–58,5] | −6,6 % [−10,3 ; −1,6] |
| Externe | 2 090 | 0,771 [0,761–0,782] | 0,340 [0,332–0,350] | 47,2 % [44,0–50,0] | −4,1 % [−5,9 ; −2,0] |
| Bruité 20 dB | 2 000 | 0,569 [0,553–0,585] | 0,218 [0,210–0,227] | 62,8 % [58,7–66,5] | −7,1 % [−9,6 ; −4,2] |
| Bruité 10 dB | 2 000 | 0,644 [0,629–0,660] | 0,277 [0,267–0,287] | 61,4 % [57,2–65,3] | −4,6 % [−6,9 ; −2,3] |
| Bruité 5 dB | 2 000 | 0,714 [0,696–0,737] | 0,359 [0,336–0,387] | 60,0 % [55,7–63,7] | −2,0 % [−6,3 ; +2,2] |
| Bruité 0 dB | 2 000 | 0,799 [0,781–0,821] | 0,466 [0,435–0,501] | 63,5 % [59,2–67,0] | −0,6 % [−5,4 ; +4,9] |

Un gain négatif = E3 moins bon qu'E1 v2. E3 est significativement moins bon sur 6 jeux sur 8 ; à 5 et
0 dB, l'écart n'est pas significatif (l'IC contient 0). Gain CER sur E1 v2 : −5,1 / −7,1 / −6,0 / −6,7 /
−7,8 / −7,1 / −8,4 / −3,0 %.
Coûts : 2 162 688 paramètres entraînés sur 74 756 608 (2,89 %) ; entraînement 4 113 s (2 800 pas,
14 évaluations d'environ 1 min 20 comprises) ; 1,03 s par pas de calcul (plus lent qu'E1 : 0,69 s) ;
réévaluation finale 1 277 s ; transcription des tests 665 s ; commande complète 6 211 s (1 h 44) ;
pic GPU 2,46 Go (E1 : 3,09 Go).

### E3b (lr 5e-4) et E3c (lr 2e-4) — choix du lr de LoRA (D052)

Lancés en parallèle le 30/11/2026 à 23 h 55, dans deux notebooks séparés (RUNNING tout de suite,
aucune relance), commit 4e24cff. Tout est identique à E3 sauf le lr.
- E3b : https://dagshub.com/Mohamedaminebelasri/sawti-asr.mlflow/#/experiments/0/runs/28b753dedbe24748a1b09d64a4973707 (Model Registry `sawti-whisper-base-e3b` version 1)
- E3c : https://dagshub.com/Mohamedaminebelasri/sawti-asr.mlflow/#/experiments/0/runs/528dae73754a4605b3fbd71689597ef2 (Model Registry `sawti-whisper-base-e3c` version 1)

**Choix du lr sur la validation (D025, D052)** — WER de la validation propre complète (1 361) du
checkpoint retenu :

| Expérience | lr | Arrêt | Checkpoint retenu | WER validation propre | Validation bruitée (moyenne) |
|---|---|---|---|---|---|
| E3 | 1e-3 | pas 2800 (1,76 époque) | 2400 | 0,632 | 0,825 |
| **E3b** | **5e-4** | pas 7400 (4,65 époques) | 6600 | **0,524** | **0,734** |
| E3c | 2e-4 | pas 5600 (3,52 époques) | 4800 | 0,555 | 0,751 |
| (E1 v2, full FT) | 1e-5 | pas 4600 (2,89 époques) | 3600 | 0,567 | 0,766 |

→ Le meilleur lr de LoRA est 5e-4 (E3b), sur la validation propre comme sur la validation bruitée.

Évaluation pendant l'entraînement (WER du sous-ensemble de 600), E3b : 0,946 (pas 200), 0,706 (600),
0,614 (1400), 0,595 (2200), 0,577 (3000), 0,561 (3400), 0,554 (4200), 0,545 (5000), 0,543 (6200),
0,533 (6400), **0,530 (6600)**, puis 0,540 / 0,537 / 0,538 / 0,537 (6800 à 7400) : arrêt au pas 7400.
E3c : 0,976 (200), 0,717 (600), 0,643 (1200), 0,623 (1800), 0,586 (3200), 0,574 (3800), 0,560 (4000),
0,557 (4400), **0,553 (4800)**, puis 0,570 / 0,564 / 0,561 / 0,567 : arrêt au pas 5600. Les courbes
sont bien plus régulières qu'avec lr 1e-3, et la perte de validation descend jusqu'à 0,583 (E3b) et
0,602 (E3c), contre 0,699 pour E3.

| Jeu | E3b WER [IC] | E3b CER [IC] | E3c WER [IC] | E3c CER [IC] |
|---|---|---|---|---|
| Propre | 0,420 [0,406–0,435] | 0,149 [0,142–0,156] | 0,458 [0,443–0,473] | 0,163 [0,156–0,171] |
| Spontané | 0,564 [0,553–0,576] | 0,222 [0,214–0,231] | 0,598 [0,585–0,613] | 0,236 [0,227–0,247] |
| Code-switching | 0,597 [0,561–0,648] | 0,268 [0,242–0,305] | 0,620 [0,585–0,668] | 0,265 [0,246–0,292] |
| Externe | 0,716 [0,704–0,729] | 0,303 [0,293–0,315] | 0,743 [0,730–0,758] | 0,318 [0,306–0,332] |
| Bruité 20 dB | 0,479 [0,455–0,511] | 0,181 [0,166–0,204] | 0,505 [0,490–0,521] | 0,184 [0,176–0,192] |
| Bruité 10 dB | 0,555 [0,538–0,571] | 0,226 [0,217–0,235] | 0,585 [0,569–0,600] | 0,246 [0,232–0,262] |
| Bruité 5 dB | 0,635 [0,619–0,653] | 0,307 [0,287–0,332] | 0,678 [0,655–0,706] | 0,326 [0,302–0,357] |
| Bruité 0 dB | 0,792 [0,742–0,850] | 0,453 [0,408–0,502] | 0,771 [0,744–0,804] | 0,434 [0,401–0,476] |

Gain relatif de WER (bootstrap apparié, IC 95 %) :

| Jeu | E3b sur E1 v2 | E3b sur E3 | E3c sur E1 v2 | E3c sur E3 |
|---|---|---|---|---|
| Propre | 12,6 % [10,2 ; 15,1] | 18,7 % [16,4 ; 21,0] | 4,7 % [2,1 ; 7,0] | 11,3 % [8,8 ; 13,6] |
| Spontané | 7,4 % [5,2 ; 9,5] | 12,7 % [10,9 ; 14,5] | 1,9 % [−0,9 ; 4,4] | 7,5 % [5,0 ; 9,8] |
| CS | 3,6 % [−4,7 ; 9,8] | 9,5 % [1,8 ; 14,3] | −0,2 % [−7,9 ; 5,6] | 6,0 % [−1,0 ; 10,4] |
| Externe | 3,4 % [1,7 ; 5,1] | 7,2 % [5,6 ; 8,5] | −0,3 % [−2,5 ; 2,0] | 3,6 % [2,0 ; 5,2] |
| Bruité 20 dB | 9,9 % [4,1 ; 14,1] | 15,9 % [10,5 ; 19,7] | 5,0 % [2,8 ; 7,2] | 11,2 % [8,9 ; 13,5] |
| Bruité 10 dB | 10,0 % [7,8 ; 12,0] | 13,9 % [11,9 ; 15,9] | 5,0 % [3,2 ; 6,8] | 9,2 % [7,1 ; 11,1] |
| Bruité 5 dB | 9,1 % [5,9 ; 12,7] | 11,0 % [8,4 ; 13,5] | 3,1 % [−1,8 ; 7,5] | 5,0 % [1,7 ; 7,6] |
| Bruité 0 dB | 0,3 % [−6,0 ; 6,2] | 0,9 % [−5,9 ; 6,9] | 2,9 % [−2,2 ; 7,9] | 3,5 % [−0,8 ; 7,2] |

Gain sur E0 : E3b de 51,0 % (externe) à 68,7 % (20 dB) ; E3c de 49,1 % à 67,0 %.
Lecture : avec un lr de 5e-4, LoRA (2,89 % des paramètres) fait mieux que le full fine-tuning (E1 v2)
sur 6 jeux sur 8 (non significatif sur le CS et à 0 dB). Ce test ne sert pas au choix (fait sur la
validation) : il est rapporté une seule fois.

Analyses : boucles E3b 0 / 2 / 1 / 3 / 1 / 0 / 0 / 5, E3c 0 / 5 / 1 / 4 / 0 / 0 / 3 / 3 (propre, spontané,
CS, externe, 20, 10, 5, 0 dB) ; extraits avec du latin (CS / spontané / externe / propre) : E3b 72 / 169 /
87 / 4, E3c 83 / 197 / 100 / 9. WER leaderboard : E3b 0,420 / 0,562 / 0,596 / 0,700 / 0,478 / 0,555 /
0,635 / 0,791 ; E3c 0,458 / 0,596 / 0,619 / 0,727 / 0,505 / 0,585 / 0,678 / 0,771.
Code-switching (test CS) : PIER E3b 0,902 [0,849–0,957], E3c 0,875 [0,813–0,929] ; erreur aux
bascules E3b 0,761 contre 0,567 ailleurs (écart +0,194 [+0,120 ; +0,248]), E3c 0,729 contre 0,601
(+0,128 [+0,065 ; +0,181]) ; latin produit correct E3b 58 / 147 = 39,5 %, E3c 71 / 186 = 38,2 %.

Coûts : 2 162 688 paramètres entraînés (2,89 %) ; pic GPU 2,46 Go ; calcul 1,00 s par pas (E3b) et
0,99 s (E3c) ; entraînement 10 579 s (E3b, 7 400 pas, 37 évaluations) et 7 950 s (E3c, 5 600 pas) ;
réévaluation finale 1 311 s et 1 315 s ; test 692 s chacun ; commande complète 12 712 s (3 h 32) et
10 122 s (2 h 49).

### E2 (full FT + augmentation) et E4 (LoRA lr 5e-4 + augmentation) (D053)

Lancés en parallèle le 01/12/2026 (commit ae91b86), notebooks séparés ; E4 RUNNING à 12 h 32 (1 tentative),
E2 RUNNING à 12 h 48 (2 tentatives : version 1 restée 15 min en file, annulée puis relancée, règle 13).
Vitesse contrôlée à 15 min (D053) : E2 0,72 s par pas réel (seuil 1,4), E4 0,97 s (seuil 2,0) : OK.
- E2 : https://dagshub.com/Mohamedaminebelasri/sawti-asr.mlflow/#/experiments/0/runs/797c59c1e0594f459210fab57a775f82 (Model Registry `sawti-whisper-base-e2` version 1)
- E4 : https://dagshub.com/Mohamedaminebelasri/sawti-asr.mlflow/#/experiments/0/runs/e621006c4cbc460e8d5bfb698f491757 (Model Registry `sawti-whisper-base-e4` version 1)

Évaluation pendant l'entraînement (WER du sous-ensemble de 600) :
- E2 : 0,940 (200), 0,821 (600), 0,690 (1000), 0,653 (1800), 0,619 (2400), 0,612 (2600), 0,606 (3000),
  **0,599 (3200)**, puis 0,613 / 0,633 / 0,633 / 0,611 : arrêt au pas 4000 (2,51 époques) ; perte encore en
  baisse (0,593).
- E4 : 0,874 (200), 0,719 (600), 0,676 (1400), 0,649 (1600), **0,624 (2000)**, puis 0,709 / 0,676 / 0,693 /
  0,642 : arrêt au pas 2800 (1,76 époque), WER très instable alors que la perte baisse encore (0,638).
  Même arrêt précoce qu'E3 ; E3b (même lr, sans augmentation) était allé jusqu'à 4,65 époques.

Choix des checkpoints (validation complète) : E2 3200 → 0,598 (bruitée 0,762) ; E4 2800 → 0,640 (bruitée 0,826).

| Jeu | E2 WER [IC] | E2 CER | E4 WER [IC] | E4 CER |
|---|---|---|---|---|
| Propre | 0,511 [0,495–0,526] | 0,192 | 0,497 [0,481–0,513] | 0,183 |
| Spontané | 0,661 [0,644–0,681] | 0,268 | 0,667 [0,647–0,690] | 0,284 |
| Code-switching | 0,710 [0,643–0,820] | 0,325 | 0,660 [0,626–0,710] | 0,303 |
| Externe | 0,767 [0,754–0,781] | 0,346 | 0,775 [0,755–0,800] | 0,346 |
| Bruité 20 dB | 0,531 [0,515–0,546] | 0,205 | 0,517 [0,501–0,531] | 0,197 |
| Bruité 10 dB | 0,598 [0,581–0,613] | 0,251 | 0,577 [0,560–0,592] | 0,240 |
| Bruité 5 dB | 0,657 [0,641–0,672] | 0,306 | 0,632 [0,617–0,647] | 0,292 |
| Bruité 0 dB | 0,735 [0,719–0,752] | 0,387 | 0,749 [0,712–0,801] | 0,393 |

Gain relatif de WER (bootstrap apparié) — effet de l'augmentation (E2 contre E1 v2, E4 contre E3b) :

| Jeu | E2 sur E1 v2 | E4 sur E3b | E4 sur E1 v2 |
|---|---|---|---|
| Propre | −6,3 % [−9,0 ; −3,6] | −18,4 % [−21,9 ; −14,8] | −3,4 % [−6,2 ; −0,7] |
| Spontané | −8,6 % [−11,8 ; −5,8] | −18,1 % [−22,3 ; −14,4] | −9,4 % [−13,3 ; −5,7] |
| CS | −14,6 % [−33,4 ; −3,5] | −10,6 % [−20,5 ; −1,1] | −6,7 % [−15,1 ; −0,0] |
| Externe | −3,5 % [−5,5 ; −1,5] | −8,3 % [−11,8 ; −5,3] | −4,7 % [−8,2 ; −2,0] |
| Bruité 20 dB | +0,1 % [−2,1 ; +2,3] | −7,8 % [−13,2 ; −1,4] | +2,9 % [+0,6 ; +5,1] |
| Bruité 10 dB | +2,9 % [+0,9 ; +4,8] | −4,0 % [−6,5 ; −1,5] | +6,3 % [+4,3 ; +8,6] |
| Bruité 5 dB | +6,1 % [+3,0 ; +9,6] | +0,6 % [−1,5 ; +2,8] | +9,7 % [+6,9 ; +13,2] |
| Bruité 0 dB | +7,5 % [+3,5 ; +12,6] | +5,4 % [−2,6 ; +12,8] | +5,7 % [−1,8 ; +12,0] |

Gain sur E0 : E2 de 44,4 % (spontané) à 66,4 % (0 dB) ; E4 de 43,9 % à 66,2 %.
Lecture : l'augmentation rend le full fine-tuning plus robuste au fort bruit (E2 meilleur qu'E1 v2 à
10, 5 et 0 dB) mais moins bon sur la parole propre, spontanée, le CS et le test externe : c'est le
compromis annoncé par Huh et al. 2023 (S3PRL). Pour LoRA, E4 est moins bon qu'E3b partout sauf à 5
et 0 dB (non significatif) ; mais E4 s'est arrêté à 1,76 époque contre 4,65 pour E3b, donc la
comparaison mélange l'effet de l'augmentation et celui de l'arrêt anticipé.

Analyses : boucles E2 1 / 8 / 2 / 3 / 1 / 2 / 2 / 2, E4 0 / 13 / 1 / 7 / 0 / 0 / 1 / 5 (propre, spontané,
CS, externe, 20, 10, 5, 0 dB) ; extraits avec du latin (CS / spontané / externe / propre) : E2 71 / 163 /
70 / 10, E4 67 / 134 / 76 / 8. WER leaderboard : E2 0,510 / 0,660 / 0,708 / 0,755 / 0,531 / 0,598 /
0,657 / 0,735 ; E4 0,497 / 0,664 / 0,658 / 0,763 / 0,516 / 0,577 / 0,631 / 0,749.
Code-switching : PIER E2 0,907 [0,835–0,981], E4 0,915 [0,861–0,967] ; erreur aux bascules E2 0,872
contre 0,680 ailleurs (+0,192 [+0,014 ; +0,415]), E4 0,910 contre 0,615 (+0,295 [+0,138 ; +0,565]) ;
latin produit correct E2 65 / 161 = 40,4 %, E4 53 / 157 = 33,8 %.

Coûts : E2 71 825 920 paramètres entraînés (98,94 %), 0,70 s par pas de calcul, entraînement 4 048 s,
réévaluation finale 1 515 s, test 865 s, commande 6 593 s (1 h 50), pic GPU 3,09 Go ; E4 2 162 688
(2,89 %), 0,96 s par pas, entraînement 3 881 s, réévaluation 1 451 s, test 735 s, commande 6 195 s
(1 h 43), pic GPU 2,46 Go.

### E4b (LoRA lr 2e-4 + augmentation) (D054)

Lancé le 01/12/2026 à 17 h 56 (commit 6605430) ; 4 versions restées plus de 15 min en file d'attente,
annulées puis relancées (règle 13) ; version 5 RUNNING à 19 h 12. Vitesse à 15 min : 0,96 s par pas
réel (seuil 2,0 s) : OK.
Lien : https://dagshub.com/Mohamedaminebelasri/sawti-asr.mlflow/#/experiments/0/runs/567108e7c1574df98edfd5272721a2b4 (Model Registry `sawti-whisper-base-e4b` version 1)

Évaluation pendant l'entraînement (WER du sous-ensemble ; perte) : 0,937 (200 ; 1,190), 0,870 (400),
0,808 (600), 0,802 (800), **0,723 (1000 ; 0,825)**, puis 0,764 / 0,732 / 0,760 / 0,756 (pas 1200 à 1800) :
arrêt au pas 1800 (1,13 époque) alors que la perte baissait encore (0,722).
Choix du checkpoint (validation complète) : 1000 → 0,753 ; **1400 → 0,709 (retenu)** ; 1800 → 0,725.
Validation bruitée moyenne du retenu : 0,828.

**Choix E4 / E4b (validation propre complète, D025, D054) :** E4 0,640 contre E4b 0,709 → **E4 retenu**
(validation bruitée : 0,826 contre 0,828).

| Jeu | E4b WER [IC] | E4b CER | Gain sur E4 [IC] | Gain sur E3b [IC] |
|---|---|---|---|---|
| Propre | 0,588 [0,572–0,604] | 0,218 | −18,3 % [−21,2 ; −15,6] | −40,0 % [−44,1 ; −36,1] |
| Spontané | 0,695 [0,686–0,706] | 0,282 | −4,3 % [−7,2 ; −1,2] | −23,2 % [−25,5 ; −20,7] |
| CS | 0,712 [0,689–0,740] | 0,320 | −7,9 % [−14,0 ; −0,1] | −19,3 % [−26,8 ; −10,0] |
| Externe | 0,804 [0,793–0,817] | 0,361 | −3,7 % [−6,6 ; −0,6] | −12,3 % [−14,3 ; −10,5] |
| Bruité 20 dB | 0,617 [0,601–0,632] | 0,240 | −19,4 % [−22,6 ; −16,6] | −28,7 % [−34,8 ; −21,5] |
| Bruité 10 dB | 0,667 [0,652–0,681] | 0,284 | −15,6 % [−18,3 ; −13,4] | −20,2 % [−23,2 ; −17,2] |
| Bruité 5 dB | 0,735 [0,716–0,755] | 0,338 | −16,4 % [−19,3 ; −13,7] | −15,7 % [−19,1 ; −12,5] |
| Bruité 0 dB | 0,788 [0,771–0,811] | 0,419 | −5,2 % [−11,2 ; +1,2] | +0,4 % [−6,2 ; +7,0] |

Gain sur E0 : de 41,5 % (spontané) à 64,0 % (0 dB). Gain sur E1 v2 : de −22,3 % (propre) à +0,8 % (0 dB).
Lecture : avec lr 2e-4 et l'augmentation, l'apprentissage est lent et le WER du sous-ensemble assez
irrégulier pour que l'arrêt anticipé (patience 4) coupe à 1,13 époque : E4b est sous-entraîné. Les
deux runs LoRA avec augmentation (E4, E4b) se sont arrêtés bien plus tôt que E3b (4,65 époques).

Analyses : boucles 1 / 2 / 0 / 2 / 1 / 1 / 2 / 2 ; extraits avec du latin (CS / spontané / externe /
propre) 52 / 117 / 53 / 10 ; WER leaderboard 0,588 / 0,693 / 0,711 / 0,794 / 0,616 / 0,667 / 0,735 /
0,788. Code-switching : PIER 0,927 [0,865–0,975] ; erreur aux bascules 0,819 contre 0,693 ailleurs
(+0,126 [+0,080 ; +0,168]) ; latin produit correct 40 / 100 = 40,0 %. Extraits au-dessus de 1 après
vitesse et pitch : 2 161 sur 14 667 (14,7 %), sur 28 877 extraits augmentés.
Coûts : 2 162 688 paramètres entraînés (2,89 %), 0,95 s par pas de calcul, entraînement 2 649 s,
réévaluation finale 1 337 s, test 676 s, commande 5 488 s (1 h 31), pic GPU 2,46 Go.

### E4c (LoRA + augmentation douce, arrêt lissé) (D055)

Lancé le 02/12/2026 à 12 h 10 (commit d07fdf5) ; version 1 en file, annulée (13 h 32) puis relancée ; version 2
RUNNING à 13 h 33, finie à 17 h 37. Vitesse réelle 1,04 s par pas (seuil 2,0 s) : OK.
Lien : https://dagshub.com/Mohamedaminebelasri/sawti-asr.mlflow/#/experiments/0/runs/e5e2718b4669467b8b6570b2138250a2 (Model Registry `sawti-whisper-base-e4c` version 1)

Évaluation pendant l'entraînement (WER du sous-ensemble de 600, tous les 200 pas) : 0,957 (200), 0,692 (800),
0,606 (1600), 0,586 (2800), 0,553 (3600), 0,544 (4400), 0,534 (4800), 0,528 (5800), 0,519 (6200), 0,518 (6600),
0,514 (7200), **0,512 (7400)**, 0,531 (7600), 0,520 (7800) ; perte 1,045 → 0,525, encore en baisse à la fin.
Pas d'arrêt anticipé : 5 époques entières (7 965 pas) ; aucune évaluation au-delà de 7800. D'après cet historique, la règle
classique (patience 4) aurait arrêté au pas 2600 (meilleur 0,601 au pas 1800, puis 0,612 / 0,676 / 0,624 / 0,629).
Choix du checkpoint (validation propre / bruitée complètes) : **7400 → 0,504 / 0,690 (retenu)** ;
7200 → 0,511 / 0,695 ; 6600 → 0,510 / 0,699.

| Jeu | E4c WER [IC] | E4c CER [IC] | Gain sur E3b [IC] | Gain sur E4 [IC] | Gain sur E2 [IC] | Gain sur E5 [IC] |
|---|---|---|---|---|---|---|
| Propre | 0,390 [0,375–0,404] | 0,139 [0,132–0,147] | +7,3 % [+4,6 ; +10,2] | +21,7 % [+19,3 ; +24,0] | +23,7 % [+21,4 ; +26,1] | +6,3 % [+1,4 ; +12,4] |
| Spontané | 0,544 [0,533–0,556] | 0,209 [0,202–0,218] | +3,7 % [+1,5 ; +5,7] | +18,4 % [+16,0 ; +21,0] | +17,8 % [+15,5 ; +20,2] | +2,1 % [−0,1 ; +4,2] |
| CS | 0,564 [0,543–0,585] | 0,244 [0,232–0,259] | +5,4 % [+0,1 ; +12,7] | +14,5 % [+9,9 ; +20,7] | +20,5 % [+12,7 ; +30,7] | +3,4 % [−0,6 ; +8,8] |
| Externe | 0,705 [0,690–0,723] | 0,299 [0,287–0,316] | +1,5 % [−1,0 ; +3,6] | +9,1 % [+6,1 ; +12,2] | +8,1 % [+5,7 ; +10,3] | −0,5 % [−3,3 ; +1,7] |
| Bruité 20 dB | 0,436 [0,411–0,470] | 0,163 [0,147–0,186] | +9,0 % [+6,5 ; +11,4] | +15,6 % [+9,7 ; +19,8] | +17,9 % [+12,2 ; +22,0] | +1,3 % [−5,4 ; +5,9] |
| Bruité 10 dB | 0,497 [0,481–0,513] | 0,199 [0,190–0,208] | +10,3 % [+8,3 ; +12,5] | +13,8 % [+11,6 ; +15,8] | +16,8 % [+14,7 ; +18,8] | +8,3 % [+4,5 ; +13,5] |
| Bruité 5 dB | 0,574 [0,555–0,595] | 0,257 [0,244–0,273] | +9,7 % [+7,0 ; +12,1] | +9,1 % [+6,4 ; +11,5] | +12,7 % [+10,2 ; +14,9] | +4,0 % [+1,5 ; +6,2] |
| Bruité 0 dB | 0,680 [0,659–0,707] | 0,346 [0,327–0,369] | +14,1 % [+7,9 ; +20,1] | +9,2 % [+3,6 ; +14,8] | +7,5 % [+3,9 ; +10,1] | +4,3 % [−0,2 ; +8,5] |

Gain sur E0 : de 51,7 % (externe) à 71,5 % (20 dB). Gain sur E1 v2 : de 4,8 % (externe) à 19,3 % (10 dB).
Lecture : sur E3b, le gain est significatif sur 7 jeux sur 8 (CS à la limite, [+0,1 ; +12,7]) ; sur l'externe, l'intervalle contient 0.
E4c / E5 : meilleur (significatif) sur propre, 10 et 5 dB ; pas de différence démontrée ailleurs. L'écart E4c / E3b mélange
augmentation et règle d'arrêt (E3b, patience 4, s'est arrêté à 4,65 époques).

Analyses : boucles 0 / 3 / 0 / 5 / 1 / 1 / 0 / 2 ; extraits avec du latin (CS / spontané / externe / propre) 85 / 193 / 77 / 5 ;
WER leaderboard 0,389 / 0,541 / 0,563 / 0,686 / 0,436 / 0,497 / 0,574 / 0,680. Code-switching : PIER 0,885 [0,822–0,939] ;
erreur aux bascules 0,717 contre 0,537 ailleurs (+0,181 [+0,135 ; +0,224]) ; latin produit correct 68 / 189 = 36,0 %.
Pics au-dessus de 1 après vitesse : 1 849 / 12 663 (14,6 %), sur 127 425 extraits présentés (5 époques).
Coûts : 2 162 688 paramètres (2,89 %), 0,99 s par pas de calcul, entraînement 11 918 s, réévaluation finale 1 338 s,
test 710 s, commande 14 165 s (3 h 56), pic GPU 2,46 Go.

### E5 (phase 2 depuis les poids LoRA d'E3b, augmentation douce) (D055)

Lancé le 02/12/2026 à 12 h 10 ; version 1 (file, annulée 13 h 33) puis version 2 (file, annulée 13 h 50) ; version 3 RUNNING à
13 h 51, finie à 16 h 20. Vitesse réelle 0,97 s par pas : OK. Poids de départ vérifiés au chargement : checkpoint-6600 d'E3b, 192 tenseurs.
Lien : https://dagshub.com/Mohamedaminebelasri/sawti-asr.mlflow/#/experiments/0/runs/ce819666021f455bb155e748a64b5712 (Model Registry `sawti-whisper-base-e5` version 1)

Évaluation pendant l'entraînement (WER du sous-ensemble) : 0,535 (400), 0,536 (800), 0,531 (1200), 0,528 (1600), **0,521 (2000)**,
0,539 (2400), 0,527 (2800). 2 époques fixes (3 186 pas), sans arrêt anticipé. Les 8 checkpoints ont été réévalués (validation
propre / bruitée) : 400 → 0,530 / 0,746 ; 800 → 0,523 / 0,711 ; 1200 → 0,517 / 0,729 ; 1600 → 0,513 / 0,698 ; 2000 → 0,521 / 0,706 ;
2400 → 0,533 / 0,698 ; **2800 → 0,518 / 0,698 (retenu : meilleur bruité avec propre ≤ 0,529)** ; 3186 → 0,510 / 0,702.
Le 2400 dépasse 0,529, le 400 aussi (0,530). Les bruités de 1600, 2400 et 2800 sont presque égaux.

| Jeu | E5 WER [IC] | E5 CER [IC] | Gain sur E3b [IC] | Gain sur E4 [IC] | Gain sur E2 [IC] |
|---|---|---|---|---|---|
| Propre | 0,416 [0,392–0,450] | 0,152 [0,137–0,176] | +1,0 % [−5,9 ; +5,5] | +16,4 % [+10,3 ; +20,7] | +18,6 % [+12,6 ; +22,9] |
| Spontané | 0,556 [0,545–0,567] | 0,215 [0,207–0,223] | +1,5 % [−0,4 ; +3,6] | +16,6 % [+14,0 ; +19,6] | +16,0 % [+13,4 ; +18,6] |
| CS | 0,584 [0,556–0,620] | 0,257 [0,237–0,283] | +2,1 % [−5,0 ; +10,3] | +11,5 % [+4,7 ; +18,8] | +17,7 % [+8,4 ; +28,9] |
| Externe | 0,701 [0,690–0,715] | 0,298 [0,287–0,311] | +2,0 % [+0,1 ; +3,7] | +9,5 % [+6,8 ; +12,4] | +8,5 % [+6,5 ; +10,5] |
| Bruité 20 dB | 0,442 [0,426–0,458] | 0,162 [0,155–0,171] | +7,7 % [+4,0 ; +12,6] | +14,4 % [+11,9 ; +16,8] | +16,8 % [+14,5 ; +19,2] |
| Bruité 10 dB | 0,542 [0,517–0,576] | 0,236 [0,214–0,265] | +2,3 % [−3,3 ; +5,8] | +6,0 % [−0,2 ; +9,9] | +9,3 % [+3,8 ; +13,1] |
| Bruité 5 dB | 0,598 [0,582–0,614] | 0,268 [0,258–0,278] | +5,9 % [+4,2 ; +7,8] | +5,3 % [+3,3 ; +7,2] | +9,0 % [+7,0 ; +11,0] |
| Bruité 0 dB | 0,711 [0,686–0,740] | 0,375 [0,351–0,406] | +10,2 % [+4,3 ; +16,4] | +5,1 % [−0,4 ; +11,2] | +3,3 % [+0,2 ; +6,2] |

Gain sur E0 : de 52,0 % (externe) à 71,1 % (20 dB). Gain sur E1 v2 : de 5,3 % (externe) à 16,9 % (20 dB) (CS non significatif).
Lecture : sur E3b, gain significatif à 20, 5 et 0 dB et, de justesse, sur l'externe ([+0,1 ; +3,7]) ; pas d'écart démontré sur propre,
spontané, CS et 10 dB. Limite : biais de sélection (8 candidats) et 3 186 pas de plus qu'E3b.

Analyses : boucles 1 / 1 / 0 / 2 / 0 / 1 / 0 / 5 ; extraits avec du latin (CS / spontané / externe / propre) 83 / 203 / 98 / 4 ;
WER leaderboard 0,415 / 0,553 / 0,583 / 0,684 / 0,442 / 0,542 / 0,598 / 0,710. Code-switching : PIER 0,867 [0,799–0,930] ;
erreur aux bascules 0,750 contre 0,554 ailleurs (+0,195 [+0,138 ; +0,246]) ; latin produit correct 72 / 189 = 38,1 %.
Pics au-dessus de 1 après vitesse : 736 / 5 067 (14,5 %), sur 50 970 extraits présentés (2 époques).
Coûts : 2 162 688 paramètres (2,89 %), 0,94 s par pas de calcul, entraînement 3 838 s, réévaluation finale 3 313 s (8 checkpoints),
test 668 s, commande 8 233 s (2 h 17), pic GPU 2,46 Go.

### E4c avec un décodage amélioré (D056)

Aucun entraînement : E4c (registre v1) réévalué avec num_beams = 5, no_repeat_ngram_size = 4 (pas moins, à cause des
répétitions normales de la Darija comme « واه واه ») et max_new_tokens = 5 jetons par seconde d'audio + 10, contre le
glouton actuel (max_new_tokens 225). Source : Whisper-LM (arXiv 2503.23542), via le rapport de recherche du 01/12/2026
(gain publié de 1,85 à 4,63 points sur des Whisper adaptés, chiffres du rapport). Règle D025 : retenu seulement s'il
améliore le WER bruité moyen de la validation sans dégrader le WER propre ; test seulement s'il est retenu.
Fait le 04/12/2026 : notebook `sawti-eval-beam5` version 1 (RUNNING dès le lancement à 15 h 39, aucune relance), commit acfe1b3.
Lien : https://dagshub.com/Mohamedaminebelasri/sawti-asr.mlflow/#/experiments/0/runs/3858696542ad40c6b8d7e48b5e74365b (Model Registry inchangé).

Contrôle de départ : le modèle du registre redonne exactement 0,504 en glouton (écart 0,0000).

| Validation complète | Glouton WER | Faisceau 5 WER | Gain WER [IC] | Gain CER [IC] |
|---|---|---|---|---|
| Propre | 0,504 | 0,529 | −5,0 % [−7,4 ; −2,6] | −35,5 % [−42,5 ; −28,0] |
| Bruité 20 dB | 0,549 | 0,562 | −2,4 % [−5,6 ; +1,2] | −26,9 % [−34,2 ; −19,4] |
| Bruité 10 dB | 0,644 | 0,618 | +3,9 % [−0,6 ; +9,0] | −10,2 % [−18,2 ; −1,7] |
| Bruité 5 dB | 0,728 | 0,671 | +7,8 % [+3,8 ; +12,2] | −1,9 % [−9,0 ; +5,4] |
| Bruité 0 dB | 0,837 | 0,736 | +12,1 % [+7,8 ; +16,7] | +6,6 % [+0,5 ; +12,9] |
| Bruité (moyenne) | 0,690 | 0,647 | — | — |

**Décision (D025) : non retenu** : le WER bruité moyen baisse (0,690 → 0,647) mais le WER propre monte (0,504 → 0,529).
**Le test n'a pas été mesuré.** E4c reste évalué en glouton.

Analyse (validation) : le faisceau supprime des mots. Délétions 0,054 → 0,173 (propre) et 0,088 → 0,213 (0 dB) ;
insertions 0,053 → 0,033 (propre) et 0,148 → 0,035 (0 dB) ; substitutions en baisse (0,397 → 0,324). Les prédictions
ont 14 % de mots en moins que la référence (glouton : autant). Boucles (prédiction > 3 fois la référence) : 1 / 2 / 3 /
9 / 7 en glouton contre 1 / 1 / 1 / 1 / 1 en faisceau. Extraits avec du latin (propre) : 178 → 150. La perte grandit
avec le débit de parole : caractères prédits / référence 1,02 sous 1,5 mot/s, 0,79 entre 2,5 et 3,5 mots/s, 0,71
au-delà (glouton : 0,95 à 1,02) ; ex. 12 s, 44 mots en référence, 23 en faisceau.
Cause probable (confiance moyenne, non isolée) : le plafond de 5 jetons par seconde + 10 est trop bas pour la Darija
parlée vite écrite en arabe (plusieurs jetons par mot) et coupe les extraits denses ; le gain en fort bruit vient
surtout de la disparition des insertions et des boucles.
Coûts : glouton validation propre 82 s, bruitée 335 s ; faisceau validation complète 703 s (1,7 fois le glouton) ;
commande 1 161 s ; pic GPU 1,89 Go. Tableau `analyses/analyse_validation_glouton_beam5.csv` dans MLflow.

#### Second essai : faisceau avec le plafond du glouton (225 jetons) (D056)

Accepté par Amine le 05/12/2026 pour isoler la cause : même faisceau (num_beams = 5, no_repeat_ngram_size = 4), seul le
plafond change (225 jetons fixes, comme le glouton). Même règle D025. Notebook `sawti-eval-beam5-cap225` : versions 1 et 2
en file plus de 15 min, annulées sur kaggle.com (13 h 07, 13 h 25) et relancées (règle 13) ; version 3 RUNNING à 13 h 26,
finie à 14 h 25. Commit f4857a3.
Lien : https://dagshub.com/Mohamedaminebelasri/sawti-asr.mlflow/#/experiments/0/runs/b8db198ed6d94b5db866afb8ca36b891 (Model Registry inchangé).

Contrôle de départ : 0,504 en glouton (écart 0,0000).

| Validation complète | Glouton WER | Faisceau-225 WER | Gain WER [IC] | Gain CER [IC] |
|---|---|---|---|---|
| Propre | 0,504 | 0,470 | +6,8 % [+5,2 ; +8,4] | +9,7 % [+6,5 ; +13,3] |
| Bruité 20 dB | 0,549 | 0,508 | +7,4 % [+5,1 ; +10,2] | +10,6 % [+6,6 ; +14,8] |
| Bruité 10 dB | 0,644 | 0,575 | +10,7 % [+6,7 ; +15,5] | +16,0 % [+10,5 ; +22,1] |
| Bruité 5 dB | 0,728 | 0,637 | +12,6 % [+8,7 ; +16,8] | +17,9 % [+12,1 ; +23,4] |
| Bruité 0 dB | 0,837 | 0,715 | +14,6 % [+10,6 ; +19,1] | +19,6 % [+14,6 ; +24,9] |
| Bruité (moyenne) | 0,690 | 0,609 | — | — |

**Décision (D025) : retenu** (bruité 0,690 → 0,609 et propre 0,504 → 0,470). Le test a donc été mesuré, une seule fois.

| Test | E4c faisceau-225 WER [IC] | CER [IC] | E4c glouton WER | Gain sur E4c glouton [IC] | Gain CER [IC] | Gain sur E1 v2 [IC] |
|---|---|---|---|---|---|---|
| Propre | 0,364 [0,349–0,379] | 0,125 [0,119–0,133] | 0,390 | +6,6 % [+5,0 ; +8,1] | +9,7 % [+7,8 ; +11,5] | +24,3 % [+22,0 ; +26,8] |
| Spontané | 0,514 [0,507–0,522] | 0,190 [0,185–0,195] | 0,544 | +5,5 % [+4,1 ; +7,1] | +9,2 % [+6,7 ; +12,1] | +15,6 % [+14,0 ; +17,3] |
| CS | 0,541 [0,519–0,563] | 0,236 [0,223–0,252] | 0,564 | +4,1 % [+1,9 ; +6,2] | +3,3 % [+0,9 ; +5,6] | +12,6 % [+9,5 ; +16,3] |
| Externe | 0,655 [0,647–0,664] | 0,260 [0,255–0,265] | 0,705 | +7,1 % [+5,4 ; +9,3] | +13,2 % [+9,6 ; +17,2] | +11,5 % [+10,3 ; +13,1] |
| Bruité 20 dB | 0,394 [0,379–0,409] | 0,138 [0,132–0,146] | 0,436 | +9,6 % [+5,6 ; +15,1] | +15,0 % [+8,3 ; +24,3] | +25,8 % [+23,7 ; +28,0] |
| Bruité 10 dB | 0,455 [0,439–0,471] | 0,175 [0,167–0,184] | 0,497 | +8,5 % [+7,0 ; +10,0] | +11,8 % [+9,8 ; +13,9] | +26,1 % [+24,0 ; +28,3] |
| Bruité 5 dB | 0,524 [0,508–0,542] | 0,226 [0,216–0,236] | 0,574 | +8,7 % [+6,8 ; +10,7] | +12,1 % [+9,2 ; +16,1] | +25,1 % [+22,3 ; +28,2] |
| Bruité 0 dB | 0,624 [0,609–0,642] | 0,302 [0,292–0,314] | 0,680 | +8,3 % [+6,1 ; +11,2] | +12,7 % [+8,6 ; +17,7] | +21,4 % [+18,1 ; +25,6] |

Lecture : gain significatif sur les 8 jeux (bootstrap apparié, mêmes extraits). Le gain sur E1 v2 mélange modèle et
décodage (E1 v2 est mesuré en glouton) ; pour comparer les modèles entre eux, garder les chiffres en glouton.

Analyse (validation) : avec 225 jetons, le faisceau ne coupe plus. Les prédictions ont autant de mots que la
référence (0,997 sur le propre, contre 0,86 au 1er essai et 0,999 en glouton), et les délétions ne montent plus (0,054 →
0,051 propre ; 0,088 → 0,094 à 0 dB). Le gain vient des substitutions (0,397 → 0,371 propre) et des insertions en bruit
(0,148 → 0,055 à 0 dB). Caractères prédits / référence par débit de parole : 1,03 / 1,02 / 0,99 / 0,95 (glouton 1,02 / 1,02 /
1,00 / 0,95 ; 1er essai 1,02 / 0,96 / 0,79 / 0,71). **La perte du 1er essai venait donc du plafond de 5 jetons/s + 10.**
Boucles validation (propre, 20, 10, 5, 0 dB) : glouton 1 / 2 / 3 / 9 / 7, faisceau 1 / 1 / 1 / 1 / 1.
Test : boucles 0 / 0 / 0 / 0 / 0 / 0 / 0 / 1 (glouton 0 / 3 / 0 / 5 / 1 / 1 / 0 / 2) ; extraits avec du latin (CS / spontané /
externe / propre) 69 / 148 / 66 / 3 (glouton 85 / 193 / 77 / 5). Mots prédits / référence sur l'externe : 0,873.
Code-switching (test CS) : PIER 0,877 [0,813–0,938] (glouton 0,885) ; erreur aux bascules 0,723 contre 0,508 ailleurs
(+0,215 [+0,164 ; +0,259]) ; latin produit correct 68 / 134 = 50,7 % (glouton 68 / 189 = 36,0 %) : le faisceau écrit
moins de latin, aussi juste en nombre, sans mieux reconnaître les mots français (PIER inchangé à l'IC près).
Coûts : glouton validation propre 83 s, bruitée 341 s ; faisceau validation complète 973 s (2,3 fois le glouton) ; test en
faisceau 1 484 s (2,1 fois les 710 s du glouton) ; commande 3 031 s ; pic GPU 1,95 Go.
Limites : deux décodages comparés sur la même validation (léger biais de sélection ; le test n'a servi à aucun choix).
Analyses dans MLflow (ajoutées le 16/12/2026) : `analyses/analyse_test_glouton_beam5_cap225.csv` et
`analyses/analyse_validation_glouton_beam5_cap225.txt`.

### Modèle « production » (D025, sur la validation)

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

Règle D025 (meilleur WER bruité, ≤ 1 point de perte sur le propre, sur la validation seulement) : **E4c** (0,690 contre 0,698 pour E5 et
0,734 pour E3b), qui a aussi le meilleur WER propre (0,504). Revérifié le 02/12/2026 : E4c remplace E3b (E3b restait inchangé avec E4b).
L'écart E4c / E5 sur la validation (0,008) n'a pas d'intervalle de confiance : les prédictions de validation ne sont pas enregistrées.
Le test n'a pas servi au choix. Limite : E4c a une autre règle d'arrêt qu'E3b, et plusieurs modèles et checkpoints sont comparés sur la
même validation (biais de sélection).
Décodage (D056, 05/12/2026) : E4c est désormais évalué en faisceau 5 + anti-répétition 4-grammes + plafond 225 jetons
(validation 0,470 / 0,609 ; test propre 0,364, externe 0,655). Le choix du modèle ci-dessus reste fait en glouton.

### Démo HITL (D058)

Fait le 16/12/2026 sur le PC (Ryzen 5 5600H, CPU seulement). E4c (registre v1), décodage glouton, fp32.
Calibration par température sur le sous-ensemble fixe de 600 extraits de validation (empreinte vérifiée ; rien sur le test).
Lien : https://dagshub.com/Mohamedaminebelasri/sawti-asr.mlflow/#/experiments/0/runs/d5c416498e5045099016f03812b6fdf8
(`analyses/calibration_resume.json`, `calibration_mots.csv`, `calibration_nll.csv`, `calibration_couleurs.csv` ;
`predictions/calibration_predictions.csv`).

| Mesure (600 extraits de validation) | Avant (T = 1) | Après (T = 0,982) |
|---|---|---|
| NLL des jetons de référence (17 312 jetons, passage forcé) | 0,7224 | 0,7219 |
| ECE de la confiance par mot (6 271 mots, 15 cases) | 0,132 | 0,140 |
| Confiance moyenne par mot | 0,674 | 0,682 |
| Précision des mots (alignement jiwer, normalisation du projet) | 0,542 | 0,542 |

Contrôle : WER glouton sur CPU 0,512 (CER 0,226), égal au WER d'E4c sur ce sous-ensemble au pas 7400 (0,512).
Lecture : T ≈ 1 : au niveau des jetons, E4c est déjà bien calibré. La confiance PAR MOT (minimum des jetons)
reste trop haute (0,68 contre 0,54 de mots justes) et la température ne la corrige pas (ECE 0,132 → 0,140) :
l'écart vient du passage jeton → mot et des sorties gloutonnes, pas de l'échelle des logits. T est gardée (règle
fixée avant la mesure) et la limite est notée.

| Couleur (après calibration) | Mots | Mots justes | Confiance moyenne |
|---|---|---|---|
| Vert (≥ 0,80) | 2 674 | 82,9 % | 0,937 |
| Orange (0,50 à 0,80) | 1 828 | 46,6 % | 0,645 |
| Rouge (< 0,50) | 1 769 | 18,5 % | 0,334 |

Les couleurs trient bien les mots (82,9 % / 46,6 % / 18,5 % de mots justes), même si la confiance est trop haute
dans chaque couleur. Phrases « à revoir » (seuil 0,50 ou alerte) : 414 / 600 = 69 % ; alertes : boucle 3,
longueur 0, latin 72. Seuils et alertes fixés avant la mesure (validés par Amine), non réglés ensuite.
Coût de la calibration : 1 638 s pour 600 extraits (2,73 s par extrait : glouton + passage forcé ; chronométrage
sur 20 extraits : 1,95 s par extrait).

Bout en bout (3 audios de validation : propre 5,4 s, bruité 10 dB 5,4 s (même phrase), code-switching 5,6 s) :

| Audio | Score | À revoir | Alertes | WER texte du modèle / correction | Calcul (Docker) |
|---|---|---|---|---|---|
| Propre | 0,496 | oui | — | 0,30 | 2,6 s (1er appel) |
| Bruité 10 dB | 0,484 | oui | — | 0,40 | 1,5 s |
| Code-switching | 0,374 | oui | latin | 0,43 | 1,7 s |

Même texte et même score avec et sans Docker. Temps de réponse : Docker 1,6 à 2,7 s par audio ; sans Docker 3,7 à
3,9 s (1,6 à 1,8 s de calcul + environ 2 s d'attente fixe, probablement la résolution de `localhost` sous Windows,
non vérifié). RAM au pic pendant le test : conteneur API 433 Mo, conteneur Gradio 231 Mo (WSL limité à 4 Go) ;
sans Docker : processus API 867 Mo, Gradio 183 Mo. Images : API 1,7 Go, Gradio 672 Mo.
Validation bruitée reconstruite sous Windows (ESC-50 folds 1-4) : extraits identiques au jeu figé 841 / 631 / 458 /
360 sur 1 361 (20 / 10 / 5 / 0 dB), même texte, même bruit, même durée ; écart probable d'arrondi au
rééchantillonnage d'ESC-50 (non vérifié). La démo n'utilise qu'un extrait identique.

Présentation refaite le 16/12/2026 (logique, seuils et base inchangés) : thème sombre, mots en pastilles,
jauge du score, onglet « Historique » (GET /history), Swagger sombre groupé par tags, tout servi en local.
Légende de l'interface : précision des mots par couleur sur la validation, lue dans
`eval/hitl/calibration_couleurs.csv` (versionné, produit par `scripts/hitl/calibrate_hitl.py` à partir de
`calibration_mots.csv` ; mêmes valeurs que le run MLflow `d5c416498e5045099016f03812b6fdf8`) :

| Couleur | Mots | Précision | Confiance moyenne |
|---|---|---|---|
| vert | 2 674 | 82,9 % | 0,937 |
| orange | 1 828 | 46,6 % | 0,645 |
| rouge | 1 769 | 18,5 % | 0,334 |

Nouveau test de bout en bout (mêmes 3 audios, mêmes textes et scores qu'avant : 0,496 / 0,374 / 0,484) :

| Mode | Temps de réponse par audio | RAM au pic |
|---|---|---|
| Sans Docker (adresse 127.0.0.1) | 1,49 à 2,13 s | non mesurée cette fois |
| Docker, CDN bloqués dans les conteneurs | 1,41 à 2,18 s | API 463 Mo, Gradio 130 Mo |

Avec `127.0.0.1` au lieu de `localhost`, l'attente fixe d'environ 2 s du mode sans Docker disparaît : elle venait
bien de la résolution de `localhost` (mesure indirecte). Test hors ligne : dans les conteneurs, cdn.jsdelivr.net,
unpkg.com, fonts.googleapis.com, fonts.gstatic.com, cdnjs.cloudflare.com, huggingface.co et api.gradio.app
pointent vers 0.0.0.0 (CDN injoignable vérifié depuis le conteneur) ; dans le navigateur, l'interface fait
106 requêtes et Swagger 6, toutes vers 127.0.0.1 ; polices Inter et IBM Plex Sans Arabic chargées.

### Analyse d'E3 et nouveau plan pour LoRA (D052)

- E3 (lr 1e-3) s'est arrêté à 1,76 époque, avec un WER du sous-ensemble très instable (0,638 → 0,762
  → 0,649 aux pas 2400, 2600, 2800) alors que la perte de validation baissait encore (0,733 → 0,715 → 0,699).
- Causes probables : (1) lr 1e-3 trop fort pour Whisper-base : chez Nareddy et al. 2025, 1e-3 est
  optimal pour Medium et Small mais « entraîne parfois une dégradation » pour Base et Tiny (indice
  faible : sur Base, 1e-3 reste le meilleur pour la plupart de leurs normalisations) ; LoRA devient
  instable sans un lr approprié, et un rang plus élevé est plus sensible au lr (He et al. 2024,
  section 3.3, Finding 3 : au rang 8, 1e-3 donne le meilleur résultat ; aux rangs plus hauts, un lr plus
  bas stabilise ; étude sur du texte, T5 sur SuperNI). (2) Le WER de validation peut remonter alors que la
  perte baisse, ce qui déclenche l'arrêt anticipé trop tôt (déjà vu sur E1 v1).
- Décision : même règle d'arrêt pour toutes les expériences (patience 4 sur le WER) ; seul le lr de
  LoRA est revu : E3b 5e-4, E3c 2e-4, en parallèle. Le meilleur des trois (sur la validation propre
  complète, jamais le test) sert pour E4. E3 reste dans le rapport.

### Tableau qualité / coût (D028)

| Expérience | Paramètres entraînés | WER propre | WER CS | WER 0 dB | Entraînement | s/pas | Pic GPU |
|---|---|---|---|---|---|---|---|
| E0 | 0 | 1,336 | 1,405 | 2,190 | — | — | 0,51 Go |
| E1 v1 | 71,8 M (98,9 %) | 0,542 | 0,698 | 0,875 | 4 239 s (1 800 pas) | ≈ 2,0 (avant D048) | 3,09 Go |
| **E1 v2** | 71,8 M (98,9 %) | **0,481** | **0,619** | **0,794** | 4 740 s (4 600 pas) | 0,69 | 3,09 Go |
| E3 | 2,16 M (2,89 %) | 0,517 | 0,660 | 0,799 | 4 113 s (2 800 pas) | 1,03 | 2,46 Go |
| **E3b** (lr 5e-4) | 2,16 M (2,89 %) | **0,420** | **0,597** | 0,792 | 10 579 s (7 400 pas) | 1,00 | 2,46 Go |
| E3c (lr 2e-4) | 2,16 M (2,89 %) | 0,458 | 0,620 | 0,771 | 7 950 s (5 600 pas) | 0,99 | 2,46 Go |
| E2 (full FT + aug.) | 71,8 M (98,9 %) | 0,511 | 0,710 | **0,735** | 4 048 s (4 000 pas) | 0,70 | 3,09 Go |
| E4 (LoRA + aug.) | 2,16 M (2,89 %) | 0,497 | 0,660 | 0,749 | 3 881 s (2 800 pas) | 0,96 | 2,46 Go |
| E4b (LoRA lr 2e-4 + aug.) | 2,16 M (2,89 %) | 0,588 | 0,712 | 0,788 | 2 649 s (1 800 pas) | 0,95 | 2,46 Go |
| **E4c** (LoRA + aug. douce) | 2,16 M (2,89 %) | **0,390** | **0,564** | **0,680** | 11 918 s (7 965 pas) | 0,99 | 2,46 Go |
| E5 (E3b + phase 2) | 2,16 M (2,89 %) | 0,416 | 0,584 | 0,711 | 3 838 s (3 186 pas, après ceux d'E3b) | 0,94 | 2,46 Go |

## 6. Analyses

### Boucles (prédictions plus de 3 fois plus longues que la référence)

| Jeu | E0 | E1 v1 | E1 v2 | E3 |
|---|---|---|---|---|
| Propre | 32 | 0 | 0 | 0 |
| Spontané | 83 | 3 | 5 | 2 |
| CS | 20 | 1 | 1 | 0 |
| Externe | 149 | 4 | 2 | 2 |
| Bruité 20 / 10 / 5 / 0 dB | 50 / 62 / 73 / 106 | 3 / 2 / 3 / 10 | 0 / 0 / 3 / 3 | 0 / 0 / 3 / 3 |

### Latin dans les prédictions (nombre d'extraits)

| Jeu | Références avec latin | E0 | E1 v1 | E1 v2 | E3 |
|---|---|---|---|---|---|
| CS | 194 / 194 | 3 | 66 | 69 | 65 |
| Spontané | 194 / 1 953 | 15 | 141 | 177 | 168 |
| Externe | 1 / 2 090 | 17 | 52 | 94 | 67 |
| Propre | 0 / 2 000 | 16 | 9 | 8 | 9 |
| Bruité 20 / 10 / 5 / 0 dB | 0 / 2 000 | 14 / 16 / 12 / 7 | 7 / 12 / 7 / 6 | 16 / 17 / 15 / 12 | 13 / 10 / 11 / 8 |

Le fine-tuning apprend à écrire le français en latin, mais en met aussi là où la référence n'en a
pas (test externe : 94 extraits pour E1 v2, contre 1 référence avec du latin).

### WER « leaderboard » (D042)

Normalisation de l'Open Universal Arabic ASR Leaderboard (`eval.py`, recopiée telle quelle ;
le dépôt ne déclare aucune licence). Le latin n'y est PAS mis en minuscules ; la ponctuation est
supprimée sans espace.

| Jeu | E0 (notre WER) | E1 v1 (notre WER) | E1 v2 [IC] (notre WER) | E3 [IC] (notre WER) |
|---|---|---|---|---|
| Propre | 1,334 (1,336) | 0,542 (0,542) | 0,480 (0,481) | 0,517 (0,517) |
| Spontané | 1,184 (1,189) | 0,643 (0,645) | 0,607 [0,595–0,620] (0,609) | 0,644 [0,634–0,656] (0,646) |
| CS | 1,406 (1,405) | 0,696 (0,698) | 0,618 [0,592–0,651] (0,619) | 0,658 [0,637–0,679] (0,660) |
| Externe | 1,487 (1,461) | 0,765 (0,776) | 0,727 [0,715–0,742] (0,741) | 0,760 [0,749–0,772] (0,771) |
| Bruité 20 / 10 / 5 / 0 dB | 1,528 / 1,659 / 1,783 / 2,188 | 0,602 / 0,672 / 0,745 / 0,874 | 0,532 / 0,616 / 0,699 / 0,794 | 0,569 / 0,644 / 0,714 / 0,799 |

CER leaderboard : E1 v1 0,199 / 0,251 / 0,306 / 0,341 / 0,235 / 0,289 / 0,354 / 0,500 ; E1 v2 0,179 /
0,238 / 0,278 / 0,315 / 0,202 / 0,258 / 0,330 / 0,452 ; E3 0,188 / 0,255 / 0,294 / 0,337 / 0,218 /
0,277 / 0,358 / 0,466. Écart au plus 0,026 avec notre WER. Notre test MoulSot a 1 953 extraits, contre 1 962 chez
VoxaPlus (9 extraits en latin seul retirés, D012) : comparaison pas exacte.

### Code-switching : PIER et bascules (D040)

test_cs_moulsot : 194 extraits, 4 626 mots, dont 399 latins et 711 aux bascules.
PIER = erreurs sur les mots latins de la référence / nombre de ces mots (Ugan et al. 2025) ;
insertions rattachées au mot de référence suivant (convention).

| Mesure | E0 | E1 v1 | E1 v2 | E3 |
|---|---|---|---|---|
| WER | 1,405 [1,232–1,587] | 0,698 [0,642–0,798] | 0,619 [0,593–0,652] | 0,660 [0,639–0,681] |
| PIER (mots latins) | 1,852 [1,003–3,050] | 0,902 [0,840–0,963] | 0,892 [0,832–0,949] | 0,982 [0,920–1,048] |
| Erreur sur les mots arabes | 1,363 | 0,678 [0,615–0,788] | 0,592 [0,565–0,630] | 0,628 [0,607–0,650] |
| Erreur aux bascules | 1,703 | 0,768 [0,722–0,809] | 0,736 [0,692–0,774] | 0,812 [0,767–0,852] |
| Erreur ailleurs | 1,351 | 0,685 [0,620–0,803] | 0,598 [0,569–0,636] | 0,632 [0,611–0,654] |
| Écart bascules − ailleurs | +0,353 [−0,287 ; +1,214] | +0,083 [−0,044 ; +0,166] | +0,138 [+0,081 ; +0,185] | +0,179 [+0,130 ; +0,220] |
| Part de latin dans la prédiction | 0,1 % (5 mots) | 3,1 % [2,2–4,2] | 3,3 % [2,5–4,3] | 3,1 % [2,4–4,0] |
| Latin produit correct | 0 / 5 | 54 / 142 = 38,0 % [26,0–50,7] | 59 / 147 = 40,1 % [28,6–51,7] | 39 / 133 = 29,3 % [20,2–39,2] |

(Part de latin dans la référence : 8,6 %.)
Lecture : tous les modèles fine-tunés se trompent nettement plus sur les mots français que sur
l'ensemble (PIER 0,89 à 0,98 contre WER 0,62 à 0,70). Pour E1 v2 et E3, l'erreur aux bascules est
significativement plus haute qu'ailleurs (IC au-dessus de 0). E3 (LoRA) a le PIER le plus haut et
produit le latin le moins juste.
Limite : un mot emprunté au français mais écrit en arabe (D002) compte comme mot arabe.

## 7. État de l'art

À rédiger à partir des sources de la section 12 :
- modèles Darija : MoulSot v0.3 (atlasia), VoxaPlus ;
- grands modèles ASR multilingues : Qwen3-ASR ;
- évaluation : Open Universal Arabic ASR Leaderboard (normalisation), PIER pour le code-switching ;
- confiance et Human-in-the-Loop : confiance avec Whisper, confiance par mot, sur-confiance en
  milieu bruité ; hallucinations de Whisper ;
- augmentation : sources de D020.

## 8. Infrastructure et coûts

- GitHub public (code), DagsHub (serveur MLflow), Hugging Face (dataset privé), Kaggle piloté par
  l'API depuis l'agent de code ; jetons dans un dataset Kaggle privé `sawti-secrets` (D021, D022).
- Kaggle : 2 GPU T4 de 16 Go par session, un seul utilisé (D037) ; quota 30 h GPU par semaine.
- Versions figées (D029) : torch 2.11.0, transformers 4.57.6, datasets 3.6.0, peft 0.21.2,
  librosa 0.11.0, mlflow 3.18.0, audiomentations 0.43.1, numpy 2.1.3.
- Traçabilité : chaque run MLflow enregistre le commit Git exact (tag `mlflow.source.git.commit`) et la config complète (paramètres aplatis, options de la ligne de commande comprises).

  | Run | Run MLflow | Commit |
  |---|---|---|
  | E0 v15 | `440665a4cfb348a0ab6aa139841c0ba8` | c0f7093 |
  | Essai E1 v18 | `857f5386b6bc44bca467d3cdef83a3cc` | 1d04b4c |
  | E1 v1 (v19) | `8b4be50ad1a544489de8f105771c9da1` | 4384c38 |
  | Diagnostic de vitesse v21 | `3160a48d469f49baa53e968d57431d0f` | a660fb8 |
  | Vérification de vitesse v23 | `a0cc7fe485d746278359644886f13363` | f0a456b |
  | E1 v2 (v29) | `4a70b166567f4e35899abe3ad8d62567` | efe8a1d |

- Suivi : MLflow (paramètres, métriques, IC, coûts, prédictions des 8 tests en artefacts,
  tableaux d'analyse), Model Registry pour le modèle retenu.
- Coûts en argent : Kaggle 0 $ ; Colab Pro 10 $ (un mois, Whisper small) (D028).
- Vitesse (D048) : 0,68 s par pas sur T4 après correction ; une expérience complète au maximum
  environ 3 h. Essai court E1 : pic GPU 2,59 Go ; E1 v1 : 3,09 Go.
- PC d'Amine (D045) : RTX 3050 4 Go, pour la démo HITL, Docker et les petits tests seulement.
- Documentation (D062) : site MkDocs + Material (`mkdocs.yml`, pages dans `docs/`), publié sur Read the Docs
  (adresse à confirmer) ; référence du code générée depuis les docstrings sans importer torch.

## 9. Problèmes rencontrés et solutions

| Problème | Constat | Solution | Décision |
|---|---|---|---|
| Bug du silence dans le bruit | 337 extraits bruités sur 8 000 sans aucun bruit (clips ESC-50 finis par du silence) | silence retiré au chargement, morceaux trop faibles refusés ; 0 extrait sans bruit après | D016 |
| File d'attente Kaggle | versions 16, 20 (1 h 40), 22, 24, 25 bloquées en QUEUED | annulation sur kaggle.com et relance ; règle automatique, d'abord 5 min et abandon à t + 30 min, puis assouplie (relance après 15 min, au plus 8 relances, arrêt à t + 2 h : annuler trop souvent remet peut-être en fin de file) ; `scripts/kaggle/kaggle_watch.py` | D049 |
| torchao | torchao 0.10 de Kaggle refusé par peft 0.21.2 (LoRA bloqué, version 17) | désinstallé dans le notebook | D029 |
| GPU visibles | 2 T4 visibles : le Trainer répartit le modèle, et les tests échouent avec le garde-fou | un seul GPU dans `scripts/train/train.py` ; GPU masqués pendant les tests (`tests/conftest.py`) | D037 |
| Lenteur MLflow | 2,0 s par pas au lieu de 0,65 s : envoi synchrone à DagsHub à chaque pas | envoi tous les 25 pas : 0,68 s par pas | D048 |
| Arrêt anticipé trop tôt | E1 v1 arrêté à 1,13 époque, WER du sous-ensemble instable | patience 4 | D047 |
| Secrets Kaggle | se détachent à chaque push par l'API | dataset privé `sawti-secrets` | D021 |
| Sessions parallèles | commits mélangés, deux versions Kaggle lancées en même temps | rôles séparés, un fichier par commit | D022 |

## 10. Limites

- Licence de MoulSot-Full non déclarée (audio YouTube, transcriptions Gemini) : rien n'est publié ;
  modèle privé dans le Model Registry, dataset privé (D006).
- Références MoulSot produites par Gemini, pas par des humains ; test CS petit (194) (D013).
- Casablanca écrit le français en arabe : notre modèle y est pénalisé ; regarder surtout le CER (D014).
- Défauts de données gardés (D019) ; niveaux très différents selon les locuteurs (D043, D044).
- PIER : convention pour les insertions ; mots empruntés écrits en arabe comptés comme arabes (D040).
- Une seule graine par expérience (coût GPU, D040).
- E4c : règle d'arrêt différente de celle d'E3b (pas d'arrêt avant 3 époques, WER lissé, D055) : le gain
  d'E4c sur E3b (de +1,5 % sur l'externe à +14,1 % à 0 dB) mélange l'effet de l'augmentation douce et celui
  de la nouvelle règle d'arrêt (E4c a fait 5 époques complètes ; E3b s'est arrêté à 4,65). Un E3b relancé
  avec la nouvelle règle d'arrêt (sans augmentation) permettrait de séparer les deux effets (bonus, non lancé). E5 compare environ 8 checkpoints sur la
  même validation (biais de sélection) et a reçu plus de pas d'entraînement qu'E3b.
- Arrêt anticipé sur le WER du sous-ensemble de 600 : E3 et E4 se sont arrêtés à 1,76 époque alors que
  la perte baissait encore ; la comparaison E4 / E3b mélange l'effet de l'augmentation et celui de
  l'arrêt anticipé (même règle pour toutes les expériences, D047, D052). E4b (lr 2e-4) s'est arrêté
  encore plus tôt (1,13 époque) : avec l'augmentation, l'arrêt sur le WER du sous-ensemble coupe LoRA
  avant la convergence (perte encore en baisse).
- La normalisation du leaderboard vient d'un dépôt sans licence déclarée (D042).
- Comparaison LoRA / full fine-tuning : 3 lr testés pour LoRA (1e-3, 5e-4, 2e-4 ; choix sur la validation,
  D052) contre un seul pour le full fine-tuning (1e-5, D004). La comparaison avantage donc un peu LoRA
  (E3b, E4) face à E1 v2 et E2.

### Limite : le français (D057)

Décision D057 : la convention D002 reste (Darija en lettres arabes, français en lettres latines). Les modèles
se trompent nettement plus sur les mots français que sur le reste ; c'est une limite du projet.
Tous les chiffres viennent du jeu `test_cs_moulsot` (194 extraits, 4 626 mots dont 399 latins, soit 8,6 % de latin
dans la référence ; source : section « Code-switching : PIER et bascules (D040) » ci-dessus).

| Mesure (test CS) | E1 v2 (glouton) | E4c glouton | E4c faisceau-225 |
|---|---|---|---|
| WER du jeu | 0,619 [0,593–0,652] | 0,564 [0,543–0,585] | 0,541 [0,519–0,563] |
| PIER (mots latins) | 0,892 [0,832–0,949] | 0,885 [0,822–0,939] | 0,877 [0,813–0,938] |
| Mots latins produits / mots latins de la référence | 147 / 399 | 189 / 399 | 134 / 399 |
| Part de latin dans la prédiction (référence : 8,6 %) | 3,3 % [2,5–4,3] | non notée | non notée |
| Latin produit correct | 59 / 147 = 40,1 % | 68 / 189 = 36,0 % | 68 / 134 = 50,7 % |
| Erreur aux bascules / ailleurs | 0,736 / 0,598 | 0,717 / 0,537 | 0,723 / 0,508 |

Sources : E1 v2, tableau de la section D040 ; E4c glouton, section « E4c (LoRA + augmentation douce, arrêt
lissé) (D055) » (WER du tableau, PIER, bascules, latin produit) ; E4c faisceau-225, section « Second essai : faisceau
avec le plafond du glouton (225 jetons) (D056) » et run MLflow `b8db198ed6d94b5db866afb8ca36b891`
(`analyses/analyse_test_glouton_beam5_cap225.csv`). Le dénominateur de « latin produit correct » est le nombre de mots
latins produits.

Lecture : le PIER reste autour de 0,88 à 0,89 pour tous ces modèles, bien au-dessus du WER du jeu (0,54 à 0,62) :
ni LoRA, ni l'augmentation, ni le faisceau n'ont amélioré la reconnaissance des mots français (les IC se chevauchent).
Les modèles écrivent moins de latin que la référence ; le faisceau en écrit encore moins, mais plus juste. L'erreur aux
bascules arabe ↔ latin reste plus haute qu'ailleurs.
Pourquoi on ne change pas la convention : le cahier des charges demande le code-switching et son évaluation ; tout
écrire en arabe obligerait à refaire les données, les jeux de test figés et tous les entraînements avant la semaine 13.
Limites de la mesure : petit jeu (194 extraits) ; références produites par Gemini (D013) ; un mot emprunté écrit
en arabe compte comme arabe (D040).

## 11. Perspectives

- Pseudo-étiquetage : un gros modèle transcrit de l'audio non étiqueté pour entraîner le petit
  (comme VoxaPlus).
- Whisper small sur E0 + la meilleure configuration (D033).
- En S12 : évaluer MoulSot v0.3 et VoxaPlus sur notre test MoulSot ; fiche du modèle ; vérifier
  l'oubli du français après fine-tuning (D042).
- Human-in-the-Loop : confiance par mot, calibration par température, boucles envoyées à un humain,
  AUC (D041).
- Notebooks reproductibles (D046, réservée, consigne de l'encadrant) ; un notebook dédié à l'augmentation
  en S12 (extraits avant et après, spectrogrammes, preuve qu'elle ne touche ni la validation ni le test).
- Réverbération (réponses impulsionnelles de salles) : non ajoutée, car nos jeux de test n'en contiennent
  pas ; piste pour un usage réel (Ko et al. 2017, cité par Huh et al. 2023).

## 12. Sources

Modèles et évaluation :
- MoulSot v0.3 (atlasia) : https://huggingface.co/atlasia/moulsot.v0.3 (Apache-2.0).
- MoulSot-Full (atlasia) : https://huggingface.co/datasets/atlasia/MoulSot-Full (licence non déclarée).
- VoxaPlus : https://huggingface.co/Nmaghura/VoxaPlus (page non lisible sans connexion le 30/11/2026).
- Qwen3-ASR Technical Report (Shi et al.) : https://arxiv.org/abs/2601.21337
- PIER: A Novel Metric for Evaluating What Matters in Code-Switching (Ugan et al. 2025) : https://arxiv.org/abs/2501.09512
- Open Universal Arabic ASR Leaderboard (Wang et al.) : https://arxiv.org/abs/2412.13788 ; dépôt :
  https://github.com/Natural-Language-Processing-Elm/open_universal_arabic_asr_leaderboard

Confiance et Human-in-the-Loop :
- Adopting Whisper for Confidence Estimation (Aggarwal et al.) : https://arxiv.org/abs/2502.13446
- An evaluation of word-level confidence estimation for end-to-end automatic speech recognition (Oneata et al.) : https://arxiv.org/abs/2101.05525
- Identifying and Calibrating Overconfidence in Noisy Speech Recognition (Huo et al.) : https://arxiv.org/abs/2509.07195
- From Text Metrics to Model Internals: A Study of Whisper ASR Hallucination Detection (Jasiński et al.) : https://arxiv.org/abs/2606.23060

Augmentation (D020, D053, D055) :
- Improving Noise Robustness of an End-to-End Neural Model for Automatic Speech Recognition (Balam et al. 2020, QuartzNet) : https://arxiv.org/abs/2010.12715 (tableau 3 : probabilité d'augmentation et WER propre)
- A Comparison of Speech Data Augmentation Methods Using S3PRL Toolkit (Huh et al. 2023) : https://arxiv.org/abs/2303.00510 (tableau 2 : test d'origine plus mauvais après vitesse ou bruit, meilleur après SpecAugment)
- Ko et al. 2015, perturbation de vitesse (×0,9 / 1,0 / 1,1).
- Park et al. 2019, SpecAugment (politique LD).
- Audiomentations (bibliothèque, p = 0,5 par défaut).
- Pranida et al. 2025 (gains forts à faible SNR).
- « No Pitch Left Behind » 2023 (pitch et équilibre de genre).

Rapport de recherche du 01/12/2026 : `docs/rapport/rapport_recherche_2026-12-01.md` (produit par l'assistant ; ses
chiffres viennent de publications, sauf ceux marqués « supposé »). Statut de relecture entre parenthèses.

Dosage, bruit et LoRA (D055) :
- Fine-tuning Strategies for ASR of Low-Resource Speech with Autism Spectrum Disorder (Park et Lee, Interspeech 2025) : https://www.isca-archive.org/interspeech_2025/park25g_interspeech.html (résumé relu : Whisper-base, LoRA améliore le CER de 10,35 % face au full fine-tuning ; petit corpus coréen)
- Fine-tuning Whisper for Pashto ASR: strategies and scale (Rahman 2026) : https://arxiv.org/abs/2604.06507 (résumé relu : contre-exemple, LoRA rang 64 nettement moins bon que le full fine-tuning ; augmentation en ligne +7,25 points)
- LoRA-Whisper: Parameter-Efficient and Extensible Multilingual ASR (Interspeech 2024) : https://www.isca-archive.org/interspeech_2024/song24_interspeech.html (titre vérifié)
- A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA (Kalajdzievski 2023) : https://arxiv.org/abs/2312.03732 (titre vérifié)
- Curriculum de SNR (EUSIPCO 2017) : https://www.eurasip.org/Proceedings/Eusipco/Eusipco2017/papers/1570341635.pdf (non relu)

Code-switching et décodage (pistes du rapport) :
- Adapting Language Balance in Code-Switching Speech (Ugan et al. 2025) : https://arxiv.org/abs/2510.18724 (résumé relu ; chiffres PIER par α non relus)
- Adapting OpenAI's Whisper for Speech Recognition on Code-Switch Mandarin-English (Yang et al. 2023) : https://arxiv.org/abs/2311.17382 (titre vérifié)
- Prompting the Hidden Talent of Web-Scale Speech Models (Peng et al. 2023) : https://arxiv.org/abs/2305.11095 (titre vérifié)
- Improving Code-Switching ASR with Code-Mixing Guided Synthetic Speech (Yeo et al. 2026) : https://arxiv.org/abs/2606.19381 (titre vérifié)
- Improving Code-Switching Speech Recognition with TTS Data Augmentation (Yeo et al. 2026) : https://arxiv.org/abs/2601.00935 (titre vérifié)
- Whisper-LM: Improving ASR Models with Language Models for Low-Resource Languages (de Zuazo et al. 2025) : https://arxiv.org/abs/2503.23542 (titre vérifié)

État de l'art Darija (liens du rapport, non relus) :
- MoulSot (AtlasIA) : https://www.atlasia.ma/blog/moulsot-darija-asr ; réplication : https://huggingface.co/digitalplacema/qwen3-asr-1.7b-darija-moulsot-replica
- Leaderboard Darija : https://benchmarklist.com/benchmarks/moroccan_darija_asr/ ; Lmaana 2.4 : https://huggingface.co/Lmaana/lmaana-2.4 ; darija-asr : https://github.com/hBouanane/darija-asr

LoRA (D051, D052) :
- Analyzing and Fine-Tuning Whisper Models for Multilingual Pilot Speech Transcription in the Cockpit (Nareddy et al. 2025) : https://arxiv.org/abs/2506.21990 (tableaux 12 à 15 : lr de LoRA par taille de Whisper)
- Parameter Efficient Instruction Tuning: An Empirical Study (He et al. 2024) : https://arxiv.org/abs/2411.16775 (section 3.3, Finding 3 : un rang LoRA plus élevé est plus sensible au lr)
- Thinking Machines Lab, « LoRA Without Regret » (2025) : https://thinkingmachines.ai/blog/lora/
- LoRA Learns Less and Forgets Less (Biderman et al. 2024) : https://arxiv.org/abs/2405.09673
- Towards Rehearsal-Free Multilingual ASR: A LoRA-based Case Study on Whisper (Xu et al. 2024) : https://arxiv.org/abs/2408.10680

Méthode :
- Lones 2021, « How to avoid machine learning pitfalls » (ne pas choisir sur le test, D025).

Données : DODa, MoulSot-Full, Casablanca-Maroc, ESC-50 (licences en section 2).
