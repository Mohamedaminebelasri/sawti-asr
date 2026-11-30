# Notes pour le rapport — Sawti-ASR

Matière brute pour le rapport final (D050). Complété après chaque expérience, analyse ou
décision : chiffres, tableaux, sources. Les détails et les raisons sont dans
`docs/DECISIONS.md` (numéros Dxxx) ; l'avancement dans `docs/ETAT.md`.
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
- Écoute humaine (Amine, 29/11/2026, `docs/ECOUTE.md`) : niveaux très différents selon le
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

## 4. Méthode (E0–E5)

| Expérience | Description | Statut |
|---|---|---|
| E0 | Whisper-base zero-shot | fait (v15) |
| E1 | full fine-tuning, sans augmentation (baseline) | v1 fait (v19) ; **v2 = référence** (D047) |
| E2 | full fine-tuning + augmentation | bonus prioritaire |
| E3 | LoRA sans augmentation : q, k, v, out_proj, fc1, fc2 (encodeur et décodeur), r = 16, alpha 32, lr 1e-3 ; 2 162 688 paramètres entraînés sur 74 756 608 (2,89 %) | prêt (D051), pas lancé |
| E4 | LoRA + augmentation, r = 16 (bonus r = 8 et 32) | à faire |
| E5 | dosage du bruit | bonus |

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

Coûts : 72 593 920 paramètres entraînés (100 %) ; entraînement 4 239 s (avec les évaluations
périodiques) ; transcription des tests 862 s ; pic GPU 3,09 Go ; environ 2,0 s par pas (avant D048).

### E1 v2 — patience 4 (référence)

À compléter après le run (lancé le 30/11/2026).

## 6. Analyses

### Boucles (prédictions plus de 3 fois plus longues que la référence)

| Jeu | E0 | E1 v1 |
|---|---|---|
| Propre | 32 | 0 |
| Spontané | 83 | 3 |
| CS | 20 | 1 |
| Externe | 149 | 4 |
| Bruité 20 / 10 / 5 / 0 dB | 50 / 62 / 73 / 106 | 3 / 2 / 3 / 10 |

### Latin dans les prédictions (nombre d'extraits)

| Jeu | Références avec latin | E0 | E1 v1 |
|---|---|---|---|
| CS | 194 / 194 | 3 | 66 |
| Spontané | 194 / 1 953 | 15 | 141 |
| Externe | 1 / 2 090 | 17 | 52 |
| Propre | 0 / 2 000 | 16 | 9 |

E1 v1 apprend à écrire le français en latin, mais en met aussi parfois là où la référence n'en a pas.

### WER « leaderboard » (D042)

Normalisation de l'Open Universal Arabic ASR Leaderboard (`eval.py`, recopiée telle quelle ;
le dépôt ne déclare aucune licence). Le latin n'y est PAS mis en minuscules ; la ponctuation est
supprimée sans espace.

| Jeu | E0 leaderboard (notre WER) | E1 v1 leaderboard [IC] (notre WER) | CER E1 v1 leaderboard |
|---|---|---|---|
| Propre | 1,334 (1,336) | 0,542 [0,527–0,558] (0,542) | 0,199 |
| Spontané | 1,184 (1,189) | 0,643 [0,630–0,658] (0,645) | 0,251 |
| CS | 1,406 (1,405) | 0,696 [0,639–0,796] (0,698) | 0,306 |
| Externe | 1,487 (1,461) | 0,765 [0,749–0,783] (0,776) | 0,341 |
| Bruité 20 / 10 / 5 / 0 dB | 1,528 / 1,659 / 1,783 / 2,188 | 0,602 / 0,672 / 0,745 / 0,874 | 0,235 / 0,289 / 0,354 / 0,500 |

Écart au plus 0,026 avec notre WER. Notre test MoulSot a 1 953 extraits, contre 1 962 chez
VoxaPlus (9 extraits en latin seul retirés, D012) : comparaison pas exacte.

### Code-switching : PIER et bascules (D040)

test_cs_moulsot : 194 extraits, 4 626 mots, dont 399 latins et 711 aux bascules.
PIER = erreurs sur les mots latins de la référence / nombre de ces mots (Ugan et al. 2025) ;
insertions rattachées au mot de référence suivant (convention).

| Mesure | E0 | E1 v1 |
|---|---|---|
| WER | 1,405 [1,232–1,587] | 0,698 [0,642–0,798] |
| PIER (mots latins) | 1,852 [1,003–3,050] | 0,902 [0,840–0,963] |
| Erreur sur les mots arabes | 1,363 | 0,678 [0,615–0,788] |
| Erreur aux bascules | 1,703 | 0,768 [0,722–0,809] |
| Erreur ailleurs | 1,351 | 0,685 [0,620–0,803] |
| Écart bascules − ailleurs | +0,353 [−0,287 ; +1,214] | +0,083 [−0,044 ; +0,166] (non significatif) |
| Part de latin dans la prédiction | 0,1 % (5 mots) | 3,1 % [2,2–4,2] (référence : 8,6 %) |
| Latin produit correct | 0 / 5 | 54 / 142 = 38,0 % [26,0–50,7] |

Lecture : E1 v1 se trompe nettement plus sur les mots français (PIER 0,902) que sur l'ensemble
(0,698) ; l'erreur aux bascules n'est pas significativement plus haute.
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

## 9. Problèmes rencontrés et solutions

| Problème | Constat | Solution | Décision |
|---|---|---|---|
| Bug du silence dans le bruit | 337 extraits bruités sur 8 000 sans aucun bruit (clips ESC-50 finis par du silence) | silence retiré au chargement, morceaux trop faibles refusés ; 0 extrait sans bruit après | D016 |
| File d'attente Kaggle | versions 16, 20 (1 h 40), 22, 24, 25 bloquées en QUEUED | annulation sur kaggle.com et relance ; règle automatique, d'abord 5 min et abandon à t + 30 min, puis assouplie (relance après 15 min, au plus 8 relances, arrêt à t + 2 h : annuler trop souvent remet peut-être en fin de file) ; `scripts/kaggle_watch.py` | D049 |
| torchao | torchao 0.10 de Kaggle refusé par peft 0.21.2 (LoRA bloqué, version 17) | désinstallé dans le notebook | D029 |
| GPU visibles | 2 T4 visibles : le Trainer répartit le modèle, et les tests échouent avec le garde-fou | un seul GPU dans `scripts/train.py` ; GPU masqués pendant les tests (`tests/conftest.py`) | D037 |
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
- La normalisation du leaderboard vient d'un dépôt sans licence déclarée (D042).

## 11. Perspectives

- Pseudo-étiquetage : un gros modèle transcrit de l'audio non étiqueté pour entraîner le petit
  (comme VoxaPlus).
- Whisper small sur E0 + la meilleure configuration (D033).
- En S12 : évaluer MoulSot v0.3 et VoxaPlus sur notre test MoulSot ; fiche du modèle ; vérifier
  l'oubli du français après fine-tuning (D042).
- Human-in-the-Loop : confiance par mot, calibration par température, boucles envoyées à un humain,
  AUC (D041).
- Notebooks reproductibles (D046, réservée, consigne de l'encadrant).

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

Augmentation (D020) :
- Ko et al. 2015, perturbation de vitesse (×0,9 / 1,0 / 1,1).
- Park et al. 2019, SpecAugment (politique LD).
- Audiomentations (bibliothèque, p = 0,5 par défaut).
- Pranida et al. 2025 (gains forts à faible SNR).
- « No Pitch Left Behind » 2023 (pitch et équilibre de genre).

LoRA (D051) :
- Thinking Machines Lab, « LoRA Without Regret » (2025) : https://thinkingmachines.ai/blog/lora/
- LoRA Learns Less and Forgets Less (Biderman et al. 2024) : https://arxiv.org/abs/2405.09673
- Towards Rehearsal-Free Multilingual ASR: A LoRA-based Case Study on Whisper (Xu et al. 2024) : https://arxiv.org/abs/2408.10680

Méthode :
- Lones 2021, « How to avoid machine learning pitfalls » (ne pas choisir sur le test, D025).

Données : DODa, MoulSot-Full, Casablanca-Maroc, ESC-50 (licences en section 2).
