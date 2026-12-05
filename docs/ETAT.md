# État du projet — mis à jour le 29/11/2026 (fin de semaine 10)

À mettre à jour à la fin de chaque session. Rendu et présentation : semaine 13.

## Fait
- Dépôt, MLflow (DagsHub), Kaggle piloté par l'API, jetons dans `sawti-secrets` (D021, D022).
- Données régénérées et sur le Hub privé (lancement 1, commit 8efd826) : train 25 485 (27,07 h), validation 1 361, test propre 2 000, test spontané 1 953, test CS 194, test externe 2 090. Filtre D018 : −5 train, −1 validation ; tests inchangés.
- Jeux bruités corrigés reconstruits : test bruité 8 000 et validation bruitée 5 444 ; SNR mesuré : 0 extrait à plus de 3 dB de la cible, 0 sans bruit (D016, D017).
- Notebook `sawti-preview` : 5 exemples augmentés à écouter.
- E0 (whisper-base zero-shot) relancé sur GPU T4 (lancement 2, sawti-run version 15, commit c0f7093), run MLflow `440665a4cfb348a0ab6aa139841c0ba8` ; empreintes OK. WER (IC 95 %) : propre 1,336 (1,216–1,473) ; spontané 1,189 (1,146–1,235) ; CS 1,405 (1,232–1,587) ; externe 1,461 (1,380–1,543) ; bruité 20 dB 1,530 (1,384–1,691) ; 10 dB 1,668 (1,513–1,852) ; 5 dB 1,784 (1,604–1,963) ; 0 dB 2,190 (1,958–2,410). Jeux propres identiques à l'ancien E0 (58899de) ; jeux bruités nouveaux (bruit corrigé, D016).
- Coûts E0 : 0 paramètre entraîné sur 72 593 920 ; évaluation 1 249 s ; pic GPU 0,51 Go. Boucles (> 3 fois trop longues) sur le test propre : 32 / 2 000. Prédictions avec du latin sur le test CS : 3 / 194.
- Notebook d'écoute `sawti-ecoute` : 0 fuite, 0 latin seul ; bug de silence trouvé et corrigé (D016).
- Écoute d'Amine du 29/11/2026 et vérifications dans `docs/ECOUTE.md` : F1 (train) très fort, 32 % de ses extraits avec un pic ≥ 0,99 ; F2 (validation) très faible, −40,9 dBFS ; M3 (test) dans la moyenne. Jeux bruités : pas d'écrêtage, mais 20 % (test) et 26 % (validation) des extraits à 0 dB rendus plus faibles par la normalisation du pic. Aucune donnée modifiée.
- Code poussé sur main : correction du bruit, filtre des transcriptions décalées, validation bruitée, module d'augmentation ; empreintes des jeux d'évaluation, IC par bootstrap, tableau qualité/coût (D028) ; manifestes des 12 jeux d'évaluation commités (09f1e01). 40 tests passent.
- Versions exactes de Kaggle épinglées dans `requirements.txt` (D029).
- Notes pour le rapport : `docs/NOTES_RAPPORT.md`, à compléter après chaque étape (D050, consignes de l'agent règle 14). Prédictions des tests et tableaux d'analyse d'E0 et d'E1 v1 dans MLflow.
- E1 v2 (référence, patience 4) : sawti-run v29, run MLflow `4a70b166567f4e35899abe3ad8d62567`, Model Registry `sawti-whisper-base-e1` version 2. Arrêt anticipé au pas 4600 (2,89 époques), checkpoint retenu 3600 (validation propre complète 0,567). WER test : propre 0,481 ; spontané 0,609 ; CS 0,619 ; externe 0,741 ; bruité 0,532 / 0,616 / 0,699 / 0,794. Gain sur E1 v1 : 4,6 à 11,8 %, significatif sur les 8 jeux. 0,69 s par pas ; 2 h 04 en tout. Détails : `docs/NOTES_RAPPORT.md`.
- E3 (LoRA, D051) : sawti-run-e3 v1, lancé en parallèle d'E1 v2 (2 sessions GPU acceptées), run MLflow `7a158576a6674e93acdcdd6f861a0fd7`, Model Registry `sawti-whisper-base-e3` version 1. Arrêt anticipé au pas 2800 (1,76 époque), checkpoint retenu 2400 (validation 0,632). WER test : propre 0,517 ; spontané 0,646 ; CS 0,660 ; externe 0,771 ; bruité 0,569 / 0,644 / 0,714 / 0,799. Moins bon qu'E1 v2 de 4 à 7,5 % sur 6 jeux sur 8 (non significatif à 5 et 0 dB) ; 2,89 % des paramètres ; 1,03 s par pas ; pic GPU 2,46 Go.
- Chaque run MLflow enregistre déjà le commit Git (tag `mlflow.source.git.commit`) et la config complète (paramètres) ; commits des runs passés dans `docs/NOTES_RAPPORT.md`.
- E3b (lr 5e-4) et E3c (lr 2e-4) faits le 30/11/2026 (D052), en parallèle (sawti-run-e3b et -e3c v1). WER de la validation propre complète : E3 0,632, **E3b 0,524**, E3c 0,555 (E1 v2 : 0,567) → meilleur lr de LoRA : 5e-4. Test : E3b propre 0,420, spontané 0,564, CS 0,597, externe 0,716, bruité 0,479 / 0,555 / 0,635 / 0,792 ; meilleur qu'E1 v2 sur 6 jeux sur 8. Runs MLflow `28b753de…` (E3b) et `528dae73…` (E3c). Détails : `docs/NOTES_RAPPORT.md`.
- E2 et E4 faits le 01/12/2026 (D053), en parallèle : E2 validation 0,598 (bruitée 0,762), E4 0,640 (0,826). L'augmentation rend E2 plus robuste au fort bruit (+3 à +7,5 % à 10, 5 et 0 dB face à E1 v2) mais moins bon ailleurs (−3,5 à −14,6 %) ; E4 s'est arrêté à 1,76 époque et reste moins bon qu'E3b. Pics au-dessus de 1 après vitesse et pitch : 14,8 % des extraits concernés (E2 4 825, E4 3 385). Modèle « production » (D025, sur la validation) : E3b. Détails : `docs/NOTES_RAPPORT.md`.
- Préparation d'E2 et E4 (D053) : `configs/experiments/e2_fullft_aug.yaml` et `e4_lora_aug.yaml` (lr d'E4 à fixer après E3b et E3c). Court test de l'augmentation réussi sur Kaggle (version 30) : 0 erreur, plis de bruit 1 à 4, gain jamais au-dessus de 1, hasard différent par époque et par processus, validation non augmentée, E2 0,60 s et E4 0,90 s par pas.
- Prévu en S12, avec D046 (notebooks reproductibles) : un notebook dédié à l'augmentation (réglages et sources, extraits avant et après à écouter, spectrogrammes, preuve qu'elle ne touche ni la validation ni le test).
- E4c et E5 prêts (D055) : augmentation douce `configs/augment_douce.yaml`, règle d'arrêt lissée (E4c), phase 2 depuis les poids LoRA d'E3b (E5). Faits le 02/12/2026 (en parallèle) : E4c validation 0,504 (bruitée 0,690), E5 0,518 (0,698). Modèle « production » (D025) : **E4c** (remplace E3b).
- E4c avec un décodage amélioré (D056, faisceau 5, sans entraînement) fait le 04/12/2026 : bruité 0,690 → 0,647 mais propre 0,504 → 0,529 → non retenu, test non mesuré ; E4c reste en glouton. Cause probable : plafond de jetons trop bas (délétions ×3). 108 tests passent.
- Journal des décisions D001 à D055. D046 est réservée aux notebooks reproductibles (consigne de l'encadrant, à faire plus tard).
- Vitesse corrigée (D048) : la cause était l'envoi du temps par pas à DagsHub à chaque pas ; désormais tous les 25 pas. Vérifié sur Kaggle (version 23) : 0,68 s par pas au lieu de 1,71 s. Une expérience complète prend au maximum environ 3 h.
- File d'attente Kaggle gérée automatiquement (D049, consignes de l'agent règle 13) : relance après 15 min en file, au plus 8 relances, arrêt à t + 2 h (réglages assouplis le 30/11/2026) ; outil `scripts/kaggle_watch.py`.
- Mesures complémentaires sur CPU (30/11/2026), avec les prédictions d'E0 (v15) et d'E1 v1 (v19) :
  - WER « leaderboard » (D042) : E1 v1 propre 0,542, spontané 0,643, CS 0,696, externe 0,765 ; écart avec notre WER au plus 0,026. Le leaderboard ne met pas le latin en minuscules ; son dépôt ne déclare pas de licence.
  - Code-switching (D040), E1 v1 sur test_cs_moulsot : PIER 0,902 [0,840–0,963] contre WER 0,698 ; erreur aux bascules 0,768 contre 0,685 ailleurs (écart non significatif) ; latin produit 3,1 % des mots (référence 8,6 %), 38 % corrects.
  - Licence MoulSot (D006) : aucune licence déclarée pour le dataset atlasia/MoulSot-Full ; le modèle atlasia/moulsot.v0.3 est sous Apache-2.0. Rien n'est publié ; limite à écrire dans le rapport.
- Essai court d'E1 réussi (sawti-run version 18, commit 1d04b4c, run MLflow `857f5386b6bc44bca467d3cdef83a3cc`) : 60 pas, coupure au pas 40 puis reprise depuis checkpoint-40 dans le même run ; empreintes OK ; 49 tests passent sur Kaggle (GPU masqués pendant les tests par `tests/conftest.py`, torchao retiré dans le notebook, D029). Mesures : 0,70 s de calcul GPU par pas (moyenne, 20 pas : ce chiffre ne compte pas la préparation des données) ; une évaluation sur les 600 extraits : 74 à 80 s ; pic GPU 2,59 Go. Quota Kaggle : 30 h GPU par semaine.
- E1 v1 (patience 2, arrêté au pas 1800) : sawti-run version 19, run MLflow `8b4be50ad1a544489de8f105771c9da1` (https://dagshub.com/Mohamedaminebelasri/sawti-asr.mlflow/#/experiments/0/runs/8b4be50ad1a544489de8f105771c9da1), Model Registry `sawti-whisper-base-e1` version 1. Arrêt anticipé au pas 1800 (1,13 époque sur 5), checkpoint retenu : 1800 (WER validation propre complète 0,632). WER test (IC 95 %) : propre 0,542 (0,527–0,558) ; spontané 0,645 (0,632–0,660) ; CS 0,698 (0,642–0,798) ; externe 0,776 (0,762–0,793) ; bruité 20 dB 0,603 (0,574–0,637) ; 10 dB 0,672 (0,650–0,699) ; 5 dB 0,745 (0,718–0,782) ; 0 dB 0,875 (0,827–0,934). CER : propre 0,199 ; spontané 0,252 ; CS 0,307 ; externe 0,344 ; bruité 0,236 / 0,289 / 0,355 / 0,500. Gain relatif de WER sur E0 (bootstrap apparié) : de 45,8 % (spontané) à 60,6 % (20 dB). Boucles sur le test propre : 0 / 2 000 (E0 : 32) → pas d'anti-répétition (D024). Latin sur le test CS : 66 / 194 prédictions (E0 : 3). Coûts : 71 825 920 paramètres entraînés sur 72 593 920 (98,94 % ; positions de l'encodeur gelées) ; entraînement 4 239 s ; test 862 s ; pic GPU 3,09 Go. Temps réel environ 2,0 s par pas hors évaluations (et non 0,70 s) ; une expérience qui irait jusqu'aux 5 époques prendrait au maximum environ 6 h (avant la correction D048 ; environ 3 h depuis). Patience trop courte : remplacé par E1 v2 comme référence (D047) ; E1 v1 reste dans MLflow.

## En cours
- E1 v2 (référence) et E3 terminés le 30/11/2026. E0, E1 v2, E2, E3, E3b, E3c et E4 faits. E4b (lr 2e-4, D054) fait le 01/12/2026 : arrêté à 1,13 époque, validation 0,709 contre 0,640 pour E4 → E4 retenu ; E4c et E5 faits le 02/12/2026 (D055) : modèle « production » = E4c (D025). E4c est allé au bout des 5 époques ; d'après son historique, la règle classique (patience 4) l'aurait arrêté au pas 2600. Ensuite à décider : bonus (E4 r = 8/32), Whisper small, HITL, rapport.

## Contraintes (D030)
- Ordre : E1 → E3 → E4 → E2, une par nuit (D038). Bonus : points de bascule du CS (D040). HITL : D041. Leçons de VoxaPlus : D042.
- PC d'Amine (RTX 3050, 4 Go) : transcription Whisper-base, démo HITL, Docker, petits tests ; pas d'entraînement E1-E5 (Kaggle T4) ni de Whisper small (Colab Pro, D032) sur le PC ; toute tâche sur le PC est proposée à Amine avant (D045).
- Niveaux des locuteurs : augmentation de gain −20 à +6 dB dans E2 et E4 (D043) ; normalisation du pic gardée dans les jeux bruités (D044).
- Seul l'Excel du prof (`4A-Initiation.xlsx`, projet n°6 + feuille « Directives ») est obligatoire. Le cahier des charges (généré par l'assistant) est un document de travail ; ses choix peuvent changer avec une raison écrite.
- Whisper gardé (D031). Whisper-base pour E0–E4 sur Kaggle gratuit ; puis Whisper small sur E0 + meilleure configuration, sur Colab Pro (10 $, S12, lancé à la main par Amine) (D032, D033).
- Plus de seuils 10 % / 5 % / 1 point : on rapporte le gain relatif réel avec son IC (D034). La règle de sélection D025 reste.
- LoRA sur q_proj, v_proj ; bonus q, k, v, o (D035). Rapport : planning jusqu'en S13, HITL obligatoire (D036).

## Bloqué / en attente
- D046 réservée : notebooks reproductibles (consigne de l'encadrant), à faire plus tard.
- 2 expériences en parallèle : faisable (E1 v2 et E3 ont tourné en même temps, dans deux notebooks séparés, le 30/11/2026) ; à décider pour la suite.
- Réponse des encadrants : mots français en latin ? ampleur du Human-in-the-Loop ? grille de notation ? règle de l'ENSAM sur l'IA ?
- Licence MoulSot : non déclarée sur la carte du dataset (vérifiée le 30/11/2026, D006) ; bloque seulement une publication.

## Prochaines étapes (semaine 11)
1. Expériences lancées vers 18 h (D038) : E1 v2, E3, E3b et E3c faits ; ensuite : E4 (meilleur lr) et E2 en parallèle (D052).
2. Rapport : contexte, données, méthode.

## Non commité
- `07_guide_nouveau_projet.md` : hors Git (`.gitignore`, D039).
