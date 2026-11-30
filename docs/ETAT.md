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
- E3 prêt (D051) : `configs/experiments/e3_lora.yaml`, LoRA sur q, k, v, out_proj, fc1, fc2, 2 162 688 paramètres entraînés (2,89 %) ; LoRA vérifié avec le gradient checkpointing (test CPU). Pas encore lancé.
- Chaque run MLflow enregistre déjà le commit Git (tag `mlflow.source.git.commit`) et la config complète (paramètres) ; commits des runs passés dans `docs/NOTES_RAPPORT.md`.
- Journal des décisions D001 à D051. D046 est réservée aux notebooks reproductibles (consigne de l'encadrant, à faire plus tard).
- Vitesse corrigée (D048) : la cause était l'envoi du temps par pas à DagsHub à chaque pas ; désormais tous les 25 pas. Vérifié sur Kaggle (version 23) : 0,68 s par pas au lieu de 1,71 s. Une expérience complète prend au maximum environ 3 h.
- File d'attente Kaggle gérée automatiquement (D049, consignes de l'agent règle 13) : relance après 15 min en file, au plus 8 relances, arrêt à t + 2 h (réglages assouplis le 30/11/2026) ; outil `scripts/kaggle_watch.py`.
- Mesures complémentaires sur CPU (30/11/2026), avec les prédictions d'E0 (v15) et d'E1 v1 (v19) :
  - WER « leaderboard » (D042) : E1 v1 propre 0,542, spontané 0,643, CS 0,696, externe 0,765 ; écart avec notre WER au plus 0,026. Le leaderboard ne met pas le latin en minuscules ; son dépôt ne déclare pas de licence.
  - Code-switching (D040), E1 v1 sur test_cs_moulsot : PIER 0,902 [0,840–0,963] contre WER 0,698 ; erreur aux bascules 0,768 contre 0,685 ailleurs (écart non significatif) ; latin produit 3,1 % des mots (référence 8,6 %), 38 % corrects.
  - Licence MoulSot (D006) : aucune licence déclarée pour le dataset atlasia/MoulSot-Full ; le modèle atlasia/moulsot.v0.3 est sous Apache-2.0. Rien n'est publié ; limite à écrire dans le rapport.
- Essai court d'E1 réussi (sawti-run version 18, commit 1d04b4c, run MLflow `857f5386b6bc44bca467d3cdef83a3cc`) : 60 pas, coupure au pas 40 puis reprise depuis checkpoint-40 dans le même run ; empreintes OK ; 49 tests passent sur Kaggle (GPU masqués pendant les tests par `tests/conftest.py`, torchao retiré dans le notebook, D029). Mesures : 0,70 s de calcul GPU par pas (moyenne, 20 pas : ce chiffre ne compte pas la préparation des données) ; une évaluation sur les 600 extraits : 74 à 80 s ; pic GPU 2,59 Go. Quota Kaggle : 30 h GPU par semaine.
- E1 v1 (patience 2, arrêté au pas 1800) : sawti-run version 19, run MLflow `8b4be50ad1a544489de8f105771c9da1` (https://dagshub.com/Mohamedaminebelasri/sawti-asr.mlflow/#/experiments/0/runs/8b4be50ad1a544489de8f105771c9da1), Model Registry `sawti-whisper-base-e1` version 1. Arrêt anticipé au pas 1800 (1,13 époque sur 5), checkpoint retenu : 1800 (WER validation propre complète 0,632). WER test (IC 95 %) : propre 0,542 (0,527–0,558) ; spontané 0,645 (0,632–0,660) ; CS 0,698 (0,642–0,798) ; externe 0,776 (0,762–0,793) ; bruité 20 dB 0,603 (0,574–0,637) ; 10 dB 0,672 (0,650–0,699) ; 5 dB 0,745 (0,718–0,782) ; 0 dB 0,875 (0,827–0,934). CER : propre 0,199 ; spontané 0,252 ; CS 0,307 ; externe 0,344 ; bruité 0,236 / 0,289 / 0,355 / 0,500. Gain relatif de WER sur E0 (bootstrap apparié) : de 45,8 % (spontané) à 60,6 % (20 dB). Boucles sur le test propre : 0 / 2 000 (E0 : 32) → pas d'anti-répétition (D024). Latin sur le test CS : 66 / 194 prédictions (E0 : 3). Coûts : 72 593 920 paramètres entraînés ; entraînement 4 239 s ; test 862 s ; pic GPU 3,09 Go. Temps réel environ 2,0 s par pas hors évaluations (et non 0,70 s) ; une expérience qui irait jusqu'aux 5 époques prendrait au maximum environ 6 h (avant la correction D048 ; environ 3 h depuis). Patience trop courte : remplacé par E1 v2 comme référence (D047) ; E1 v1 reste dans MLflow.

## En cours
- Script d'entraînement commun E1-E5 écrit (`scripts/train.py`, `src/sawti_asr/train/`, `configs/experiments/e1_fullft.yaml`, D037), tests CPU ajoutés, commité et poussé ; essai court réussi (version 18) ; E1 v1 terminé (version 19). Vitesse corrigée (D048) ; E1 v2 (patience 4, D047) lancé le 30/11/2026 dans l'après-midi, à la demande d'Amine (d'habitude vers 18 h, D038), avec la règle 13 (D049).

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
- 2 expériences en parallèle sur les 2 GPU : décision à prendre (pic GPU d'E1 v1 : 3,09 Go ; une expérience au maximum environ 3 h sur un GPU depuis D048).
- Réponse des encadrants : mots français en latin ? ampleur du Human-in-the-Loop ? grille de notation ? règle de l'ENSAM sur l'IA ?
- Licence MoulSot : non déclarée sur la carte du dataset (vérifiée le 30/11/2026, D006) ; bloque seulement une publication.

## Prochaines étapes (semaine 11)
1. Une expérience par nuit, lancée le soir (D038) : E1 v2 (patience 4, D047), puis E3, E4 r = 16, puis E2.
2. Rapport : contexte, données, méthode.

## Non commité
- `07_guide_nouveau_projet.md` : hors Git (`.gitignore`, D039).
