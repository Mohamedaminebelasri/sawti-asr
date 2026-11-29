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
- Journal des décisions D001 à D045.
- Essai court d'E1 réussi (sawti-run version 18, commit 1d04b4c, run MLflow `857f5386b6bc44bca467d3cdef83a3cc`) : 60 pas, coupure au pas 40 puis reprise depuis checkpoint-40 dans le même run ; empreintes OK ; 49 tests passent sur Kaggle (GPU masqués pendant les tests par `tests/conftest.py`, torchao retiré dans le notebook, D029). Mesures : 0,70 s par pas (moyenne, 0,69 s médiane, 20 pas) ; une évaluation sur les 600 extraits : 74 à 80 s ; pic GPU 2,59 Go. Estimations (calculées, non mesurées) : environ 29 min par époque (1 593 pas) ; E1 complet au maximum environ 3,5 h. Quota Kaggle : 30 h GPU par semaine.

## En cours
- Script d'entraînement commun E1-E5 écrit (`scripts/train.py`, `src/sawti_asr/train/`, `configs/experiments/e1_fullft.yaml`, D037), tests CPU ajoutés, commité et poussé ; essai court réussi (version 18) ; E1 complet lancé le 29/11/2026 au soir avec l'accord d'Amine.

## Contraintes (D030)
- Ordre : E1 → E3 → E4 → E2, une par nuit (D038). Bonus : points de bascule du CS (D040). HITL : D041. Leçons de VoxaPlus : D042.
- PC d'Amine (RTX 3050, 4 Go) : transcription Whisper-base, démo HITL, Docker, petits tests ; pas d'entraînement E1-E5 (Kaggle T4) ni de Whisper small (Colab Pro, D032) sur le PC ; toute tâche sur le PC est proposée à Amine avant (D045).
- Niveaux des locuteurs : augmentation de gain −20 à +6 dB dans E2 et E4 (D043) ; normalisation du pic gardée dans les jeux bruités (D044).
- Seul l'Excel du prof (`4A-Initiation.xlsx`, projet n°6 + feuille « Directives ») est obligatoire. Le cahier des charges (généré par l'assistant) est un document de travail ; ses choix peuvent changer avec une raison écrite.
- Whisper gardé (D031). Whisper-base pour E0–E4 sur Kaggle gratuit ; puis Whisper small sur E0 + meilleure configuration, sur Colab Pro (10 $, S12, lancé à la main par Amine) (D032, D033).
- Plus de seuils 10 % / 5 % / 1 point : on rapporte le gain relatif réel avec son IC (D034). La règle de sélection D025 reste.
- LoRA sur q_proj, v_proj ; bonus q, k, v, o (D035). Rapport : planning jusqu'en S13, HITL obligatoire (D036).

## Bloqué / en attente
- 2 expériences en parallèle sur les 2 GPU : décision à prendre ; chiffres de l'essai disponibles (2,59 Go de pic, E1 environ 3,5 h au maximum sur un GPU).
- Réponse des encadrants : mots français en latin ? ampleur du Human-in-the-Loop ? grille de notation ? règle de l'ENSAM sur l'IA ?
- Licence MoulSot (seulement pour publier le modèle).

## Prochaines étapes (semaine 11)
1. Une expérience par nuit, lancée le soir (D038) : E1 (lancé le 29/11/2026), puis E3, E4 r = 16, puis E2.
2. Rapport : contexte, données, méthode.

## Non commité
- `07_guide_nouveau_projet.md` : hors Git (`.gitignore`, D039).
