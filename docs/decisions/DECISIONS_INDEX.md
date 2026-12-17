# Index des décisions (détail dans DECISIONS.md)

Une ligne par décision du projet : numéro, titre court et statut. Le détail (contexte, mesures, raisons) est dans DECISIONS.md, dans le même dossier.

| N° | Titre | Statut |
|---|---|---|
| D001 | Sujet, baseline et métrique | en vigueur (objectifs chiffrés remplacés par D034) |
| D002 | Convention d'écriture (arabe + français latin, pas d'Arabizi) | en vigueur, à confirmer |
| D003 | Modèle whisper-base | en vigueur (complétée par D033) |
| D004 | Hyperparamètres de départ | en vigueur |
| D005 | Plan d'expériences E0-E5 et priorités | en vigueur |
| D006 | Sources de données et rejets | en vigueur (licence MoulSot-Full non déclarée, vérifiée le 30/11/2026) |
| D007 | Langue forcée « ar » | en vigueur |
| D008 | Prétraitement audio | en vigueur |
| D009 | Normalisation du texte | en vigueur |
| D010 | Découpage par locuteur et par chaîne | en vigueur |
| D011 | Filtre latin seul (train/val) | en vigueur |
| D012 | Retrait du latin seul dans test_moulsot | en vigueur |
| D013 | Test code-switching = MoulSot arabe + latin | en vigueur |
| D014 | Casablanca en test externe | en vigueur |
| D015 | Jeux de test bruités | en vigueur (corrigée par D016) |
| D016 | Correction du bug de silence dans le bruit | en vigueur |
| D017 | Validation bruitée | en vigueur |
| D018 | Filtre des transcriptions décalées | en vigueur |
| D019 | Défauts de données gardés et documentés | en vigueur |
| D020 | Réglages de l'augmentation | en vigueur (complétée par D043) |
| D021 | Infrastructure | en vigueur |
| D022 | Sessions de l'agent de code parallèles | remplacée par D060 |
| D023 | Durée d'entraînement (early stopping) | en vigueur (patience modifiée par D047) |
| D024 | Anti-répétition au décodage | en vigueur (non nécessaire : 0 boucle dans E1 v1) |
| D025 | Sélection du modèle (validation, jamais le test) | en vigueur |
| D026 | Planning et livrables | en vigueur |
| D027 | Adoption du guide « nouveau projet » | en vigueur (bonus revus par D040) |
| D028 | Empreintes des jeux d'évaluation, IC par bootstrap, tableau qualité/coût | en vigueur |
| D029 | Versions exactes de Kaggle épinglées dans requirements.txt | en vigueur |
| D030 | Source des contraintes : seul l'Excel du prof est obligatoire | en vigueur |
| D031 | On garde Whisper (arabe + latin dans un seul modèle) | en vigueur |
| D032 | GPU : Kaggle gratuit pour E0–E4, Colab Pro 10 $ en S12 pour Whisper small | en vigueur |
| D033 | Whisper-base pour E0–E4, puis Whisper small sur E0 + meilleure configuration | en vigueur |
| D034 | Pas de seuils de gain : gain relatif réel avec IC (D025 inchangée) | en vigueur |
| D035 | LoRA sur q_proj et v_proj ; bonus q, k, v, o | remplacée par D051 pour E3 (q, v devient un bonus) |
| D036 | Corrections pour le rapport (planning S13, HITL obligatoire) | en vigueur |
| D037 | Validation pendant l'entraînement (sous-ensemble fixe de 600), 3 meilleurs checkpoints réévalués, un seul GPU | en vigueur |
| D038 | Ordre des expériences : une par nuit, E1 → E3 → E4 → E2 ; lancement vers 18 h | en vigueur |
| D039 | notebooks/exploration/ecoute/ et notebooks/exploration/preview/ dans Git ; guide hors Git | en vigueur |
| D040 | Bonus : points de bascule du CS ; test caché optionnel ; pas de graines multiples | en vigueur (analyse CS faite pour E0 et E1 v1) |
| D041 | Human-in-the-Loop : confiance par mot, calibration, boucles à un humain, AUC | en vigueur |
| D042 | Leçons de VoxaPlus : normalisation du leaderboard, fiche du modèle, références, oubli du français | en vigueur (WER leaderboard calculé pour E0 et E1 v1) |
| D043 | Augmentation de gain −20 à +6 dB, p = 0,5, train seulement (E2, E4) | en vigueur |
| D044 | Normalisation du pic gardée dans les jeux bruités (documentée) | en vigueur |
| D045 | PC d'Amine (RTX 3050 4 Go) : démo, Docker, petits tests ; pas d'entraînement E1-E5 ni de Whisper small | en vigueur |
| D047 | Patience de l'arrêt anticipé : 4 évaluations (E1 à E5) ; référence = E1 v2 | en vigueur |
| D048 | Vitesse : temps par pas envoyé à MLflow tous les 25 pas (0,68 s par pas au lieu de 1,7 à 2,0 s) | en vigueur |
| D049 | File d'attente Kaggle : relancer après 15 min en file, au plus 8 relances, arrêt à t + 2 h (scripts/kaggle/kaggle_watch.py) | en vigueur (assouplie le 30/11/2026) |
| D050 | docs/rapport/NOTES_RAPPORT.md complété après chaque étape ; prédictions et analyses dans MLflow | en vigueur |
| D051 | E3 : LoRA sur q, k, v, out_proj, fc1, fc2 (encodeur et décodeur), r = 16, lr 1e-3 ; 2 162 688 paramètres entraînés (2,89 %) | en vigueur |
| D052 | lr de LoRA revu : E3b 5e-4 et E3c 2e-4 (même arrêt pour tous) ; meilleur lr choisi sur la validation pour E4 | en vigueur |
| D053 | E2 et E4 : configs (lr d'E4 à fixer), graine d'augmentation par époque, court test de l'augmentation réussi, arrêt si plus de 2 fois plus lent | en vigueur |
| D054 | E4b : LoRA + augmentation, lr 2e-4 (E4 arrêté à 1,76 époque) ; même arrêt ; choix E4/E4b sur la validation | en vigueur |
| D055 | Augmentation douce (une transformation, p = 0,3) ; E4c : E3b + douce, arrêt sur WER lissé ; E5 : phase 2 depuis les poids LoRA d'E3b | en vigueur |
| D056 | E4c évalué avec un décodage amélioré (faisceau 5, anti-répétition 4-grammes, plafond 5 jetons/s + 10) ; retenu seulement s'il gagne sur la validation bruitée sans perdre sur la propre ; test seulement s'il est retenu ; 1er essai non retenu (propre 0,529 > 0,504), pas de test ; 2e essai avec le plafond du glouton (225) retenu (propre 0,470, bruitée 0,609), test +4,1 à +9,6 % sur E4c glouton ; E4c évalué en faisceau | en vigueur |
| D057 | On garde le français : D002 inchangée (Darija en arabe, français en latin) ; la faiblesse sur le français est une limite du projet, chiffrée dans le rapport | en vigueur |
| D058 | Démo HITL : E4c glouton sur CPU, confiance calibrée (T = 0,982 ; ECE par mot 0,132 → 0,140, non améliorée), seuils 0,80 / 0,50, alertes boucle, longueur, latin ; FastAPI + Gradio + SQLite, avec ou sans Docker | en vigueur |
| D059 | Réorganisation du dépôt : déplacements seulement (`git mv`), scripts par étape, configs/augment/, notebooks/, docs/ en decisions, suivi, rapport ; tableau ancien → nouveau chemin | en vigueur |
| D060 | Une seule session de l'agent de code, pour le code et les lancements Kaggle (remplace D022) ; gardé : pull --rebase avant chaque commit, un fichier par commit, jamais git add ., rien sans l'accord d'Amine | en vigueur |
| D061 | Historique Git réécrit (git filter-repo) : outils d'assistance retirés de tous les commits et gardés hors du dépôt, messages nettoyés ; 426 commits, correspondance des hash dans `docs/decisions/correspondance_commits.tsv` ; push forcé autorisé pour cette seule opération | en vigueur |
| D062 | Documentation MkDocs + Material en français sur Read the Docs (`mkdocs.yml`, `.readthedocs.yaml`, `requirements-docs.txt` figé) ; référence du code par mkdocstrings en analyse statique ; ETAT, NOTES_RAPPORT et rapport hors du site | en vigueur |
