# CLAUDE.md — Sawti-ASR

## Le projet
Pipeline ASR & MLOps pour la Darija marocaine et le code-switching français-arabe (projet 6, ENSAM Meknès, Pr. Hosni et Pr. Menaoui). Whisper-base, full fine-tuning (baseline E1) et LoRA, augmentation audio, évaluation WER/CER, MLflow sur DagsHub.
Métrique : gain relatif de WER par rapport à E1. Pas de seuil : on rapporte le gain réel avec son intervalle de confiance (D034).

## À lire d'abord
- `docs/ETAT.md` : où on en est.
- `docs/DECISIONS_INDEX.md`, puis la décision utile dans `docs/DECISIONS.md`. Ne pas refaire une décision rejetée sans nouvelle mesure.

## Dossiers
| Dossier | Contenu |
|---|---|
| `src/sawti_asr/` | data, augment, evaluate, tracking, train, models |
| `configs/` | base.yaml, data.yaml, augment.yaml, experiments/ |
| `scripts/` | prepare_data, fetch_data, build_test_sets, run_e0, preview_augment |
| `tests/` | tests rapides, sans GPU ni téléchargement |
| `kaggle/` | lanceurs Kaggle (session Kaggle uniquement) |
| `docs/` | DECISIONS, DECISIONS_INDEX, ETAT |

## Commandes
- Installer : `pip install -r requirements.txt && pip install -e .`
- Tester : `pytest -q`
- Données : `python scripts/fetch_data.py` (recharge depuis le Hub privé et reconstruit les jeux bruités)
- E0 : `python scripts/run_e0.py --model openai/whisper-base`

## Règles
1. Répondre en français simple ; donner son niveau de confiance ; ne jamais deviner ni inventer un chiffre ; vérifier sur le disque, pas de mémoire.
2. Rien sans l'accord d'Amine : pas de commit, pas de push, pas de lancement Kaggle, pas d'ajout non demandé. Prévenir avant une tâche longue.
3. Sessions : « code » touche src/, configs/, scripts/, tests/, docs/, README ; « Kaggle » touche kaggle/ et seule elle lance des calculs. `git pull --rebase` avant chaque commit, un fichier par commit, jamais `git add .`, jamais `--force`.
4. Ne jamais utiliser les jeux de test pour régler ou choisir : on choisit sur la validation (D025). Les jeux de test ne changent pas sans décision écrite.
5. Convention : Darija en arabe, français en latin, pas d'Arabizi (D002). Langue forcée « ar » (D007).
6. Préparation des données sur CPU ; GPU seulement pour E0 et les entraînements.
7. Jamais de jeton ni de secret dans le code, Git ou les logs. Aucun audio dans Git. Dataset Hugging Face toujours privé.
8. Une décision prise = une ligne dans DECISIONS_INDEX.md + son détail dans DECISIONS.md. Mettre à jour ETAT.md en fin de session. Un document change dans le même commit que le code qu'il décrit.
9. Chaque rendu se termine par « ce que je n'ai pas vérifié ».
10. En cas de doute sur une contrainte, vérifier l'Excel du prof (`4A-Initiation.xlsx`, projet n°6 + feuille « Directives »), pas le cahier des charges (D030).
11. Problème sur Kaggle (file bloquée, version à annuler, notebook à relancer, statut à vérifier) : Claude peut ouvrir kaggle.com dans le Chrome d'Amine et le régler lui-même, sans demander avant. Limites : seulement kaggle.com et les notebooks et datasets du projet sawti ; jamais les paramètres du compte, les jetons, sawti-secrets ni rien de payant ; jamais supprimer un notebook ou un dataset ; jamais lancer E1 complet ni une autre expérience sans l'accord d'Amine ; fermer l'onglet après et toujours dire dans le rapport ce qui a été fait dans Chrome.
12. PC d'Amine (D045) : RTX 3050 Laptop 4 Go, RAM 15,3 Go (souvent ~85 % utilisée). Possible : transcription Whisper-base, démo HITL (Gradio + SQLite), Docker, petits tests GPU, tests CPU. Interdit : entraînement E1-E5 (Kaggle T4) et Whisper small. Toute tâche qui peut tourner sur le PC est proposée à Amine avant d'être lancée.
13. File d'attente Kaggle (D049) : t = heure du premier lancement. En file (QUEUED) depuis plus de 15 min : annuler puis relancer exactement la même configuration, et recommencer tant qu'il n'a pas démarré, au plus 8 relances. À t + 2 h sans démarrage (ou après la 8e relance) : annuler la dernière version, ne plus relancer, prévenir Amine (tentatives, heures, statut de chaque version) et proposer : réessayer plus tard ou Colab Pro. Dès RUNNING : plus aucune annulation, surveillance seulement. Jamais de changement de GPU (T4) ; une seule version active (relancer seulement après l'annulation confirmée) ; annuler sur kaggle.com dans Chrome selon la règle 11 ; noter chaque tentative dans le rapport. Outil : `scripts/kaggle_watch.py`.
14. Rapport (D050) : après chaque expérience, analyse ou décision, ajouter chiffres, tableaux et sources dans `docs/NOTES_RAPPORT.md` et le commiter. Les prédictions et les tableaux d'analyse vont aussi dans MLflow (artefacts du run).
