# Journal des décisions — Sawti-ASR

Une décision = contexte, choix, pourquoi (mesure ou source), options rejetées, date, statut.
Index court : `docs/DECISIONS_INDEX.md`. Ajouter les nouvelles décisions à la fin (D028, D029…).
Une décision remplacée n'est pas effacée : elle passe en statut « remplacée par Dxxx ».

---

## D001 — Sujet, baseline et métrique
- **Date :** 13/11/2026. **Statut :** en vigueur ; **objectifs chiffrés remplacés par D034**.
- **Choix :** projet n° 6 de la liste du prof (« Sawti-ASR-FineTuner & Data-Augmenter »). Baseline imposée : full fine-tuning de Whisper sans augmentation ni PEFT. Métrique : gain relatif de WER = (WER_E1 − WER_modèle) / WER_E1.
- **Objectifs (cahier des charges) :** gain ≥ 10 % sur le bruité (visé 20 %), ≥ 5 % sur le code-switching (visé 10 %), perte ≤ 1 point de WER sur le propre.
- **Source :** fiche du prof (fichier Excel, projet 6), cahier des charges.

## D002 — Convention d'écriture
- **Date :** 24/11/2026. **Statut :** en vigueur, **à confirmer par les encadrants** (mots français).
- **Choix :** Darija en alphabet arabe ; mots français en lettres latines ; pas d'Arabizi.
- **Pourquoi :** le projet 1 de la même fiche dit que l'Arabizi « pollue l'entraînement des futurs modèles ASR » ; 85,5 % du train est déjà en arabe seul et 13,1 % en arabe + latin (analyse Kaggle) : aucune conversion à faire.
- **Rejeté :** tout en arabe (il faudrait translittérer le français de ≈ 3 400 extraits MoulSot) ; Arabizi.

## D003 — Modèle
- **Date :** 13/11/2026. **Statut :** en vigueur ; complétée par D033 (whisper-small après E0–E4).
- **Choix :** `openai/whisper-base` (74 M). Secours : whisper-tiny.
- **Pourquoi :** GPU gratuits (T4 16 Go, quota limité) ; même modèle de E0 à E5 pour des comparaisons justes.
- **Rejeté :** whisper-small (≈ 3 fois plus lent) ; medium/large (hors budget).

## D004 — Hyperparamètres de départ
- **Date :** 13/11/2026. **Statut :** en vigueur.
- **Choix :** LoRA sur `q_proj`, `v_proj`, r = 16 (tests 8 et 32), alpha = 32, dropout = 0,05, lr = 1e-3 ; full FT lr = 1e-5 ; batch effectif 16 ; fp16 ; gradient checkpointing ; checkpoint toutes les 200 étapes.
- **Source :** cahier des charges, tableau 5.1. Peu de recherche d'hyperparamètres (temps, GPU).

## D005 — Plan d'expériences
- **Date :** 13/11/2026, révisée le 28/11/2026. **Statut :** en vigueur.
- **Choix :** E0 zero-shot ; E1 full FT sans augmentation (baseline) ; E3 LoRA sans augmentation ; E4 LoRA + augmentation r = 16 : **indispensables**. E2 full FT + augmentation : **bonus prioritaire**. E4 r = 8 et 32, E5 (dosage du bruit) : bonus.
- **Pourquoi :** 2 semaines de travail réel avant le rendu (semaine 13). Ordre de coupe en cas de retard : E5 → E4 r = 8/32 → E2 ; jamais E0, E1, E3, E4 r = 16.

## D006 — Sources de données
- **Date :** 23/11/2026. **Statut :** en vigueur.
- **Choix :** DODa (atlasia, MIT, ≈ 9 h 46, 7 locuteurs) : train + test propre. MoulSot-Full (atlasia, ≈ 20 h prises sur ≈ 80 h, transcriptions Gemini, pas de licence déclarée) : train + tests spontané et code-switching. Casablanca-Maroc (UBC-NLP, CC BY-NC-ND, validation + test publiés) : test externe uniquement. ESC-50 (CC BY-NC 3.0) : bruits.
- **Rejeté :** corpus Sawti (jamais reçu) ; NOISEX-92 (plus distribué officiellement, copie au statut juridique incertain) ; MGB-5 (sur demande ELRA) ; DVoice (licence non vérifiée) ; MDVC (non publié) ; Common Voice (pas de Darija).
- **Source :** rapport de recherche « DATASET DE PROJET.pdf ».
- **Licence de MoulSot vérifiée (30/11/2026) :** la carte du dataset [atlasia/MoulSot-Full](https://huggingface.co/datasets/atlasia/MoulSot-Full) ne déclare AUCUNE licence (pas de champ `license`, pas de fichier de licence, pas de section licence) ; elle dit que l'audio vient de vidéos YouTube publiques (51 chaînes) et que les transcriptions sont faites par Gemini 2.5 Pro. Le modèle [atlasia/moulsot.v0.3](https://huggingface.co/atlasia/moulsot.v0.3) est sous Apache-2.0 (« same as the base model ») : cette licence couvre le modèle, pas le dataset. Personne n'a été contacté.
- **Conséquence :** rien n'est publié en public ; le modèle reste privé dans le Model Registry MLflow et le dataset Hugging Face reste privé. À écrire comme limite dans le rapport et dans la fiche du modèle (D042).

## D007 — Langue forcée « ar »
- **Date :** 25/11/2026. **Statut :** en vigueur.
- **Choix :** `language="ar"` pour toutes les expériences.
- **Pourquoi :** pas de code Darija dans Whisper ; la détection automatique risque de basculer en français ou de traduire. En E0, Whisper écrit le français en arabe (3 extraits CS sur 194 contiennent du latin) : le fine-tuning doit apprendre la convention D002.
- **Plan B (non activé) :** pas de langue forcée ou jeton spécial, avec accord.

## D008 — Prétraitement audio
- **Date :** 23/11/2026. **Statut :** en vigueur.
- **Choix :** mono, 16 kHz, durée entre 0,3 et 30 s, fichiers vides ou corrompus retirés.
- **Pourquoi :** format et fenêtre de Whisper.

## D009 — Normalisation du texte
- **Date :** 23/11/2026. **Statut :** en vigueur.
- **Choix :** appliquée aux références ET aux prédictions : diacritiques retirés, alef unifié (أ إ آ ٱ → ا), ڭ et گ → ݣ, ponctuation retirée, latin en minuscules.
- **Pourquoi :** mesurer les mots compris, pas des variantes d'écriture.

## D010 — Découpage
- **Date :** 23/11/2026. **Statut :** en vigueur.
- **Choix :** DODa par locuteur : train F1, F3, M1, M2 ; validation F2 ; test F4 + M3 (table index → locuteur de la carte DODa, vérifiée : 2 000 en test, 731 en validation). MoulSot par chaîne : les 6 chaînes du test officiel sont exclues du train ; validation = chaînes avec crc32 % 20 == 0.
- **Pourquoi :** aucune voix ni chaîne partagée entre entraînement et test.

## D011 — Filtre « latin seul » sur train et validation
- **Date :** 24/11/2026. **Statut :** en vigueur.
- **Choix :** `drop_latin_only_train: true` : retire les extraits sans aucune lettre arabe (−372 train, −10 validation).
- **Mesure :** analyse Kaggle : 1,4 % du train en latin seul (Arabizi, français, anglais, turc).

## D012 — Retrait du latin seul dans test_moulsot
- **Date :** 25/11/2026. **Statut :** en vigueur.
- **Choix :** `drop_latin_only_test` : −9 extraits (1 962 → 1 953). Les autres tests n'en contenaient aucun.
- **Pourquoi :** une référence en Arabizi ne peut pas être comparée à une sortie en arabe.

## D013 — Jeu de test code-switching
- **Date :** 23/11/2026. **Statut :** en vigueur.
- **Choix :** `test_cs_moulsot` = extraits du test MoulSot contenant arabe ET latin (194, 0,43 h).
- **Rejeté :** Casablanca comme test CS : 1 seul segment avec du latin (le français y est translittéré en arabe).
- **Limite :** références Gemini, petite taille.

## D014 — Casablanca en test externe
- **Date :** 23/11/2026. **Statut :** en vigueur.
- **Choix :** `test_casablanca_all` (2 090) gardé tel quel, transcrit par des humains. Limite documentée : français écrit en arabe, donc notre modèle est pénalisé ; on regarde surtout le CER.

## D015 — Jeux de test bruités
- **Date :** 23/11/2026, corrigée par D016. **Statut :** en vigueur.
- **Choix :** test propre DODa + bruits ESC-50 du fold 5, SNR 20/10/5/0 dB, graine fixe, reconstruits à chaque session (pas sur le Hub).
- **Pourquoi :** même contenu que le propre : toute baisse vient du bruit ; fold 5 jamais vu à l'entraînement.

## D016 — Correction du bug de silence dans le bruit
- **Date :** 28/11/2026. **Statut :** en vigueur.
- **Constat :** 368 extraits bruités sur 8 000 à plus de 3 dB de la cible, dont 337 sans aucun bruit (clips ESC-50 terminés par du silence).
- **Choix :** silence retiré au chargement (`librosa.effects.trim`, top_db = 60, clips < 0,5 s écartés) ; morceau trop faible refusé et retiré (20 essais, puis choix parmi les positions valables).
- **Mesure :** sur 1 000 mélanges de test, 773 sans bruit avant, 0 après.
- **Conséquence :** jeux bruités régénérés, partie bruitée d'E0 à relancer.

## D017 — Validation bruitée
- **Date :** 28/11/2026. **Statut :** en vigueur.
- **Choix :** validation (1 361) + bruits ESC-50 folds 1 à 4 (jamais le 5), SNR 20/10/5/0, graine = seed + 1000. Reconstruite à chaque session.
- **Pourquoi :** choisir le modèle « production » sur la robustesse sans toucher au test (D025).

## D018 — Filtre des transcriptions décalées
- **Date :** 28/11/2026. **Statut :** en vigueur.
- **Choix :** `drop_misaligned_train: true` : retire de train/validation les extraits < 2 s avec ≥ 10 mots, ou ≥ 8 s avec ≤ 2 mots (−5 train, −1 validation). Les 11 cas des tests sont gardés.
- **Limite :** critère prudent ; ≈ 360 extraits MoulSot au débit anormal mais moins extrême sont gardés.

## D019 — Défauts de données gardés
- **Date :** 28/11/2026. **Statut :** en vigueur.
- **Choix :** garder les 13 paires de doublons de test_moulsot, les 768 extraits de moins d'1 s, la saturation de F1 (415 extraits), les 140 textes DODa communs entre train et test (voix différentes). Tous documentés comme limites.
- **Mesure :** notebook d'écoute `sawti-ecoute` : 0 fuite audio train ↔ test, 0 latin seul restant.

## D020 — Réglages de l'augmentation
- **Date :** 28/11/2026. **Statut :** en vigueur ; complétée par D043 (gain).
- **Choix :** bruit ESC-50 folds 1-4, p = 0,5, SNR uniforme 0-20 dB ; vitesse p = 0,3, ×0,9 à ×1,1 (TimeStretch) ; pitch p = 0,3, ±2 demi-tons ; SpecAugment 2 masques fréquence (F = 27) et 2 masques temps (≤ 0,5 s, ≤ 10 % de la parole), valeur 0 ; ordre vitesse → pitch → bruit ; train uniquement ; hasard différent à chaque époque et worker.
- **Sources :** Ko et al. 2015 (vitesse 0,9/1,0/1,1) ; Park et al. 2019, politique LD (F = 27, 2 masques) ; Audiomentations (p = 0,5 par défaut) ; Pranida et al. 2025 (gains forts à faible SNR) ; « No Pitch Left Behind » 2023 (pitch et équilibre de genre : train DODa ≈ 7 000 phrases d'hommes contre 3 000 de femmes).
- **Rejeté :** SNR 5-20 (prépare mal le 0 dB) ; 0-30 (bruit inaudible) ; vitesse ×0,8-1,2 ; time warping.

## D021 — Infrastructure
- **Date :** 23-24/11/2026. **Statut :** en vigueur.
- **Choix :** GitHub public (code) ; DagsHub (serveur MLflow) ; Hugging Face, dataset PRIVÉ `BELASRI/sawti-asr-data` ; Kaggle piloté par l'agent de code via l'API ; préparation des données sur CPU, GPU seulement pour E0 et les entraînements ; jetons dans un dataset Kaggle privé `sawti-secrets`.
- **Rejeté :** MLflow sur Google Drive (Colab seulement) ou export manuel ; Secrets Kaggle (se détachent à chaque push par l'API, vérifié) ; dataset public (licences).

## D022 — Sessions de l'agent de code parallèles
- **Date :** 24/11/2026. **Statut :** remplacée par D060.
- **Choix :** session « code » (src/, configs/, scripts/, tests/, docs/, README) et session « Kaggle » (kaggle/, lancements). Seule la session Kaggle lance des calculs. `git pull --rebase` avant chaque commit, un fichier par commit, jamais `git add .`, rien sans l'accord d'Amine.
- **Pourquoi :** deux incidents (commits mélangés, versions Kaggle 7 et 8 lancées en même temps).

## D023 — Durée d'entraînement
- **Date :** 28/11/2026. **Statut :** en vigueur ; patience passée de 2 à 4 évaluations par D047.
- **Choix :** early stopping sur le WER de validation, 5 époques au maximum, arrêt après 2 évaluations sans progrès, meilleur checkpoint gardé ; même règle pour toutes les expériences.

## D024 — Anti-répétition au décodage
- **Date :** 28/11/2026. **Statut :** en vigueur ; condition vérifiée le 30/11/2026 : anti-répétition non nécessaire.
- **Choix :** pas de `repetition_penalty` ni `no_repeat_ngram_size`, SAUF si E1 a autant ou plus de prédictions en boucle qu'E0 (plus de 3 fois trop longues : 32 sur 2 000 sur le test propre). Dans ce cas : réglage pour toutes les expériences et E0 relancé.
- **Résultat (30/11/2026) :** E1 v1 a 0 boucle sur 2 000 sur le test propre (E0 : 32). L'anti-répétition n'est pas nécessaire ; E0 n'est pas relancé.

## D025 — Sélection du modèle
- **Date :** 28/11/2026. **Statut :** en vigueur.
- **Choix :** checkpoint = meilleur WER sur la validation propre ; modèle « production » = meilleur WER sur la validation bruitée, avec une perte ≤ 1 point sur la validation propre ; le test n'est mesuré qu'une fois, pour le rapport.
- **Remplace :** une recommandation antérieure (choisir sur le test bruité), rejetée car le test deviendrait une partie de l'entraînement (Lones 2021, « How to avoid ML pitfalls »).

## D026 — Planning et livrables
- **Date :** 28/11/2026. **Statut :** en vigueur.
- **Choix :** présentation et rendu complet en semaine 13 ; tout est prêt en fin de semaine 12. Semaine 11 : augmentation, entraînement, E1, E3, E4 r = 16. Semaine 12 : bonus, analyse, registre, `run_pipeline.py`, Human-in-the-Loop minimal + Docker, documentation, rapport et slides. Travail à deux, sans rôles fixes.
- **Directives du prof (feuille Excel) :** documentation (README, docstrings, diagrammes) et Human-in-the-Loop (score de confiance, interface de correction, registre d'erreurs, conteneur) obligatoires.

## D027 — Adoption du guide « nouveau projet » (assistant de recherche)
- **Date :** 28/11/2026. **Statut :** en vigueur ; bonus revus par D040.
- **Choix :** journal des décisions + index + `ETAT.md` ; consignes de l'agent courtes ; empreintes SHA-256 des jeux de test avant E1 ; intervalles de confiance par rééchantillonnage ; tableau qualité/coût ; demander la grille de notation et la règle de l'ENSAM sur l'IA. Bonus : analyse fine du code-switching, jeu de test « maison » caché, plusieurs graines.
- **Points du guide dépassés :** « pas d'interface » (remplacé par la directive Human-in-the-Loop) ; « jetons dans les Secrets Kaggle » (remplacé par D021).

## D028 — Empreintes des jeux d'évaluation, intervalles de confiance, tableau qualité/coût
- **Date :** 28/11/2026. **Statut :** en vigueur. Met en œuvre trois points de D027.
- **Empreintes :** un manifeste par jeu d'évaluation dans `eval/manifests/` (tests propres, 4 tests bruités, 4 validations bruitées) : index, durée, SHA-256 de l'audio (échantillons PCM 16 bits décodés), SHA-256 du texte ; `empreintes.tsv` donne l'empreinte globale de chaque jeu. Créés une fois par `scripts/build_manifests.py` ; `scripts/fetch_data.py` les vérifie à chaque session et s'arrête si un jeu a changé.
- **Texte en empreinte, pas en clair :** le dépôt est public ; les licences de Casablanca (CC BY-NC-ND) et de MoulSot (non déclarée) interdisent de republier les transcriptions.
- **Intervalles de confiance :** IC à 95 % du WER et du CER par bootstrap sur les extraits (1 000 tirages, graine fixe) ; gain relatif entre deux modèles par bootstrap apparié (mêmes extraits tirés pour les deux). Bornes enregistrées dans MLflow (`<jeu>/wer_ci_low`, `<jeu>/wer_ci_high`, idem CER).
- **Qualité/coût :** chaque run enregistre `cost/params_trained`, `cost/params_total`, `cost/params_trained_pct`, `cost/train_seconds`, `cost/eval_seconds`, `cost/gpu_peak_gb` (E0 : 0 paramètre entraîné).
- **Coûts en argent :**

  | Poste | Coût | Pour quoi |
  |---|---|---|
  | Kaggle (GPU T4) | 0 $ | E0–E4 (D032) |
  | Colab Pro, un mois, acheté en S12 | 10 $ | Whisper small (D032, D033) |

- **Pourquoi :** un écart de WER sans intervalle ne dit pas s'il est réel ; un jeu de test modifié en silence fausserait toutes les comparaisons (règle 4 de consignes de l'agent) ; le tableau qualité/coût est demandé par le guide (D027).
- **Reste à faire :** créer les manifestes (un lancement Kaggle CPU) ; brancher `paired_gain_ci` dans la comparaison des runs quand E1 existera.

## D029 — Versions figées dans requirements.txt
- **Date :** 29/11/2026. **Statut :** en vigueur.
- **Choix :** `requirements.txt` épingle les versions exactes relevées sur Kaggle (`versions.txt`, sawti-run version 15, commit c0f7093) : torch 2.11.0, transformers 4.57.6, datasets 3.6.0, peft 0.21.2, librosa 0.11.0, soxr 0.5.0.post1, soundfile 0.14.0, numpy 2.1.3, scipy 1.16.3, audiomentations 0.43.1, mlflow 3.18.0 ; plus huggingface_hub 0.36.2 (journal pip de la même exécution).
- **torch :** Kaggle a `2.11.0+cu130` ; on écrit `torch==2.11.0`, qui accepte cette version locale (PEP 440) sans réinstaller torch. Sur Colab (D032), vérifier la version de torch avant d'installer.
- **Pas encore figés :** accelerate, jiwer, pyyaml, pandas, pytest (absents de `versions.txt`) : bornes gardées, à relever plus tard.
- **Pourquoi :** des résultats reproductibles ; E0 v15 a tourné avec exactement ces versions.
- **torchao (29/11/2026) :** l'image Kaggle contient torchao 0.10.0 ; peft 0.21.2 refuse torchao < 0.16.0 et bloque LoRA (erreur vue à l'essai E1, version 17). Le projet ne se sert pas de torchao : le notebook `kaggle/sawti_run.ipynb` le désinstalle (`pip uninstall -y torchao`) après l'installation et avant les tests.

## D030 — Source des contraintes
- **Date :** 28/11/2026. **Statut :** en vigueur.
- **Choix :** seul le fichier Excel du prof (`4A-Initiation.xlsx`, projet n°6 + feuille « Directives ») est obligatoire. Le cahier des charges a été généré par l'assistant : c'est un document de travail, pas une contrainte. Ses choix peuvent changer s'il existe une meilleure option, avec une raison écrite ici et dans le rapport.
- **Auto-imposé (révisable avec l'accord d'Amine) :** Whisper-base (D003), T4 et GPU gratuits, seuils 10 % / 5 % / 1 point (D001), hyperparamètres (D004), planning (D026).
- **Bonus :** Whisper small en semaine 12, si le temps le permet.
- **En cas de doute sur une contrainte :** vérifier l'Excel, pas le cahier des charges.

## D031 — On garde Whisper
- **Date :** 28/11/2026. **Statut :** en vigueur.
- **Choix :** Whisper reste le modèle du projet.
- **Pourquoi :** il écrit l'arabe et le latin dans un seul modèle (code-switching), contrairement aux wav2vec2 Darija qui écrivent seulement en arabe ; LoRA/PEFT est classique sur Whisper ; E0 est déjà fait.
- **Rejeté :** wav2vec2 Darija (arabe seul).

## D032 — GPU
- **Date :** 28/11/2026. **Statut :** en vigueur.
- **Choix :** Kaggle gratuit pour E0–E4 (automatisé par l'API). Colab Pro (10 $, un mois, acheté en S12) pour Whisper small. Sur Colab, Amine lance les notebooks à la main.

## D033 — Taille du modèle
- **Date :** 28/11/2026. **Statut :** en vigueur. Complète D003.
- **Choix :** Whisper-base pour E0–E4. Ensuite, Whisper small sur E0 + la meilleure configuration, pour mesurer l'effet de la taille.

## D034 — Pas de seuils de gain
- **Date :** 28/11/2026. **Statut :** en vigueur. Remplace les objectifs chiffrés de D001.
- **Choix :** on retire les seuils 10 % / 5 % / 1 point du cahier des charges. On rapporte le gain relatif réel de WER avec son intervalle de confiance (D028).
- **Pourquoi :** l'Excel du prof demande de maximiser le gain, sans seuil (D030).
- **Attention :** la règle de sélection D025 (≤ 1 point de perte sur la validation propre) reste en place : c'est une règle de sélection, pas un objectif.

## D035 — Modules LoRA
- **Date :** 28/11/2026. **Statut :** remplacée par D051 pour le choix des couches d'E3 ; LoRA sur q, v seulement devient un bonus.
- **Choix :** LoRA reste sur `q_proj` et `v_proj` (D004). Bonus : test sur `q_proj`, `k_proj`, `v_proj`, `out_proj` (q, k, v, o).

## D036 — Corrections pour le rapport
- **Date :** 28/11/2026. **Statut :** en vigueur.
- **Choix :** planning réel jusqu'en S13 (au lieu de 16 semaines, D026) ; Human-in-the-Loop obligatoire selon la feuille « Directives » (au lieu de « pas d'interface », D027).

## D037 — Évaluation pendant l'entraînement, choix du checkpoint, un seul GPU
- **Date :** 29/11/2026. **Statut :** en vigueur. Met en œuvre D023 et D025 dans `scripts/train.py` (commun à E1-E5).
- **Validation pendant l'entraînement :** si la validation propre a 1 000 extraits ou moins, elle est évaluée en entier ; sinon, un sous-ensemble FIXE d'environ 600 extraits, tiré avec une graine fixe (42) et proportionnel à chaque source (plus forts restes). Mesure du 29/11/2026 sur le Hub (commit f65db45) : 1 361 extraits (DODa 731, MoulSot 630), donc sous-ensemble de 600 (DODa 322, MoulSot 278, 0,749 h). Son empreinte est dans `eval/manifests/validation_subset.tsv` (empreinte globale a74206d5…) et `scripts/fetch_data.py` la vérifie comme les jeux de test.
- **Checkpoints :** évaluation et checkpoint tous les 200 pas ; arrêt anticipé après 2 évaluations sans progrès du WER ; au plus 5 époques (D023). Sur le disque : les 3 meilleurs (WER du sous-ensemble) + le dernier (pour la reprise), soit au plus 4. Remplace `save_total_limit` du Trainer, qui garde les plus RÉCENTS et pas les 3 meilleurs (validé par Amine le 29/11/2026).
- **Choix final :** les 3 meilleurs checkpoints sont réévalués sur la validation propre COMPLÈTE (1 361) et sur la validation bruitée (4 x 1 361) ; checkpoint retenu = meilleur WER sur la validation propre complète (D025). Le WER bruité moyen est enregistré pour le choix du modèle « production » entre expériences (D025).
- **Test :** une seule fois, après le choix, avec le même code qu'E0 (`src/sawti_asr/evaluate/runner.py`). Le fichier `termine.json` du dossier de sortie empêche une 2e mesure.
- **Un seul GPU :** `CUDA_VISIBLE_DEVICES=0` est fixé dans `scripts/train.py` avant tout import de torch ; l'entraînement refuse de démarrer si plusieurs GPU sont visibles. Kaggle donne 2 T4 : sans cela, le Trainer répartirait les lots sur les deux (DataParallel), ce qui change le batch par GPU et les mesures de coût.
- **Reprise :** relancer la même commande repart du dernier checkpoint du dossier de sortie et rouvre le même run MLflow (`mlflow_run_id.txt`) ; le temps d'entraînement est cumulé entre sessions (`cout.json`).
- **Coûts :** `cost/train_seconds` = entraînement + évaluations périodiques ; `cost/eval_seconds` = transcription des tests (même définition qu'E0) ; `cost/val_final_seconds` = réévaluation des 3 checkpoints.
- **Warmup (non fixé par D004) :** 200 pas de montée linéaire du taux d'apprentissage, choisi par Amine le 29/11/2026.
- **Essai court (`--trial`) :** run MLflow « <exp>-essai », sans mesure sur les tests, sans Model Registry, sans `termine.json` (un `essai.json` à la place) ; `--stop-after N` simule une coupure pour tester la reprise ; `--eval-steps` change l'intervalle d'évaluation et de checkpoint pour l'essai seulement.
- **Rejeté :** évaluer toute la validation à chaque évaluation (plus de deux fois plus d'extraits à chaque fois) ; évaluer sur le test pendant l'entraînement (D025) ; `save_total_limit` seul.

## D038 — Ordre des expériences
- **Date :** 29/11/2026. **Statut :** en vigueur.
- **Choix :** une expérience par nuit, dans l'ordre E1 → E3 → E4 → E2. Les tâches longues sont lancées le soir.
- **Précision (30/11/2026) :** les expériences longues sont lancées vers 18 h, sauf demande contraire d'Amine (E1 v2 lancé le 30/11/2026 dans l'après-midi, à sa demande).

## D039 — Notebooks d'écoute dans Git
- **Date :** 29/11/2026. **Statut :** en vigueur.
- **Choix :** `kaggle/ecoute/` et `kaggle/preview/` vont dans Git, comme preuve d'écoute (notebooks sans sorties, donc sans audio). `07_guide_nouveau_projet.md` reste hors Git (ajouté au `.gitignore`).

## D040 — Bonus
- **Date :** 29/11/2026. **Statut :** en vigueur.
- **Choix :** analyse des points de bascule du code-switching (0 GPU). Test maison caché : optionnel en S12. Plusieurs graines : non (coût GPU).
- **Remplace en partie :** les bonus de D027 (test maison caché et plusieurs graines).
- **Analyse faite (30/11/2026), sur CPU, avec les prédictions déjà calculées :** `scripts/cs_switch_analysis.py` (`src/sawti_asr/evaluate/codeswitch.py`), réutilisable pour E2 à E4. Mesures complémentaires ; notre WER reste la métrique principale.
  - **Méthode :** notre normalisation (latin gardé, en minuscules) et notre alignement mot à mot (jiwer). PIER (Ugan et al. 2025, arXiv 2501.09512) = erreurs sur les seuls mots latins de la référence / nombre de ces mots ; une insertion est rattachée au mot de référence qui la suit, et une insertion finale au dernier mot (convention, l'article ne la fixe pas ; la somme sur tous les mots redonne notre WER). Bascule = mot juste avant ou juste après un changement arabe ↔ latin. IC à 95 % par bootstrap sur les extraits.
  - **test_cs_moulsot (194 extraits, 4 626 mots, dont 399 latins et 711 aux bascules) :**
    - E1 v1 : WER 0,698 [0,642–0,798] ; PIER (mots latins) 0,902 [0,840–0,963] ; erreur sur les mots arabes 0,678 [0,615–0,788] ; erreur aux bascules 0,768 [0,722–0,809] contre 0,685 [0,620–0,803] ailleurs, écart +0,083 [−0,044 ; +0,166] (non significatif) ; latin produit : 3,1 % des mots prédits [2,2–4,2] (référence : 8,6 %), dont 54 / 142 corrects, soit 38,0 % [26,0–50,7].
    - E0 : WER 1,405 [1,232–1,587] ; PIER 1,852 [1,003–3,050] ; 5 mots latins produits, 0 correct.
  - **Limite :** un mot emprunté au français mais écrit en arabe dans la référence (règle D002) compte comme mot arabe, même s'il est français à l'oral.

## D041 — Human-in-the-Loop (détails en S12)
- **Date :** 29/11/2026. **Statut :** en vigueur (directive de la feuille Excel, D036).
- **Score de confiance par mot :** à partir des probabilités des tokens ; score de la phrase = score du mot le plus faible ; calibration par température sur la validation.
- **Règle à part :** toute boucle (prédiction plus de 3 fois trop longue) va à un humain.
- **Mesure :** qualité du score (AUC) ; seuil choisi sur la validation (jamais sur le test, D025).

## D042 — Leçons de VoxaPlus
- **Date :** 29/11/2026. **Statut :** en vigueur.
- **(1)** Calculer aussi le WER avec la normalisation de l'Open Universal Arabic ASR Leaderboard.
  - **Fait (30/11/2026) :** `normalize_arabic_text` recopiée telle quelle depuis `eval.py` du dépôt officiel (https://github.com/Natural-Language-Processing-Elm/open_universal_arabic_asr_leaderboard, commit 8fce859) dans `src/sawti_asr/evaluate/leaderboard.py` ; option `normalizer` de `evaluate/metrics.py`, notre WER est inchangé ; calcul sur CPU : `scripts/leaderboard_wer.py`. Copie identique à l'original sur les 56 948 textes de E0 et E1 v1.
  - **Licence :** le dépôt ne déclare aucune licence (pas de fichier LICENSE, champ licence vide sur GitHub).
  - **Latin :** PAS mis en minuscules (aucun `lower()` dans le code) ; ponctuation supprimée sans espace (« l'entrée » → « lentrée ») ; ء supprimé, ؤ → و, ئ → ي, و isolé collé au mot suivant.
  - **Résultats (WER leaderboard [IC 95 %] ; notre WER entre parenthèses) :** E1 v1 : propre 0,542 [0,527–0,558] (0,542) ; spontané 0,643 [0,630–0,658] (0,645) ; CS 0,696 [0,639–0,796] (0,698) ; externe 0,765 [0,749–0,783] (0,776) ; bruité 20 dB 0,602 (0,603), 10 dB 0,672 (0,672), 5 dB 0,745 (0,745), 0 dB 0,874 (0,875). E0 : propre 1,334 (1,336) ; spontané 1,184 (1,189) ; CS 1,406 (1,405) ; externe 1,487 (1,461) ; bruité 1,528 / 1,659 / 1,783 / 2,188. CER leaderboard E1 v1 : 0,199 / 0,251 / 0,306 / 0,341 / 0,235 / 0,289 / 0,354 / 0,500. Écart avec notre WER : au plus 0,026 (test externe d'E0) ; tableaux complets dans `leaderboard_metrics.csv` de chaque dossier de résultats.
  - **Écart de test avec VoxaPlus :** notre test MoulSot a 1 953 extraits, contre 1 962 chez VoxaPlus (9 extraits en latin seul retirés, D012) : les chiffres ne sont pas exactement comparables.
- **(2)** Écrire une fiche du modèle (paramètres, écriture produite, limites, licences des données) dans le Model Registry.
- **(3)** En S12, évaluer MoulSot v0.3 et VoxaPlus sur notre test MoulSot, comme références.
- **(4)** Vérifier l'oubli du français après le fine-tuning ; décision après les résultats sur le code-switching.

## Perspectives du rapport et décisions en attente (29/11/2026)
- **Perspectives :** pseudo-étiquetage (un gros modèle transcrit de l'audio non étiqueté pour entraîner le petit), comme VoxaPlus. Petite mesure en S12 si on a le temps : vérifier si MoulSot v0.3 écrit le français en latin.
- **En attente :** 2 expériences en parallèle sur les 2 GPU (décision avec les chiffres de l'essai E1). L'augmentation de gain est décidée (D043).

## D043 — Augmentation de gain (E2 et E4)
- **Date :** 29/11/2026. **Statut :** en vigueur. Complète D020.
- **Choix :** dans E2 et E4, sur le train seulement : gain aléatoire tiré uniformément entre −20 et +6 dB, p = 0,5 (`configs/augment.yaml`, section `gain`). Ordre : vitesse → pitch → gain → bruit. Si le gain fait dépasser le pic de 1, l'extrait est ramené à un pic de 1 (pas d'écrêtage). E1 et E3 n'ont aucune augmentation.
- **Pourquoi :** les locuteurs DODa vont de −14,7 dBFS (F1) à −40,9 dBFS (F2) (`docs/ECOUTE.md`) ; F2 est le seul locuteur DODa de la validation et le plus faible.
- **Inchangé :** les jeux de validation et de test (aucune augmentation hors du train).

## D044 — Normalisation du pic dans les jeux bruités
- **Date :** 29/11/2026. **Statut :** en vigueur. Précise D016.
- **Choix :** on garde la normalisation du pic dans `mix_at_snr` : si le mélange dépasse 1, tout l'extrait est divisé par son pic. Pas de saturation, SNR exact.
- **Documenté :** à 0 dB, 20 % des extraits du test bruité et 26 % de la validation bruitée deviennent plus faibles, jusqu'à environ 20 dB (pic avant normalisation jusqu'à 9,7 et 10,7) (`docs/ECOUTE.md`). Les jeux bruités et leurs empreintes ne changent pas.
- **Rejeté :** écrêter (déforme la parole) ; réduire le bruit au lieu de la parole (le SNR ne serait plus celui annoncé).

## D045 — PC d'Amine
- **Date :** 29/11/2026. **Statut :** en vigueur.
- **Configuration :** Windows ; NVIDIA GeForce RTX 3050 Laptop, 4 Go dédiés (+ AMD Radeon intégré, inutile pour l'IA) ; RAM 15,3 Go, souvent utilisée à environ 85 % ; SSD NVMe de 477 Go.
- **Tâches conseillées sur le PC :** transcription avec Whisper-base, démo HITL (Gradio + SQLite), Docker, petits tests de code sur GPU, tests sur CPU.
- **À ne pas faire sur le PC :** entraînement d'E1 à E5 (reste sur Kaggle T4, pour des coûts comparables) ; Whisper small (mémoire trop juste).
- **Règle :** quand une tâche peut tourner sur le PC, la proposer à Amine avant de la lancer.

## D047 — Patience de l'arrêt anticipé : 4 évaluations
- **Date :** 30/11/2026. **Statut :** en vigueur. Modifie D023.
- **Choix :** l'entraînement s'arrête après 4 évaluations sans progrès du WER (au lieu de 2), pour E1 à E5 (même règle pour toutes). Évaluation tous les 200 pas sur les 600 extraits de validation, 5 époques au maximum : inchangés.
- **Pourquoi :** dans E1 v1 (patience 2, arrêté au pas 1800, 1,13 époque), le WER des 600 extraits varie beaucoup d'une évaluation à l'autre (0,637 → 0,713 → 0,650 aux pas 1400, 1600 et 1800) alors que la perte de validation baisse sans arrêt (1,095 au pas 200 → 0,653 au pas 1800). Décision prise sur la validation, jamais sur le test (D025).
- **Conséquence :** E1 v1 reste dans MLflow pour la transparence (run `8b4be50ad1a544489de8f105771c9da1`, Model Registry `sawti-whisper-base-e1` version 1). La référence des gains devient E1 v2 (patience 4).

## D048 — Vitesse d'entraînement : temps par pas envoyé à MLflow tous les 25 pas
- **Date :** 30/11/2026. **Statut :** en vigueur.
- **Problème :** dans E1 v1, un pas prenait environ 2,0 s au lieu des 0,70 s mesurés pendant l'essai (le chiffre de l'essai ne comptait que le calcul).
- **Diagnostic (sawti-run version 21, T4, environ 7 min de GPU, mode essai : ni test, ni Model Registry ; `scripts/bench_speed.py`) :**
  - lecture d'un extrait 0,7 ms (médiane), features log-Mel 6,6 ms, étiquettes 0,3 ms ; audio déjà à 16 kHz (pas de rééchantillonnage) ; 4 CPU ;
  - lecture seule d'un lot de 16 : 0,10 s en moyenne avec 2 processus, 0,08 s avec 4 : bien plus rapide que le GPU ;
  - un envoi `mlflow.log_metrics` à DagsHub : 0,38 s en moyenne, jusqu'à 4,0 s ;
  - 25 vrais pas : 1,71 s par pas avec l'envoi MLflow à chaque pas (médiane 0,77, p90 3,98) ; 0,65 s sans cet envoi ; 0,67 s avec 4 processus de lecture (aucun gain).
  - **Cause :** `time/step_seconds` était envoyé à DagsHub à chaque pas, en attendant la réponse du réseau. La lecture de l'audio, le rééchantillonnage et les features ne sont pas en cause ; `num_workers` non plus.
- **Correction :** les durées restent en mémoire ; MLflow reçoit leur moyenne tous les `logging_steps` (25) pas (`src/sawti_asr/train/runner.py`). Rien d'autre ne change : mêmes données, mêmes lots, mêmes réglages, mêmes résultats ; `dataloader_num_workers` reste à 2. Options `dataloader_persistent_workers` et `dataloader_pin_memory` ajoutées à la config, sans changer leur valeur.
- **Vérification (version 23, même test, 50 pas, environ 7 min de GPU) :** 0,68 s par pas avec MLflow (médiane 0,64) contre 1,71 s avant ; 0,68 s sans MLflow. Tests : 57 sur Kaggle et 71 sur le PC passent.
- **Conséquence :** une expérience complète (5 époques, 7 965 pas) prend au maximum environ 3 h au lieu d'environ 6 h (estimation : 1,5 h d'entraînement + 39 évaluations d'environ 1 min + réévaluation finale environ 30 min + test environ 15 min).

## D049 — File d'attente Kaggle : annulation et relance automatiques
- **Date :** 30/11/2026. **Statut :** en vigueur ; réglages assouplis le 30/11/2026 (voir « Révision »). Règle permanente (consignes de l'agent, règle 13) ; complète la règle 11.
- **Règle :** t = heure du premier lancement d'un notebook. En file d'attente (QUEUED) depuis plus de 15 min : annuler puis relancer exactement la même configuration, et recommencer tant qu'il n'a pas démarré, au plus 8 relances. À t + 2 h sans démarrage (ou après la 8e relance) : annuler la dernière version, ne plus relancer, prévenir Amine avec la liste des tentatives (heures, statut de chaque version) et proposer deux options : réessayer plus tard ou passer sur Colab Pro. Dès que le notebook démarre (RUNNING) : plus aucune annulation, surveillance seulement jusqu'à la fin.
- **Sécurités :** jamais de changement du type de GPU (toujours T4, pour des comparaisons justes entre E1 et E4) ; une seule version active à la fois (relance seulement après l'annulation confirmée : pas de doublon, limite de 2 sessions GPU) ; annulation sur kaggle.com dans le Chrome d'Amine (l'API ne sait pas annuler), dans les limites de la règle 11 ; chaque tentative (heure, version, statut) notée dans le rapport.
- **Outil :** `scripts/kaggle_watch.py` (`lancer`, `surveiller`, `relancer`, `rapport`). La configuration est figée au premier lancement (copie de `kaggle/sawti_run.ipynb` et `kernel-metadata.json` dans `kaggle/output/attente/`, empreinte SHA-256 vérifiée avant chaque relance) ; journal des tentatives dans `kaggle/output/attente/journal.json` (hors Git). Test sans réseau : `tests/test_kaggle_watch.py`.
- **Pourquoi :** les versions 20 (1 h 40) et 22 (28 min) sont restées bloquées en file d'attente ; annulées puis relancées, les versions 21 et 23 ont démarré en moins d'une minute.
- **Révision (30/11/2026, validée par Amine) :** premiers réglages : relance après 5 min, arrêt à t + 30 min, sans limite de relances. Trop sévères : annuler trop souvent remet peut-être en fin de file ; un autre projet relance après 15 min (PR #11 de Tej-128/jove-visualize-studio). Nouveaux réglages : 15 min, t + 2 h, au plus 8 relances. Appliqués tout de suite à E1 v2 (t = 15 h 28, arrêt au plus tard à 17 h 28 ; versions 24 et 25 annulées avec l'ancien réglage, version 26 en file).

## D050 — Notes pour le rapport et prédictions dans MLflow
- **Date :** 30/11/2026. **Statut :** en vigueur. Règle permanente (consignes de l'agent, règle 14).
- **Choix :** `docs/NOTES_RAPPORT.md` rassemble tout ce qui servira au rapport (contexte, données, bruit et augmentations, méthode, résultats par expérience, analyses, état de l'art, infrastructure et coûts, problèmes et solutions, limites, perspectives, sources). Après chaque expérience, analyse ou décision, on y ajoute les chiffres, tableaux et sources, et on le commite.
- **Pourquoi :** Amine écrit tout le rapport à la fin ; rien ne doit dépendre de la mémoire ou de ce PC.
- **Prédictions dans MLflow :** les prédictions des 8 jeux de test sont déjà envoyées comme artefacts du run (`predictions/`) par le code d'évaluation, pour E0 et pour E1-E5 ; vérifié sur DagsHub le 30/11/2026 pour E0 (v15) et E1 v1 (v19) : 8 fichiers chacun. Ajoutés à la main le 30/11/2026 dans `analyses/` : `leaderboard_metrics.csv` (E0, E1 v1) et `cs_analysis_e0_e1v1.csv` (E1 v1).

## D051 — Configuration d'E3 : LoRA sur l'attention et le MLP
- **Date :** 30/11/2026. **Statut :** en vigueur, validée par Amine. Remplace le choix des couches de D035 pour E3.
- **Choix :** LoRA sur toutes les couches linéaires de l'attention et du MLP, dans l'encodeur et le décodeur : `q_proj`, `k_proj`, `v_proj`, `out_proj`, `fc1`, `fc2` (dans le décodeur, l'auto-attention et l'attention croisée). r = 16, alpha = 32, dropout = 0,05, lr = 1e-3 ; sans augmentation ; batch effectif 16, warmup 200, patience 4, au plus 5 époques, évaluation tous les 200 pas sur le sous-ensemble de 600 (D037, D047) ; Model Registry `sawti-whisper-base-e3`. Fichier : `configs/experiments/e3_lora.yaml` ; seuls LoRA, le taux d'apprentissage et le nom du registre diffèrent d'E1.
- **Paramètres entraînés (calcul exact sur l'architecture de whisper-base, test `test_e3_parametres_entraines_whisper_base`) :** 2 162 688 sur 74 756 608, soit 2,89 % (modèle de base : 72 593 920, comme E0 et E1). Par couche : r × (entrée + sortie) ; encodeur 6 × (4 attention + fc1 + fc2) = 884 736 ; décodeur 6 × (8 attention + fc1 + fc2) = 1 277 952.
- **Gradient checkpointing :** `enable_input_require_grads()` est appelé avant LoRA (`train/model.py`) et le Trainer utilise `use_reentrant=False`. Test sur CPU (`test_e3_lora_apprend_avec_gradient_checkpointing`, Whisper minuscule) : l'encodeur et le décodeur reçoivent des gradients, la perte baisse à chaque pas, les pertes sont identiques avec et sans checkpointing, et les poids de base ne bougent pas.
- **Pourquoi :** LoRA sur l'attention seule fait moins bien, même avec peu de données (Thinking Machines, « LoRA Without Regret », 2025 ; Biderman et al. 2024, « LoRA Learns Less and Forgets Less », arXiv 2405.09673) ; sur Whisper, une étude utilise q, k, v, o, fc1, fc2 avec lr 1e-3 (Xu et al. 2024, arXiv 2408.10680).
- **Bonus :** LoRA sur `q_proj` et `v_proj` seulement (ancien choix de D035). E4 (LoRA + augmentation) : couches à confirmer dans sa propre décision ; les tests r = 8 et 32 de D004 restent des bonus.

## D052 — Taux d'apprentissage de LoRA revu (E3b, E3c), même règle d'arrêt
- **Date :** 30/11/2026. **Statut :** en vigueur, validée par Amine. Complète D051.
- **Constat (E3, lr 1e-3) :** arrêt anticipé au pas 2800 (1,76 époque sur 5) ; WER du sous-ensemble de 600 très instable (0,638 au pas 2400, 0,762 au pas 2600, 0,649 au pas 2800) alors que la perte de validation baissait encore (0,733 → 0,715 → 0,699). E3 reste moins bon qu'E1 v2 de 4 à 7,5 % sur 6 jeux de test sur 8.
- **Causes probables :**
  - (1) lr 1e-3 trop fort pour Whisper-base. Nareddy et al. 2025 (arXiv 2506.21990, LoRA sur Whisper, voix de pilotes) : 1e-3 est le meilleur lr pour Medium et Small ; pour Base et Tiny, 1e-3 « entraîne parfois une dégradation » (sur Base, 1e-3 reste pourtant le meilleur pour la plupart des normalisations de leur tableau 14 : l'indice est faible). He et al. 2024 (arXiv 2411.16775) : LoRA devient instable sans un lr approprié ; section 3.3, « Finding 3: Higher LoRA rank is more sensitive to the learning rate » : un rang bas tolère mieux un lr fort (au rang 8, 1e-3 donne même le meilleur résultat), et plus le rang monte, plus un lr bas stabilise l'entraînement (vérifié dans le corps de l'article le 30/11/2026 ; cadre différent du nôtre : texte, T5 sur SuperNI, pas de la parole). E3 utilise r = 16.
  - (2) Le WER de validation peut remonter alors que la perte baisse, ce qui déclenche l'arrêt anticipé trop tôt (vu ici sur E3 et déjà sur E1 v1).
- **Décision :** la règle d'arrêt reste la même pour toutes les expériences (patience 4 sur le WER du sous-ensemble, D047), pour des comparaisons justes. Seul le lr de LoRA est revu : E3b lr 5e-4 et E3c lr 2e-4, tout le reste identique à E3 (`configs/experiments/e3b_lora_lr5e-4.yaml`, `e3c_lora_lr2e-4.yaml`, Model Registry `sawti-whisper-base-e3b` et `-e3c`). Le meilleur lr des trois (E3, E3b, E3c) est choisi sur le WER de la validation propre complète du checkpoint retenu, jamais sur le test (D025).
- **Plan :** E3b et E3c en parallèle (date et heure à décider par Amine) sur Kaggle, dans deux notebooks séparés (`sawti-run-e3b`, `sawti-run-e3c`, préparés par `scripts/make_kernel.py`), règle 13. Nuit suivante : E4 avec le meilleur lr, en parallèle d'E2.
- **Transparence :** E3 (lr 1e-3) reste dans le rapport et dans MLflow.

## D053 — E2 et E4 : configs, court test de l'augmentation, vitesse au lancement
- **Date :** 30/11/2026. **Statut :** en vigueur, validée par Amine.
- **Configs (non lancées) :** `configs/experiments/e2_fullft_aug.yaml` = E1 + augmentation (lr 1e-5, Model Registry `sawti-whisper-base-e2`) ; `configs/experiments/e4_lora_aug.yaml` = E3 + augmentation (mêmes couches LoRA, r = 16, alpha 32, dropout 0,05, Model Registry `sawti-whisper-base-e4`). Diff et test : seuls `augment.enabled` et les champs qui nomment l'expérience diffèrent (identifiant, description, dossier de sortie, registre). Le lr d'E4 vaut `null` (« à fixer » : meilleur d'E3, E3b, E3c sur la validation propre complète, D052) ; `scripts/train.py` refuse alors le lancement complet, et `--learning-rate` n'est permis qu'avec `--trial`.
- **Correction avant E2 et E4 :** la graine d'augmentation de chaque processus de lecture était `seed + 1000 × (id + 1)`, la même à chaque époque, car les processus sont recréés à chaque époque (`persistent_workers` désactivé). Elle vient maintenant de la graine torch du processus (`get_worker_info().seed`), nouvelle à chaque époque et différente par processus, reproductible avec la graine du Trainer (`train/data.py`). E1 et E3 n'étaient pas concernés (sans augmentation).
- **Court test sur Kaggle (sawti-run version 30, 30/11/2026 22 h 43 à 22 h 51, environ 7 min de GPU, mode essai : aucune mesure sur le test, rien dans le Model Registry, aucun run MLflow ; `scripts/check_augment.py`) :**
  - 300 extraits réels du train, 0 erreur ; part des extraits touchés : vitesse 0,297, pitch 0,277, gain 0,503, bruit 0,490, SpecAugment 1,0 (attendu : 0,3 / 0,3 / 0,5 / 0,5 / 1) ; bruits ESC-50 des plis 1 à 4 seulement (39 / 39 / 38 / 31 ; 1 597 clips chargés) ; 0,018 s par extrait sur le CPU.
  - Gain : pic après le gain au plus 1,0, jamais au-dessus. Constat : le pic final atteint 2,08 sur au moins un extrait ; le mélange avec le bruit ramène toujours le pic à 1, donc cela vient de la vitesse ou du pitch sur un extrait sans bruit. Laissé tel quel (features en float, pas d'écrêtage), à discuter.
  - **Correction (30/11/2026, validée par Amine) :** après la vitesse et le pitch, si le pic dépasse 1, tout l'extrait est divisé par son pic (pas d'écrêtage), comme pour le gain et le bruit (`augment/augmenter.py`, pic d'avant noté dans `aug.last["peak_after_speed_pitch"]`). Le hasard ne change pas (aucun tirage en plus). Tests : `test_pic_ramene_a_1_apres_vitesse_et_pitch`, `test_pic_inchange_si_vitesse_et_pitch_restent_sous_1`. Nombre d'extraits concernés sur les 300 du court test : pas encore compté (seul le pic maximum avait été enregistré) ; `scripts/check_augment.py` compte maintenant `vitesse_pitch_depasse_1_avant_correction` et `final_depasse_1`, à relancer sur Kaggle avec l'accord d'Amine (mêmes graines, donc mêmes 300 extraits et mêmes tirages).
  - **Compte au vrai lancement d'E2 (demandé par Amine le 30/11/2026, pas de relance du court test) :** l'augmenteur compte les extraits augmentés, ceux touchés par la vitesse ou le pitch, et parmi eux ceux dont le pic dépassait 1 avant correction ; chaque processus de lecture écrit ses compteurs dans `<dossier de sortie>/augment_stats/` ; à la fin de l'entraînement, le runner en fait la somme (toutes époques et sessions), l'envoie à MLflow (`augment/extraits`, `augment/vitesse_ou_pitch`, `augment/vitesse_pitch_depasse_1`) et l'écrit dans `termine.json` (`augment_stats`). Chaque époque recompte les extraits (un même extrait est augmenté une fois par époque). Résultats (01/12/2026) : E2, 64 074 extraits augmentés (4 000 pas × 16 = 64 000, plus les lots préchargés), 32 637 avec vitesse ou pitch, dont **4 825 (14,8 %) au-dessus de 1** avant correction ; E4 : 44 877, 22 904 et **3 385 (14,8 %)**. Le compte des extraits correspond au nombre de pas × 16 : le comptage marche avec les processus de lecture.
  - **Vitesse au lancement (01/12/2026) :** à 15 min, E2 0,72 s par pas réel (seuil 1,4 s) et E4 0,97 s (seuil 2,0 s) : aucun arrêt.
  - Hasard : même extrait, 2 processus recréés à chaque époque : 0 / 6 features identiques entre époques, et premiers tirages des 2 processus différents.
  - Validation et test : features de la validation identiques aux features brutes (20 / 20) ; l'augmenteur est inactif hors du train.
  - 30 pas sans évaluation (sans MLflow) : E2 0,60 s par pas (calcul 0,59 s), E4 (lr provisoire 1e-3) 0,90 s par pas (calcul 0,90 s) ; attente des données au plus 0,009 s : l'augmentation ne ralentit pas l'entraînement. Pic GPU : E2 2,74 Go, E4 2,06 Go.
- **Vitesse au vrai lancement :** pendant les 15 premières minutes d'E2 et d'E4, lire le temps par pas dans MLflow (`time/step_seconds`). S'il dépasse 2 fois le temps sans augmentation (E1 v2 : 0,69 s, donc environ 1,4 s pour E2 ; E3 : 1,03 s, donc environ 2,0 s pour E4), arrêter le run et prévenir Amine.

## D054 — E4b : LoRA + augmentation avec un lr plus bas (2e-4)
- **Date :** 01/12/2026. **Statut :** en vigueur, validée par Amine. Complète D052 et D053.
- **Constat (E4, lr 5e-4) :** arrêt anticipé au pas 2800 (1,76 époque) avec un WER du sous-ensemble instable (0,624 au pas 2000, puis 0,709, 0,676, 0,693, 0,642) alors que la perte baissait encore (0,638), comme E3 avec lr 1e-3. L'augmentation rend l'entraînement plus bruité et LoRA y est sensible au lr.
- **Choix :** E4b = E4 avec lr 2e-4 (celui d'E3c), tout le reste identique (`configs/experiments/e4b_lora_aug_lr2e-4.yaml`, Model Registry `sawti-whisper-base-e4b`) ; test `test_e4b_seul_le_lr_change`. La règle d'arrêt ne change pas (patience 4 sur le WER, D047), pour des comparaisons justes. Le choix entre E4 et E4b se fait sur la validation propre complète, jamais sur le test (D025). E4 reste dans le rapport.
- **Lancement :** notebook séparé `sawti-run-e4b` (`scripts/make_kernel.py`), règle 13, contrôle de vitesse D053 (seuil 2,0 s par pas).
- **Résultat (01/12/2026) :** 5 versions (4 annulées après 15 min en file) ; vitesse 0,96 s par pas. Arrêt anticipé au pas 1800 (1,13 époque ; meilleur WER du sous-ensemble 0,723 au pas 1000) ; validation propre complète **0,709** (E4 : 0,640) → **E4 retenu** ; E4b reste dans le rapport. Run MLflow `567108e7c1574df98edfd5272721a2b4`. Modèle « production » (D025) inchangé : E3b.

## D055 — Augmentation douce, E4c (arrêt lissé) et E5 (phase 2)
- **Date :** 02/12/2026. **Statut :** en vigueur, validée par Amine. Complète D020, D043, D053 et D054 ; E5 remplace le « dosage du bruit » de D005.
- **Pourquoi :** la recette d'E2 et E4 modifie environ 88 % des extraits (1 − 0,7 × 0,7 × 0,5 × 0,5, sans compter SpecAugment), et E4 / E4b se sont arrêtés à 1,76 et 1,13 époque avec un WER du sous-ensemble instable. Balam et al. 2020 (arXiv 2010.12715, QuartzNet) : avec p = 0,3 le WER propre passe de 3,86 à 4,03 % (4,14 % à p = 0,5 ; 4,33 % à 0,7), et leurs modèles finaux utilisent p = 0,1 à 0,2 : une faible probabilité limite la perte sur le propre, sans l'annuler (vérifié dans le texte le 02/12/2026 ; modèle CTC et bruit différents des nôtres).
- **Augmentation douce (`configs/augment_douce.yaml`, choisie par `augment_config` dans l'expérience ; `configs/augment.yaml` n'est pas modifié) :** au plus une transformation par extrait, probabilité totale 0,3, parts égales entre bruit ESC-50 plis 1–4 (SNR uniforme 5–20 dB, et 0 dB dans 10 % des cas bruités), vitesse ×0,9–1,1 et gain −6 à +6 dB ; pas de pitch ; SpecAugment réduit (1 masque de fréquence F = 15, 1 masque de temps, largeur inchangée), appliqué à tous les extraits du train ; pic ramené à 1 ; jamais sur la validation ni le test.
- **E4c (`e4c_lora_augdouce.yaml`) :** E3b + augmentation douce, avec une nouvelle règle d'arrêt (`train/stopping.py`) : pas d'arrêt avant 3 époques ; décision sur le WER lissé (moyenne des 3 dernières évaluations) ; patience de 1,5 époque ; 5 époques au maximum ; les meilleurs checkpoints bruts sont toujours gardés. Choix du checkpoint sur la validation (D025). Registre `sawti-whisper-base-e4c`. **Limite : sa règle d'arrêt diffère de celle d'E3b.**
- **E5 (`e5_phase2.yaml`) :** repart des poids LoRA d'E3b, augmentation douce, lr 1e-4, warmup 160 pas (5 % de 3 186), 2 époques fixes sans arrêt anticipé, checkpoint tous les 400 pas (et le dernier). Tous réévalués sur la validation propre et bruitée complètes ; choix = meilleur WER bruité moyen avec un WER propre ≤ 0,529 (E3b 0,524 + 0,5 point) ; si aucun ne convient, E3b est gardé (ni registre ni test pour E5). Registre `sawti-whisper-base-e5`.
- **Poids de départ d'E5 :** le registre `sawti-whisper-base-e3b` version 1 contient le modèle fusionné, pas l'adaptateur. L'adaptateur vient donc du checkpoint dont cette version est issue (checkpoint-6600), dans la sortie du notebook `sawti-run-e3b` montée par Kaggle (`kernel_sources`). Avant l'entraînement : run MLflow, version du registre, checkpoint et empreinte SHA-256 vérifiés, puis égalité de chaque poids chargé.
- **Résultats (02/12/2026) :** E4c (run `e5e2718b4669467b8b6570b2138250a2`, registre v1) : 5 époques entières, aucun arrêt anticipé, checkpoint 7400, validation 0,504 (bruitée 0,690), test propre 0,390, CS 0,564, 0 dB 0,680. E5 (run `ce819666021f455bb155e748a64b5712`, registre v1) : checkpoint 2800, validation 0,518 (bruitée 0,698), test propre 0,416, CS 0,584, 0 dB 0,711. **Modèle « production » (D025, validation) : E4c remplace E3b** ; intervalle de confiance non disponible pour l'écart E4c / E5 sur la validation. Détails : `docs/NOTES_RAPPORT.md`.
- **Biais de sélection à noter :** plusieurs candidats sont comparés sur la même validation ; E5 en compare environ 8.
- **Sources (`docs/rapport_recherche_2026-12-01.md`, copié le 02/12/2026) :**
  - Dosage et phase 2 : Balam et al. 2020 (QuartzNet, arXiv 2010.12715), tableau 3 relu ; le rapport ajoute p = 1 → WER propre 72,91 %.
  - LoRA sur Whisper-base : Park et Lee, Interspeech 2025, LoRA améliore le CER de 10,35 % face au full fine-tuning (résumé relu ; petit corpus coréen de parole de personnes autistes, ce que le rapport ne précise pas). Rahman 2026 (pashto, arXiv 2604.06507) : LoRA rang 64 nettement moins bon que le full fine-tuning, 21,22 % de WER contre 33,36 points de plus (résumé relu ; le résumé ne dit pas quelles couches, « q et v » vient du rapport). LoRA-Whisper, Interspeech 2024 (titre vérifié). rsLoRA : arXiv 2312.03732 (titre vérifié).
  - Augmentation : Rahman 2026 rapporte aussi 7,25 points de gain avec une augmentation en ligne (résumé relu).
  - Code-switching (pistes, hors E4c et E5) : Ugan et al. 2025 (arXiv 2510.18724, résumé relu ; les chiffres PIER par α viennent du rapport) ; Yang et al. 2023 (arXiv 2311.17382) ; Peng et al. 2023 (arXiv 2305.11095) ; TTS : arXiv 2606.19381 et 2601.00935 (titres vérifiés).
  - Décodage (piste) : Whisper-LM, arXiv 2503.23542 (titre vérifié).
  - Arrêt anticipé lissé : recommandation du rapport, classée « supposé » : aucune publication citée à l'appui.

## D056 — E4c évalué avec un décodage amélioré (faisceau)
- **Date :** 04/12/2026. **Statut :** en vigueur, validée par Amine. Aucun entraînement. Complète D024 (pas d'anti-répétition pendant les expériences, inchangé) et D025.
- **Pourquoi :** toutes les expériences sont évaluées en glouton (max_new_tokens 225). Le rapport de recherche (`docs/rapport_recherche_2026-12-01.md`) classe « faisceau 5 + anti-boucle + plafond de jetons » comme la piste la moins chère (évaluation seule), avec un gain publié de 1,85 à 4,63 points sur des Whisper déjà adaptés (Whisper-LM, arXiv 2503.23542 ; chiffres du rapport, non relus dans l'article).
- **Décodage testé (une seule configuration) :** num_beams = 5 ; no_repeat_ngram_size = 4 (pas moins : la Darija a des répétitions normales comme « واه واه ») ; max_new_tokens = 5 jetons par seconde d'audio + 10 (par lot, extraits groupés par durée voisine, durée la plus longue du lot) ; langue « ar », tâche « transcribe ». Comparé au glouton actuel d'E4c.
- **Modèle :** E4c lu dans le Model Registry (`sawti-whisper-base-e4c` version 1, run `e5e2718b…` vérifié) ; le registre n'est pas modifié. Contrôle de départ : le glouton doit redonner 0,504 sur la validation propre complète (écart permis 0,002), sinon arrêt sans rien d'autre.
- **Règle (D025, validation seulement) :** le glouton est remesuré sur la validation propre et bruitée complètes, puis le faisceau. Le faisceau est retenu seulement si son WER bruité moyen est plus bas ET son WER propre pas plus haut. Seulement s'il est retenu : les 8 jeux de test, une seule fois, en faisceau ; sinon pas de test.
- **Code :** `src/sawti_asr/evaluate/decoding.py`, option `decoding` de `evaluate/runner.py` (glouton inchangé), `scripts/eval_decoding.py`, `configs/experiments/e4c_beam5.yaml`, `scripts/make_kernel.py --script`. Tests : `tests/test_decoding.py`.
- **Résultat (04/12/2026) :** contrôle OK (glouton 0,504, écart 0,0000). Validation glouton / faisceau : propre 0,504 / 0,529, bruitée moyenne 0,690 / 0,647 → **non retenu** (propre dégradé) ; **test non mesuré** ; E4c reste en glouton. Le faisceau triple les délétions (0,054 → 0,173 sur le propre), surtout sur la parole rapide : plafond de 5 jetons/s probablement trop bas (cause non isolée). Run MLflow `3858696542ad40c6b8d7e48b5e74365b` ; registre inchangé.
- **Second essai (05/12/2026, accepté par Amine) :** même faisceau (num_beams = 5, no_repeat_ngram_size = 4 inchangé) avec le plafond du glouton (max_new_tokens = 225, fixe) pour isoler l'effet du plafond ; même règle D025. Config `configs/experiments/e4c_beam5_cap225.yaml` (option `max_new_tokens` de `decoding.py`), notebook `sawti-eval-beam5-cap225`, run MLflow « E4c-beam5-cap225 » `b8db198ed6d94b5db866afb8ca36b891`, commit f4857a3 ; registre inchangé. Versions 1 et 2 en file plus de 15 min, annulées sur kaggle.com (13 h 07 et 13 h 25) ; version 3 RUNNING à 13 h 26, finie à 14 h 25.
- **Résultat du second essai :** contrôle OK (0,504, écart 0,0000). Validation glouton / faisceau-225 : propre 0,504 / **0,470**, bruitée moyenne 0,690 / **0,609** → **retenu** ; test mesuré une seule fois : gain WER sur E4c glouton de +4,1 % (CS) à +9,6 % (20 dB), significatif sur les 8 jeux. Avec 225 jetons, les délétions ne montent plus (0,054 → 0,051 sur le propre) : la perte du 1er essai venait bien du plafond de 5 jetons/s. **E4c est désormais évalué en faisceau 5 + anti-répétition 4 + plafond 225** (modèle inchangé).
- **Limites :** deux configurations de décodage comparées sur la même validation (léger biais de sélection, le test n'a servi à aucun choix). Les autres expériences (E0–E5) restent mesurées en glouton : le gain d'E4c-faisceau sur E1 v2 mélange modèle et décodage ; pour comparer les modèles entre eux, garder les chiffres en glouton.
- **Lancement :** notebook séparé `sawti-eval-beam5`, un GPU T4, règle 13 ; run MLflow séparé « E4c-beam5 ». Quota avant lancement : 4,41 h ; durée estimée au plus 2 h (faisceau 2 à 5 fois plus lent que le glouton : validation 446 s et test 710 s en glouton pour E4c).

## D057 — On garde le français : D002 inchangée, faiblesse présentée comme une limite
- **Date :** 16/12/2026. **Statut :** en vigueur, décidée par Amine. Confirme D002.
- **Choix :** la convention D002 ne change pas : Darija en lettres arabes, mots français en lettres latines, pas d'Arabizi. La faiblesse des modèles sur les mots français est présentée dans le rapport comme une limite du projet (section « Limite : le français » de `docs/NOTES_RAPPORT.md`), sans la cacher.
- **Pourquoi :** (1) le cahier des charges demande le code-switching français-arabe et son évaluation ; (2) tout écrire en lettres arabes obligerait à refaire les données, les jeux de test figés et tous les entraînements avant la semaine 13 ; (3) une limite présentée honnêtement, avec ses chiffres, vaut mieux qu'un changement de convention en fin de projet.
- **Constat (chiffres déjà notés, test_cs_moulsot) :** PIER d'E4c 0,885 en glouton et 0,877 en faisceau, contre un WER de 0,564 et 0,541 sur le même jeu ; 189 mots latins produits en glouton (134 en faisceau) pour 399 dans la référence ; 36,0 % du latin produit est correct en glouton, 50,7 % en faisceau. Détail et sources : `docs/NOTES_RAPPORT.md`.
- **Rejeté :** tout réécrire en lettres arabes (déjà rejeté par D002 ; coût en données et en GPU trop haut à ce stade).

## D058 — Démo HITL : E4c en glouton sur CPU, confiance calibrée, alertes, base d'erreurs
- **Date :** 16/12/2026. **Statut :** en vigueur ; seuils, alertes, plan des fichiers, téléchargement d'ESC-50 et démarrage de Docker validés par Amine. Pour la présentation d'avancement.
- **Modèle :** E4c (Model Registry `sawti-whisper-base-e4c` v1, poids LoRA fusionnés, 277 Mo) téléchargé dans `models/e4c-v1/` (hors Git) par `scripts/fetch_e4c.py` ; décodage **glouton** uniquement (pas le faisceau de D056), CPU, fp32, langue « ar », plafond 225 jetons. Contrôle : WER glouton sur CPU 0,512 sur le sous-ensemble de 600 (= WER d'E4c au pas 7400 pendant l'entraînement).
- **Confiance :** jeton = probabilité calibrée (softmax des logits bruts / T) du jeton choisi ; mot = minimum de ses jetons ; phrase = minimum de ses mots. Couleurs : vert ≥ 0,80, orange ≥ 0,50, rouge < 0,50. « À revoir » si le score de la phrase < 0,50 ou s'il y a une alerte.
- **Alertes :** boucle (même groupe de 1 à 4 mots répété au moins 4 fois de suite, ou plafond de jetons atteint sans fin) ; longueur anormale (texte vide, > 5 mots/s, ou < 0,3 mot/s pour un audio de plus de 2 s) ; mot latin (au moins un, faiblesse connue, D057).
- **Calibration :** T minimise la NLL des jetons de référence (passage forcé) sur le sous-ensemble fixe de 600 extraits de validation (empreinte vérifiée ; rien sur le test, D025). Log-somme-exp gardé sur une grille de T (0,50 à 4,00, pas 0,05) puis spline. **Résultat : T = 0,982** (NLL 0,7224 → 0,7219) ; ECE de la confiance par mot des sorties gloutonnes **0,132 avant, 0,140 après** : la température ne corrige pas l'excès de confiance par mot (confiance moyenne 0,68, précision 0,54), qui vient du passage jeton → mot et du glouton, pas de l'échelle des jetons. T est gardée telle quelle (règle fixée avant la mesure) ; la limite est notée. Run MLflow « HITL-calibration » `d5c416498e5045099016f03812b6fdf8`.
- **Démo :** API FastAPI (`demo/api/app.py`, Swagger sur /docs), interface Gradio (`demo/ui/app.py`, appelle l'API), base SQLite `demo_data/hitl.sqlite` (volume partagé, hors Git), `docker-compose.yml` (deux conteneurs) ; même démo sans Docker (uvicorn + python), même modèle, même config, même base. WSL limité à 4 Go (`%USERPROFILE%\.wslconfig`).
- **Présentation (ajout du 16/12/2026, logique inchangée) :** interface Gradio en thème sombre (deux colonnes, mots en pastilles colorées avec la confiance au survol, jauge du score, badge « Accepté » / « À revoir », alertes en badges, arabe de droite à gauche en IBM Plex Sans Arabic, légende avec la précision par couleur lue dans `eval/hitl/calibration_couleurs.csv` via GET /health) ; onglet « Historique » (20 dernières corrections, lecture seule, via la nouvelle route GET /history : l'interface ne lit jamais la base) ; Swagger sombre, routes groupées (Transcription, Relecture humaine, Santé) avec description et exemple tiré d'une vraie réponse. Hors ligne : Swagger UI 5.32.4 et polices (Inter, IBM Plex Sans Arabic, OFL) dans `demo/static/` avec leurs licences, aucun CDN, ReDoc désactivé ; vérifié avec les CDN bloqués dans les conteneurs et 0 requête hors 127.0.0.1 dans le navigateur.
- **Interface plus professionnelle (ajout du 17/12/2026, logique inchangée) :** pleine largeur centrée (lisible de 1366 à 1920 px) ; audio, 3 exemples (« Propre », « Bruité 10 dB », « Code-switching », lus dans `demo_data/e2e` hors Git, monté en lecture seule ; absents = boutons cachés) et Transcrire à gauche ; légende sur une ligne (lue sur /health), résultat, correction et Valider (vert) à droite ; indicateur ① Audio → ② Résultat → ③ Correction ; après Valider, « ✓ Enregistré · WER … » et mots changés par l'humain mis en évidence (comparaison mot à mot, `demo/ui/ui_helpers.py`, testée).
- **Limites :** confiance par mot trop haute (ECE 0,14) ; 69 % des phrases de validation sont « à revoir » (WER ~0,5, et toutes les phrases avec du latin) ; le faisceau (meilleur, D056) n'est pas dans la démo ; validation bruitée reconstruite sous Windows identique au jeu figé pour 26 à 62 % des extraits seulement (arrondi probable du rééchantillonnage d'ESC-50, non vérifié) : la démo n'utilise que des extraits identiques ; une seule langue forcée « ar ».

## D059 — Réorganisation du dépôt (déplacements seulement)
- **Date :** 16/12/2026. **Statut :** en vigueur ; plan validé par Amine (demande du binôme : dépôt plus facile à lire).
- **Règle :** on déplace, on ne supprime rien. Déplacements par `git mv` (historique gardé), aucune logique modifiée.
- **Structure :** `scripts/` en sous-dossiers par étape (data, train, eval, augment, kaggle, hitl) ; `configs/augment/` (forte, douce) ;
  `kaggle/` ne garde que le lanceur `sawti_run.ipynb` et son `kernel-metadata.json` ; les autres notebooks vont dans
  `notebooks/` (exploration, archive), chacun avec son `kernel-metadata.json` pour rester poussable sur Kaggle ;
  `docs/` en `decisions/`, `suivi/`, `rapport/`, avec un index `docs/README.md`. `.dockerignore` reste à la racine (Docker le lit là).
- **Références :** chemins corrigés dans le code, les configs, les tests, les lanceurs Kaggle, docker-compose, les Dockerfile,
  consignes de l'agent, README, ETAT et NOTES_RAPPORT. Les décisions D001 à D058 ne sont pas réécrites : leurs anciens chemins se lisent
  avec le tableau ci-dessous. Un en-tête de description a été ajouté aux fichiers qui n'en avaient pas.
- **Limite :** les notebooks Kaggle déjà poussés (versions passées) gardent les anciens chemins ; ils ne sont pas relancés.

| Ancien chemin | Nouveau chemin |
|---|---|
| `configs/augment_douce.yaml` | `configs/augment/douce.yaml` |
| `configs/augment.yaml` | `configs/augment/forte.yaml` |
| `docs/DECISIONS.md` | `docs/decisions/DECISIONS.md` |
| `docs/DECISIONS_INDEX.md` | `docs/decisions/DECISIONS_INDEX.md` |
| `docs/NOTES_RAPPORT.md` | `docs/rapport/NOTES_RAPPORT.md` |
| `docs/Sawti-ASR_dossier_technique.pdf` | `docs/rapport/Sawti-ASR_dossier_technique.pdf` |
| `docs/rapport_recherche_2026-12-01.md` | `docs/rapport/rapport_recherche_2026-12-01.md` |
| `docs/ECOUTE.md` | `docs/suivi/ECOUTE.md` |
| `docs/ETAT.md` | `docs/suivi/ETAT.md` |
| `kaggle/presentation/kernel-metadata.json` | `notebooks/archive/presentation/kernel-metadata.json` |
| `kaggle/presentation/sawti_presentation.ipynb` | `notebooks/archive/presentation/sawti_presentation.ipynb` |
| `kaggle/analyse/kernel-metadata.json` | `notebooks/exploration/analyse/kernel-metadata.json` |
| `kaggle/analyse/sawti_analyse.ipynb` | `notebooks/exploration/analyse/sawti_analyse.ipynb` |
| `kaggle/ecoute/kernel-metadata.json` | `notebooks/exploration/ecoute/kernel-metadata.json` |
| `kaggle/ecoute/sawti_ecoute.ipynb` | `notebooks/exploration/ecoute/sawti_ecoute.ipynb` |
| `kaggle/preview/kernel-metadata.json` | `notebooks/exploration/preview/kernel-metadata.json` |
| `kaggle/preview/sawti_preview.ipynb` | `notebooks/exploration/preview/sawti_preview.ipynb` |
| `scripts/check_augment.py` | `scripts/augment/check_augment.py` |
| `scripts/preview_augment.py` | `scripts/augment/preview_augment.py` |
| `scripts/build_manifests.py` | `scripts/data/build_manifests.py` |
| `scripts/build_test_sets.py` | `scripts/data/build_test_sets.py` |
| `scripts/fetch_data.py` | `scripts/data/fetch_data.py` |
| `scripts/prepare_data.py` | `scripts/data/prepare_data.py` |
| `scripts/bench_speed.py` | `scripts/eval/bench_speed.py` |
| `scripts/cs_switch_analysis.py` | `scripts/eval/cs_switch_analysis.py` |
| `scripts/eval_decoding.py` | `scripts/eval/eval_decoding.py` |
| `scripts/leaderboard_wer.py` | `scripts/eval/leaderboard_wer.py` |
| `scripts/calibrate_hitl.py` | `scripts/hitl/calibrate_hitl.py` |
| `scripts/fetch_e4c.py` | `scripts/hitl/fetch_e4c.py` |
| `scripts/hitl_e2e.py` | `scripts/hitl/hitl_e2e.py` |
| `scripts/kaggle_watch.py` | `scripts/kaggle/kaggle_watch.py` |
| `scripts/make_kernel.py` | `scripts/kaggle/make_kernel.py` |
| `scripts/run_e0.py` | `scripts/train/run_e0.py` |
| `scripts/train.py` | `scripts/train/train.py` |

## D060 — Une seule session de l'agent de code, pour le code et Kaggle (remplace D022)
- **Date :** 17/12/2026. **Statut :** en vigueur ; demandée par Amine.
- **Constat :** D022 (deux sessions parallèles, « code » et « Kaggle ») ne correspond plus à la pratique : depuis, une seule session de l'agent de code fait à la fois le code et les lancements Kaggle.
- **Choix :** une seule session de l'agent de code. Elle touche tout le dépôt (src/, configs/, scripts/, tests/, docs/, README, kaggle/, notebooks/, demo/) et lance les calculs sur Kaggle, selon les règles 11 et 13 de consignes de l'agent.
- **Gardé de D022 :** `git pull --rebase` avant chaque commit, un fichier par commit, jamais `git add .`, rien sans l'accord d'Amine (ni commit, ni push, ni lancement Kaggle).
- **Pourquoi :** les incidents qui avaient motivé D022 (commits mélangés, deux versions Kaggle lancées en même temps) venaient de deux sessions sur le même dépôt ; avec une seule session, ce risque disparaît, et les bonnes pratiques de commit restent.

## D061 — Historique Git réécrit, outils d'assistance gardés hors du dépôt
- **Date :** 17/12/2026. **Statut :** en vigueur ; demandée et validée par Amine (étape 0 : sauvegardes, recherche de secrets, essai à blanc).
- **Choix :** les fichiers des outils d'assistance au développement (consignes, réglages, contexte, prompt du projet) sont retirés de TOUS les commits (git filter-repo) et gardés seulement sur le PC, ignorés par `.gitignore` ; les lignes de signature de ces outils sont retirées des messages de commit, et leurs mentions dans le texte des fichiers suivis sont remplacées (« l'agent de code », « l'assistant », « consignes de l'agent »). Désormais, aucun commit ni fichier suivi ne les cite.
- **Chiffres :** 437 commits avant ; 426 après (tous réécrits, nouveaux hash) ; 11 commits supprimés car devenus vides (ils ne modifiaient que les consignes) ; 4 fichiers retirés de l'historique ; 492 mentions remplacées dans 145 versions de fichiers. Contrôle : aucune mention restante dans les fichiers de toutes les versions ni dans les messages.
- **Traçabilité :** les hash ont changé ; la correspondance ancien → nouveau est dans [`docs/decisions/correspondance_commits.tsv`](correspondance_commits.tsv) (commit-map de git filter-repo, 437 lignes). Pour un commit supprimé (exemple : `efe8a1d`, commit d'E1 v2), la table donne le nouveau hash de son parent avec « code identique au parent ». Les hash cités par MLflow (tag `mlflow.source.git.commit`) et par les documents antérieurs sont les anciens : les retrouver dans cette table.
- **Secrets :** recherche avant réécriture dans tous les fichiers de toutes les versions et dans les messages : aucun jeton Hugging Face, mot de passe DagsHub/MLflow, clé Kaggle ni contenu de secrets.env ou kaggle.json ; aucun audio ni fichier de dataset suivi (les manifests ne contiennent que des empreintes).
- **Exception :** push forcé sur main autorisé par Amine pour cette seule opération ; la règle « jamais --force » reste valable ensuite.
- **Retour en arrière :** sauvegardes hors du dépôt (miroir `git clone --mirror` et `git bundle --all` vérifié, ancien main `6b5f290`) ; restaurer = pousser en force l'ancien main depuis le miroir ou depuis un clone du bundle.
- **Binôme :** remettre son clone à jour avec `git fetch origin` puis `git reset --hard origin/main` (après avoir mis de côté ses changements non poussés), ou faire un nouveau clone.
- **Limites :** GitHub peut garder un temps les anciens commits accessibles par leur hash ; les anciens clones gardent l'ancien historique tant qu'ils ne sont pas remis à jour ; les anciennes versions des fichiers gardent des tournures maladroites issues du remplacement automatique (corrigées dans les fichiers actuels).
- **Rejeté :** ne nettoyer que les commits futurs (les mentions restaient visibles dans l'historique public).

## D062 — Documentation publiée avec MkDocs + Material sur Read the Docs
- **Date :** 17/12/2026. **Statut :** en vigueur ; demandée par Amine. L'adresse https://sawti-asr.readthedocs.io est à confirmer après l'import du dépôt sur readthedocs.org.
- **Choix :** site en français construit par MkDocs 1.6.1 et le thème Material 9.8.2 (recherche, mode clair/sombre, onglets), schémas Mermaid (pymdownx.superfences) ; `mkdocs.yml` à la racine, pages dans `docs/`. Pages : accueil, démarrage rapide, architecture, données, augmentation, modèle et entraînement, expériences et résultats, MLOps, démo HITL, référence du code, journal des décisions (`docs/decisions/` tel quel).
- **Référence du code :** générée depuis les docstrings par mkdocstrings-python 2.0.11 en analyse statique (`allow_inspection: false`) : le code n'est jamais importé, la doc se construit sans torch.
- **Dépendances :** `requirements-docs.txt`, versions figées, séparé de `requirements.txt` ; `.readthedocs.yaml` (version 2, Ubuntu 24.04, Python 3.11, `mkdocs.yml`, échec au moindre avertissement).
- **Non publiés :** `docs/suivi/` (ETAT, ECOUTE), `docs/rapport/` (NOTES_RAPPORT, rapport de recherche, PDF) et `docs/README.md` sont exclus du site (`exclude_docs`) : documents de travail internes.
- **Règles :** chiffres et faits repris des fichiers du dépôt (NOTES_RAPPORT, DECISIONS, configs, README) ; aucun audio, aucune transcription des jeux de données, aucun secret. Contrôle : `mkdocs build --strict` sans erreur ni avertissement (liens internes et ancres vérifiés).
- **Limite :** les pages reprennent des chiffres de NOTES_RAPPORT ; une nouvelle expérience demande de mettre à jour les deux (règle : un document change avec ce qu'il décrit).
