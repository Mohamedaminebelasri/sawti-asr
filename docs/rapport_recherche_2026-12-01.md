# Rapport de recherche — Sawti-ASR (01/12/2026)

**Titre :** Sawti-ASR : comment progresser en 2 semaines sur T4 (code-switching, bruit, LoRA, décodage, confiance)

Rapport produit par la recherche approfondie de l'assistant le 01/12/2026, à partir de nos résultats (E0 à E3c, E2, E4). Les chiffres « prouvés » viennent de publications. Les points « supposés » ne sont pas mesurés pour notre cas.

## Résumé

- **Base recommandée :** garder E3b (LoRA sur toutes les couches linéaires, lr 5e-4).
- **Trois corrections de méthode peu coûteuses :**
  - dosage d'augmentation trop fort ;
  - arrêt anticipé piloté par un WER de validation bruité ;
  - décodage glouton sans garde-fou contre les boucles.
- **Code-switching :** le modèle écrit environ 3 % de mots latins au lieu de 8,6 %, donc il **sous-produit** le français.
  - Correctif prouvé : une perte d'entropie croisée qui pondère les tokens latins (α ≈ 1,5). Sur ArzEn, le PIER passe de 19,55 à 18,29 %, avec un WER stable. Avec α = 2, le WER se dégrade fortement.
  - À tester : un biais de logits latins au décodage (supposé) et un audit des conventions d'écriture entre DODa, MoulSot et Casablanca.
- **Bruit :** notre recette modifie environ 88 % des extraits (1 − 0,7×0,7×0,5×0,5), plus SpecAugment sur tous.
  - Sur QuartzNet, une augmentation sur tous les extraits (p = 1) fait monter le WER propre à 72,91 %.
  - Avec p ≈ 0,2–0,3 après un entraînement propre, le WER propre est presque préservé (3,86 → 3,98).
  - Recette : une seconde phase courte à faible dose, en partant d'E3b.
- **Décodage :** beam = 5, un anti-boucle et une limite de tokens proportionnelle à la durée. Sur des Whisper déjà adaptés, le gain publié va de 1,85 à 4,63 points.

## Diagnostic de nos résultats

- **LoRA plus fort que le full fine-tuning est plausible.**
  - Interspeech 2025 (Park et Lee, Whisper-base, coréen) : LoRA sur q, v, k, o, fc améliore le CER de 10,35 % par rapport au full fine-tuning.
  - Pashto, Whisper-base (arXiv 2604.06507) : LoRA sur q et v seulement fait nettement moins bien (54,58 % contre 21,22 %).
  - La différence clé est le ciblage des couches fc1 et fc2, que nous faisons déjà.
- **Le français est d'abord un problème de « décision d'écriture ».** Le modèle est biaisé vers l'arabe par :
  - la langue forcée « ar » ;
  - le poids de la langue principale ;
  - très probablement, des conventions d'écriture contradictoires dans les données.
- **Casablanca pénalise le latin :** ce jeu translittère le français en arabe. Améliorer le code-switching fera donc monter le WER sur Casablanca. Il faut le dire dans le rapport, et regarder le CER ou une normalisation qui translittère.
- **Comparabilité :** MoulSot v0.3 annonce 38,99 % avec sa normalisation, mais 34,35 % avec celle du leaderboard. La normalisation vaut donc environ 4,6 points de WER.

## Prouvé ou supposé

| Levier | Statut | Preuve chiffrée |
|---|---|---|
| Perte pondérée sur tokens latins | Prouvé (arabe égyptien–anglais, Whisper large-v3-turbo) | PIER 19,55 → 18,29 (α = 1,5) ; WER 31,37 → 31,19 |
| Augmentation à faible probabilité après entraînement propre | Prouvé (QuartzNet) ; transfert à Whisper supposé | Propre 3,86 → 3,98 ; champ lointain 29,22 → 17,57 |
| Bruit pendant le fine-tuning de Whisper | Prouvé (Whisper-Large, Whisper-Flamingo) | Propre 0,68 → 0,85 ; bruité 23,6 → 11,9 |
| Beam 5 + anti-boucle + plafond de tokens | Prouvé (Whisper adapté, parole dysarthrique) | −1,85 à −4,63 points |
| LoRA sur toutes les linéaires plutôt que sur q et v seuls | Prouvé indirectement (2 études Whisper-base) | 54,58 % (q, v) contre 21,22 % (full fine-tuning) |
| rsLoRA / DoRA | Preuve faible en ASR | LoRA ≈ DoRA (p = 0,79) |
| Données de code-switching par TTS | Prouvé en mandarin–anglais (gros moyens) ; contre-exemple en igbo–anglais | MER 12,1 / 17,8 → 10,1 / 16,0 |
| Pseudo-étiquetage par MoulSot v0.3 | Prouvé (VoxaPlus) | 39,84 → 36,87 |
| Biais de logits latins au décodage | Supposé | Aucune publication pour la Darija |
| Moyennage de checkpoints / EMA | Supposé | Piste de VoxaPlus, non mesurée |

## 1. Code-switching

- **a) Perte pondérée sur les tokens latins (priorité 1, prouvée).** Ugan, Pham et Waibel, arXiv 2510.18724.
  - On construit une table « token → écriture » par regex.
  - La perte de chaque token latin est multipliée par α, puis la perte est normalisée.
  - Résultats sur ArzEn :

    | Réglage | WER | PIER |
    |---|---|---|
    | Standard | 31,37 | 19,55 |
    | α = 1,5 | 31,19 | 18,29 |
    | α = 1,7 | 31,81 | 17,59 |
    | α = 2 | 38,21 | 22,00 |

  - Recommandation : α ∈ {1,5 ; 1,7}, jamais au-delà de 2.
- **b) Audit des conventions d'écriture (priorité 1 bis, sur CPU).**
  - VoxaPlus a vu son modèle se dégrader en ajoutant DODa, « likely from spelling and domain mismatch ».
  - MoulSot (transcrit par Gemini) écrit le français en latin. Si DODa écrit les emprunts en arabe, le modèle reçoit des étiquettes contradictoires.
  - À faire : compter le latin par source, lister les emprunts écrits en arabe, puis fixer et harmoniser une règle.
- **c) Token de langue.** On garde `<|ar|>`. Tester au décodage `<|ar|>` contre `<|ar|><|fr|>` sur la validation ne coûte rien.
- **d) Biais de logits latins au décodage (supposé, gratuit).** Ajouter +b aux tokens latins, avec b ∈ {0,5 ; 1 ; 1,5 ; 2}, choisi sur la validation. Objectif : un taux de latin proche de 8,6 %, sans dégrader le WER.
- **e) Données synthétiques.**
  - La TTS n'est pas faisable en 2 semaines.
  - Possible : concaténer à la volée (p ≈ 0,1) un extrait Darija et un court extrait français.
- **f) Post-traitement :** un dictionnaire « forme arabe → forme latine », seulement pour les formes à plus de 90 % de précision.
- **g) Tokenizer :** ne pas l'étendre.

## 2. Bruit sans dégrader le propre

**Les preuves sur le dosage (QuartzNet) :**

| Probabilité d'augmentation | Test propre | Champ lointain D105 |
|---|---|---|
| 0 | 3,86 | 29,22 |
| 0,3 | 4,03 | 18,42 |
| 0,5 | 4,14 | 17,72 |
| 1 | **72,91** | 17,45 |

**Les autres preuves :**
- **Whisper-Large (Whisper-Flamingo) :** le bruit pendant le fine-tuning fait passer le propre de 0,68 à 0,85 et le bruité de 23,6 à 11,9.
- **Soundanais et javanais :** l'entraînement bruité coûte 0,4 à 1,4 point en propre, et divise par deux le WER à SNR négatif.
- **Whisper-base, pashto :** une augmentation douce (SNR ≥ 15 dB) aide même le propre. C'est la sévérité qui fait mal.

**La recette recommandée :**
1. Phase 1 = E3b.
2. Phase 2 = reprise depuis E3b pendant 1 à 2 époques, avec un lr de 1e-4 à 2e-4 et une seule transformation par extrait (p total 0,25–0,3) :
   - bruit à SNR 5–20 dB, 0 dB rarement ;
   - vitesse ×0,9–1,1 ;
   - gain ±6 dB ;
   - pas de pitch ;
   - SpecAugment réduit (1 masque de fréquence F = 15, 1 masque de temps).
3. Choix du checkpoint : le meilleur WER bruité, avec un WER propre au plus égal à E3b + 0,5 point.

## 3. LoRA pour Whisper-base

- **Modules :** q, k, v, o, fc1 et fc2, dans l'encodeur et le décodeur.
- **Rang :** sur Whisper-small, r = 32 est l'optimum (WER 7,94 contre 8,54 avec r = 16). C'est l'essai suivant logique.
- **rsLoRA :** il change l'échelle α/r en α/√r. Si on l'utilise, il faut garder α/√r ≈ 2.
- **DoRA :** pas mieux que LoRA en ASR, et plus lent. Priorité basse.
- **Learning rate :** 5e-4 est un bon point. Warmup de 5 à 10 %, puis une décroissance cosinus ou linéaire.
- **Arrêt anticipé avec un WER instable :**
  - pas d'arrêt avant 3 époques ;
  - décision sur une moyenne mobile de 3 évaluations (ou EMA) ;
  - une patience en époques (≥ 1,5) ;
  - toujours garder le meilleur checkpoint brut ;
  - la perte de validation comme critère secondaire.
- **Moyennage des 3 meilleurs checkpoints :** coût nul, gain supposé.

## 4. État de l'art Darija

| Système | Architecture | Données / méthode | Résultats |
|---|---|---|---|
| MoulSot v0.3 (AtlasIA) | Qwen3-ASR-1.7B, full fine-tuning | 1 500 h filtrées jusqu'à 80 h, transcrites par Gemini 2.5 Pro | WER 34,96 (test MoulSot), 53,88 (Casablanca) selon une réplication ; 38,99 sur sa carte |
| VoxaPlus (60 M) | FastConformer + TDT + CTC | 102 h réelles, puis 300 à 541 h de pseudo-étiquettes filtrées | 39,84 → 36,87 / CER 14,08 |
| ISMA | Non documentée | — | WER 0,392 (agrégateur) |
| Lmaana 2.4 | OmniASR CTC 3B | Full fine-tuning CTC | WER 39,53 % (annonce LinkedIn) |
| Voxtral Darija | Voxtral adapté | Annoncé en septembre 2026 | Pas de WER public |

**À retenir :**
- La qualité des étiquettes prime : VoxaPlus filtre ses pseudo-étiquettes (WER des étiquettes 34,3 → 23,6 %).
- **Fuite à éviter :** le pool non étiqueté de MoulSot contient 1 850 extraits du test. Il faut exclure ces 6 chaînes : @BASSOU, @Boughatate, @EddiePacerOfficer, @Tobiss_bla_fran, @lballonbdarija et @walo_maydi3_family.
- Les références MoulSot sont générées par Gemini, sans relecture humaine.
- **Faisable pour nous :**
  - normalisation du leaderboard ;
  - audit des conventions ;
  - perte pondérée ;
  - biais latin ;
  - décodage ;
  - bruit en 2 phases ;
  - moyennage de checkpoints ;
  - à petite échelle, 30 à 60 h de pseudo-étiquettes.

## 5. Décodage

- **Beam search :** sans beam, le WER monte de 3 à 17 %. Utiliser num_beams = 5.
- **Anti-boucle :** utiliser `no_repeat_ngram_size=4` ou `repetition_penalty=1,1`, avec un plafond `max_new_tokens` d'environ 4 à 5 tokens par seconde, plus 10. Attention aux répétitions légitimes en Darija (« واه واه »).
- **Prompts initiaux :** risque de dégradation, puisque le modèle n'a pas été entraîné avec.
- **Langue et inférence longue :** garder `language="ar"` et utiliser `condition_on_previous_text=False` avec un VAD.
- **LM n-gram Darija :** possible si le temps le permet.

## 6. Confiance pour le HITL

- Les heuristiques natives de Whisper détectent mal les hallucinations (F1 de 23,6 %).
- **La base :** une température apprise sur la validation, puis l'entropie négative, agrégée par mot. Mesurer l'ECE.
- **Le score composite proposé (supposé) :** un extrait est envoyé à un humain si :
  - la confiance mot minimale est sous un seuil ;
  - le nombre de tokens par seconde est anormal ;
  - le taux de compression gzip dépasse 2,4, ou un n-gramme est répété plus de 3 fois ;
  - il contient un mot latin ;
  - le beam et le glouton sont en fort désaccord.
- Calibrer la température séparément pour le propre et le bruité.

## Recommandations classées

| Rang | Amélioration | Gain attendu | Coût T4 | Risque | Statut |
|---|---|---|---|---|---|
| 1 | Décodage : beam 5 + anti-boucle + plafond de tokens | −1 à −4 points | 1–2 h (évaluation seule) | Faible | Prouvé |
| 2 | Normalisation leaderboard + CER + bootstrap ; Casablanca avec translittération | Comparabilité (~4 points) | 0 (CPU) | Nul | Prouvé |
| 3 | Audit et harmonisation des conventions latin / arabe | Potentiellement fort sur le PIER | 0 GPU (+1 run) | Moyen | Supposé |
| 4 | Perte pondérée sur les tokens latins (α = 1,5 puis 1,7) | PIER −6 à −10 % relatif | 1–2 runs | Faible à moyen | Prouvé |
| 5 | Arrêt anticipé robuste | Évite les arrêts à 1,8 époque | 0 | Faible | Supposé |
| 6 | Bruit en phase 2 depuis E3b | Propre ≤ +0,5 point ; −3 à −8 points sur le bruité | 0,5–1 run | Faible | Prouvé ailleurs ; transfert supposé |
| 7 | Biais de logits latins | Taux de latin vers 8,6 % | 1 h | Moyen | Supposé |
| 8 | Moyennage des 3 meilleurs checkpoints | 0 à −1 point | ~0 | Faible | Supposé |
| 9 | Pseudo-étiquettes (30–60 h, hors chaînes du test) | −1 à −3 points sur le spontané | 8–15 h | Élevé | Prouvé à grande échelle |
| 10 | Concaténation Darija + français | Plus de latin produit | 1 run | Moyen | Partiellement prouvé |
| 11 | r = 32 (rsLoRA, α/√r ≈ 2) | 0 à −0,6 point | 1 run | Faible | Supposé pour Whisper-base |
| 12 | Confiance HITL | Triage des erreurs | 1 h | Faible | Prouvé en partie |

## Limites

- Plusieurs preuves viennent d'autres langues ou d'autres modèles. Leur transfert à Whisper-base et à la Darija est supposé.
- Le test CS (194 extraits) et les références MoulSot sont transcrits par Gemini. Un gain de moins de 2 points peut ne pas être significatif.
- Les chiffres d'ISMA, de Voxtral et de Lmaana ne viennent pas de protocoles publiés.
- Licences : MoulSot et Nawah n'en déclarent pas, et Casablanca est en CC BY-NC-ND.
- Améliorer le latin fera monter le WER sur Casablanca. Il faut présenter ce compromis.

## Sources principales

- QuartzNet, dosage de l'augmentation : https://arxiv.org/pdf/2010.12715
- Perte pondérée pour le code-switching (Ugan et al.) : https://www.arxiv.org/pdf/2510.18724
- Whisper pour le pashto (Rahman) : https://arxiv.org/pdf/2604.06507
- LoRA sur Whisper, parole coréenne (Park et Lee, Interspeech 2025) : https://www.isca-archive.org/interspeech_2025/park25g_interspeech.pdf
- LoRA-Whisper (Interspeech 2024) : https://www.isca-archive.org/interspeech_2024/song24_interspeech.pdf
- rsLoRA : https://arxiv.org/pdf/2312.03732
- Whisper en code-switching (Yang et al.) : https://arxiv.org/pdf/2311.17382
- Prompts de langue pour Whisper (Peng et al.) : https://arxiv.org/pdf/2305.11095
- TTS pour le code-switching : https://arxiv.org/html/2606.19381 et https://arxiv.org/pdf/2601.00935
- Whisper-LM, beam search : https://arxiv.org/pdf/2503.23542
- Hallucinations de Whisper : https://arxiv.org/pdf/2606.23060
- Confiance par mot en ASR : https://arxiv.org/pdf/2101.05525v1
- Calibration sous bruit : https://arxiv.org/pdf/2509.07195
- Curriculum de SNR (EUSIPCO 2017) : https://www.eurasip.org/Proceedings/Eusipco/Eusipco2017/papers/1570341635.pdf
- VoxaPlus : https://huggingface.co/Nmaghura/VoxaPlus
- MoulSot (AtlasIA) : https://www.atlasia.ma/blog/moulsot-darija-asr
- Réplication de MoulSot : https://huggingface.co/digitalplacema/qwen3-asr-1.7b-darija-moulsot-replica
- Leaderboard Darija : https://benchmarklist.com/benchmarks/moroccan_darija_asr/
- Lmaana 2.4 : https://huggingface.co/Lmaana/lmaana-2.4
- darija-asr : https://github.com/hBouanane/darija-asr
