# Données

Aucun audio ni aucune transcription n'est publié ici ni dans le dépôt : seuls les chiffres, les règles et les
empreintes le sont (D028).

## Les 4 sources

| Source | Contenu | Rôle | Licence |
|---|---|---|---|
| [DODa](https://huggingface.co/datasets/atlasia/DODa-audio-dataset) (atlasia) | parole lue, environ 9 h 46, 7 locuteurs | entraînement + test propre | MIT |
| [MoulSot-Full](https://huggingface.co/datasets/atlasia/MoulSot-Full) (atlasia) | vidéos YouTube publiques ; environ 20 h prises sur environ 80 h transcrites par Gemini 2.5 Pro | entraînement + tests spontané et code-switching | **aucune déclarée** (vérifié le 30/11/2026) |
| Casablanca, partie Maroc (UBC-NLP) | parole transcrite par des humains | test externe seulement | CC BY-NC-ND 4.0 |
| [ESC-50](https://github.com/karolpiczak/ESC-50) | bruits d'environnement | bruit : plis 1-4 pour l'entraînement et la validation, pli 5 pour le test | CC BY-NC 3.0 |

Rejetés (D006) : corpus Sawti (jamais reçu), NOISEX-92, MGB-5, DVoice, MDVC, Common Voice.

Conséquence des licences : le dataset Hugging Face préparé (`BELASRI/sawti-asr-data`) et les modèles restent
**privés** (D006).

## Les jeux

| Jeu | Extraits | Remarque | Décision |
|---|---|---|---|
| train | 25 485 (27,07 h) | après les filtres latin seul (−372) et transcriptions décalées (−5) | D011, D018 |
| validation | 1 361 | DODa 731 (locutrice F2) + MoulSot 630 | D010 |
| test_clean_doda (propre) | 2 000 | locuteurs F4 + M3 | D010 |
| test_moulsot (spontané) | 1 953 | 9 extraits en latin seul retirés (1 962 → 1 953) | D012 |
| test_cs_moulsot (code-switching) | 194 (0,43 h) | extraits avec de l'arabe ET du latin | D013 |
| test_casablanca_all (externe) | 2 090 | le français y est écrit en lettres arabes | D014 |
| tests bruités | 4 × 2 000 | test propre + ESC-50 pli 5, SNR 20 / 10 / 5 / 0 dB | D015, D016 |
| validation bruitée | 4 × 1 361 | validation + ESC-50 plis 1-4, mêmes SNR | D017 |
| sous-ensemble de validation | 600 | DODa 322 + MoulSot 278, graine 42 ; évaluation pendant l'entraînement | D037 |

## Découpage par locuteur et par chaîne

```mermaid
flowchart LR
    subgraph DODa[DODa : par locuteur]
        TR1[train : F1, F3, M1, M2]
        VA1[validation : F2]
        TE1[test : F4, M3]
    end
    subgraph MoulSot[MoulSot : par chaîne YouTube]
        TR2[train : autres chaînes]
        VA2[validation : chaînes avec crc32 % 20 == 0]
        TE2[test : les 6 chaînes du test officiel]
    end
```

- **DODa** est découpé par locuteur grâce à la table « index → locuteur » de la carte du dataset
  (`configs/data.yaml`, `doda.speaker_ranges`) : aucune voix du test n'est entendue à l'entraînement (D010).
- **MoulSot** est découpé par chaîne : les 6 chaînes du test officiel sont exclues du train ; la validation
  prend les chaînes dont le crc32 vaut 0 modulo 20 (D010).
- **Casablanca** ne sert qu'au test externe ; **ESC-50** sépare aussi ses bruits : plis 1-4 pour
  l'augmentation et la validation bruitée, pli 5 pour les tests bruités (D015, D017).

## La lutte contre la fuite

| Risque | Parade | Décision |
|---|---|---|
| même voix ou même chaîne en train et en test | découpage par locuteur et par chaîne | D010 |
| même bruit en train et en test | plis ESC-50 séparés (1-4 contre 5) | D015, D017 |
| choisir un modèle ou un réglage sur le test | tout choix se fait sur la validation ; le test est mesuré une fois | D025 |
| test mesuré deux fois | le fichier `termine.json` du dossier de sortie empêche une 2e mesure | D037 |
| jeu de test modifié en silence | empreintes SHA-256 vérifiées à chaque session | D028 |
| augmentation qui touche l'évaluation | l'augmentation n'est appliquée qu'au train | D020, D043 |

Défauts connus, gardés et documentés plutôt que corrigés en silence (D019) : 13 paires de doublons dans
test_moulsot, 768 extraits de moins de 1 s, saturation du locuteur F1 (415 extraits), 140 textes DODa communs au
train et au test, lus par des voix différentes.

## La préparation

La préparation tourne sur CPU (`scripts/data/prepare_data.py`, `src/sawti_asr/data/prepare.py`) :

1. **Audio** (D008) : mono, 16 kHz, durée entre 0,3 et 30 s (fenêtre de Whisper) ; fichiers vides ou corrompus
   retirés.
2. **Texte** (D009), appliqué aux références ET aux prédictions : diacritiques retirés, alef unifié
   (أ إ آ ٱ → ا), ڭ et گ → ݣ, tatweel et ponctuation retirés, latin en minuscules.
3. **Filtres du train et de la validation** : extraits sans aucune lettre arabe (Arabizi ou langue étrangère,
   1,4 % du train, D011) ; transcriptions décalées, moins de 2 s avec 10 mots ou plus, ou 8 s et plus avec 2 mots
   ou moins (D018). Les tests ne sont jamais filtrés, sauf le latin seul de test_moulsot (D012).
4. **Jeux bruités** : mélange au SNR exact ; le silence des clips ESC-50 est retiré au chargement (correction du
   bug de D016 : 337 extraits sur 8 000 étaient sans bruit) ; si le mélange dépasse 1, l'extrait est divisé par
   son pic (D044). Les jeux bruités sont reconstruits à chaque session avec une graine fixe.
5. **Sauvegarde** sur le Hub privé ; `scripts/data/fetch_data.py` recharge tout au début d'une session.

Analyse du train (D002) : 85,5 % des extraits en arabe seul, 13,1 % arabe + latin, 1,4 % latin seul (retiré).

## Les empreintes SHA-256

Un jeu de test ne doit jamais changer sans décision écrite. Chaque jeu d'évaluation a un manifeste dans
[`eval/manifests/`](https://github.com/Mohamedaminebelasri/sawti-asr/tree/main/eval/manifests) (D028) :

- une ligne par extrait : index, durée, **SHA-256 de l'audio** (échantillons PCM 16 bits décodés) et
  **SHA-256 du texte** ; le texte n'apparaît jamais en clair (licences) ;
- `empreintes.tsv` donne l'empreinte globale de chaque jeu (tests propres, 4 tests bruités, 4 validations
  bruitées, sous-ensemble de validation) ;
- les manifestes sont créés une fois par `scripts/data/build_manifests.py` ; `scripts/data/fetch_data.py` les
  vérifie à chaque session et **s'arrête** si un jeu a changé.

Code : [`sawti_asr.evaluate.manifests`](reference/evaluate.md).
