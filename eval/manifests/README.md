# Manifests des jeux d'évaluation

Empreintes versionnées des jeux de test et de validation, pour vérifier qu'un jeu n'a pas changé (les audios ne sont
pas dans Git). Fichiers TSV, sans commentaire possible ; produits par `scripts/data/build_manifests.py` et vérifiés
par `sawti_asr.evaluate.manifests`.

| Fichier | Contenu |
|---|---|
| `empreintes.tsv` | une ligne par jeu : nom, nombre d'extraits, heures, empreinte SHA-256 globale |
| `test_*.tsv` | jeux de test (propre DODa, spontané MoulSot, code-switching, externe Casablanca, bruités 20 / 10 / 5 / 0 dB) |
| `validation_noisy_snr_*.tsv` | validation bruitée aux 4 SNR |
| `validation_subset.tsv` | sous-ensemble fixe de 600 extraits de validation (validation pendant l'entraînement, calibration HITL) |

Colonnes des fichiers par jeu : `idx`, `duree_s`, `sha256_audio`, `sha256_texte`. Les jeux de test ne changent pas
sans décision écrite (consignes de l'agent, règle 4).
