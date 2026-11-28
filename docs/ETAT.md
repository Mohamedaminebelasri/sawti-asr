# État du projet — mis à jour le 28/11/2026 (fin de semaine 10)

À mettre à jour à la fin de chaque session. Rendu et présentation : semaine 13.

## Fait
- Dépôt, MLflow (DagsHub), Kaggle piloté par l'API, jetons dans `sawti-secrets` (D021, D022).
- Données préparées et sur le Hub privé : train 25 490 (27,07 h), validation 1 362, test propre 2 000, test spontané 1 953, test CS 194, test externe 2 090.
- E0 (whisper-base zero-shot), run MLflow `E0_whisper-base` (commit 58899de) : WER propre 1,336 ; 20 dB 1,376 ; 10 dB 1,658 ; 5 dB 1,842 ; 0 dB 2,070 ; CS 1,405 ; spontané 1,189 ; externe 1,461. **Partie bruitée à relancer** (D016).
- Notebook d'écoute `sawti-ecoute` : 0 fuite, 0 latin seul ; bug de silence trouvé et corrigé (D016).
- Code poussé sur main (8efd826) : correction du bruit, filtre des transcriptions décalées, validation bruitée, module d'augmentation. 35 tests passent.
- Journal des décisions D001 à D027.

## En cours
- Régénération unique des données (CPU) + jeux bruités corrigés + validation bruitée + écoute des exemples augmentés (lancement 1, en attente d'accord).
- Relance d'E0 sur GPU (lancement 2, après validation du lancement 1).
- Empreintes SHA-256 des jeux de test, intervalles de confiance, tableau qualité/coût (D027).

## Bloqué / en attente
- Réponse des encadrants : mots français en latin ? ampleur du Human-in-the-Loop ? grille de notation ? règle de l'ENSAM sur l'IA ?
- Licence MoulSot (seulement pour publier le modèle).

## Prochaines étapes (semaine 11)
1. Données figées (après régénération et empreintes).
2. Script d'entraînement (full FT + LoRA, early stopping D023, sélection D025, reprise, MLflow).
3. E1, puis E3 et E4 r = 16.
4. Rapport : contexte, données, méthode.

## Non commité
- `kaggle/ecoute/` (notebook d'écoute).
