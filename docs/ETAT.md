# État du projet — mis à jour le 28/11/2026 (fin de semaine 10, soir)

À mettre à jour à la fin de chaque session. Rendu et présentation : semaine 13.

## Fait
- Dépôt, MLflow (DagsHub), Kaggle piloté par l'API, jetons dans `sawti-secrets` (D021, D022).
- Données régénérées et sur le Hub privé (lancement 1, commit 8efd826) : train 25 485 (27,07 h), validation 1 361, test propre 2 000, test spontané 1 953, test CS 194, test externe 2 090. Filtre D018 : −5 train, −1 validation ; tests inchangés.
- Jeux bruités corrigés reconstruits : test bruité 8 000 et validation bruitée 5 444 ; SNR mesuré : 0 extrait à plus de 3 dB de la cible, 0 sans bruit (D016, D017).
- Notebook `sawti-preview` : 5 exemples augmentés à écouter.
- E0 (whisper-base zero-shot), run MLflow `E0_whisper-base` (commit 58899de) : WER propre 1,336 ; 20 dB 1,376 ; 10 dB 1,658 ; 5 dB 1,842 ; 0 dB 2,070 ; CS 1,405 ; spontané 1,189 ; externe 1,461. **Partie bruitée à relancer** (D016).
- Notebook d'écoute `sawti-ecoute` : 0 fuite, 0 latin seul ; bug de silence trouvé et corrigé (D016).
- Code poussé sur main : correction du bruit, filtre des transcriptions décalées, validation bruitée, module d'augmentation ; empreintes des jeux d'évaluation, IC par bootstrap, tableau qualité/coût (D028) ; manifestes des 12 jeux d'évaluation commités (09f1e01). 40 tests passent.
- Journal des décisions D001 à D028 et D030 à D036 (D029 réservé au gel des versions, pas encore écrit).

## En cours
- Relance d'E0 sur GPU (lancement 2, sawti-run version 15, commit c0f7093) : en cours, avec les empreintes, les IC et le tableau qualité/coût.

## Contraintes (D030)
- Seul l'Excel du prof (`4A-Initiation.xlsx`, projet n°6 + feuille « Directives ») est obligatoire. Le cahier des charges (généré par l'assistant) est un document de travail ; ses choix peuvent changer avec une raison écrite.
- Whisper gardé (D031). Whisper-base pour E0–E4 sur Kaggle gratuit ; puis Whisper small sur E0 + meilleure configuration, sur Colab Pro (10 $, S12, lancé à la main par Amine) (D032, D033).
- Plus de seuils 10 % / 5 % / 1 point : on rapporte le gain relatif réel avec son IC (D034). La règle de sélection D025 reste.
- LoRA sur q_proj, v_proj ; bonus q, k, v, o (D035). Rapport : planning jusqu'en S13, HITL obligatoire (D036).

## Bloqué / en attente
- Réponse des encadrants : mots français en latin ? ampleur du Human-in-the-Loop ? grille de notation ? règle de l'ENSAM sur l'IA ?
- Licence MoulSot (seulement pour publier le modèle).

## Prochaines étapes (semaine 11)
1. Données figées (après régénération et empreintes).
2. Script d'entraînement (full FT + LoRA, early stopping D023, sélection D025, reprise, MLflow).
3. E1, puis E3 et E4 r = 16.
4. Rapport : contexte, données, méthode.

## Non commité
- `kaggle/ecoute/` (notebook d'écoute), `kaggle/preview/` (écoute de l'augmentation).
