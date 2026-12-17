# Démo HITL

## Principe

La démo « Human-in-the-Loop » associe le modèle et un relecteur humain : le modèle E4c transcrit un audio et signale
les mots et les phrases dont il doute ; l'humain corrige ; chaque correction est enregistrée dans une base d'erreurs.
La démo tourne sur CPU, en décodage glouton.

```mermaid
flowchart LR
    U[Audio] --> API[API FastAPI<br/>E4c sur CPU]
    API --> R[Texte, confiance par mot,<br/>alertes, décision]
    R --> H((Relecteur))
    H -- correction --> DB[(Base SQLite)]
```

L'interface Gradio n'accède jamais à la base : elle passe toujours par l'API.

## Score de confiance

| Niveau | Calcul |
|---|---|
| Jeton | probabilité du jeton choisi, calibrée par une température (T = 0,982) mesurée sur la validation |
| Mot | minimum des confiances de ses jetons |
| Phrase (score) | minimum des confiances de ses mots |

La confiance par mot reste un peu trop haute (0,68 en moyenne sur la validation pour 54 % de mots justes) ; la
calibration par température ne corrige pas cet écart.

## Couleurs

| Couleur | Confiance | Mots justes sur la validation |
|---|---|---|
| Vert | ≥ 0,80 | 82,9 % |
| Orange | 0,50 à 0,80 | 46,6 % |
| Rouge | < 0,50 | 18,5 % |

Les couleurs trient bien les mots : un mot rouge est faux dans plus de 80 % des cas.

## Critères « à revoir »

Une phrase est marquée **« à revoir »** si son score est inférieur à 0,50, ou si au moins une alerte est levée :

| Alerte | Déclenchement |
|---|---|
| Boucle | un même groupe de 1 à 4 mots répété au moins 4 fois de suite, ou génération arrêtée au plafond de jetons |
| Longueur anormale | texte vide, plus de 5 mots par seconde, ou moins de 0,3 mot par seconde pour un audio de plus de 2 s |
| Latin | au moins un mot en lettres latines (le français est le point faible du modèle) |

Sinon, la phrase est **« acceptée »**.

## Comment s'en servir

1. Lancer la démo (voir [Démarrage rapide](demarrage.md#lancer-la-demo-hitl)) et ouvrir `http://127.0.0.1:7860`.
2. Charger un audio (30 s au plus) ou cliquer sur un exemple, puis **Transcrire**.
3. Lire le résultat : mots colorés (confiance au survol), score de la phrase, alertes, badge « Accepté » ou
   « À revoir ».
4. Corriger le texte si besoin, puis **Valider** : la correction est enregistrée avec le WER entre le texte du modèle
   et le texte corrigé, et les mots changés sont mis en évidence.
5. L'onglet **Historique** montre les 20 dernières corrections.

La base `demo_data/hitl.sqlite` garde, pour chaque correction : la date, la version du modèle, l'empreinte de l'audio
(jamais l'audio lui-même), le texte du modèle, le score, les alertes, le texte corrigé et le WER.

L'API peut aussi être utilisée directement ; sa documentation interactive est sur `http://127.0.0.1:8000/docs` :

| Méthode | Route | Rôle |
|---|---|---|
| `POST` | `/transcribe` | transcrire un audio (texte, confiances, couleurs, score, alertes, décision) |
| `POST` | `/validate` | enregistrer une correction |
| `GET` | `/history` | lire les dernières corrections |
| `GET` | `/health` | état du service et légende des couleurs |
