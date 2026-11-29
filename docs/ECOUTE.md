# Notes d'écoute

Notes d'écoute humaine des données, et mesures faites pour les vérifier. Aucune donnée
n'a été modifiée à la suite de ces notes (toute modification demande une décision écrite).

## 29/11/2026 — écoute d'Amine

### Extraits bruités (notebook `sawti-preview`)
- Voix compréhensible (plus dur à 0 dB).
- Bruit bien présent, un peu artificiel.
- Légers défauts audibles.
- Transcriptions correctes.

### Locuteurs DODa (notebook `sawti-ecoute`, section 3)
- Même voix par locuteur, bonne qualité, parole lue, Darija, transcriptions correctes.
- F1 parle très fort ou très près du micro.
- F2 parle doucement ou loin du micro.
- M3 semble enregistrer exprès à côté de bruit (hypothèse).

## Vérifications (29/11/2026, lecture seule)

Données : Hub `BELASRI/sawti-asr-data`, commit f65db45. Mesures sur le CPU d'un PC,
sans rien écrire dans les données.

### 1. Où sont F1, F2 et M3

| Locuteur | Jeu | Extraits | Heures |
|---|---|---|---|
| F1 | train | 2 000 | 1,19 |
| F2 | validation | 731 | 0,66 |
| M3 | test propre (`test_clean_doda`) | 1 000 | 0,77 |

Autres locuteurs DODa : train F3 996, M1 4 449, M2 2 544 ; test propre F4 1 000.
F2 est le seul locuteur DODa de la validation ; M3 et F4 sont les deux du test propre.

### 2. Niveau sonore (RMS) par locuteur

RMS = racine de la moyenne des carrés des échantillons (pleine échelle = 1). Pour le
train, mesure sur la partie 1 des 7 fichiers du Hub (`train-00000-of-00007`) ; pour
la validation et le test, sur tous les extraits du locuteur.

| Locuteur (jeu) | Extraits mesurés | RMS moyen | Niveau moyen (dBFS) | Pic médian | Extraits avec un pic ≥ 0,99 |
|---|---|---|---|---|---|
| F1 (train) | 294 | 0,189 | −14,7 | 0,869 | 93 (32 %) |
| M1 (train) | 654 | 0,099 | −20,6 | 0,665 | 1 |
| M3 (test) | 1 000 | 0,078 | −22,9 | 0,521 | 2 |
| F3 (train) | 146 | 0,074 | −23,3 | 0,552 | 2 |
| M2 (train) | 363 | 0,051 | −26,6 | 0,362 | 0 |
| F4 (test) | 1 000 | 0,050 | −26,5 | 0,330 | 0 |
| F2 (validation) | 731 | 0,009 | −40,9 | 0,068 | 0 |

- **F1** : le plus fort (environ 6 dB au-dessus de M1, le suivant) ; 32 % de ses extraits
  touchent presque la pleine échelle (pic ≥ 0,99), signe probable d'écrêtage à
  l'enregistrement. Cohérent avec l'écoute.
- **F2** : le plus faible, environ 14 dB sous F4 et M2 et 26 dB sous F1. Cohérent avec l'écoute.
- **M3** : niveau dans la moyenne. Le RMS ne dit pas s'il y a du bruit de fond :
  l'hypothèse « enregistré à côté de bruit » n'est pas vérifiée par cette mesure.

### 3. Saturation des jeux bruités

Le mélange (`mix_at_snr`) ne sature jamais le fichier : si le pic dépasse 1, tout
l'extrait est divisé par son pic (le SNR ne change pas, mais tout l'extrait devient
plus faible). Nombre d'extraits dont le pic AVANT cette normalisation dépassait 1 :

| Jeu | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|
| Test bruité (2 000 par SNR) | 7 (0,35 %) | 78 (3,9 %) | 194 (9,7 %) | 400 (20,0 %) |
| Validation bruitée (1 361 par SNR) | 103 (7,6 %) | 144 (10,6 %) | 226 (16,6 %) | 350 (25,7 %) |

Pic maximal avant normalisation : 9,74 (test, 0 dB) et 10,70 (validation, 0 dB) ;
ces extraits sont donc rendus jusqu'à environ 20 dB plus faibles.

Méthode : mêmes tirages que la construction des jeux (même code, mêmes graines), en
mémoire, avec ESC-50 téléchargé sur ce PC. Les versions locales (librosa, rééchantillonnage
des bruits) peuvent différer de celles de Kaggle : les comptes peuvent varier de
quelques extraits.
