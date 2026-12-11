# Polices du thème « Grille néon »

L'application ne sert qu'un fichier : `fonts.css`, généré, qui contient chaque police
encodée en base64 (`@font-face`, `src: url(data:font/woff2;base64,…)`). Le dépôt ne suit
aucun fichier binaire : le compte Hugging Face gratuit a dépassé son quota de stockage
et refuse tout objet Git LFS (2026-12-11).

## Fichiers d'origine (non suivis par git)

À placer dans `assets/fonts/src/` (dossier ignoré par git). Ils viennent des paquets npm
de Fontsource, version **5.3.1**, dossier `files/` de chaque archive, sous-ensemble
latin :

- `@fontsource/orbitron` 5.3.1 : https://registry.npmjs.org/@fontsource/orbitron/-/orbitron-5.3.1.tgz
- `@fontsource/inter` 5.3.1 : https://registry.npmjs.org/@fontsource/inter/-/inter-5.3.1.tgz

| Fichier | Famille | Graisse | SHA-256 |
|---|---|---|---|
| `orbitron-latin-500-normal.woff2` | Orbitron | 500 | `c13360768270c65d6c97701b100a88993885671dfdfd2a400aa58ea0195381ea` |
| `orbitron-latin-700-normal.woff2` | Orbitron | 700 | `ee6acc5ad5349018f9ca71fab8118144160e110838931874150a1ac3f97db38d` |
| `orbitron-latin-900-normal.woff2` | Orbitron | 900 | `ce87e6a1b1955bbc7b1d2d1c30fb5b53af5e34edb5b93a33e28068054892ef74` |
| `inter-latin-400-normal.woff2` | Inter | 400 | `8909904ab6c872eb994093482a88a28eca2cd95912d7b6fecd72103b0dc07edc` |
| `inter-latin-500-normal.woff2` | Inter | 500 | `f3779f1efccc4bdcdf9c0a02ab95bf6bd092ed09c48c08cedc725889edd1d19f` |
| `inter-latin-600-normal.woff2` | Inter | 600 | `f9a06e79cd3a2a20951c0f0e28f66dd0e6d3fda73911d640a2125c8fcb78f21a` |

Ce sont les graisses que l'interface utilise (relevé `document.fonts` sur le parcours
complet de `benchmarks/ui_screenshots.py`). Les fichiers sont encodés tels quels, sans
sous-ensemble ni conversion, ce que permet la licence SIL Open Font License 1.1
(`OFL-Inter.txt`, `OFL-Orbitron.txt`, à garder dans le dépôt).

## Régénérer `fonts.css`

```bash
mkdir -p assets/fonts/src
# copier les six fichiers ci-dessus depuis files/ des deux archives, puis :
make fonts            # ou : .venv/bin/python scripts/embed_fonts.py
make fonts-check      # vérifie que fonts.css correspond aux fichiers d'origine
```

Le script vérifie l'empreinte SHA-256 de chaque fichier avant de l'encoder (liste dans
`src/ui/fonts.py`, `FONT_FILES`). `tests/test_fonts.py` vérifie que `fonts.css` contient
chaque police, octet pour octet, et qu'aucun fichier binaire n'est suivi par git.
