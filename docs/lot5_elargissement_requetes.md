# Lot 5 — Élargissement des requêtes d'offres (étape 1 : conception et mesure)

État : étape 1 (conception et mesure) puis **étape 2 implémentée, recette locale faite, non déployée** (2026-12-09).
Banc de mesure : `benchmarks/measure_query_expansion.py` (prototype de l'expansion inclus,
appels réels Adzuna + France Travail, Jooble exclue). Sorties brutes non committées.

## 1. Constat

Production (3550dc0) : requêtes depuis `target_title` seul, 2 au plus (la seconde vient de
`JOB_TITLE_SYNONYMS`, 5 entrées, dont « data scientist → ml engineer », un autre métier),
30 offres par source et par requête. Deux défauts mesurés en plus du vocabulaire :

- **Intitulé composé** : « Cuisinier, chef de partie » part tel quel → 11 offres. « Cuisinier » seul → 60.
- **Pas d'intitulé en en-tête** (synth_fr_comptable, synth_fr_infirmier) : `_build_query` retombe sur
  `skills_flat[:3]`, vide → **aucune requête**. L'utilisateur doit saisir l'intitulé.

## 2. Construction de la liste d'intitulés

Module pur `src/services/title_expansion.py` (prototype : `expand_titles` du banc).

1. **Découpage** de l'intitulé sur `,` `/` `|` `;` ` - ` ` & ` ` ou ` → 2 intitulés au plus
   (« Cuisinier, chef de partie » → « Cuisinier », « chef de partie »). Nettoyage actuel conservé
   par intitulé (`_SENIORITY_RE`, `_trim_title_for_query`).
2. **Profil de l'intitulé, pas du CV** : premier intitulé encodé (MiniLM, ~10 ms) contre la matrice
   d'alias déjà construite par `SectorDetector` → nouvelle méthode
   `SectorDetector.nearest_profile_by_title(title) -> (profile_id, sim)`. Profil retenu si
   `sim ≥ 0,60` (à calibrer, §8), sinon **aucun équivalent**. Justification mesurée : comptable et
   infirmier sont `non_detecte` par le CV mais à 1,00 par l'intitulé ; cuisinier est détecté
   `chef_partie` par le CV, `cuisinier` par l'intitulé. L'intitulé saisi par l'utilisateur prime.
3. **Candidats** : `profile.job_title` + `profile.aliases`, dans l'ordre du registre
   (l'ordre devient la priorité de recherche).
4. **Filtres** :
   - doublons (casse, accents : `fold`) ;
   - sigles de 2 lettres ou moins (« rn ») ;
   - **inclusion** : alias dont les mots incluent ceux d'une requête retenue
     (« comptable général » ⊇ « comptable », « infirmier DE » ⊇ « infirmier ») : sous-ensemble des
     résultats, appel perdu ;
   - **anglais seulement pour `informatique_digital`** (ou si l'intitulé saisi est anglais) :
     mesuré, les alias anglais des métiers non tech ne rapportent rien (§5).
5. **Plafond** : intitulé(s) du CV + équivalents, **4 requêtes au total**.
6. **Remplace** `_find_synonym_queries` / `JOB_TITLE_SYNONYMS` (seuls utilisateurs :
   `job_matcher.py` et `tests/test_job_matcher.py`, 4 tests à réécrire).

Retouche du registre (même lot) : `ml_engineer` place « ingénieur IA » en tête de ses alias
(apport mesuré le plus fort, +25 en local, §5). Le manque d'un profil « AI Engineer / IA générative »
reste dans la dette « lot détection ».

## 3. UI

`job_title_input` (Textbox) → `gr.Dropdown(multiselect=True, allow_custom_value=True,
max_choices=4, elem_classes=["title-chips"])` : natif en Gradio 4.44 (vérifié dans
`components/dropdown.py`), étiquettes avec « × » pour retirer, saisie + Entrée pour ajouter,
aucun JS.

- Libellé : « Intitulés recherchés (retirez-en ou ajoutez-en, 4 au plus) ».
- Rempli au dépôt (`choices` = `value` = liste proposée) ; l'utilisateur garde la main : pas de
  ré-expansion automatique après modification.
- Style : `.title-chips .token { background: var(--app-badge-bg); color: var(--app-badge-text); }`
  (mêmes variables que `.skill-badge`, correctif `.dark` déjà présent).
- Liste vide → message « Indiquez au moins un intitulé », pas d'appel.
- Ligne « 🔍 Requête » : toutes les requêtes avec, après la recherche, l'apport de chacune
  (« ingénieur IA · 31 offres »), pour que l'utilisateur sache quoi retirer.

API `/find-jobs` : paramètre optionnel `titles: list[str]` ; absent → expansion automatique.

## 4. Quotas et appels

| Source | Limite connue | Appels / recherche aujourd'hui | Avec la règle |
|---|---|---|---|
| Adzuna | **Non publiée** : les conditions renvoient aux limites « affichées dans votre compte » ; clé gratuite « destinée à l'évaluation ». Aucune en-tête de quota dans les réponses. 503 passagers fréquents (vus le 2026-12-08 et le 2026-12-09), jamais de 429 sur ~45 appels en quelques minutes | 1 à 2 | 1 à 4 |
| France Travail | Non trouvée publiquement ; le code gère déjà le 429. Jeton OAuth2 en cache | 1 à 2 | 1 à 4 |
| Jooble (désactivée par défaut) | 500 requêtes **au total** par clé selon des tiers (non confirmé par Jooble) | 1 à 2 | **1** : premier intitulé seulement |

**Plafond proposé** : 4 requêtes par recherche → 8 appels au plus (Adzuna + France Travail),
+1 si Jooble est cochée. À relever dans le compte Adzuna avant le déploiement : si la limite
journalière est de l'ordre de 250, cela fait ~60 recherches par jour au pire (contre ~125 aujourd'hui).

**Latence** : `find_matching_jobs` appelle les requêtes une par une, et l'orchestrateur les
sources une par une → 8 appels en série. À paralléliser dans le même lot (`ThreadPoolExecutor`
sur les couples requête × source, 4 fils). Durée réseau non mesurée ici : à journaliser à l'étape 2
(`job_matcher | providers: N calls in … ms`).

## 5. Mesures (2026-12-09, appels réels, 30 offres par source et par requête)

Localisation du CV (rayon 30 km) sauf mention. `score_many` sur 2 fils (≈ Space cpu-basic, local).
« FT adaptées » : offres France Travail dont le `romeCode` appartient au métier du CV
(`corpus_labels.json`). Comptable et infirmier : intitulé saisi (aucun dans le CV).

### Apport de chaque requête (offres nouvelles après dédoublonnage, Adzuna + FT)

| CV | Requêtes élargies (apport) |
|---|---|
| AI Engineer — Lille | AI Engineer +14 · ingénieur machine learning +7 · Machine Learning Engineer +4 · **ingénieur IA +25** |
| AI Engineer — France entière | AI Engineer +60 · ingénieur machine learning +57 · Machine Learning Engineer +43 · ingénieur IA +54 |
| Data Analyst — Lille | Data Analyst +38 · analyste de données +1 · business intelligence analyst +0 · analyste BI +1 |
| Cuisinier — Caen | Cuisinier +60 · chef de partie +35 · cook +0 · commis de cuisine +38 |
| Infirmier — Tours | Infirmier +60 · registered nurse +0 · infirmière diplômée d'état +21 · nurse +27 |
| Comptable — Nantes | Comptable +60 · accountant +2 · bookkeeper +0 |

### Avant / après

| CV | Variante | Offres | Fortes (≥ 33,5) | Partielles (≥ 28,5) | Part ≥ seuil | score_many | FT adaptées |
|---|---|---|---|---|---|---|---|
| AI Engineer — Lille | actuel | 14 | 2 | 1 | 21 % | 61 ms | – |
| | élargi | 50 | 5 | 4 | 18 % | 243 ms | – |
| AI Engineer — France | actuel | 60 | 8 | 5 | 22 % | 407 ms | – |
| | élargi | 214 | **22** | **38** | 28 % | 1 328 ms | – |
| Data Analyst — Lille | actuel | 38 | 5 | 6 | 29 % | 135 ms | 4/8 |
| | élargi | 40 | 5 | 6 | 28 % | 156 ms | 4/9 |
| Cuisinier — Caen | actuel | 11 | 8 | 1 | 82 % | 60 ms | 7/8 |
| | élargi | 133 | **82** | 9 | 68 % | 490 ms | 48/58 |
| Infirmier — Tours | actuel | 60 | 38 | 16 | 90 % | 324 ms | 28/30 |
| | élargi | 108 | 66 | 25 | 84 % | 619 ms | 49/61 |
| Comptable — Nantes | actuel | 60 | 41 | 12 | 88 % | 343 ms | 29/30 |
| | élargi | 62 | 42 | 12 | 87 % | 375 ms | 30/31 |

Variante France Travail par `codeROME` (1 appel, métiers du corpus) : 30/30 adaptées pour
cuisinier, infirmier, comptable ; 4/4 pour data analyst (contre 4/8 par mot-clé).

### Lecture

- **Le gain se concentre là où l'intitulé seul est rare** (AI Engineer : ×3,6 offres, fortes ×2,5
  à ×2,75) ou composé (cuisinier). Quand l'intitulé sature déjà les 30 offres par source
  (comptable, infirmier, data analyst), l'apport est faible ou nul : la liste ne coûte alors que
  des appels.
- **Alias anglais des métiers non tech : inutiles** (accountant +2, bookkeeper 0, cook 0,
  registered nurse 0) → règle « anglais seulement pour `informatique_digital` ».
- **Dilution modérée** : la part au-dessus du seuil baisse de 1 à 14 points ; la part FT adaptée
  passe de 93 % à 80 % pour l'infirmier (« nurse » ramène des offres voisines). Le seuil
  `MATCH_SCORE_MIN` fait le tri, les cartes restent classées.
- **score_many** : ~6 ms par offre en local (2 fils), 1,3 s au pire mesuré (214 offres). Sur le
  Space, à lire dans le log `job_matcher | score_many` ; plafond structurel 4 × 2 × 30 = 240 offres.
- **Ordre du registre ≠ rendement** : « ingénieur IA » (le plus productif) arrivait en dernier.

## 6. RGPD

Seuls des **intitulés** partent vers les fournisseurs, avec la même localisation : les équivalents
viennent du registre (pas du CV), l'expansion est locale (MiniLM, aucun appel externe). Une
étiquette ajoutée à la main est du texte libre, comme le champ actuel. Textes à mettre à jour :

- `privacy_notice.py`, résumé : « l'intitulé de poste visé » → « les intitulés de poste
  recherchés (celui de votre CV et jusqu'à 3 intitulés équivalents, modifiables avant la
  recherche) » ; tableau des destinataires (Adzuna, France Travail) idem ; Jooble : « le premier
  intitulé ».
- Paragraphe « Intitulé et localisation envoyés » : ajouter l'origine des équivalents
  (liste interne de métiers, sans donnée du CV).
- Texte d'introduction de l'onglet « Recherche d'offres » (`app.py`) et section « Confidentialité »
  du README.
- Logs : nombre de requêtes et d'offres par requête (rang), **jamais les intitulés**.

## 7. Même déploiement : télémétrie Gradio

`app.py`, avant `import gradio` (ligne 13) : `os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"`
(affectation forcée, pas `setdefault` : une variable du Space à `"True"` ne la réactive pas).
Indispensable avant l'import : `gradio/strings.py:39` lit la variable **à l'import**
(récupération des messages), `analytics.py:48` à l'exécution. En plus : `gr.Blocks(...,
analytics_enabled=False)`. Test : importer `app` dans un sous-processus avec
`GRADIO_ANALYTICS_ENABLED=True` dans l'environnement, vérifier `"False"` après import.

## 8. Effort (étape 2)

| Tâche | Effort |
|---|---|
| `title_expansion.py` (découpage, filtres, langue, plafond) + `nearest_profile_by_title` + tests | 0,5 j |
| `job_matcher` : paramètre `titles`, retrait de `JOB_TITLE_SYNONYMS`, parallélisation, Jooble 1er intitulé, logs | 0,5 j |
| UI étiquettes (Dropdown multiselect, CSS, dépôt, liste vide, apport par requête) | 0,5 j |
| Calibration du seuil 0,60 sur ~50 intitulés (vrais / faux profils) + ordre des alias tech du registre | 0,25 j |
| `/find-jobs` `titles` ; textes RGPD (encart, onglet, README) ; `GRADIO_ANALYTICS_ENABLED` + test | 0,25 j |
| Re-mesure (ce banc) + recette UI | 0,25 j |
| **Total** | **≈ 2,25 j** |

Hors lot, à noter : France Travail par `codeROME` (1 appel, ~100 % d'offres adaptées pour les
métiers non tech mesurés) demande un code ROME par profil (134) ; c'est le meilleur levier de
précision FT, à traiter avec le lot détection.

---

# Étape 2 — implémentation et recette (2026-12-09)

## Décisions appliquées

| Décision | Implémentation |
|---|---|
| Élargissement adaptatif, variante « toujours » en réglage | `QUERY_EXPANSION_MODE` (`adaptive` par défaut, `always`). **Par source** : les équivalents ne partent que vers la source qui a renvoyé moins de 30 offres pour un intitulé principal (Data Analyst : Adzuna saturée, seul France Travail est élargi). Une source en erreur ou hors quota n'est jamais élargie |
| Français d'abord, anglais seulement pour l'informatique, « ingénieur IA » en tête, 4 requêtes, Jooble premier intitulé | `title_expansion.equivalent_titles`, `sector_registry` (`ml_engineer`), `MAX_SEARCH_TITLES = 4`, `job_matcher._FIRST_TITLE_ONLY` |
| Appels en parallèle, traitement existant des 429 / 503 | `JobSearchOrchestrator.search_many` (4 fils) ; les fournisseurs journalisent comme avant (code HTTP seul), sans nouvel essai ; `fetch()` signale l'échec (`ProviderError`) pour ne pas élargir sur une erreur |
| UI : étiquettes, remplies au dépôt puis laissées à l'utilisateur, apport par intitulé | `gr.Dropdown(multiselect, allow_custom_value, max_choices=4)` ; bouton « Proposer des intitulés équivalents » (seulement sur clic, pour un CV sans intitulé ou un intitulé saisi) ; ligne « 🔍 Intitulés : **AI Engineer** (14 offres) · **ingénieur IA** (28 offres) · *…* (non interrogé : assez d'offres) » |
| Seuil intitulé → profil calibré | **0,72** (et non 0,60), voir ci-dessous |
| RGPD | encart (résumé, tableau, paragraphe « Intitulés et localisation »), intro de l'onglet, README ; logs `job_matcher | providers:` en nombres seulement |
| Télémétrie | `os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"` avant `import gradio`, `gr.Blocks(analytics_enabled=False)`, `tests/test_app_telemetry.py` (sous-processus avec `GRADIO_ANALYTICS_ENABLED=True` dans l'environnement) |
| Quota Adzuna | `src/core/call_quota.py`, 45 / jour et 1 350 / mois, `adzuna_quota.json` à côté de `claude_quota.json` ; disponibilité sans appel ; cache d'une heure (`ResultCache`) |

Écarts à la conception de l'étape 1 :

- **Découpage protégé** : la seconde partie n'est gardée que si l'un de ses mots figure dans le vocabulaire des alias du registre (ou `JOB_TITLE_RE`) : « ML Engineer - ACME » reste un seul intitulé.
- **Rapprochement sur l'intitulé non tronqué** (`matching_form`) : `_trim_title_for_query` coupe « Chargé de mission RSE » en « Chargé de mission » (profil RH à 0,93) ; le profil se cherche sur la forme complète, la requête garde la forme nettoyée.
- **Qualificatifs français** retirés comme les anglais : confirmé(e), expérimenté(e), débutant(e).
- **Disponibilité d'Adzuna** : elle n'était pas vérifiée au démarrage, mais à **chaque chargement de page** (`demo.load`) : un appel par visiteur. Elle ne fait plus d'appel (clés présentes et quota restant).

## Calibration du seuil (65 intitulés étiquetés avant calcul)

`benchmarks/calibrate_title_threshold.py`, `tests/fixtures/title_calibration.json` (51 intitulés avec profil attendu, 14 sans profil dans le registre).

| Seuil | Justes | Fausses | Manquées |
|---|---|---|---|
| 0,60 | 46 | 10 | 3 |
| 0,65 | 45 | 7 | 4 |
| **0,70 – 0,74** | **42** | **2** | **9** |
| 0,80 | 34 | 2 | 17 |
| 0,85 | 27 | 0 | 24 |

Fausses à 0,60 : « Pilote de ligne » → conducteur de ligne, « Architecte DPLG » → architecte logiciel, « Ingénieur mécanique » → ML engineer, « Traducteur » → assistant social… Restent à 0,72 : « Data Engineer » → data scientist et « Chargé de mission RSE » → chargé de mission RH (0,81 : aucun seuil ne les retire sans perdre 8 intitulés justes ; l'utilisateur voit et retire les étiquettes). Manquées : aucun équivalent, comme avant le lot.

## Recette (appels réels, 30 offres par source et par requête, `score_many` sur 2 fils)

`benchmarks/recette_query_expansion.py`, cache vidé avant chaque recherche. Comptable et infirmier : intitulé saisi.

| Cas | Variante | Intitulés envoyés (apport) | Offres | Fortes | Partielles | Appels Adzuna / FT | Recherche | dont score_many |
|---|---|---|---|---|---|---|---|---|
| AI Engineer — Lille | adaptative | AI Engineer +14 · ingénieur IA +28 · ingénieur ML +4 · ingénieur apprentissage automatique +0 | 46 | 4 | 4 | 4 / 4 | 2,1 s | 0,24 s |
| | toujours | idem | 46 | 4 | 4 | 4 / 4 | 0,8 s | 0,24 s |
| AI Engineer — France | adaptative | AI Engineer +60 | 60 | 8 | 5 | 1 / 1 | 1,0 s | 0,47 s |
| | toujours | +60 · +60 · +51 · +13 | 184 | 17 | 28 | 4 / 4 | 2,4 s | 1,13 s |
| Data Analyst — Lille | adaptative | Data Analyst +38 · analyste de données +1 · analyste BI +0 · chargé d'études statistiques +0 | 39 | 5 | 6 | **1** / 4 | 1,0 s | 0,17 s |
| | toujours | idem (+1 analyste BI) ; 1 erreur 503 Adzuna | 40 | 5 | 6 | 4 / 4 | 0,7 s | 0,18 s |
| Cuisinier — Caen | adaptative | Cuisinier +60 · chef de partie +35 · commis de cuisine +23 (FT seul) | 118 | 73 | 7 | **2** / 3 | 1,4 s | 0,47 s |
| | toujours | Cuisinier +60 · chef de partie +35 · commis de cuisine +38 | 133 | 82 | 9 | 3 / 3 | 1,1 s | 0,49 s |
| Infirmier — Tours | adaptative | Infirmier +60 | 60 | 38 | 16 | 1 / 1 | 0,9 s | 0,32 s |
| | toujours | Infirmier +60 · infirmière diplômée d'état +21 · IDE +31 | 112 | 61 | 26 | 3 / 3 | 1,3 s | 0,45 s |
| Comptable — Nantes | adaptative | Comptable +60 (aucun équivalent) | 60 | 41 | 12 | 1 / 1 | 1,1 s | 0,35 s |
| | toujours | idem | 60 | 41 | 12 | 1 / 1 | 0,8 s | 0,35 s |

Recherche répétée dans l'heure (AI Engineer, Lille) : **0 appel, 8 réponses du cache**. Recette : **33 appels Adzuna** (plafond 60, compteur dédié).

Avant le lot : voir l'étape 1, §5 (par exemple « Cuisinier, chef de partie » envoyé en une requête : 11 offres).

### Lecture

- **L'adaptatif économise 47 % des appels Adzuna** (10 contre 19 sur les 6 cas) sans rien perdre quand l'intitulé est rare (AI Engineer à Lille : élargi des deux côtés) ou quand l'élargissement n'apporte rien (Data Analyst, comptable).
- **Il perd des correspondances quand l'intitulé sature les 30 offres mais que peu sont bonnes** : AI Engineer France (8 fortes contre 17), infirmier (38 contre 61). La règle compte des offres, pas des correspondances. Piste (non implémentée, décision à prendre) : élargir aussi quand moins de N offres d'une source passent `MATCH_SCORE_MIN` après un premier `score_many` (≈ 0,3 à 0,5 s de plus).
- **« Français d'abord » coûte sur l'IA** : « ingénieur apprentissage automatique » (+0 à Lille, +13 en France) a pris la place de « Machine Learning Engineer » (+4 et +43 à l'étape 1). Le registre décide de l'ordre : placer « machine learning engineer » avant « ingénieur apprentissage automatique » demanderait une exception à la règle (alias anglais d'usage courant en France), à trancher.
- **Durée** : 0,7 à 2,4 s par recherche, réseau compris. L'adaptatif paie un second aller-retour quand il élargit (AI Engineer Lille : 2,1 s contre 0,8 s ; la première recherche ouvre aussi les connexions).

## Quota Adzuna : recherches possibles par mois

Trial Access : 1 500 appels par mois ; plafonds locaux 1 350 par mois et 45 par jour (10 % de marge pour l'usage local avec la même clé, que le compteur du Space ne voit pas).

| Variante | Appels Adzuna par recherche (6 cas) | Recherches par jour (45) | Recherches par mois (1 350) |
|---|---|---|---|
| Adaptative | 1,67 en moyenne (1 à 4) | ≈ 27 | **≈ 810** (337 au pire : 4 appels à chaque fois) |
| Toujours élargir | 3,17 en moyenne (1 à 4) | ≈ 14 | **≈ 426** (337 au pire) |
| Avant le lot | 1 à 2 par recherche, **+ 1 par chargement de page** | — | non plafonné |

Le cache d'une heure rend gratuites les recherches répétées (même intitulés, même localisation), fréquentes quand on change seulement de filtre ou qu'on relance. Le compteur vit dans `/tmp` du Space : un redémarrage le remet à zéro, comme le quota Claude.

---

# Étape 2 bis — élargissement fondé sur la pertinence (2026-12-09)

## Décisions

1. **Règle adaptative** : on élargit si au moins une source a renvoyé moins de 30 offres (vers cette source), **ou** si, après un premier `score_many` sur les offres des intitulés du CV, moins de `EXPANSION_MIN_STRONG_MATCHES` (10, réglable) sont des correspondances fortes (≥ `MATCH_SCORE_GOOD`) : alors vers toutes les sources qui ont répondu. Une source en erreur ou hors quota n'est jamais élargie. Chaque offre n'est scorée qu'une fois (deux lots). `QUERY_EXPANSION_MODE=always` reste disponible.
2. **Un intitulé anglais garanti** pour l'informatique et le numérique : `english_anchor(profile)`, le titre du profil s'il est anglais, sinon son premier alias anglais (« Machine Learning Engineer », « DevOps engineer », « web developer »), occupe la dernière place, sauf si un intitulé du CV est déjà celui-là (« Data Analyst »). Les autres places restent au français. Lecture retenue : « AI Engineer » est anglais mais n'est pas l'intitulé courant du profil ; « Machine Learning Engineer » est ajouté.
3. **« Data Engineer » → data scientist** : dans la dette du lot détection (`CLAUDE.md`), avec « Chargé de mission RSE » → chargé de mission RH.

## Mesure (cas concernés, variante adaptative, cache vidé, 13 appels Adzuna)

| Cas | Motif (fortes avant élargissement) | Intitulés envoyés (apport) | Offres | Fortes | Partielles | Appels Adzuna / FT | Recherche | dont score_many |
|---|---|---|---|---|---|---|---|---|
| AI Engineer — Lille | peu de fortes (2) | AI Engineer +14 · ingénieur IA +28 · ingénieur machine learning +4 · Machine Learning Engineer +4 | 50 | 5 | 4 | 4 / 4 | 2,6 s | 0,26 s |
| AI Engineer — France | peu de fortes (8) | AI Engineer +60 · ingénieur IA +30 · ingénieur machine learning +51 · Machine Learning Engineer +43 | 184 | **22** | 30 | 4 / 4 | 3,1 s | 1,27 s |
| Infirmier — Tours | non élargi (38) | Infirmier +60 | 60 | 38 | 16 | 1 / 1 | 1,4 s | 0,32 s |
| Data Analyst — Lille | peu de fortes (5) | Data Analyst +38 · analyste de données +1 · analyste BI +1 · chargé d'études statistiques +0 | 40 | 5 | 6 | 4 / 4 | 1,7 s | 0,17 s |

AI Engineer — France : une erreur 503 d'Adzuna sur un équivalent (« ingénieur IA » +30 au lieu de +60 à la recette précédente).

Comparaison avec la règle de l'étape 2 (offres seulement) :

| Cas | Avant : offres / fortes / appels Adzuna | Maintenant | « Toujours élargir » (étape 2) |
|---|---|---|---|
| AI Engineer — Lille | 46 / 4 / 4 | 50 / 5 / 4 | 46 / 4 / 4 |
| AI Engineer — France | 60 / 8 / 1 | **184 / 22 / 4** | 184 / 17 / 4 |
| Infirmier — Tours | 60 / 38 / 1 | 60 / 38 / 1 | 112 / 61 / 3 |
| Data Analyst — Lille | 39 / 5 / 1 | 40 / 5 / 4 | 40 / 5 / 4 |

- **AI Engineer** : la règle de pertinence élargit sur toute la France (8 fortes < 10), et « Machine Learning Engineer » apporte 43 offres : 22 correspondances fortes, contre 8 avant et 17 avec « toujours élargir » et l'ancienne liste.
- **Infirmier** : 38 fortes ≥ 10, pas d'élargissement ; « toujours » en donnait 61. Le seuil de 10 vise le manque, pas le maximum.
- **Data Analyst** : 5 fortes < 10 → élargi vers les deux sources, pour 1 offre de plus et aucune forte : 3 appels Adzuna de plus sans gain. Le métier a peu d'offres proches autour de Lille ; aucun équivalent n'y change rien.
- **Durée** : 1,4 à 3,1 s, réseau compris ; la règle ajoute un `score_many` intermédiaire et un second aller-retour quand elle élargit.

## Recherches possibles par mois (quota Adzuna 1 350 / mois, 45 / jour)

Appels Adzuna par recherche sur les 6 cas : 4 (AI Lille), 4 (AI France), 4 (Data Analyst), 1 (infirmier) mesurés ici ; cuisinier 2 et comptable 1 repris de l'étape 2 (non re-mesurés : 95 offres pour les deux intitulés du cuisinier, dont la plupart fortes, donc ≥ 10 ; le comptable n'a pas d'équivalent).

| Variante | Appels Adzuna par recherche | Recherches par jour | Recherches par mois |
|---|---|---|---|
| Adaptative, offres seulement (étape 2) | 1,67 | ≈ 27 | ≈ 810 |
| **Adaptative, offres ou pertinence (actuelle)** | **2,67** | **≈ 17** | **≈ 506** |
| Toujours élargir | 3,17 | ≈ 14 | ≈ 426 |
| Au pire (4 appels à chaque recherche) | 4 | ≈ 11 | ≈ 337 |

Le cache d'une heure rend gratuites les recherches répétées.
