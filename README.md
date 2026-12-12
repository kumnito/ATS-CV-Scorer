---
title: ATS CV Scorer
emoji: 📋
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 4.44.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Score your CV, find matching jobs, get AI feedback
---

# ATS CV Scorer

**Déposez un CV en PDF : l'outil montre comment un logiciel de recrutement le lit, le note pour le métier détecté, trouve les offres qui lui correspondent et rédige, à la demande, un conseil vérifié par offre.**

[**Essayer la démo**](https://voroman-ats-cv-scorer.hf.space) · projet portfolio, parcours ML Engineer (DataScientest)

![Accueil de l'application, thème « Grille néon »](https://raw.githubusercontent.com/kumnito/ATS-CV-Scorer/main/docs/images/accueil_grille_neon.png)

| Chiffre clé | Valeur |
|---|---|
| Classement des offres (AUC, calibration / validation hors échantillon) | **0,826 → 0,961** / **0,810 → 0,920** |
| Métiers reconnus | **134 profils** répartis en **23 secteurs** |
| Tests automatisés | **965**, aucun ignoré (`make test`) |
| RGPD | consentement explicite, PDF supprimé dès sa lecture, coordonnées retirées avant tout envoi à Claude, aucune ressource tierce chargée par la page |

---

## Architecture

![Schéma d'architecture : le CV (PDF) passe par l'extraction (pdfplumber puis OCR), l'analyse du texte, la détection du métier parmi 134 profils et le scoring des critères (onglet « Analyse du CV ») ; en parallèle, un plan d'intitulés part vers Adzuna, France Travail et Jooble, les offres sont classées par score (35 × sémantique + 40 × mots-clés) / 75, avec élargissement aux intitulés équivalents s'il y a moins de 10 correspondances fortes (onglet « Offres d'emploi ») ; à la demande, Claude rédige un conseil, contrôlé par un vérificateur déterministe](https://raw.githubusercontent.com/kumnito/ATS-CV-Scorer/main/docs/images/architecture.svg)

Source du schéma : [`docs/architecture.mmd`](docs/architecture.mmd) (Mermaid), image régénérée par `make diagram`.

---

## Stack

| Couche | Technologie |
|---|---|
| Extraction PDF | pdfplumber (layout-aware) → Tesseract OCR → Vision LLM, cascade 3 niveaux (Vision désactivée sur la démo) |
| NLP | spaCy `en_core_web_sm` + regex (lexiques FR/EN) |
| Scoring sémantique | `sentence-transformers` `all-MiniLM-L6-v2` |
| Détection secteur | MiniLM cosine sim · 134 profils · 23 secteurs · n-gram title matching |
| Scoring ATS adaptatif | `CVQualityScorer` — critères pondérés par profil sectoriel |
| Feedback IA | Anthropic Claude `claude-sonnet-4-6` (feedback, Vision) · `claude-haiku-4-5` (critères d'un métier non reconnu) · réponses en français |
| Recherche d'offres | `JobSearchOrchestrator` — Adzuna, France Travail (OAuth2), Jooble (désactivée par défaut) |
| API REST | FastAPI `v0.3.0` — `/score`, `/find-jobs`, `/health` (local uniquement) |
| UI | Gradio 4.44 — 2 onglets, thème « Grille néon », polices intégrées, schéma du traitement animé |
| Déploiement | Hugging Face Spaces, SDK Gradio 4.44.0 (en-tête de ce fichier), Python 3.12, paquets système dans `packages.txt` |
| Keep-alive | GitHub Actions — ping cron 6h du Space |

---

## Pipeline détaillé

### Onglet 1 — Analyse du CV

Déclenché à l'upload, une fois la case d'information cochée. Traitement local, sauf deux appels à Anthropic : Vision (niveau 3, désactivé par défaut) et Claude Haiku, qui reçoit le `job_title` quand le secteur n'est pas détecté, pour proposer 5 critères d'évaluation du métier (voir « Confidentialité »).

**1. Extraction — CVTransformer**

Cascade de confiance (confidence = `min(1.0, word_count / 450)`) :

- **Niveau 1 pdfplumber** : lit les positions caractère (`x0`, `top`, `size`, `fontname`), détecte le layout (gap central en x0 → 1 ou 2 colonnes), reconstruit l'ordre de lecture colonne gauche → droite, parse sections, header structuré (nom, titre, email, tél., localisation, code postal). Puces et symboles des polices PDF standard réparés (`src/core/pdf_glyphs.py`). Confiance ≥ 0.85 → fin.
- **Niveau 2 OCR Tesseract** : remplace pdfplumber seulement si `ocr_words > pdf_words × 1.10 AND ocr_words ≥ 150`.
- **Niveau 3 Vision LLM** : déclenché si confiance encore < 0.85, `VISION_LLM_ENABLED=true`, `ANTHROPIC_API_KEY` présent et quota session non épuisé. Gagne sur richesse structurelle (expériences, formations, projets, email, titre) — pas sur le word_count. Le layout est toujours pris sur les données pdfplumber réelles.

**2. NLP — NLPPipeline**

- `job_title` : regex `JOB_TITLE_KEYWORDS` (58 mots-clés FR/EN, 56 distincts) sur les premières lignes du header. Des métiers courants (infirmier, comptable, cuisinier, maçon…) n'y figurent pas : `job_title` reste vide et le secteur n'est pas détecté (voir « Limites connues »).
- `location` : **validée** contre la liste officielle des communes (`src/core/geo.py`, `src/core/data/communes_fr.tsv`, geo.api.gouv.fr, Licence Ouverte 2.0, `make update-communes`). Sources par fiabilité décroissante : champ localisation de l'en-tête, lignes d'en-tête, titre brut, texte entier (code postal + ville, puis `Croix (59)`, puis `Lille, France`), enfin candidats NER, gardés seulement si une seule commune porte ce nom. Une valeur qui reprend un mot du nom d'en-tête est rejetée. En cas de doute (`Croix` seul existe dans le Nord et le Territoire de Belfort), pas de localisation. Champs : `location` (nom officiel), `postal_code`, `department`, `insee_code`.
- `target_title` : intitulé visé, lu dans l'en-tête, à défaut le poste occupé aujourd'hui (période « Aujourd'hui », « présent »…) ; jamais un ancien poste. Les requêtes d'offres en partent. `job_title` garde le dernier poste en repli pour la détection sectorielle.
- `skills_flat` : regex pré-compilée `ALL_SKILLS_RE` sur `raw_text` (union des lexiques catégorisés ML / MLOps / Cloud / Data / Langages / Commerce / Autres).
- `sector` : scan `SECTOR_KEYWORDS` sur le texte des expériences (titre + company + bullets). N'entre plus dans les requêtes d'offres : il vient des anciens postes (« AI Engineer transport »).

**3. Détection sectorielle — SectorDetector**

Score composite par profil :

```
score = 0.40 × title_sim + 0.35 × skills_kw + 0.25 × exp_kw
```

- `title_sim` : fenêtres n-gram (2–4 mots) sur `job_title` bruité → cosine sim max avec matrix d'aliases MiniLM précalculée.
- `skills_kw` : proportion de `detection_keywords` du profil trouvés dans `skills_flat + sections["skills"]`.
- `exp_kw` : proportion trouvée dans bullets d'expérience + `sections["experience"]`.
- Seuil de confiance : 0.30. En-dessous → profil générique `non_detecte`.
- Correction manuelle disponible via menu déroulant (override → `SectorDetector.make_forced_result()`).

**4. Scoring ATS adaptatif — CriteriaBuilder + CVQualityScorer**

Chaque `SectorProfile` définit une liste de `Criterion` (id, label, poids, required, fonction d'évaluation). `CriteriaBuilder` instancie les critères du profil détecté ; `CVQualityScorer` les évalue (score binaire 0/100 par critère, `weighted_score = score × weight / 100`) et produit :

- `ATSReadability` — layout, sections trouvées/manquantes, méthode d'extraction, machine-readable.
- `ProfileStrength` — score 0-100 (`Solide` ≥ 75 / `Correct` ≥ 50 / `À renforcer`), forces et améliorations.
- `list[Recommendation]` — ordonnées par priorité (1 Fort ATS-bloquant / 2 Moyen matching / 3 Faible polish).
- Timeline carrière — années d'expérience, année début, dernier poste, trous > 12 mois.

Le score principal affiché est le **score pour ce métier** : la somme des critères pondérés du métier détecté (ou corrigé). `ProfileStrength` n'apparaît qu'en secondaire.

### Onglet 2 — Offres d'emploi

Réutilise le CV déjà parsé. Pas de re-traitement PDF.

**5. Sources d'offres — JobSearchOrchestrator**

| Provider | Couverture | Auth |
|---|---|---|
| **Adzuna** | FR natif | `ADZUNA_ID` + `ADZUNA_API_KEY` |
| **France Travail** | Pôle Emploi officiel | OAuth2 client credentials (`FRANCE_TRAVAIL_CLIENT_ID` / `_SECRET`) |
| **Jooble** (siège en Ukraine) | International — **désactivée par défaut**, cochée par l'utilisateur dans « Sources actives » | `JOOBLE_API_KEY` (+ `JOOBLE_ENABLED_BY_DEFAULT=true` pour la pré-cocher) |

- Disponibilité affichée au chargement de la page : Adzuna **sans appel** (clés présentes et quota restant : chaque appel compte), France Travail par son jeton OAuth2, Jooble par sa clé.
- **Intitulés recherchés** (lot 5, `src/services/title_expansion.py`, conception et mesures : [`docs/lot5_elargissement_requetes.md`](docs/lot5_elargissement_requetes.md)) : `target_title` découpé sur `,` `/` `-` `&` `ou` (2 intitulés au plus, la seconde partie gardée seulement si elle ressemble à un métier), puis jusqu'à 4 intitulés au total avec les **équivalents** du profil le plus proche **de l'intitulé** (`SectorDetector.nearest_profile_by_title`, similarité ≥ `TITLE_MATCH_MIN` = 0,72) : alias du registre, français d'abord, anglais seulement pour l'informatique et le numérique, sigles de 2 lettres et alias qui incluent les mots d'un intitulé retenu écartés. UI : étiquettes modifiables, remplies au dépôt. Sans intitulé, l'UI ne lance pas de recherche (bouton désactivé, avec la raison) : seuls des intitulés partent vers les sites d'emploi. L'API `/find-jobs` garde le repli sur les 3 premières compétences.
- **Élargissement adaptatif** (`QUERY_EXPANSION_MODE=adaptive`, défaut) : les intitulés du CV partent vers toutes les sources et leurs offres sont scorées ; les équivalents partent vers toutes les sources qui ont répondu si moins de `EXPANSION_MIN_STRONG_MATCHES` (10) offres sont des correspondances fortes (≥ 33,5), sinon seulement vers la source qui a renvoyé moins de 30 offres (une source en erreur ou hors quota n'est jamais élargie). Chaque offre n'est scorée qu'une fois. `always` : équivalents envoyés à chaque fois (comparaison). Informatique et numérique : une place réservée à l'intitulé anglais le plus courant du profil (« Machine Learning Engineer »). Jooble ne reçoit que le premier intitulé. Appels en parallèle (4 fils), réponses gardées une heure (`ResultCache`).
- `RESULTS_PER_QUERY = 30` offres demandées par source et par requête (plafonds : Adzuna 50 par page, France Travail 150 par plage). Mesure : `benchmarks/measure_pagination.py` (au-delà de 30, la moyenne du top 10 ne progresse plus).
- Localisation (`SearchLocation`, `job_providers/base.py`) : seule une localisation validée part. Adzuna et Jooble reçoivent `"59170 Croix"` (rayon 30 km), un département seul (`"Nord"`) ou la région ; France Travail le code INSEE de la commune (`commune` + `distance=30`), sinon `departement`, sinon `region`. Sans localisation validée : toute la France. Région manuelle prioritaire. France Travail : 204 = aucun résultat.
- Déduplication par URL, seuil qualité `_MIN_SCORE_THRESHOLD = 28.5` (calibré, voir section 6), signal `few_results` si < 3 offres. 10 cartes d'offres au plus.

**6. Score de compatibilité CV / offre — SemanticScorer**

`overall_score = (35 × semantic_similarity + 40 × keyword_match) / 75` — échelle 0-100, soit ≈ 46,7 % sémantique et 53,3 % mots-clés.

- `semantic_similarity` : MiniLM. L'offre est encodée par morceaux de 254 tokens (chevauchement 50 %, moyenne normalisée), pour que la description du poste compte même après une longue présentation de l'entreprise. Le CV est encodé sur sa première fenêtre (titre, accroche, dernier poste) ; la suite du CV compte via les mots-clés.
- `keyword_match` : part des 40 mots les plus fréquents de l'offre (mots vides FR/EN et mots génériques d'annonce retirés, nom de l'entreprise exclu) présents dans le CV, en mots entiers, sans tenir compte des accents ni de la casse.
- `structure_completeness` reste calculé et renvoyé dans `breakdown`, mais ne fait plus partie du score : il est identique pour toutes les offres d'un même CV et ne faisait que décaler ses scores. La structure du CV est évaluée dans le rapport de qualité (onglet 1).
- Repères (calibrés, voir ci-dessous) : une offre est retenue à partir de **28,5** (`MATCH_SCORE_MIN`, seuil de filtrage). Une offre adaptée obtient typiquement 28 à 44 : un score sous 50 n'est pas faible sur cette échelle. La carte d'offre n'affiche donc qu'un badge : « Correspondance forte » à partir de **33,5** (`MATCH_SCORE_GOOD`), « Correspondance partielle » à partir de 28,5, « Correspondance faible » (gris) pour les offres de repli, montrées seulement quand aucune n'atteint le seuil. Le score brut n'apparaît que dans l'infobulle du badge : il sert à comparer les offres, ce n'est pas un pourcentage de chances (`src/ui/match_badge.py`). Pas d'échelle recalculée : 12 paires adaptées ne justifient pas une transformation du score.

**Méthode d'évaluation** (`benchmarks/measure_scoring.py --fr-set`, données dans `benchmarks/private/`, non versionnées) :

- Jeu étiqueté : 12 CV (10 CV synthétiques français couvrant 8 métiers, dont 2 longs de plus de 1 000 tokens, et 2 CV du corpus) × 10 offres France Travail de métiers éloignés pour la calibration, et 124 autres offres France Travail pour la validation hors échantillon. Une offre est **adaptée** à un CV quand son code ROME appartient à l'ensemble des codes du métier du CV (`tests/fixtures/corpus_labels.json`), fixé avant tout calcul de score.
- Mesure : AUC (probabilité qu'une paire CV/offre adaptée ait un meilleur score qu'une paire non adaptée). Avant/après mesurés sur le code de production de chaque version (`--src-root` sur un worktree).

| AUC (calibration / validation) | Avant le lot 3 | Après le lot 3 | Actuel (après le lot 4c) |
|---|---|---|---|
| `overall_score` | 0,826 / 0,810 | 0,956 / 0,916 | **0,961 / 0,920** |
| sémantique | 0,771 / 0,865 | 0,873 / 0,869 | 0,873 / 0,869 |
| mots-clés | 0,786 / 0,746 | 0,957 / 0,895 | 0,959 / 0,901 |

Lot 4c : mots génériques d'annonce ajoutés (compétences, projets, outils, jour, travailler, capacité, quotidien) ; « environnement » écarté, car il faisait baisser l'AUC de calibration. Détail : [`docs/lot4_verification_feedback.md`](docs/lot4_verification_feedback.md), section 13.

- Seuil : le plus haut score qui garde au moins 90 % des offres adaptées de la calibration → 28,5 (inchangé au lot 4c). En validation, il garde 87 % des offres adaptées et rejette 83 % des autres. L'ancien seuil (25 sur l'ancienne formule) ne rejetait que 0,5 % des offres non adaptées.
- Réserves : la calibration ne compte que 12 paires adaptées (chaque paire pèse environ 8 points de rappel) et repose sur des CV synthétiques. Les offres non adaptées de la validation sont surtout d'autres métiers, alors qu'en production les offres viennent de requêtes construites sur le titre du CV, donc plus proches les unes des autres. Les seuils sont à re-mesurer quand le jeu s'agrandit. Les poids 35/40 n'ont pas été réajustés sur cet échantillon.
- Coût : l'encodage par morceaux multiplie environ par 3,4 le temps de `score_many` sur des offres France Travail complètes (50 offres, 2 threads CPU : 1,9 s → 6,3 s). Adzuna et Jooble ne renvoient que des extraits. La durée réelle est loggée à chaque recherche (`job_matcher | score_many: …`).

**7. Feedback Claude vérifié — ClaudeFeedback**

Déclenché par « Analyser cette offre », une offre à la fois. Conception, règles et recettes : [`docs/lot4_verification_feedback.md`](docs/lot4_verification_feedback.md).

- **Entrée** : le CV pseudonymisé en lignes numérotées (`L07 [projet #1] …`, 6 000 caractères au plus, coordonnées retirées : voir « Confidentialité »), l'offre (2 000 caractères), le tableau de ses mots-clés avec leur statut dans le CV, les compétences par origine (pratique, formation, liste, profil), le score détaillé, l'intitulé du CV, le métier de référence (présenté comme une catégorie interne) et les critères obligatoires et recommandés non satisfaits. La confiance de détection n'est pas envoyée : indépendante de l'offre, Claude la lisait comme une note ATS.
- **Sortie structurée** (`messages.parse`, `claude-sonnet-4-6`) : un `FeedbackReport` en 3 parties, « 1. Points forts », « 2. Points à améliorer », « 3. Conseil prioritaire », 250 mots au plus, en français. Un JSON invalide deux fois lève une erreur : jamais de texte libre.
- **Vérificateur déterministe** (`src/services/rewrite_verifier.py`, fonctions pures) : Claude ne juge plus lui-même si une reformulation est fidèle au CV. Chaque suggestion cite ses lignes ; le code vérifie qu'elle n'ajoute ni mot-clé absent du CV (`JD_KEYWORD_ABSENT`), ni mot nouveau (`NEW_TERM`), ni nombre absent du poste ou du projet cité (`NEW_NUMBER`), ni terme vu seulement en formation ou en liste présenté comme pratiqué (`TRAINING_AS_PRACTICE`), ni terme venu d'un autre poste (`CROSS_ENTRY`), ni réalisation seulement prévue (`PLANNED_AS_DONE`), qu'elle cite les bonnes lignes (`ANCHOR_MISMATCH`), garde les mots-clés de l'offre déjà présents (`KEYWORD_DROPPED`) et ne se déclare pas fidèle d'elle-même (`SELF_CERTIFICATION`).
- **Une seule régénération** : si une suggestion reste en violation, Claude reçoit son JSON et la liste des violations, une fois (appel compté dans le quota) ; ce qui échoue encore est retiré, et le pied de page l'annonce.
- **Rendu** : « Avant / Après » dans la langue du CV, avec le repère « ✓ Vérifié automatiquement », posé par le seul vérificateur ; les faits sur les mots-clés (« le mot « RAG » n'apparaît qu'en liste de compétences ») sont écrits par le code, pas par Claude ; les actions sans équivalent dans le CV sont regroupées sous « À acquérir (hors CV) ».
- **Cache de prompt** sur le premier message, relu par la régénération.
- **Recette réelle** (recette 3, 14 feedbacks, appels facturés) : 0 % de reformulations retirées après régénération, 100 % des feedbacks avec au moins une suggestion vérifiée, 0,043 $ par feedback en moyenne, régénération dans 43 % des cas.
- Sans secteur détecté : même schéma, même vérification, prompt sans bloc secteur.

---

## API REST

`FastAPI v0.3.0` — démarrage : `make dev` → `http://localhost:8000/docs`

> **L'API n'est pas exposée par la démo HF Spaces.** Le Space lance l'UI Gradio seule
> (`demo.launch()`, sans `mount_gradio_app`) : `https://voroman-ats-cv-scorer.hf.space/`
> sert l'interface, et les routes ci-dessous y renvoient `404`. Pour les utiliser,
> lancer l'API en local.

### `GET /health`

```json
{
  "status": "ok",
  "claude_budget_remaining": 297,
  "adzuna_calls_remaining_today": 45,
  "adzuna_calls_remaining_month": 1350
}
```

### `POST /score`

Champs form-data : `cv_file` (PDF), `job_description` (str), `include_feedback` (bool, défaut false).

Réponse `ATSResponse` :

```json
{
  "scoring_result": {"overall_score": 36.8, "breakdown": {...}, "missing_keywords": [...], "feedback": null, "feedback_report": null},
  "parsed_cv": {"job_title": "Data Scientist", "skills_flat": [...], ...},
  "processing_time_seconds": 1.243,
  "detected_sector": "Informatique & Digital",
  "detected_profile": "data_scientist",
  "detection_confidence": 0.47,
  "criteria_results": [{"criterion_id": "eval_experience", "score": 100, "weighted_score": 20.0, ...}]
}
```

`feedback` reste une chaîne Markdown ; `feedback_report` porte le rapport vérifié. Une erreur Claude renvoie `503` avec un message destiné à l'utilisateur.

### `POST /find-jobs`

Champs : `cv_file` (PDF), `max_results` (int, défaut 20).  
Réponse : `list[RankedJobMatch]` (job + scoring_result, triés par score décroissant). Sources : Adzuna, et Jooble seulement si `JOOBLE_ENABLED_BY_DEFAULT=true` (France Travail n'y est pas encore branché).

---

## Protections budget (démo live)

- **Session Vision LLM** : max 3 appels par session Gradio.
- **Session feedback Claude** : max 5 appels par session Gradio.
- **`VISION_LLM_ENABLED`** : désactivé par défaut (niveau 3 cascade off). À laisser désactivé sur le Space : voir « Confidentialité ».
- **`CLAUDE_CALLS_LIMIT`** (300, `src/core/budget_guard.py`) : quota global processus, régénérations comprises — une fois épuisé, le feedback IA est silencieusement désactivé sans casser l'extraction ni la recherche.
- **Quota Adzuna** (`src/core/call_quota.py`) : compte en Trial Access, 1 500 appels par mois. Plafonds locaux `ADZUNA_DAILY_CALL_LIMIT=45` et `ADZUNA_MONTHLY_CALL_LIMIT=1350` (10 % de marge pour l'usage local avec la même clé, que ce compteur ne voit pas). Compteur persistant à côté de celui de Claude (`adzuna_quota.json`, dans le dossier de `CLAUDE_QUOTA_FILE`), jours et mois civils UTC, remis à zéro par un redémarrage du Space comme le quota Claude. Plafond atteint : Adzuna est ignorée sans erreur, France Travail continue, l'UI l'indique. `/health` expose les appels restants.

---

## Confidentialité

Le texte affiché aux utilisateurs avant le dépôt est dans `src/ui/privacy_notice.py` : un premier niveau visible de trois points (« Vos données » : PDF supprimé dès sa lecture et analyse effacée au plus tard une heure après la fermeture de la page ; ce que reçoit Claude ; seuls des intitulés et la ville ou la région partent vers les sites d'emploi), puis le détail dans l'accordéon « Détail : destinataires, durées, vos droits ». **Il décrit le comportement du code et doit être mis à jour avec lui.**

**Consentement.** Case « J'accepte que mon CV soit analysé et utilisé pour chercher des offres d'emploi, selon les conditions ci-contre. », collée à la zone de dépôt, à côté de l'encart « Vos données » (qui nomme les deux transferts vers les États-Unis : hébergeur et Claude). L'envoi à Claude n'étant pas systématique, il est annoncé au moment de l'action : une mention, une fois au-dessus des offres et de leurs boutons « Analyser cette offre » (« Le conseil est rédigé par Claude, l'IA d'Anthropic : le texte de votre CV lui est transmis sans vos coordonnées et traité aux États-Unis. »). Le dépôt du CV est désactivé (grisé, avec une phrase) tant que la case n'est pas cochée (elle ne l'est jamais par défaut). Les handlers vérifient aussi la case côté serveur : dépôt, recherche d'offres et feedback Claude. Décocher la case efface le CV, l'analyse et les offres de la session.

**Aucune ressource tierce chargée par la page.** Le navigateur ne contacte que le Space :

- **Polices intégrées** : Orbitron et Inter, encodées en base64 dans `assets/fonts/fonts.css`, servi par l'application (`src/ui/self_hosted.py`, sous `/neon-assets/`) ; jamais Google Fonts (le thème `Base` de Gradio les chargerait par défaut : ses polices sont redéfinies).
- **iframe-resizer** : le script que Gradio 4.44 chargeait depuis cdnjs est servi par l'application (`assets/vendor/`), et la préconnexion à Google Fonts que Gradio ajoute à la page est retirée (middleware `SelfHostedAssets`).
- **Mini-en-tête Hugging Face désactivé** (`demo.space_id = None`) : sur un Space ouvert directement, il chargeait Google Fonts et appelait huggingface.co.
- **Seule exception**, la requête d'état du service décrite dans le tableau ci-dessous (huggingface.co, nom de l'application seul).
- **Contrôlé** à chaque capture (`benchmarks/ui_screenshots.py`) et sur le Space déployé (`benchmarks/space_check.py`) : toute autre requête tierce les fait échouer.

**Flux de données du Space :**

| Destinataire | Données | Déclencheur |
|---|---|---|
| Hugging Face (hébergeur, établi aux États-Unis) | PDF déposé, traité le temps de l'extraction puis supprimé ; analyse en mémoire (`gr.State`) | dépôt |
| Hugging Face (huggingface.co) | requête technique d'état du service, envoyée par le navigateur : `GET https://huggingface.co/api/spaces/by-subdomain/voroman-ats-cv-scorer` (client JS de Gradio 4.44, seulement sur une page servie depuis `*.hf.space`) ; nom de l'application seul, rien du CV. Acceptée : c'est l'hébergeur, déjà nommé, qui voit déjà l'adresse IP en servant la page. Annoncée dans le détail de l'encart (`HOST_STATUS_SENTENCE`) | ouverture de la page |
| Anthropic Ireland Limited, Claude Sonnet (traitement pouvant avoir lieu aux États-Unis) | 6 000 premiers caractères du CV en lignes numérotées, **coordonnées retirées avant l'envoi** (voir ci-dessous), `job_title` nettoyé, compétences par origine, offre (2 000 caractères) et ses mots-clés, scores, critères KO | clic sur « Analyser cette offre » (+ une régénération au plus) |
| Anthropic Ireland Limited, Claude Haiku | `job_title` nettoyé | dépôt (donc après consentement), si le secteur n'est pas détecté |
| Adzuna | intitulés recherchés (4 au plus, étiquettes modifiables) : `target_title` découpé (« Cuisinier, chef de partie » → 2 intitulés) + intitulés équivalents du registre interne (`title_expansion`), envoyés seulement si l'intitulé rapporte moins de 30 offres de cette source, ou moins de 10 correspondances fortes ; code postal + commune validés (30 km), ou département, ou région ; rien si non reconnue | recherche (réponse identique dans l'heure : cache, pas d'appel) |
| Jooble (siège en Ukraine) | **premier intitulé seulement**, même localisation | recherche, **seulement si l'utilisateur coche la source** (désactivée par défaut) |
| France Travail | mêmes intitulés qu'Adzuna, code INSEE de la commune (30 km), ou département, ou code région ; rien si non reconnue | recherche (cache d'une heure) |

**Transferts hors de l'Union européenne** (article 13.1.f, tous mentionnés dans l'encart) :

- **Anthropic** : clauses contractuelles types de la Commission européenne, intégrées au contrat de sous-traitance (DPA) d'Anthropic.
- **Adzuna** (Royaume-Uni) : décision d'adéquation de la Commission européenne.
- **Hugging Face** (États-Unis) : hébergeur de l'application ; aucune garantie contractuelle spécifique n'est conclue à ce jour (offre gratuite). Le fichier PDF n'y reste que le temps de l'extraction.
- **Jooble** (Ukraine) : pas de décision d'adéquation de la Commission européenne ; aucun transfert tant que l'utilisateur n'active pas cette source.

**Jooble désactivée par défaut.** `job_providers/defaults.default_active_providers` : la case Jooble de « Sources actives » est décochée, et `/find-jobs` ne l'interroge pas, sauf si `JOOBLE_ENABLED_BY_DEFAULT=true`. L'encart l'annonce : ne pas l'activer par défaut sur le Space sans mettre l'encart à jour.

**Ce qui part vers Claude (feedback).** `cv_evidence.pseudonymize_lines`, fonction pure appliquée dans `ClaudeFeedback.iter_feedback`, sur les lignes `section_lines` :

- lignes `header` et `contact` **retirées**, sauf la ligne qui porte l'intitulé de poste, réduite à ses segments sans donnée personnelle (« Senior Backend Engineer - Lyon, France » → « Senior Backend Engineer ») ;
- dans toutes les autres lignes, `src/core/pii.scrub` remplace e-mails, téléphones (9 à 15 chiffres, hors dates), URL, adresses (rue, code postal + ville, État US + ZIP) et le nom (`header.name`, s'il ressemble à un nom de personne) par `[E-MAIL]`, `[TÉL]`, `[URL]`, `[ADRESSE]`, `[NOM]` ; une ligne qui ne contenait que des coordonnées est retirée ;
- les identifiants de ligne sont conservés : **le vérificateur travaille sur ces mêmes lignes**, une reformulation qui cite « [URL] » est ancrée, pas en `ANCHOR_MISMATCH` ;
- `evidence` des critères KO passée au même filtre.

Ce qui reste : le parcours (postes, entreprises, lieux et dates des postes, formations, compétences), base du conseil. **Limite connue** : sur un texte sans ponctuation ni casse (CV `hf_*` du corpus), un nom absent de `header.name` et collé à d'autres mots (« dianadawa ») n'est pas reconnu.

**`job_title` nettoyé à sa création** (`pii.clean_job_title`, dans `NLPPipeline.parse_normalized`) : e-mails, URL, fragments collés (« tonyhirationcom »), jetons à chiffres, nom, et 2 ou 3 mots de tête hors vocabulaire métier suivis d'un mot métier (« tony almeida devops engineer » → « devops engineer »). Le titre nettoyé part vers Haiku, le prompt Sonnet, Adzuna, Jooble et France Travail, et s'affiche dans l'UI ; la cascade de localisation lit toujours le titre brut (code postal collé au titre).

**Durées :**

- **PDF** : supprimé juste après l'extraction (`transform_then_delete`, `src/ui/upload_cleanup.py`, dans un `finally` : même si l'extraction échoue). Filet : `gr.Blocks(delete_cache=(3600, 3600))` efface toutes les heures les fichiers temporaires de plus d'une heure, donc aucun fichier ne reste plus de deux heures.
- **Analyse** : `gr.State`, en mémoire du processus ; Gradio 4.44 l'efface une heure après la fermeture de l'onglet. Pas de base de données.
- **Réponses des sources d'offres** : `ResultCache` (`job_providers/orchestrator.py`), une heure en mémoire, clé = empreinte SHA-256 de (source, intitulé, localisation, rayon, taille) : aucun intitulé ni localisation en clair, offres publiques seulement.
- **Anthropic** : entrées et sorties de l'API supprimées sous 30 jours selon sa politique publiée (jusqu'à 2 ans pour un contenu signalé comme contraire à ses règles d'utilisation) ; cache de prompt de 5 minutes.
- **Logs du Space** : ni texte du CV, ni `job_title`, ni intitulé recherché, ni localisation, ni requête (`job_matcher | providers: …` n'écrit que des nombres), ni URL des fournisseurs (qui contient les clés Adzuna et Jooble) — longueurs, codes HTTP et types d'exception seulement (`describe_http_error`, `job_providers/base.py`). Les loggers `httpx`, `httpx2`, `httpcore`, `httpcore2` et `urllib3` sont au niveau WARNING (`src/core/logging_setup.py`, appelé par `app.py` et `server.py`) : à INFO, httpx écrit chaque URL de requête (recette du 2026-12-08). Test : `tests/test_logging_setup.py`.
- **Télémétrie de Gradio** coupée (`GRADIO_ANALYTICS_ENABLED=False` et `analytics_enabled=False`, `app.py`) : ni vérification de version, ni statistiques d'usage.

**Vision LLM désactivée.** `VISION_LLM_ENABLED` vaut `false` par défaut et **ne doit pas être activée sur le Space** : Vision envoie à Anthropic une image PNG de la première page entière (nom, coordonnées, photo éventuelle) **sans masquage**. Le masquage (rectangles sur les zones de contact et les images) est reporté ; l'encart annonce Vision comme désactivée. Pour un CV scanné, l'extraction s'arrête à l'OCR Tesseract.

**API REST** (`make dev`, locale, non déployée) : `/score` envoie le CV à Claude sans case de consentement ; elle n'est destinée qu'à un usage local.

---

## Interface — thème « Grille néon »

Maquette de référence : `docs/design/reference_grille_neon.html`. Code : `src/ui/neon_theme.py` (jetons, thème Gradio, fragments HTML) et `src/ui/neon_theme.css`.

- **Jetons** : fond `#05070D`, texte `#D8F6FF`, accent cyan `#3DF2FF` (accent, état atteint, correspondance forte), alerte orange `#FF9F43` (critère manquant, correspondance partielle), libellés secondaires `#8FB3C2` ; panneaux translucides à bordure cyan et lueur. Ni vert, ni rouge, ni couleur de marque. Typographie : Orbitron (titres, étiquettes, chiffres clés, en capitales) et Inter (texte courant).
- **Une seule apparence** : le mode sombre de Gradio reçoit les mêmes valeurs que le mode clair ; les captures vérifient que les deux sont identiques au pixel près.
- **Polices intégrées en base64** dans `assets/fonts/fonts.css` (généré par `scripts/embed_fonts.py`) : aucun appel à Google Fonts (RGPD), et aucun fichier binaire dans le dépôt, car le compte Hugging Face gratuit refuse les objets Git LFS (quota de stockage) et le Space refuse les binaires poussés directement. `tests/test_fonts.py` vérifie que le CSS correspond octet pour octet aux fichiers d'origine.
- **Parcours guidé analyse → offres** : onglets « Analyse du CV » → « Offres d'emploi », reliés par une flèche. Après l'analyse, l'onglet des offres s'allume (cyan, pastille « Suivant ») et un bloc « Étape suivante » propose « Trouver mes offres → », qui ouvre l'onglet sans lancer de recherche (chaque recherche compte dans le quota Adzuna). Une seule action principale par étape ; étapes numérotées de « 01 · Déposer » à « 04 · Offres ».
- **Animations en CSS seul** (`transform` / `opacity`, fluides sur mobile) : sol quadrillé en perspective sous l'en-tête, traînées de lumière autour de la zone de dépôt, anneau du score, pulsation de la carte « Mots-clés du métier » quand le critère manque. Le schéma du traitement trace ses connecteurs SVG étape par étape. Avec `prefers-reduced-motion: reduce`, tout s'arrête et le schéma s'affiche déjà tracé.
- **Pied de page** : mention exigée par ESCO (phrase anglaise exacte, puis sa traduction), en gris secondaire 12 px, au-dessus de « Construit avec Gradio ».
- **Aucun emoji** dans l'interface ni dans le feedback (`strip_emoji`) : des icônes SVG au trait (`src/ui/icons.py`) là où un pictogramme aide ; restent ✓, ✕ et les flèches. Contrôlé par `tests/test_no_emoji.py` et à chaque capture.
- **Contrastes testés** : chaque couple texte / fond est déclaré dans `CONTRAST_PAIRS` (27 couples) et doit atteindre 4,5:1 (`tests/test_neon_theme.py`), petits libellés compris.
- **Mise en page** : une colonne sur mobile (390 px), contenu centré de 1 200 px au-delà de 1 440 px, jamais de défilement horizontal.
- **Vue d'ensemble** (`src/ui/cv_overview.py`) : état de la lecture, puis le score pour ce métier dans un anneau (orange sous 50), les mots-clés du métier en clair (« 2 mots-clés du métier sur 14 »), la mise en page et l'expérience (durées accordées : « 5 mois », « 1 an », « 8 ans »). Suivent le métier détecté (avec correction manuelle), les critères du métier (✓ / ✕, points, preuve), les compétences repérées et le parcours (frise : expérience, formation, période sans activité).
- **Cartes d'offres** : rang, badge seul (« Correspondance forte / partielle / faible »), score brut dans l'infobulle du badge, salaire en clair (« dès 15 000 €/an »), contrat traduit (CDI, CDD / mission), bouton « Analyser cette offre ».
- **Script de captures** (`benchmarks/ui_screenshots.py`) : parcourt l'application avec Playwright, à 390, 1 280, 1 920 et 2 560 px, et échoue si une règle ci-dessus n'est pas tenue (voir « Installation locale »).

---

## Keep-alive de la démo

Le Space tourne sur le hardware gratuit `cpu-basic`, mis en veille après **48h
d'inactivité** — un visiteur tombe alors sur un cold start de plusieurs dizaines de
secondes. `.github/workflows/keep-alive.yml` le maintient éveillé :

- **`schedule`** : ping HTTP de `https://voroman-ats-cv-scorer.hf.space/` toutes les 6h
  (4/jour, large marge sous les 48h même si GitHub retarde un cron).
- **`workflow_dispatch`** : ping manuel depuis l'onglet *Actions*, utile avant une démo.
- **Aucun secret** : l'URL du Space est publique, le ping n'est pas authentifié.
- La racine `/` est ciblée et non `/health` — cf. l'avertissement de la section API REST.
- `curl --max-time 60 --retry 3 --retry-all-errors` : couvre le cold start (chargement
  MiniLM + spaCy + embeddings des 134 profils). `--retry` seul ne rejoue pas les
  timeouts de connexion, d'où `--retry-all-errors`.

> GitHub désactive automatiquement les workflows `schedule` sur les dépôts publics après
> **60 jours sans commit**. Si le Space s'endort malgré tout, vérifier d'abord que le
> workflow n'a pas été suspendu pour inactivité.

C'est le seul workflow du dépôt : les tests et le lint restent locaux (`make test`, `make lint`).

---

## Installation locale

```bash
cp .env.example .env
# Renseigner dans .env :
# ANTHROPIC_API_KEY, ADZUNA_ID, ADZUNA_API_KEY
# (optionnel) JOOBLE_API_KEY — Jooble reste décochée par défaut ; JOOBLE_ENABLED_BY_DEFAULT=true la pré-coche
# (optionnel) FRANCE_TRAVAIL_CLIENT_ID, FRANCE_TRAVAIL_CLIENT_SECRET
# (optionnel, local uniquement — jamais sur le Space, voir « Confidentialité ») VISION_LLM_ENABLED=true

make install        # dépendances runtime
make install-dev    # + pytest, fpdf2, reportlab, playwright (tests, benchmark, captures)
make run            # UI Gradio → http://localhost:7860
make dev            # API FastAPI → http://localhost:8000/docs
make test           # 965 tests, 0 ignoré
make lint           # ruff sur src/ et tests/
make benchmark-sectoriel  # rapport CSV justesse détection × scoring par CV
make update-lexicons      # régénère lexicons_generated.json (voir ci-dessous)
make update-communes      # régénère la liste des communes (voir « Données et licences »)
make fonts          # régénère assets/fonts/fonts.css depuis les .woff2 d'origine (assets/fonts/src/, non suivi)
make fonts-check    # vérifie que fonts.css correspond aux fichiers d'origine (empreintes SHA-256)
make diagram        # régénère docs/images/architecture.svg depuis docs/architecture.mmd (Node.js + Chromium de Playwright)
```

OCR (niveau 2) requiert : `tesseract-ocr`, `tesseract-ocr-fra`, `poppler-utils`
(installés sur le Space via `packages.txt` ; en local : `make install-ocr`).

**Vérifications visuelles et réseau** (Playwright, Chromium headless) :

```bash
.venv/bin/python -m playwright install chromium   # une fois, après make install-dev
.venv/bin/python benchmarks/ui_screenshots.py      # captures du parcours complet
.venv/bin/python benchmarks/space_check.py         # accueil du Space déployé, sans aucun clic
```

- `benchmarks/ui_screenshots.py` lance l'application en local, dépose un CV synthétique (`tests/fixtures/synth_ai_engineer_genai.pdf`) et capture chaque étape, de l'accueil au feedback, sur ordinateur, mobile et grands écrans (`benchmarks/private/ui/`, non suivi). Par défaut, offres et feedback sont rejoués : aucun appel aux sites d'emploi ni à Claude (`--record` complète le rejeu, `--live` s'en passe). Il échoue si le navigateur contacte un domaine tiers, si les modes clair et sombre diffèrent, si une animation tourne en mouvement réduit, si une capture contient un emoji, si une page défile horizontalement, si une police manque ou si le parcours n'est pas guidé.
- `benchmarks/space_check.py` ouvre l'accueil du Space (390, 1 280 et 1 920 px), sans déposer de CV ni lancer de recherche : aucune requête tierce hors requête d'état du service, polices servies et appliquées, aucun emoji, libellé de consentement à jour, mention de la requête d'état dans l'encart, pas de défilement horizontal.

---

## Données et licences

**Liste des communes et des départements français** (`src/core/data/communes_fr.tsv`, `src/core/data/departements_fr.tsv`), utilisée pour valider la localisation envoyée aux sites d'offres :

- **Source :** API Découpage administratif, [geo.api.gouv.fr](https://geo.api.gouv.fr) (codes INSEE, noms officiels, départements, codes postaux).
- **Licence :** [Licence Ouverte / Open Licence 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence) (Etalab).
- **Date d'extraction :** 8 décembre 2026, également écrite en tête de chaque fichier.
- **Modifications :** seules sont gardées les colonnes code INSEE, nom, département et codes postaux, une ligne par commune, triées par code INSEE.
- **Mise à jour :** `make update-communes` (`scripts/update_communes.py`), qui écrit la nouvelle date d'extraction.

**Polices Orbitron et Inter** (`assets/fonts/fonts.css`) :

- **Licence :** SIL Open Font License 1.1 (`assets/fonts/OFL-Orbitron.txt`, `assets/fonts/OFL-Inter.txt`).
- **Provenance :** paquets npm Fontsource, version 5.3.1 : [`@fontsource/orbitron`](https://www.npmjs.com/package/@fontsource/orbitron/v/5.3.1) (graisses 500, 700, 900) et [`@fontsource/inter`](https://www.npmjs.com/package/@fontsource/inter/v/5.3.1) (400, 500, 600), sous-ensemble latin.
- **Modifications :** aucune ; fichiers encodés tels quels en base64. Liste des fichiers, empreintes SHA-256 et procédure : [`assets/fonts/README.md`](assets/fonts/README.md).

**Classification ESCO** (compétences et métiers, `lexicons_generated.json`, voir « Mise à jour des lexiques ESCO ») :

- **Source :** API ESCO, Commission européenne ([esco.ec.europa.eu](https://esco.ec.europa.eu)).
- **Conditions :** selon la [FAQ d'ESCO](https://esco.ec.europa.eu/en/about-esco/faq), en application de la décision de la Commission du 12 décembre 2011 relative à la réutilisation des documents de la Commission (2011/833/UE), la classification peut être téléchargée, utilisée, reproduite et réutilisée gratuitement, à toute fin, à deux conditions : publier la mention d'attribution, et signaler comme telle toute version modifiée ou adaptée.
- **Mention d'attribution exigée :** « This service uses the ESCO classification of the European Commission. », affichée dans le pied de page de l'application, suivie de sa traduction « Ce service utilise la classification ESCO de la Commission européenne (version adaptée). » (`src/ui/privacy_notice.py`, vérifiée par `tests/test_privacy_notice.py` et `benchmarks/space_check.py`).
- **Modifications :** version adaptée. Les lexiques générés viennent d'ESCO seulement : une sélection de compétences et de métiers, filtrée, puis fusionnée au démarrage avec les lexiques écrits dans le code (`src/core/lexicons.py`).

**iframe-resizer** 4.3.1 (`assets/vendor/iframeResizer.contentWindow.min.js`), licence MIT : script de Gradio 4.44, servi par l'application au lieu de cdnjs.

## Mise à jour des lexiques ESCO

```bash
make update-lexicons
```

Lance `python -m src.services.lexicon_builder --force`, donc `LexiconBuilder.build(force_refresh=True)` :
1. Interroge l'API ESCO (Commission européenne), seule source, pour les compétences et les métiers. Licence et mention exigée : « Données et licences ».
2. Régénère `lexicons_generated.json`, à la racine du dépôt (commit le fichier pour propager les mises à jour). Le fichier n'est pas réécrit si son contenu ne change pas (date de génération comprise), ni si ESCO ne répond pas.
3. Les embeddings des expressions de compétences (`lexicons_embeddings.npy`, non suivi) sont recalculés au démarrage par `init_lexicons()` s'ils manquent ou n'ont plus le bon nombre de lignes.
4. Relancer l'app (`make run`) pour charger le nouveau fichier.

Sans `--force` (`python -m src.services.lexicon_builder`), le builder renvoie le fichier existant sans appel réseau.

## Limites connues

- **Détection du métier** : secteur juste pour 16 CV sur 25 du corpus de test (64 %), objectif 80 %. Principale cause : le lexique d'intitulés (58 mots-clés) ignore des métiers courants. Pas encore de profil « AI Engineer / IA générative » ni « Data Engineer ».
- **Calibration du score** sur 12 paires CV / offre adaptées, avec des CV synthétiques : seuils à re-mesurer quand le jeu s'agrandit.
- **Feedback** : le vérificateur ne laisse passer que réordonnancements et suppressions, et ne détecte pas deux mots d'un même poste recombinés en fausse affirmation ; « Avant » s'arrête parfois au milieu d'une phrase.
- **Lexiques ESCO** figés au 10 juin 2026 : une régénération (décembre 2026) ajoute environ 420 compétences et 30 métiers, dont certains mal classés (« food storage » rangé en ML). À mesurer avec `benchmark_sectoriel` avant de l'intégrer.
- **Vision** désactivée faute de masquage des coordonnées sur l'image ; l'API REST n'est pas déployée.

Liste complète, avec impact et effort : section « Dette technique résiduelle » de [`CLAUDE.md`](CLAUDE.md).
