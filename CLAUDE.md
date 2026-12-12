# ATS CV Scorer — Contexte projet

Projet portfolio (parcours ML Engineer DataScientest) : analyse un CV (PDF)
via un pipeline NLP + scoring sémantique + détection sectorielle +
feedback IA Claude. Déployé sur Hugging Face Spaces.

## Stack

| Couche | Tech |
|---|---|
| Extraction PDF | pdfplumber → Tesseract OCR → Vision LLM Claude, cascade 3 niveaux |
| NLP | spaCy `en_core_web_sm` + regex (lexiques FR/EN dans `lexicons.py`) |
| Scoring sémantique | sentence-transformers `all-MiniLM-L6-v2` |
| Détection secteur | MiniLM cosine sim · 134 profils · 23 secteurs (`sector_registry.py`) |
| Scoring ATS | `CVQualityScorer` — critères pondérés par profil sectoriel |
| Feedback IA | Anthropic Claude `claude-sonnet-4-6` · prompt sectoriel · réponse FR |
| Recherche d'offres | Adzuna (`ADZUNA_ID`/`ADZUNA_API_KEY`) · Jooble (désactivée par défaut) · France Travail OAuth2 |
| API REST | FastAPI v0.3.0 (`src/api/server.py`) — `/score`, `/find-jobs`, `/health` — **local uniquement, non déployée sur le Space** |
| UI | Gradio 4.44 (`app.py`) — 2 onglets, thème « Grille néon » (`src/ui/neon_theme.py`), polices auto-hébergées |

## Structure

```
src/
  core/
    config.py          — Settings (pydantic-settings, lit .env)
    schemas.py         — modèles Pydantic (NormalizedCV, CVQualityReport,
                         ATSResponse, SectorDetectionResult, CriterionResult…)
    lexicons.py        — lexiques FR/EN (skills, secteurs, regex pré-compilées)
                         init_lexicons() idempotent, appelé au démarrage
    sector_profiles.py — dataclass SectorProfile
    sector_registry.py — 134 profils en 23 secteurs + ALL_PROFILES + GENERIC_PROFILE
    budget_guard.py    — quota global appels Claude (fichier JSON persistant)
    call_quota.py      — CallQuota jour + mois (Adzuna Trial : 45 / 1 350), fichier à côté du quota Claude
    text_norm.py       — fold() (casse + accents) et WORD_RE, partagés parsing / scoring / vérification
    emoji.py           — find_emoji() / strip_emoji() : aucun emoji dans l'interface (✓ ✕ admis)
    durations.py       — duration_label() : « 5 mois » sous un an, « 1 an », « 8 ans » (scorer et UI)
    pii.py             — données personnelles (fonctions pures) : scrub() (e-mail, tél., URL, adresse,
                         nom → [E-MAIL]…), name_pattern(), clean_job_title(), identity_free_segments()
    geo.py             — localisations validées (liste officielle des communes, data/*.tsv,
                         `make update-communes`) : validate(), find_in_text(), REGION_CODES
    logging_setup.py   — configure_logging() / quiet_http_loggers() : httpx & co au niveau WARNING
    pdf_glyphs.py      — réparation des puces / symboles des polices PDF standard
                         (Symbol, ZapfDingbats, "(cid:127)"), appliquée à l'extraction
  services/
    cv_transformer.py      — extraction PDF cascade 3 niveaux, layout-aware
    vision_extractor.py    — niveau 3 Vision LLM
    nlp_pipeline.py        — NLPPipeline.parse_normalized() → NormalizedCV enrichi
    semantic_scorer.py     — SemanticScorer (MiniLM)
    semantic_skill_matcher.py — matching sémantique compétences ESCO
    sector_detector.py     — SectorDetector (MiniLM n-gram, matrix aliases)
    criteria_builder.py    — CriteriaBuilder : instancie les critères par profil
    criteria_evaluator.py  — fonctions d'évaluation binaires (0/100)
    cv_quality_scorer.py   — CVQualityScorer : orchestre critères + ProfileStrength
    claude_feedback.py     — ClaudeFeedback : prompt sectoriel enrichi, budget guard
    cv_evidence.py         — origines des sections, index des termes du CV (racines),
                             preuve par mot-clé de l'offre (lot 4), pseudonymize_lines (RGPD)
    rewrite_verifier.py    — vérification déterministe des reformulations (fonctions pures, lot 4)
    lexicon_builder.py     — LexiconBuilder (ESCO seule, version adaptée) — utilisé off-line, pas en runtime ;
                             fichier non réécrit si le contenu ne change pas ni si ESCO ne répond pas
    title_expansion.py     — intitulés recherchés (lot 5) : split_titles, équivalents du registre,
                             build_title_plan / plan_from_selection → TitlePlan (primary + equivalents)
    job_matcher.py         — find_matching_jobs() : plan d'intitulés, élargissement adaptatif par source,
                             dédup, seuil, compteurs (title_counts, provider_calls, quota_skipped)
    job_providers/
      base.py              — ABC JobProvider
      adzuna.py            — AdzunaProvider
      jooble.py            — JoobleProvider
      france_travail.py    — FranceTravailProvider (OAuth2)
      oauth2_token_manager.py — cache token thread-safe
      orchestrator.py      — JobSearchOrchestrator : search_many (appels parallèles, QueryOutcome
                             avec statut ok/cached/error/quota), ResultCache 1 h (clé SHA-256)
      defaults.py          — default_active_providers() : sources cochées par défaut (UI et /find-jobs)
  api/
    server.py              — FastAPI : /score (pipeline complet), /find-jobs, /health
  ui/
    match_badge.py         — badge de correspondance des cartes d'offres (seuils calibrés), score brut en infobulle
    job_card.py            — salaire (« dès 15 000 €/an », « jusqu'à … ») et type de contrat Adzuna en français
    icons.py               — icônes SVG au trait (lieu, salaire, verrou), à la place des emoji
    fonts.py               — FONT_FILES (famille, graisse, fichier, SHA-256), font_face_css() (base64), fonts_css_url()
    privacy_notice.py      — encart d'information RGPD, libellé du consentement, mention de l'envoi à Claude (ADVICE_NOTICE_MD)
    upload_cleanup.py      — suppression du PDF déposé juste après l'extraction (transform_then_delete)
    safe_handler.py        — @safe_handler(fallback) sur dépôt, recherche, feedback : exception imprévue →
                             log « type + fichier:ligne », sorties de repli, message générique
    search_summary.py      — barre de synthèse des résultats (offres · fortes · partielles, pastille par intitulé)
    cv_overview.py         — vue d'ensemble : score pour le métier, mots-clés du métier, durées, état de lecture
    neon_theme.py / .css   — thème « Grille néon » : jetons, gr.themes.Base (clair = sombre), CSS, @font-face,
                             en-tête animé, étiquettes d'étape, anneau du score ; CONTRAST_PAIRS (testés)
    self_hosted.py         — middleware ASGI : sert assets/ sous /neon-assets/ (liste fixe), retire de la page
                             Gradio la préconnexion Google Fonts et le script cdnjs (servi en local)
    pipeline_diagram.py    — schéma pipeline animé (HTML/CSS/SVG) + BRIDGE_JS
                             get_pipeline_html() rendu unique · get_stage_signal() canal JS
app.py                     — UI Gradio (point d'entrée HF Spaces)
assets/
  fonts/                   — fonts.css (Orbitron 500/700/900, Inter 400/500/600 en base64, généré) + README.md
                             (provenance, SHA-256) + OFL-*.txt ; src/ : woff2 d'origine, ignoré par git
  vendor/                  — iframeResizer.contentWindow.min.js 4.3.1 (MIT), que Gradio chargeait depuis cdnjs
docs/design/
  reference_grille_neon.html — maquette de référence du thème (validée le 2026-12-10)
docs/architecture.mmd      — source Mermaid du schéma du README (+ mermaid-config.json, puppeteer-config.json)
docs/images/               — images du README, GitHub seulement, jamais sur le Space (liées par URL raw)
  accueil_grille_neon.png  — capture de l'accueil
  architecture.svg         — schéma, généré par `make diagram` (scripts/build_diagram.py : mermaid-cli épinglé,
                             Chromium de Playwright, libellés en <text> sans foreignObject, taille fixe)
.github/workflows/
  keep-alive.yml           — cron 6h : ping HTTP du Space (anti mise en veille 48h)
tests/
  test_*.py                — un fichier par service, mocks httpx.MockTransport
  benchmark_sectoriel.py   — rapport CSV : justesse de la détection × scoring par CV
  fixtures/
    sample_cvs/            — 25 CVs PDF (corpus benchmark, ignorés par git,
                             régénérés par ensure_corpus.py / make fixtures)
    corpus_labels.json     — vérité terrain : secteurs/profils attendus, offre
                             adaptée, codes ROME par métier
    generate_fr_cvs.py     — 10 CVs synthétiques FR (données fictives)
    generate_ai_engineer_cv.py — CV AI Engineer synthétique + offre IA générative
                             (synth_ai_engineer_genai.pdf, ai_engineer_genai_offer.txt,
                             committés) : cas d'acceptation du vérificateur
    benchmark_sectoriel.csv
benchmarks/
  measure_scoring.py       — mesures du scoring (lot 2) + jeu FR (--fr-set,
                             --compare, --cost, --kw-explore ; --src-root)
  fetch_offres_fr.py       — offres France Travail → benchmarks/private/ (non suivi)
  recette_feedback.py      — recette réelle du feedback vérifié (lot 4c, appels facturés,
                             hors make test ; --dry-run sans appel)
  measure_query_expansion.py — lot 5 étape 1 : prototype d'élargissement, apport par intitulé
  calibrate_title_threshold.py — seuil intitulé → profil (tests/fixtures/title_calibration.json)
  recette_query_expansion.py — lot 5 étape 2 : adaptatif vs toujours, quota Adzuna dédié (--quota-file)
  space_check.py           — vérification de l'accueil du Space déployé (Playwright, aucun clic : requêtes tierces
                             hors HF_SPACE_STATUS_URL, polices, emoji, consentement, encart, défilement) → space_*
  ui_screenshots.py        — captures Playwright de l'UI (ordinateur, mobile, clair = sombre, CV sans intitulé) →
                             benchmarks/private/ui/ ; offres rejouées depuis offers_replay.json
```

## Règles d'interface

À appliquer à toute modification d'UI (`app.py`, `src/ui/`).

- **Le parcours analyse → offres est toujours guidé** (revue de design du 2026-12-11). Onglets « Analyse du CV » → « Offres d'emploi », reliés par une flèche au trait (CSS, `#tab-offers-button::before`). Avant analyse, l'onglet des offres garde son style ; dès que la vue d'ensemble existe (`body:has(.overview)` : Gradio garde le contenu des onglets inactifs dans la page), il passe en cyan avec une lueur et une pastille « Suivant » qui pulse une fois (`neon-pop`, arrêtée en mouvement réduit), masquée quand l'onglet est ouvert. En fin d'analyse, après le parcours : bloc « Étape suivante » (`#next-step`, panneau principal), « 03 · Trouver vos offres », une phrase avec le métier et la ville (`_next_step_html`, recalculée à la correction du métier) et le bouton principal « Trouver mes offres → » : il ouvre l'onglet (`gr.Tabs(selected="offers")`) puis remonte la vue en haut des onglets (`SCROLL_TO_TABS_JS`, `.then(fn=None, js=…)`), **sans jamais lancer de recherche** (chaque recherche compte dans le quota Adzuna : elle reste au bouton « Rechercher des offres »). Intitulés et ville sont déjà remplis au dépôt. Sans CV analysé, l'onglet des offres dit « Déposez d'abord votre CV dans l'onglet « Analyse du CV » pour lancer une recherche. », bouton désactivé. Mobile : onglets sur une ligne avec la pastille (largeur naturelle), bloc et bouton en pleine largeur. Tests : `tests/test_journey.py` ; captures : contrôles du parcours dans `ui_screenshots.py`.
- **Une seule action principale par étape** (bouton plein `primary-cta` : « Trouver mes offres → » en fin d'étape 02, « Rechercher des offres » à l'étape 03) ; ce qui ne sert pas à l'étape en cours est masqué (divulgation progressive : correction du secteur après l'analyse, filtres avec les résultats, bouton de suggestion seulement s'il peut ajouter un intitulé).
- **Textes visibles courts** : 1 phrase pour une accroche, 2 lignes au plus pour une aide ; le détail va dans un accordéon.
- **Pas de jargon technique** dans les textes destinés à l'utilisateur (ni « API », « quota », « parseur », « sémantique »…).
- **Hiérarchie** : titre, sous-titre, contenu ; l'important en évidence (nombres, statuts), le secondaire en petit et en gris (`--app-text-secondary`).
- **Système de titres** (CSS « Système de titres » dans `src/ui/neon_theme.css`), sans exception. Le texte s'écrit toujours en casse de phrase : les capitales viennent du CSS.
  - **Niveau 1** : l'accroche de l'en-tête (`.neon-hero h1`, Orbitron 700, 44 px, 28 px sur mobile), une seule fois. Le nom de l'application est le logo (`.neon-logo`), pas un titre.
  - **Étiquette d'étape** : `step_label(n, texte)` → « 01 · Déposer », « 02 · Résultat » (onglet 1), « 03 · Trouver vos offres » (`STEP_FIND_OFFERS`, en tête de l'onglet 2 et dans le bloc « Étape suivante » qui y mène), « 04 · Offres » (onglet 2) : numérotation continue d'un onglet à l'autre ; Orbitron 13 px, capitales, cyan. Une par étape.
  - **Niveau 2** : titre de section (« Vos données », « Actions prioritaires », « Parcours », « Compétences repérées », « Critères du métier ») : `##` en Markdown ou `<h2 class="section-title">` en HTML, Orbitron 700 14 px, capitales, espacement 0,16 em, **sans emoji**. Jamais `###` ni `#` ailleurs (la CSS ramène h3 au niveau 2 par sécurité ; seul le feedback Claude garde ses `###` : « 1. Points forts », « 2. Points à améliorer », « 3. Conseil prioritaire » (`claude_feedback.SECTION_TITLES`), Orbitron 12 px cyan, la section 2 en orange, et son sous-titre `####` « À acquérir (hors CV) » dans la même famille, 11 px).
  - **Niveau 3** : étiquette dans une carte (« Métier détecté », « Obligatoires », libellés des cartes de chiffres, catégories de compétences) : `.section-label` (ou `.metric-label`, `.criteria-section-title`), Inter 12 px, capitales, espacement 0,14 em, `#8FB3C2`, sans emoji.
- **Aucun emoji dans l'interface** (revue de design du 2026-12-11) : ni onglet, ni bouton, ni message, ni titre, ni feedback. Là où un pictogramme aide à comprendre (lieu, salaire, verrou ; le fichier garde le pictogramme SVG de la zone de dépôt de Gradio), une icône SVG au trait de `src/ui/icons.py` (`icon("pin" | "salary" | "lock", tone="cyan" | "inherit")`, 14 px, `stroke="currentColor"`, `aria-hidden`) ; ailleurs, rien. Restent les marques typographiques ✓, ✕ et ! (critères, états) et les flèches (→, ↗). Le texte de Claude passe par `strip_emoji` (`render_markdown`). Contrôles : `tests/test_no_emoji.py` (code de l'interface, configuration de la page Gradio, fragments HTML des handlers), `tests/test_claude_feedback.py` (feedback) et `ui_screenshots.py` (page à chaque capture).
- **Un seul score principal par écran** : le « score pour ce métier » (`cv_overview.job_score`, total des critères), dans l'anneau (`score_ring_html`, orange sous 50) ; la qualité de rédaction (`ProfileStrength`) n'apparaît qu'en secondaire. Une seule mesure des mots-clés, en clair : « 2 mots-clés du métier sur 14 ». Durées accordées (« 1 an », « 8 ans »), jamais « an(s) » ni « (s) » ; sous 12 mois, en mois (« 5 mois », `durations.duration_label`). Une durée écrite dans l'intitulé (« Bootcamp … (5 mois) ») l'emporte sur une plage d'années seules (« 2025 – 2026 » = 12 mois), jamais sur une plage au mois près (`cv_transformer._build_entry`).
- **Offres** : badge seul (« Correspondance forte / partielle / faible ») et rang #N ; le score brut n'est que dans l'infobulle du badge. Salaire : « 35 000 – 45 000 €/an », « dès 15 000 €/an », « jusqu'à 40 000 €/an », jamais « ? » ; contrats Adzuna traduits (permanent → CDI, contract → CDD / mission, full_time → temps plein, part_time → temps partiel ; `job_card.py`).
- **États désactivés visibles et expliqués en une phrase** (dépôt verrouillé → « Cochez la case… » ; recherche sans intitulé → « Ajoutez au moins un intitulé… »).
- **Couleurs** : uniquement les jetons du thème « Grille néon » (ci-dessous) : cyan = accent, état atteint, correspondance forte ; orange = alerte, critère manquant, correspondance partielle. Plus de vert, de rouge ni d'indigo, ni de couleur de marque d'un fournisseur (`source_color` n'est plus affichée). Contraste ≥ 4,5:1 pour chaque couple, petits libellés compris : tout nouveau couple texte / fond s'ajoute à `CONTRAST_PAIRS` (`neon_theme.py`, vérifié par `tests/test_neon_theme.py`). Lisible sur mobile (390 px), une seule colonne.
- **Vérification visuelle obligatoire** avant de rendre compte d'un changement d'UI : `.venv/bin/python benchmarks/ui_screenshots.py` (Playwright, Chromium headless, `make install-dev` puis `python -m playwright install chromium`), regarder chaque capture de `benchmarks/private/ui/` (non suivi) et la confronter à ces règles et à la maquette. Captures `desktop_` (1280 px) et `mobile_` (390 px) de chaque étape : `01_accueil`, `01b_offres_sans_cv`, `02_case_cochee`, `03_analyse_en_cours`, `04_cv_analyse` (onglet des offres allumé), `04b_etape_suivante`, `05_recherche` (juste après « Trouver mes offres »), `06_resultats` (+ `_page`), `07_feedback_en_cours`, `08_feedback` (+ `_carte`) ; grands écrans `ecran_1920_` (1920 × 1080) et `ecran_2560_` (2560 × 1440) : `01_accueil`, `04_cv_analyse`, `04b_etape_suivante`, `05_recherche`, `06_resultats`, `08_feedback` ; `theme_clair_accueil` / `theme_sombre_accueil` ; `sans_intitule_*`. Par défaut, **rejeu seul** de `offers_replay.json` : aucun appel aux sources (une requête absente renvoie une liste vide et est signalée), aucun appel à Claude (critères IA coupés, feedback rejoué) ; `--record` complète le rejeu (appels Adzuna comptés par `call_quota`), `--live` sans rejeu. Le script échoue (code 1) si le navigateur contacte un domaine tiers, si la page servie contient une balise tierce, si clair et sombre diffèrent, si une animation tourne en `prefers-reduced-motion`, si une capture contient un emoji (texte ou attribut), si une page défile horizontalement (chaque capture, et l'accueil de 390 à 2560 px), ou si le parcours n'est pas guidé (onglet des offres allumé avant l'analyse ou éteint après, recherche lancée par « Trouver mes offres », vue pas ramenée en haut des onglets).

### Thème « Grille néon »

Maquette : `docs/design/reference_grille_neon.html` (sa balise Google Fonts ne sert qu'à l'ouvrir seule : l'application n'en a pas). Code : `src/ui/neon_theme.py` (jetons, thème, fragments HTML) et `src/ui/neon_theme.css`.

- **Jetons** : fond `#05070D` ; texte `#D8F6FF` ; titres `#F2FDFF` ; secondaires `#8FB3C2` (petits libellés), `#A8CBD8` (sous-titre), `#B9D8E3` (panneau secondaire) ; accent cyan `#3DF2FF` (lueur `rgba(61,242,255,…)`) ; alerte orange `#FF9F43`, texte `#FFB877`. Panneaux : fond `rgba(5,12,22,0.88)`, bordure `rgba(61,242,255,0.55)` (blocs principaux : `.neon-panel.panel-main`, carte du score, barre de synthèse) ou `0.25` (secondaires : `.neon-panel`, cartes `.block.neon-card`, cartes d'offres), rayon 6 px, lueur `0 0 22px rgba(61,242,255,0.18)` + `inset`. Bouton principal fond `#3DF2FF`, texte `#05070D` ; boutons secondaires en contour cyan.
- **Typographie** : Orbitron (500/700/900) pour les titres, étiquettes et chiffres clés, en capitales avec espacement ; Inter (400/500/600) pour le texte courant.
- **Une seule apparence** : `build_theme()` donne à chaque variable `_dark` la valeur claire ; aucune règle `.dark` dans le CSS. Ne jamais réintroduire de couleur qui dépend du mode.
- **Polices auto-hébergées (RGPD)** : **intégrées en base64** dans `assets/fonts/fonts.css` (généré par `scripts/embed_fonts.py`, `make fonts` / `make fonts-check` ; `@font-face` avec `url(data:font/woff2;base64,…)`, `font-display: swap`), servi par `self_hosted.SelfHostedAssets` sous `/neon-assets/fonts/fonts.css?v=<empreinte>` (cache d'un an) et lié par `neon_theme.head_html()` ; liste, graisses et SHA-256 dans `src/ui/fonts.py` (`FONT_FILES`). Graisses : celles que charge le parcours complet (relevé `document.fonts` de `ui_screenshots.py`, qui échoue si Orbitron ou Inter manque sur une capture) ; sous-ensemble latin seul. Les `.woff2` d'origine (Fontsource 5.3.1, provenance et empreintes dans `assets/fonts/README.md`) restent hors de git, dans `assets/fonts/src/` (ignoré) ; licences OFL suivies. Jamais `gr.themes.GoogleFont` ni `@import` (le thème `Base` charge par défaut Source Sans Pro et IBM Plex Mono depuis Google : `font` et `font_mono` sont redéfinis). Gradio 4.44 contacte aussi des tiers de lui-même : préconnexion `fonts.googleapis.com` / `fonts.gstatic.com` et script iframe-resizer sur cdnjs (retirés ou servis en local par le middleware, passé par `demo.launch(app_kwargs=self_hosted_app_kwargs())`), et, sur un Space ouvert directement (`*.hf.space`), un mini-en-tête Hugging Face qui charge Google Fonts et appelle huggingface.co (coupé par `demo.space_id = None`). **Seule requête tierce acceptée** (2026-12-11) : sur une page servie depuis `*.hf.space`, le client JS de Gradio 4.44 demande l'état du Space à `https://huggingface.co/api/spaces/by-subdomain/voroman-ats-cv-scorer` (`self_hosted.HF_SPACE_STATUS_URL`). Destinataire : l'hébergeur déjà nommé, qui voit déjà l'IP en servant la page ; annoncée dans le détail de l'encart (`privacy_notice.HOST_STATUS_SENTENCE`) et le README. Les contrôles (`ui_screenshots.py`, `benchmarks/space_check.py`) n'autorisent que cette URL exacte, et seulement quand la page vient du Space (`self_hosted.is_allowed_third_party`) : toute autre requête tierce les fait échouer. `tests/test_self_hosted.py` vérifie que le bundle de Gradio fait encore cet appel (à revoir à toute montée de version). Toute montée de version de Gradio : relancer `tests/test_self_hosted.py` et le contrôle réseau des captures. **Plus de Git LFS, aucun binaire suivi** (2026-12-11) : le compte Hugging Face gratuit a dépassé son quota de stockage public et refuse tout objet LFS (« You have exceeded your public storage space »), et le Space refuse les binaires poussés directement (précédent `.npy`). Seules exceptions : les PDF de test déclarés dans `.gitignore`, et les images du README (`docs/images/`, 2026-12-12, liste `README_IMAGES` de `tests/test_fonts.py` : capture PNG et schéma SVG), **suivies sur GitHub seulement, jamais poussées sur le Space** : le déploiement `hf-deploy` ne reprend pas `docs/images/` (`git checkout main -- <fichiers>` sans ce dossier), le README les lie par leur URL `raw.githubusercontent.com`, et `git diff --stat main hf/main` les montre toujours. Le schéma n'est plus un bloc Mermaid dans le README : huggingface.co l'affiche en code brut (vérifié le 2026-12-12) ; modifier `docs/architecture.mmd` puis `make diagram`. `tests/test_fonts.py` le vérifie (aucun autre binaire ni pointeur LFS suivi, `fonts.css` identique aux fichiers d'origine). Ne jamais réintroduire de `.woff2`, d'autre image ou de `.gitattributes` LFS dans le dépôt.
- **Largeurs** : sous 1024 px, mise en page inchangée (mobile, tablette) ; de 1024 à 1440 px, marges de 48 à 120 px ; au-delà, contenu de 1200 px centré. Une seule formule `min()` / `max()` sur `.gradio-container` (pas de `@media` possible sur ce sélecteur). Blocs de texte limités à `38em` (≈ 75 caractères : `.prose p`, `.prose li`, explications). À partir de 1024 px, sol quadrillé et horizon en pleine largeur de la fenêtre (`100vw`, fondus sur les côtés et vers le bas), texte et panneaux dans la colonne : `.gradio-container` en `overflow: visible` (Gradio la coupe), coupe horizontale sur `gradio-app` (`overflow-x: clip`), donc jamais de barre de défilement horizontale.
- **Composants Gradio retouchés** : accordéons (le « ▼ » pivoté en « ◄ » est remplacé par un chevron en CSS, à droite fermé, en bas ouvert ; règles sans `.gradio-container` pour passer devant celles des accordéons) ; listes `.prose` en retrait suspendu (`list-style-position: outside`, Gradio les met en `inside`) ; pied de page « Construit avec Gradio » en gris secondaire 12 px ; texte d'aide des menus déroulants (`neon_theme.PLACEHOLDERS`, posé par `PLACEHOLDER_JS` dans `head_html()` : le `Dropdown` de Gradio 4.44 n'a pas de `placeholder`).
- **Animations** (CSS seul, `transform` / `opacity` uniquement, rendues par le compositeur, fluides sur mobile ; testé) : sol quadrillé en perspective sous l'en-tête et ligne d'horizon (limités à l'en-tête), traînées de lumière sur les bords de la zone de dépôt (ouverte seulement), anneau en pointillés autour du score, pulsation orange de la carte « Mots-clés du métier » quand le critère manque (`keyword_alert`) — seule la lueur pulse, jamais l'opacité du texte (contraste).
- **`prefers-reduced-motion: reduce`** : toutes les animations et transitions s'arrêtent (`animation: none !important`), les connecteurs du schéma s'affichent tracés. Toute nouvelle animation doit s'arrêter par cette règle.
- **CSS et Gradio 4.44** : chaque règle du CSS personnalisé est recopiée avec le préfixe `gradio-app .gradio-container.gradio-container-4-44-0 .contain` ; **dans un `@media`, seule la copie préfixée est gardée** : n'y viser que des éléments de la page (jamais `.gradio-container`, `body`, `html`). `@supports`, `@container` et `@layer` sont ignorés. Les `elem_classes` sont posées sur le bloc **et** sur son `.prose` interne : viser `.block.ma-classe`.

## Conventions

- `make lint` / `make format` couvrent `src/` et `tests/` uniquement — **pas `app.py`** (code legacy non formaté par ruff). `src/ui/` est couvert.
- **Bridge JS pipeline diagram** : injecter du JS persistant via `gr.Blocks(head=f"<script>{JS}</script>")`, **jamais** `gr.Blocks(js=...)` — le paramètre `js=` en Gradio 4.44 passe le code via `new Function()` et brise silencieusement les event handlers (aucun upload ne fonctionne).
- **Recette RGPD 2026-12-08 (logs, localisation)** : `httpx`, `httpx2`, `httpcore`, `httpcore2`, `urllib3` au niveau WARNING (`logging_setup`, appelé par `app.py` avant tout import et par `server.py`) — à INFO, httpx écrit l'URL complète (intitulé, ville, `app_key`). Les fournisseurs ne reçoivent qu'une `SearchLocation` (`job_providers/base.py`) construite depuis `geo.ValidatedLocation` ou une région de `REGION_CODES` ; une chaîne libre y est revalidée (`SearchLocation.coerce`), sinon France entière. `job_matcher._search_location` revalide la localisation du CV au moment de l'envoi. Nom d'en-tête jamais pris pour une ville. Requêtes depuis `target_title` (en-tête, sinon poste occupé aujourd'hui), jamais un ancien poste ni `cv.sector`. Tests : noms fictifs (« Lucien MARVALDI »), jamais le nom réel. Handlers `on_cv_upload`, `on_search`, `_analyze_one` décorés `@safe_handler` : jamais `str(exc)` ni traceback (un `ValidationError` pydantic cite ses entrées). `GRADIO_ANALYTICS_ENABLED=False` (variable du Space) coupe la vérification de version, les messages et la télémétrie de Gradio 4.44 (`blocks.py:1025`, `strings.py`) : toute valeur autre que `"True"` les désactive.
- **RGPD (audit 2026-12-08)** : dépôt, recherche et feedback refusés sans la case de consentement (UI **et** handlers). **Libellé de la case** (`privacy_notice.CONSENT_LABEL`, 2026-12-11) : « J'accepte que mon CV soit analysé et utilisé pour chercher des offres d'emploi, selon les conditions ci-contre. » : elle ne nomme pas Anthropic, car l'envoi à Claude n'est pas systématique (intitulé seul si le métier n'est pas reconnu, texte pseudonymisé seulement sur demande de conseil). **Information au moment de l'action** : `ADVICE_NOTICE_MD` (« Le conseil est rédigé par Claude, l'IA d'Anthropic : le texte de votre CV lui est transmis sans vos coordonnées et traité aux États-Unis. »), une seule fois par liste d'offres, au-dessus des cartes (`#advice-notice`, visible avec les résultats, avant le premier « Analyser cette offre » sur mobile ; vérifié par `ui_screenshots.py`). Le résumé « Vos données » nomme les deux transferts vers les États-Unis (hébergeur Hugging Face, Claude) ; le détail donne destinataires, transferts et garanties. Ne jamais revenir à une case qui annonce un envoi systématique à Anthropic. Le PDF est supprimé dans un `finally` après l'extraction ; `delete_cache=(3600, 3600)` en filet. Logs : jamais de `job_title`, de requête, ni de `str(exc)` d'une erreur httpx (URL avec clés API) → `describe_http_error`. Toute évolution d'un flux de données se reporte dans `src/ui/privacy_notice.py` et la section « Confidentialité » du README. **Jooble (siège en Ukraine) est désactivée par défaut** (`default_active_providers`, `JOOBLE_ENABLED_BY_DEFAULT=false`) : l'encart l'annonce, ne pas la réactiver par défaut sans le modifier. Tests : données fictives uniquement (`example.com`).
- **Ce qui part vers Claude** : `iter_feedback` envoie `pseudonymize_lines(get_section_lines(cv), cv)` — en-tête et contact retirés sauf la ligne de l'intitulé (segments sans ville ni nom), `pii.scrub` sur le reste. **Le vérificateur travaille sur ces mêmes lignes** (identifiants conservés) : ne jamais construire `CVEvidence` sur les lignes brutes dans le flux du feedback. `job_title` est nettoyé à sa création (`clean_job_title` dans `parse_normalized`) ; la cascade de localisation lit le titre brut. Vision reste désactivée (`VISION_LLM_ENABLED`, page 1 envoyée sans masquage ; avertissement au démarrage d'`app.py` si activée). Contrôle : `recette_feedback.py --dump-requests` écrit le contenu exact des requêtes.
- **ESCO, seule source des lexiques** (2026-12-12) : ses conditions (FAQ d'ESCO, décision 2011/833/UE) exigent la mention « This service uses the ESCO classification of the European Commission. » : pied de page de l'application (`privacy_notice.ESCO_ATTRIBUTION_EN` + traduction, `#esco-notice`), vérifiée par `tests/test_privacy_notice.py` et `benchmarks/space_check.py`, et dans le README. Ne jamais ajouter une source de lexique sans licence vérifiée (un jeu de données Hugging Face sans licence, seconde source, a été retiré le 2026-12-12). `datasets==5.0.0` et `pyarrow==24.0.0` restent épinglés dans `requirements.txt` bien que l'application ne les utilise pas : le SDK Gradio du Space installe `datasets` de lui-même, et sans épinglage pip prend un `pyarrow` qui exige NumPy 2 (RUNTIME_ERROR du 2026-12-12 après leur retrait, comme le 2026-12-07). Ne jamais les retirer.
- Secrets : `.env` (jamais commité), `.env.example` reste vide. **Ne jamais afficher la valeur d'un secret** (`cut -d'=' -f1` pour vérifier la présence, jamais `cat`/`grep` sur les valeurs).
- pydantic-settings mappe `nom_du_champ` ↔ `NOM_DU_CHAMP` (insensible à la casse, sans préfixe).
- Réponses Claude forcées en français via `_SYSTEM_PROMPT` (`claude_feedback.py`).
- `init_lexicons()` doit être appelé avant tout import de service. Elle est idempotente.
- `NLPPipeline.parse_normalized(cv)` retourne un **nouveau** `NormalizedCV` via `model_copy(update={...})` — l'objet `cv` original n'est pas muté. Toujours utiliser le retour.
- `scorer.score()` doit recevoir le `parsed_cv` (retour de `parse_normalized`), pas le `normalized_cv` brut — `skills_flat` est vide sur le transformer brut.

## Pipeline complet

```
PDF
 → CVTransformer (pdfplumber → OCR → Vision LLM)
 → NormalizedCV (raw_text, header, experience, education, projects, skills,
                 section_lines : chaque ligne étiquetée section + bloc)
 → NLPPipeline.parse_normalized()
 → NormalizedCV enrichi (job_title, location, postal_code, skills_flat, sector)
 → SectorDetector.detect()                  → SectorDetectionResult
 → CVQualityScorer.score(cv, sector_result) → CVQualityReport
   (ATSReadability + ProfileStrength + list[CriterionResult] + Recommendations)
 → [UI Onglet 1 : qualité affichée immédiatement]
 → JobSearchOrchestrator.search()           → list[JobListing] (3 sources)
 → SemanticScorer.score_many()              → list[RankedJobMatch]
 → [UI Onglet 2 : offres classées]
 → ClaudeFeedback.generate_feedback(        → str markdown
     cv, job_desc, scoring_result,
     sector_result=..., criteria_results=...)
   [à la demande, par offre]
```

## Détection sectorielle

`score = 0.40 × title_sim + 0.35 × skills_kw + 0.25 × exp_kw`

- `title_sim` : fenêtres n-gram 2–4 mots sur `job_title` bruité → cosine sim max contre matrix d'aliases MiniLM (batch encodé à l'init, lazy).
- `skills_kw` : proportion `detection_keywords` trouvés dans `skills_flat + sections["skills"]`.
- `exp_kw` : proportion trouvés dans bullets experience + `sections["experience"]`.
- Seuil : 0.30. En dessous → `GENERIC_PROFILE` (`non_detecte`).
- `detection_keywords` en FR **et** EN pour tous les profils `informatique_digital` (CVs anglophones).
- Correction manuelle : dropdown UI → `SectorDetector.make_forced_result(profile_id)`.

## Score de compatibilité CV / offre (lot 3)

- `overall_score = (35 × sémantique + 40 × mots-clés) / 75` (0-100). La structure n'en fait plus partie : `breakdown.structure_completeness` reste calculé (API, rapport qualité) mais ne pèse pas.
- Sémantique : offre encodée par morceaux de 254 tokens (moyenne), CV sur sa **première fenêtre** (`_CV_MAX_CHUNKS = 1`). Mesuré : moyenner les morceaux du CV, ou prendre leur max, dégrade la validation.
- Repères calibrés dans `semantic_scorer.py` : `MATCH_SCORE_MIN = 28.5` (filtre `job_matcher._MIN_SCORE_THRESHOLD`, orange) et `MATCH_SCORE_GOOD = 33.5` — source unique. Cartes d'offres : badge « Correspondance forte » (≥ 33,5) / « Correspondance partielle » (≥ 28,5) ; score brut seulement dans l'infobulle du badge (`src/ui/match_badge.py`), badge gris « Correspondance faible » pour les offres de repli. Badge forte en cyan, partielle en orange. **Échelle distincte du score du CV** (75/50, `cv_overview.score_level`) : ne pas réutiliser ses seuils pour les offres.
- Mots génériques d'annonce (`_JOB_AD_STOP_WORDS`, exclus des mots-clés de l'offre, donc du score **et** du feedback) : en 4c, ajout de compétences, projets, outils, jour, travailler, capacité, quotidien(ne). **Pas « environnement »** (fait baisser l'AUC de calibration). AUC overall 0,956 / 0,916 → 0,961 / 0,920 (calibration / réservoir), seuils inchangés.
- Toute modification du score se mesure avant/après avec `benchmarks/measure_scoring.py --fr-set <label>` (+ `--src-root` d'un worktree pour l'avant, `--compare`, `--cost`). Données dans `benchmarks/private/` (jamais committées), vérité terrain par code ROME dans `tests/fixtures/corpus_labels.json`. Seuils à recalibrer si la formule change.

## Intitulés recherchés (lot 5)

Conception, mesures et recette : [`docs/lot5_elargissement_requetes.md`](docs/lot5_elargissement_requetes.md).

- **Plan** (`title_expansion.build_title_plan`) : `target_title` découpé (`,` `/` `-` `&` `ou`, 2 au plus, la 2ᵉ partie gardée seulement si l'un de ses mots est dans le vocabulaire des alias ou `JOB_TITLE_RE`) + équivalents du profil le plus proche **de l'intitulé** (`SectorDetector.nearest_profile_by_title` sur `matching_form` : non tronqué, ancienneté retirée), si similarité ≥ `TITLE_MATCH_MIN = 0.72` (calibré : 0,60 donnait 10 fausses suggestions sur 65). Alias français d'abord, anglais seulement pour « Informatique & Digital », sigles ≤ 2 lettres et alias qui incluent les mots d'un intitulé retenu écartés. 4 intitulés au plus. « ingénieur IA » en tête des alias de `ml_engineer` (ordre du registre = priorité de recherche).
- **Adaptatif** (`QUERY_EXPANSION_MODE`, défaut `adaptive`) : intitulés principaux vers toutes les sources, offres scorées ; équivalents vers **toutes** les sources qui ont répondu si moins de `EXPANSION_MIN_STRONG_MATCHES` (10) correspondances fortes (≥ `MATCH_SCORE_GOOD`), sinon vers la source qui a renvoyé < `RESULTS_PER_QUERY` (`expansion_reason` : `few_strong` / `short_source`). Chaque offre scorée une fois (deux lots). Source en erreur ou hors quota : jamais élargie. `always` : comparaison. Jooble : premier intitulé seulement.
- **Intitulé anglais garanti** pour « Informatique & Digital » : `english_anchor(profile)` (titre du profil s'il est anglais, sinon premier alias anglais) occupe une place, la dernière, sauf si un intitulé principal est déjà cet intitulé. Les autres places restent au français.
- **UI** : `gr.Dropdown(multiselect, allow_custom_value, max_choices=4)` rempli au dépôt, puis laissé à l'utilisateur ; bouton « Proposer des intitulés équivalents » (CV sans intitulé). Une étiquette suggérée reste un équivalent (adaptatif), toute autre est principale (`plan_from_selection`). Après la recherche : apport de chaque intitulé.
- **Quota Adzuna** (`call_quota.adzuna_quota()`) : compté avant la requête, jamais rendu (un 503 peut compter chez Adzuna). Plafond atteint → `QuotaExhausted`, source ignorée sans erreur, avis dans l'UI, carte « Quota du jour atteint ». `check_availability` d'Adzuna **n'appelle plus l'API** (elle était appelée à chaque chargement de page via `demo.load`). Les benchmarks qui appellent Adzuna ne passent pas par ce compteur : compter leurs appels (`recette_query_expansion.py --quota-file`).
- **Fournisseurs** : `fetch()` lève `ProviderError` (déjà journalisée, code HTTP seul) ; `search()` garde son contrat (liste vide).

## Feedback Claude sectoriel

Depuis 4c : sortie structurée (`messages.parse(output_format=FeedbackReport)`, `claude-sonnet-4-6`, sans appel d'outil forcé ni cache), vérifiée puis rendue en markdown (détail dans la section lot 4). `iter_feedback()` produit les étapes `drafting` / `verifying` / `regenerating` / `done` (messages d'attente de l'UI) ; `generate_result()` → `FeedbackResult` (rapport vérifié, markdown, compteurs) ; `generate_feedback()` → `str` (rétrocompatible). Paramètre `company` : exclu des mots-clés, comme dans le score.

`ClaudeFeedback.generate_feedback()` accepte `sector_result` et `criteria_results` (optionnels, rétrocompatible) :

- Quand fournis : prompt inclut le score CV/offre détaillé (sémantique, mots-clés, mots-clés absents, repères de lecture de l'échelle — `_build_score_block`, aussi dans le prompt générique) + intitulé du CV (`parsed_cv.job_title`) + métier de référence (`sector_result.job_title`, nom du profil — présenté comme catégorie interne, jamais comme intitulé du CV) + critères obligatoires KO (label + evidence) + critères recommandés KO. **Pas de confiance de détection** (indépendante de l'offre, Claude la lisait comme une note ATS). Instructions Claude : 3 parties (POINTS FORTS / POINTS À AMÉLIORER / CONSEIL PRIORITAIRE), max 250 mots.
- Sans `sector_result` : même schéma, même vérification, prompt sans bloc secteur (branche générique fusionnée en 4c).
- `app.py` transmet `sector_result_state` + `quality_report_state.criteria_results` au handler "Analyser cette offre".

## Vérification des reformulations (lot 4)

**Conception complète, état, mesures et plan de 4c : [`docs/lot4_verification_feedback.md`](docs/lot4_verification_feedback.md)** (à lire avant de reprendre 4c). Cas de recette 4c : `tests/fixtures/feedback_live_ai_engineer_genai.md` (feedback réel du flux actuel sur la fixture synthétique).

Le LLM ne juge plus lui-même si une suggestion est fidèle au CV : un vérificateur déterministe le fait. Livré : 4a (`section_lines`) et 4b (`rewrite_verifier`), déployés. **4c et 4c-bis déployés le 2026-12-08** (recette 3 validée). Recette 1 KO sur les critères 2, 3 et 4 ; après les ajustements 1 à 8, **recette 2 OK sur les 4 critères** (0 % de reformulations retirées, 100 % de feedbacks avec une suggestion vérifiée, 0,038 $ en moyenne, régénération dans 29 % des cas, 21 s de latence moyenne). Relecture : refusé en l'état (contenus trompeurs à côté du repère « Vérifié ») → **lot 4c-bis** (faits rédigés par le système, `KEYWORD_DROPPED`, doublons, ordre de coupe, glyphes PDF), recette 3 OK sur les 4 critères (0 %, 100 %, 0,043 $, régénération 43 %). Reste : 2 feedbacks sur 14 sans point fort, « Avant » encore fragmentaire. Chiffres et défauts restants : sections 13 et 14 du document de conception.

- **Flux 4c** (`claude_feedback.py`) : CV en lignes numérotées `L07 [projet #1] …` (6 000 caractères), tableau des mots-clés de l'offre avec leur statut (`KeywordEvidence`), compétences par origine → `FeedbackReport` → vérification de chaque élément → **une** régénération (second tour : JSON précédent + violations), comptée dans `budget_guard`, si une **suggestion** garde une violation autre que l'auto-certification (un point fort en violation est retiré sans régénération) → suppression de ce qui échoue encore → rendu (mêmes titres, origine des points forts, Avant / Après dans la langue du CV, « À acquérir (hors CV) » (`####`), repère « ✓ Vérifié automatiquement » posé par le seul vérificateur, pied de page des suggestions retirées, 250 mots écrits par Claude sans compter « Avant », coupe dans l'ordre structure → hors CV → reformulations). Cache de prompt sur le premier message (`cache_control`), relu par la régénération ; rentable au-delà de r ≈ 28 %. JSON invalide deux fois → `ClaudeServiceError`, jamais de texte libre. Erreur API sur la régénération → quota rendu, premier rapport gardé. Log : `claude_feedback | verify first= final= dropped= regen= …`, codes et compteurs seulement. API : `ScoringResult.feedback` reste un `str`, `feedback_report` (`VerifiedFeedbackReport`) ajouté.
- **Faits du système (4c-bis)** : Claude donne `mots_cles` (points à améliorer, conseil) ; le code écrit où chacun figure dans le CV (`keyword_facts`, depuis `KeywordEvidence`). Le constat porte sur le **mot**, pas sur la capacité : « le mot « LLM » apparaît en projet », « le mot « RAG » n'apparaît qu'en liste de compétences », « le mot « X » est absent du CV », « l'expression « … » » pour plusieurs mots. Les variantes de même racine (clés de `term()`) forment un seul constat : « les mots « indienne » et « indiens » sont absents du CV ». Un élément `hors_cv` s'affiche « faits → action » : le constat de Claude n'est jamais affiché. `strip_presence_claims` retire toute phrase de Claude qui affirme la présence ou l'absence d'un mot-clé. Doublon conseil / section 2 retiré. Coupe par longueur : conseil > 1er point fort > hors CV > reformulations > autres points forts > structure, annoncée « N éléments non affichés (limite de longueur) ».
- **Lignes « prévues »** (`CVLine.status`, déduit du texte par `is_planned`) : tournures complètes de non-réalisation (« non codé(e) », « pas encore », « prévu(e) », « à venir », « in progress »…), jamais « non » / « pas » seuls (« non-régression » reste réalisé). Leurs termes ne comptent jamais comme pratique (origine `planned`) : code `PLANNED_AS_DONE`.

- **`NormalizedCV.section_lines`** : chaque ligne de contenu, avec sa section et son bloc (poste, projet, diplôme). C'est le découpage ligne à ligne du transformer, qui était jeté auparavant. Il couvre 72 à 95 % des mots hors en-tête (médiane 88 %). `sections` reste reconstruit à partir des champs structurés et ne sert pas de preuve. Pour Vision, les lignes sont construites à partir du JSON (`section_lines_from_structured`), et `raw_text` n'est pas modifié.
- **Origines** : `practice` (experience, projects), `training` (education, certifications), `listed` (skills, languages), `profile` (header, summary), `other` (unknown, intérêts…, jamais compté comme pratique).
- **Règles de `verify_rewrite`** :
  - `JD_KEYWORD_ABSENT` : mot-clé de l'offre absent du CV ;
  - `NEW_TERM` : mot porteur de sens absent du CV ;
  - `NEW_NUMBER` : nombre ou date absent **du bloc** ancré ;
  - `TRAINING_AS_PRACTICE` : terme vu seulement en formation, en liste ou en profil, ajouté à une ligne d'expérience ou de projet (ou terme de formation ou de liste ajouté au profil) ;
  - `CROSS_ENTRY` : terme venant d'un autre poste ou projet ;
  - `ANCHOR_MISMATCH` : lignes citées introuvables, ou « avant » différent de ces lignes ;
  - `PLANNED_AS_DONE` : terme vu seulement sur une ligne « prévue », présenté comme réalisé ;
  - `KEYWORD_DROPPED` (4c-bis) : mot-clé de l'offre présent dans « avant », retiré de « après » ;
  - `SELF_CERTIFICATION` : la suggestion se dit fidèle ou sans invention (y compris « sans rien inventer »). Retirée sans régénération ; les textes sont vérifiés une fois l'auto-certification retirée.
  
  La section cible est déduite des identifiants de ligne, jamais déclarée par le LLM.
- **Correspondance des termes** : comparaison sans accents ni majuscules, pluriel simple, racines Snowball FR/EN (`snowballstemmer==3.2.1`) **d'au moins 6 lettres**. Des racines plus courtes confondent data/date, rag/ragas et générative/génération (« IA générative » passait pour pratiquée). Contrepartie : évaluation/évaluer ne correspondent plus, ce qui donne un faux blocage, jamais un faux passage. Mots neutres admis sans preuve : `NEUTRAL_WORDS` (liaisons uniquement, aucun verbe de capacité).
- **Limite connue** : deux mots d'un même bloc recombinés en fausse affirmation ne sont pas détectés.
- **Critères d'acceptation de la recette réelle (avant tout déploiement de 4c)** :
  1. les 8 cas bloqués de `tests/test_rewrite_verifier.py` (7 + `PLANNED_AS_DONE`) le sont avec le bon code ;
  2. **≤ 20 %** des suggestions retirées après régénération ;
  3. **≥ 80 %** des feedbacks avec au moins une suggestion vérifiée ;
  4. coût réel moyen **≤ 0,05 $** par feedback (`usage` de l'API, régénérations comprises).
  
  Si un critère échoue, on ajuste `NEUTRAL_WORDS` et la correspondance des racines (`cv_evidence.py`) avant de déployer.

## API REST (v0.3.0)

- `/score` : CVTransformer + NLPPipeline + SectorDetector + CVQualityScorer + SemanticScorer + ClaudeFeedback (optionnel). `ATSResponse` inclut `detected_sector`, `detected_profile`, `detection_confidence`, `criteria_results`.
- `/find-jobs` : CVTransformer + NLPPipeline + JobSearchOrchestrator (Adzuna + Jooble) + SemanticScorer.
- `/health` : `claude_budget_remaining`.

**L'API n'est pas déployée sur HF Spaces.** `app.py` fait un `demo.launch()` Gradio pur (pas de `mount_gradio_app`) : sur le Space, seule `/` répond, et `/health` renvoie 404. Ces trois routes ne sont joignables qu'en local via `make dev` (`http://localhost:8000`).

## Pitfalls connus

- **`en_core_web_sm` sur texte FR** : NER GPE/LOC produit des faux positifs (noms de langues, noms de rues). Solution : cascade `_cascade_location()` dans `nlp_pipeline.py` : `POSTAL_FIRST_RE` (code-avant-ville) → `POSTAL_CODE_CITY_RE` (ville-avant) → NER filtré (`LOCATION_BLOCKLIST` + `STREET_TOKENS`). Même priorité appliquée dans `cv_transformer._extract_location_from_text()`. **`POSTAL_CODE_CITY_RE` seul ne suffit pas** : il matche "Jean Jaurès, 59170" avant "59170 Croix" — toujours essayer `POSTAL_FIRST_RE` en premier.
- **`gr.Blocks(js=...)` Gradio 4.44** : brise silencieusement les event handlers (aucun upload ne fonctionne). Utiliser `head=f"<script>{JS}</script>"` à la place.
- **Adzuna géocode mal les petites villes** : utiliser le code postal (`"59170 Croix"` au lieu de `"Croix"`). La région manuelle Gradio prend toujours la priorité sur la localisation CV.
- **Limites des API d'offres** (mesuré 2026-12-08) : Adzuna renvoie au plus 50 résultats par page (`results_per_page=100` → 50) et répond parfois 503 ; France Travail refuse une plage de plus de 150 (`range=0-150` → 400), répond 206 (résultats partiels) ou **204 sans corps** (aucun résultat, ne pas appeler `.json()`). Le paramètre FT du rayon est `distance` (avec `commune` = code INSEE) ; `rayon` n'existe pas.
- **`job_title` bruité** : le champ peut contenir nom, téléphone, email. Le n-gram windowing (2–4 mots) dans `_compute_title_scores` permet d'extraire "devops engineer" d'une chaîne bruitée.
- **France Travail OAuth2** : l'application francetravail.io doit être **abonnée** à l'API "Offres d'emploi v2" (souscription distincte de la création de l'app). Sinon : `invalid_client` sur le token endpoint même avec des credentials valides.
- **`font_mono` Gradio 4.44** : doit être une liste (`[gr.themes.GoogleFont(...)]`), pas un objet nu.
- **`/score` et erreurs Claude** : `ClaudeServiceError` → 503 avec le message destiné à l'utilisateur (c'était un 500 brut).
- **`/health` absent du Space HF** : l'API FastAPI n'est pas montée dans `app.py` (`demo.launch()` seul). Tout ping/monitoring externe doit viser `/`, pas `/health` (404). Cf. `.github/workflows/keep-alive.yml`.
- **Titres de section sans accents** : `_match_section_name` compare sans accents (`fold`). Avant, « COMPETENCES » n'était pas reconnu, et la liste de compétences était lue comme un projet (synth_reconversion_fr).
- **CV en deux colonnes** : chaque colonne reprend sa propre dernière section. Une colonne droite qui ne commence pas par un titre est `unknown`, au lieu d'hériter de la dernière section de la colonne gauche.
- **Puces et symboles des polices standard (ReportLab, Helvetica)** : « • » est écrit au code WinAnsi 127, lu `(cid:127)` ; « → », « ⇒ », « ≤ »… passent en police Symbol, et « ✓ », « ★ », « ▪ » en ZapfDingbats, que pdfminer décode avec StandardEncoding (« → » lu « fi »). Réparé à l'extraction (`src/core/pdf_glyphs.py`, `_repair_page_chars` dans `cv_transformer`), seulement pour les polices non incorporées. Les fixtures générées utilisent toujours « - ». Filet à l'affichage du feedback : `(cid:N)` et glyphes privés retirés de « Avant ».
- **Variables CSS Gradio** : `--body-text-color(-subdued)`, `--background-fill-primary/secondary`, `--border-color-primary` existent ; `--color-text-primary` n'existe pas dans cette version. Depuis le thème « Grille néon », elles ont la même valeur en clair et en sombre (`build_theme`) : préférer les variables `--neon-*` de `neon_theme.css`.

## État actuel

- **Tests : voir `make test`** (811+ au lot 5, 0 skippé) — layout 2 colonnes couvert par des PDFs synthétiques (`synth_two_columns_simple.pdf`, `synth_two_columns_sidebar.pdf`, régénérables via `tests/fixtures/generate_two_column_fixtures.py`) ; vérificateur de reformulations couvert par `synth_ai_engineer_genai.pdf` (`generate_ai_engineer_cv.py`) ; feedback vérifié (4c) couvert par un faux client (`tests/test_claude_feedback.py`).
- **Benchmark sectoriel** : mesure la **justesse** (secteur détecté ∈ secteurs attendus de `corpus_labels.json`, `non_detecte` = faux), et non le seul taux de détection. Sur 25 CVs : secteur juste 64 % (16/25 ; 71 % EN, 55 % FR), précision parmi les CVs détectés 89 %. Objectif ≥ 80 % non atteint. `make benchmark-sectoriel` génère `tests/fixtures/benchmark_sectoriel.csv`.
- **Déployé** : HF Spaces `voroman/ats-cv-scorer`, remote `hf`.
- **Keep-alive HF** : `.github/workflows/keep-alive.yml` — ping de `/` toutes les 6h (le Space `cpu-basic` s'endort après 48h d'inactivité). `workflow_dispatch` pour un ping manuel. Seul workflow du repo — **il n'y a pas de CI GitHub** (tests/lint restent locaux via `make test` / `make lint`). GitHub désactive les workflows `schedule` sur les repos publics après 60 jours sans commit : si le Space s'endort, vérifier d'abord l'onglet Actions.
- **Pipeline diagram animé** : `src/ui/pipeline_diagram.py` — schéma 7 blocs + connecteurs SVG `stroke-dashoffset` (animation draw 2s/étape). Bridge `MutationObserver` injecté via `head=<script>` pour transitions CSS zero-clignotement. Schéma rendu une seule fois (yield 1), JS mis à jour via `stage_signal_html` caché.

## Dette technique résiduelle

| Dette | Impact | Effort |
|---|---|---|
| Lexiques ESCO snapshot statique | `lexicons_generated.json` versionné (10 juin 2026), `lexicons_embeddings.npy` recalculé au démarrage (non suivi). Régénéré le 2026-12-12 puis **non gardé** : ESCO renvoie ~420 compétences et 32 métiers de plus (cuisinier, boulanger…), dont des catégories fausses (`_categorize` par sous-chaîne : « food storage » → ml, « road traffic laws » → cloud) | Moyen — corriger `_categorize`, régénérer, mesurer `benchmark_sectoriel` et `measure_scoring.py` avant de committer |
| `JOB_TITLE_KEYWORDS` limité à 58 mots-clés | Sans `infirmier`, `comptable`, `cuisinier`, `maçon`… → `job_title` vide → `title_sim` = 0 → `non_detecte` sur des CVs FR non tech (cause principale des 64 %). Lot ultérieur dédié à la détection | Moyen — dériver le lexique des alias des 134 profils, re-mesurer avec `benchmark_sectoriel` |
| Pas de profil « AI Engineer / IA générative » | « ai engineer » n'est qu'un alias de `ml_engineer` : un CV IA générative / RAG / LLM est rattaché à « Machine Learning Engineer » (confiance 0,45 sur un CV réel), avec des critères et `detection_keywords` ML classiques. À traiter dans le même lot détection que `JOB_TITLE_KEYWORDS` | Moyen — nouveau profil dans `sector_registry.py` (alias, mots-clés FR/EN, critères), re-mesurer avec `benchmark_sectoriel` |
| **Lot 4d** — extension des lignes citées jusqu'à la fin de la phrase | « Avant » / « Après » s'arrêtent encore au milieu d'une phrase (conseil de cv_v6, recette 3) : « citer toutes les lignes d'une phrase » n'est qu'une consigne. Le code étendrait les lignes citées jusqu'à la ligne qui termine la phrase, avant vérification | Faible — dans `_check_report`, à partir de `section_lines` |
| **Lot 4d** — phrase orpheline | Quand `strip_presence_claims` ou `strip_self_certification` retire la phrase principale d'un constat, la phrase suivante reste seule, sans contexte (« Regrouper ou signaler… », cv_v6). Retirer l'élément quand sa première phrase a été supprimée | Faible — dans `_clean_report` |
| **Lot 4d** — actions hors CV qui invitent à écrire dans le CV | « Mentionne explicitement le travail en équipe dans tes descriptions de poste » (cuisinier) : texte à ajouter au CV que le vérificateur ne contrôle pas. Une action hors CV ne doit proposer qu'une action dans le monde (projet, formation, préparation d'entretien) ; consigne + règle (verbes « mentionne / ajoute / indique … dans ton CV ») | Faible à moyen — consigne, motif dans `rewrite_verifier`, re-mesurer avec la recette |
| **Lot 4d** — tableau de couverture de l'offre | Les faits sur les mots-clés ne s'affichent qu'élément par élément (4c-bis). Un tableau calculé par le système (mot-clé de l'offre → pratiqué / formation / liste / profil / absent), affiché à l'utilisateur, donnerait la vue d'ensemble sans passer par Claude Le **choix des mots-clés** est le point dur : pas les 40, et pas des mots génériques comme « développement », dont la présence au mot près trompe sur la capacité (reconversion, recette 3 : « n'apparaît que dans le profil » alors que les projets montrent du développement) | Moyen — `keyword_evidence` existe ; rendu UI + sélection des mots-clés (spécifiques, pondérés) |
| **Lot 4d** — mise en avant plutôt que réécriture | Le vérificateur ne laisse passer que réordonnancements et suppressions : gain faible (recette 4c relue). Suggérer de remonter ou de regrouper des lignes existantes (« place L60 en tête du projet ») serait plus utile et vérifiable par construction | Moyen — nouveau type d'élément, vérification = lignes existantes |
| **Lot 4d** — réparation des citations des points forts | `STRENGTH_UNSUPPORTED` retire des points forts justes mais mal cités (7 feedbacks sur 14 avec un seul point fort en recette 2). Réparation déterministe : ajouter aux lignes citées celles du même poste ou projet qui contiennent le mot-clé | Faible à moyen — dans `_clean_report`, re-mesurer avec la recette |
| Masquage avant Vision (RGPD) | Vision envoie la page 1 entière (nom, coordonnées, photo) sans masquage : désactivée et documentée en attendant. Rectangles blancs sur les zones e-mail / tél. / URL / nom (`pdfplumber`) et sur `page.images`, 150 dpi | Moyen — 1 j |
| Pas de profil `data_engineer` | « Data Engineer » est rapproché de `data_scientist` (similarité 0,81, au-dessus du seuil 0,72) : ses étiquettes proposent « scientifique des données », « ingénieur data science » (calibration du lot 5, `tests/fixtures/title_calibration.json`). Même lot détection que les deux lignes ci-dessus ; « Chargé de mission RSE » → `charge_mission_rh` (0,81) aussi | Moyen — profil `data_engineer` (alias, mots-clés FR/EN, critères), relancer `benchmarks/calibrate_title_threshold.py` et `benchmark_sectoriel` |
| **Lot interface** — action prioritaire du critère le plus faible | « Actions prioritaires » (`ProfileStrength`) ignore le critère du métier le plus faible (ex. « Mots-clés du métier » 0/10). La carte de la vue d'ensemble passe déjà en orange (`keyword_alert`, thème « Grille néon ») ; reste l'action correspondante | Faible — `_format_quality_report`, captures `ui_screenshots.py` |
| **Lot interface** — mobile | Onglets sur une ligne depuis le thème « Grille néon » ; reste : étiquettes d'intitulés une par ligne dans le champ multisélection, à compacter | Faible — CSS `.title-chips` sous 640 px, captures mobiles |
| `NormalizedCV.sector` inutilisé | Ne sert plus aux requêtes (lu dans les anciens postes, sous-chaînes : « mode » dans « model ») ; reste dans le schéma et l'API | Faible — retirer `_extract_sector` et le champ |
| Noms collés sur texte sans ponctuation | Corpus `hf_*` : « dianadawa » (nom collé, inconnu de `header.name`) reste dans une ligne d'expérience envoyée à Claude. Les PDF réels gardent casse et ponctuation | Faible — limite documentée dans l'encart |
| France Travail absent de `/find-jobs` API | Orchestrateur API : Adzuna + Jooble seulement | Faible — ajouter `FranceTravailProvider` à `_orchestrator` dans `server.py` |
