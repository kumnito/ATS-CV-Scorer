"""Hugging Face Spaces entry point — Gradio interface for ATS CV Scorer."""

import logging
import os
from html import escape
import time

# Before importing Gradio (forced, not setdefault: a Space variable set to
# "True" must not turn it back on). gradio/strings.py reads it at import time
# (messages fetched from Hugging Face), analytics.py on each event; any value
# other than "True" disables the version check, messages and telemetry.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

from src.core.logging_setup import configure_logging, quiet_http_loggers  # noqa: E402

# Before any other import: httpx logs each request URL (job title, city, API
# keys) at INFO — raised to WARNING here (RGPD recette 2026-12-08).
configure_logging()
logger = logging.getLogger(__name__)

import gradio as gr
import gradio_client.utils as _gradio_client_utils

from src.core.budget_guard import budget_guard
from src.core.call_quota import adzuna_quota
from src.core.config import settings
from src.core.lexicons import init_lexicons
from src.core.schemas import CVQualityReport, CriterionResult, NormalizedCV
from src.services.claude_feedback import ClaudeBudgetExceeded, ClaudeFeedback, ClaudeServiceError
from src.services.experiment_tracker import ExperimentTracker
from src.services.cv_quality_scorer import CVQualityScorer
from src.services.cv_transformer import CVTransformer
from src.services.job_matcher import FRANCE_REGIONS, cv_location_label, find_matching_jobs
from src.services.job_providers.adzuna import AdzunaProvider
from src.services.job_providers.defaults import default_active_providers
from src.services.job_providers.france_travail import FranceTravailProvider
from src.services.job_providers.jooble import JoobleProvider
from src.services.job_providers.orchestrator import JobSearchOrchestrator
from src.services.nlp_pipeline import NLPPipeline
from src.services.sector_detector import SectorDetectionResult, SectorDetector
from src.services.semantic_scorer import SemanticScorer
from src.services.title_expansion import (
    MAX_SEARCH_TITLES,
    TitlePlan,
    build_title_plan,
    can_suggest_titles,
    plan_from_selection,
)
from src.core.sector_registry import ALL_PROFILES, PROFILE_BY_SECTOR, SECTOR_DISPLAY_NAMES
from src.ui.match_badge import match_score_html
from src.ui.pipeline_diagram import BRIDGE_JS, get_pipeline_html, get_stage_signal
from src.ui.privacy_notice import (
    CONSENT_LABEL,
    CONSENT_REQUIRED_MD,
    PRIVACY_DETAILS_LABEL,
    PRIVACY_DETAILS_MD,
    PRIVACY_SUMMARY_MD,
    UPLOAD_LOCKED_MD,
)
from src.ui.cv_overview import (
    job_score,
    keyword_coverage,
    reading_status,
    score_level,
    years_label,
)
from src.ui.search_summary import search_summary_html
from src.ui.safe_handler import UNEXPECTED_ERROR_MD, safe_handler
from src.ui.upload_cleanup import delete_uploaded_file, transform_then_delete

# Again after the imports: a library may have reset these levels on import.
quiet_http_loggers()


def _patch_gradio_client_bool_schema() -> None:
    # gradio_client 1.3.0 (bundled with gradio==4.44.0) assumes JSON-schema nodes
    # are always dicts. Pydantic 2.11+ emits `additionalProperties: true` (a bare
    # bool) for `dict[str, Any]`-shaped fields, which crashes the route Gradio
    # itself queries on launch to verify localhost is reachable.
    original = _gradio_client_utils._json_schema_to_python_type

    def patched(schema, defs):
        if isinstance(schema, bool):
            return "Any"
        return original(schema, defs)

    _gradio_client_utils._json_schema_to_python_type = patched


_patch_gradio_client_bool_schema()

init_lexicons()

_cv_transformer = CVTransformer()
_nlp_pipeline = NLPPipeline()
_sector_detector = SectorDetector()
_semantic_scorer = SemanticScorer()
_cv_quality_scorer = CVQualityScorer()
_experiment_tracker = ExperimentTracker()
_providers = [
    AdzunaProvider(
        app_id=settings.adzuna_id,
        app_key=settings.adzuna_api_key,
        country=settings.adzuna_country,
        quota=adzuna_quota(),
    ),
    JoobleProvider(
        api_key=settings.jooble_api_key,
        country=settings.adzuna_country,
    ),
    FranceTravailProvider(
        client_id=settings.france_travail_client_id,
        client_secret=settings.france_travail_client_secret,
    ),
]
_orchestrator = JobSearchOrchestrator(providers=_providers)

# Display label + tagline per source, used for the source cards and the
# "Sources actives" toggle in the "Recherche d'offres" tab.
_PROVIDER_LABELS: dict[str, tuple[str, str]] = {
    "adzuna": ("Adzuna", "FR natif"),
    "jooble": ("Jooble", "International"),
    "france_travail": ("France Travail", "Officiel FR"),
}


def _default_active_providers() -> list[str]:
    return default_active_providers(settings)

logger.info("budget_guard | quota Claude global restant : %d/%d",
            budget_guard.get_remaining(), budget_guard.limit)
if settings.vision_llm_enabled:
    # The privacy notice states Vision is disabled: the first page would be
    # sent to Anthropic unmasked. Local use only.
    logger.warning("VISION_LLM_ENABLED is on: the privacy notice says Vision is disabled "
                   "(first page sent unmasked). Do not enable it on the Space.")

MAX_JOB_RESULTS = 10

# Limites par session (gr.State) pour protéger le budget ANTHROPIC_API_KEY de la démo.
MAX_VISION_CALLS_PER_SESSION = 3
MAX_FEEDBACK_CALLS_PER_SESSION = 5

_DEMO_LIMIT_MD = (
    "⚠️ **Limite de la démo atteinte.** Pour un usage illimité, clonez le projet "
    "et ajoutez votre propre clé API.\n\n"
    "[📦 Voir le projet sur GitHub](https://github.com/kumnito/ATS-CV-Scorer)"
)

# ── Thème & CSS — Tech Dashboard ─────────────────────────────────────────────

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.indigo,
    secondary_hue=gr.themes.colors.slate,
    neutral_hue=gr.themes.colors.slate,
    font=gr.themes.GoogleFont("Inter"),
    # gr.themes.Base (4.44.0) only wraps font_mono in a list when it's a str —
    # a bare GoogleFont object hits `for fontfam in font_mono` on a non-iterable.
    font_mono=[gr.themes.GoogleFont("JetBrains Mono")],
)

# Palette propre à l'app — basée sur les variables CSS natives du thème Gradio
# (--body-text-color, --background-fill-*, --border-color-*), qui basculent
# automatiquement entre light et dark mode. Aucune couleur de texte/fond n'est
# hardcodée en hex, sauf les accents indigo (lisibles sur les deux fonds) et
# les paires bg/texte des badges, qui ont un correctif .dark dédié.
CUSTOM_CSS = """
.gradio-container {
    --app-border: var(--border-color-primary);
    --app-card-bg: var(--background-fill-primary);
    /* slate-500 : contraste 4,7:1 sur blanc (le gris « subdued » du thème,
       slate-400, n'atteint que 2,6:1) */
    --app-text-secondary: #64748b;
    --app-badge-bg: #eef2ff;
    --app-badge-text: #4338ca;
    /* Teintes des badges de correspondance (match_badge : #22c55e / #f59e0b),
       assombries pour le texte : contraste ≥ 4,5:1 sur fond clair */
    --match-strong-text: #15803d;
    --match-partial-text: #b45309;
    background: var(--background-fill-secondary);
}

.dark .gradio-container {
    --app-text-secondary: var(--body-text-color-subdued);
    --app-badge-bg: #312e81;
    --app-badge-text: #c7d2fe;
    --match-strong-text: #4ade80;
    --match-partial-text: #fbbf24;
}

/* Cards résultats */
.result-card, .metric-card {
    border: 0.5px solid var(--app-border);
    border-radius: 12px;
    padding: 1.25rem;
    background: var(--app-card-bg);
    color: var(--body-text-color);
}

/* Grille de métriques (4 cards horizontales) */
.metrics-grid {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
    margin-bottom: 1rem;
}
.metric-card {
    flex: 1;
    min-width: 150px;
}
.metric-label {
    font-size: 12px;
    color: var(--app-text-secondary);
    margin-bottom: 6px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
.metric-value {
    font-size: 28px;
    font-weight: 600;
    line-height: 1.2;
    color: var(--body-text-color);
}
.metric-sub {
    font-size: 12px;
    color: var(--app-text-secondary);
    margin-top: 2px;
}

/* Onglets — accent indigo sur l'onglet actif */
.tab-nav button.selected, div[role="tablist"] button.selected {
    border-bottom: 2px solid #6366f1 !important;
    color: #6366f1 !important;
    font-weight: 600;
}

/* Bouton "Analyser" — style outline discret */
/* Action secondaire : contour, texte indigo (cliquable, jamais grisé) */
.analyze-outline {
    background: transparent !important;
    border: 1px solid var(--app-border) !important;
    color: var(--app-badge-text) !important;
}
.analyze-outline:hover {
    border-color: #6366f1 !important;
    color: #6366f1 !important;
}

/* Action principale de l'étape : un seul bouton plein par onglet */
.primary-cta {
    background: #4f46e5 !important;
    border-color: #4f46e5 !important;
    color: #ffffff !important;
}
.primary-cta:hover { background: #4338ca !important; }
.primary-cta:disabled {
    opacity: 0.45;
    cursor: not-allowed;
}

/* Zone d'upload du CV */
.cv-upload .wrap {
    border: 1.5px dashed var(--app-border) !important;
    border-radius: 12px;
    transition: border-color 0.15s ease, background-color 0.15s ease;
}
.cv-upload .wrap:hover {
    border-color: #6366f1 !important;
    background-color: var(--app-badge-bg);
}

/* Dépôt verrouillé tant que la case n'est pas cochée : grisé, sans survol */
.cv-upload-locked {
    opacity: 0.5;
    pointer-events: none;
}
.upload-hint {
    background: var(--block-background-fill) !important;
    padding: 2px 12px 8px !important;
}
.upload-hint p {
    font-size: 13px !important;
    color: var(--app-text-secondary) !important;
    margin: 0 !important;
}
/* La zone de dépôt occupe toute la largeur du bloc */
.cv-upload button,
.cv-upload .wrap {
    width: 100% !important;
}

/* Accroche */
#hero h1 { margin-bottom: 0.15rem; }
#hero p {
    font-size: 1.05rem;
    color: var(--app-text-secondary);
    margin-top: 0;
}

/* Encart « Vos données » : premier niveau */

#privacy-notice ul { margin: 0; }
#privacy-notice li { font-size: 14px; margin: 0.15rem 0; }

/* Intitulés recherchés : pas de bouton « tout effacer », la croix de
   chaque étiquette suffit */
.title-chips .remove-all { display: none !important; }

/* Barre de synthèse des résultats */
.search-summary {
    border: 0.5px solid var(--app-border);
    border-radius: 12px;
    padding: 0.9rem 1.1rem;
    background: var(--app-card-bg);
    display: flex;
    flex-direction: column;
    gap: 0.55rem;
}
.summary-counts {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: 0.3rem 0.5rem;
    font-size: 15px;
    color: var(--body-text-color);
}
.summary-counts b { font-size: 1.5rem; font-weight: 700; }
.summary-sep { color: var(--app-text-secondary); }
.summary-strong b { color: var(--match-strong-text); }
.summary-partial b { color: var(--match-partial-text); }
.summary-titles { display: flex; flex-wrap: wrap; gap: 6px; }
.title-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 13px;
    padding: 3px 10px;
    border-radius: 999px;
    background: var(--app-badge-bg);
    color: var(--app-badge-text);
}
.title-pill b { font-weight: 700; }
.title-pill.skipped {
    background: transparent;
    color: var(--app-text-secondary);
    border: 1px dashed var(--app-border);
    cursor: help;
}
.summary-meta { font-size: 12px; color: var(--app-text-secondary); }
@media (max-width: 480px) {
    .summary-sep { display: none; }
    .summary-counts { gap: 0 0.9rem; }
}

/* Intitulés recherchés — étiquettes de la liste à choix multiples */
.title-chips .token {
    background: var(--app-badge-bg) !important;
    color: var(--app-badge-text) !important;
    border-color: transparent !important;
    border-radius: 8px !important;
    font-weight: 500;
}

/* Badges génériques */
.skill-badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 11px;
    padding: 3px 8px;
    border-radius: 8px;
    background: var(--app-badge-bg);
    color: var(--app-badge-text);
    margin: 2px;
}
.extraction-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    font-weight: 500;
    padding: 4px 10px;
    border-radius: 8px;
    margin-bottom: 0.75rem;
}
.source-pill {
    display: inline-flex;
    align-items: center;
    font-size: 10px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 6px;
    margin-left: 8px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    vertical-align: middle;
}

/* Sector detection card */
.sector-card {
    border: 1px solid var(--app-border);
    border-radius: 12px;
    padding: 1rem 1.25rem;
    background: var(--app-card-bg);
    color: var(--body-text-color);
    margin-bottom: 0.75rem;
}
.sector-card-title {
    font-size: 16px;
    font-weight: 600;
    color: var(--body-text-color);
}
.sector-card-sub {
    font-size: 13px;
    color: var(--app-text-secondary);
    margin-top: 4px;
}
.sector-alternatives {
    font-size: 12px;
    color: var(--app-text-secondary);
    margin-top: 6px;
}

/* Criteria evaluation rows */
.criteria-container {
    border: 1px solid var(--app-border);
    border-radius: 12px;
    padding: 1rem 1.25rem;
    background: var(--app-card-bg);
    color: var(--body-text-color);
}
.criteria-section { margin-bottom: 1rem; }
.criteria-section:last-of-type { margin-bottom: 0; }
.criteria-section-title {
    font-size: 10px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--app-text-secondary);
    margin-bottom: 8px;
    padding-bottom: 4px;
    border-bottom: 1px solid var(--app-border);
}
.criterion-row {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 8px 0;
    border-bottom: 0.5px solid var(--app-border);
    color: var(--body-text-color);
}
.criterion-row:last-child { border-bottom: none; }
.criterion-icon { font-size: 13px; margin-top: 2px; flex-shrink: 0; }
.criterion-body { flex: 1; min-width: 0; }
.criterion-label { font-size: 13px; font-weight: 500; color: var(--body-text-color); }
.criterion-evidence { font-size: 11px; color: var(--app-text-secondary); margin-top: 2px; }
.criterion-score { display: flex; align-items: center; gap: 8px; flex-shrink: 0; }
.criterion-bar {
    width: 72px;
    height: 5px;
    background: var(--app-border);
    border-radius: 3px;
    overflow: hidden;
}
.criterion-fill { height: 100%; border-radius: 3px; }
.criterion-pts {
    font-size: 11px;
    font-weight: 600;
    white-space: nowrap;
    color: var(--body-text-color);
    min-width: 46px;
    text-align: right;
}
.criteria-footer {
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px solid var(--app-border);
    font-size: 13px;
    text-align: right;
    color: var(--body-text-color);
}

/* Timeline carrière */
.timeline-entry {
    display: flex;
    gap: 12px;
    padding: 10px 0;
    border-bottom: 0.5px solid var(--app-border);
    color: var(--body-text-color);
}
.timeline-entry:last-child {
    border-bottom: none;
}
.timeline-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    margin-top: 4px;
    flex-shrink: 0;
}
.timeline-title {
    font-weight: 500;
    color: var(--body-text-color);
}
.timeline-meta {
    font-size: 12px;
    color: var(--app-text-secondary);
}
.timeline-badge {
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 8px;
    background: var(--app-badge-bg);
    color: var(--app-badge-text);
    align-self: center;
    white-space: nowrap;
}

/* ── Système de titres (Règles d'interface, CLAUDE.md) ──────────────────
   Niveau 1 : nom de l'application, une seule fois (#hero h1).
   Niveau 2 : titre de section, `##` en Markdown ou h2.section-title en HTML :
              18 px, demi-gras, casse de phrase, sans emoji.
   Niveau 3 : étiquette dans une carte (.section-label et équivalents) :
              11 px, gras, capitales, gris secondaire.                       */
#hero h1 { font-size: 1.75rem !important; font-weight: 700 !important; }
.gradio-container .prose h2,
.gradio-container .prose h3,
.section-title {
    font-size: 1.125rem !important;
    font-weight: 600 !important;
    line-height: 1.35 !important;
    margin: 0 0 0.6rem !important;
    color: var(--body-text-color) !important;
    text-transform: none !important;
    letter-spacing: 0 !important;
}
.section-label,
.metric-label,
.criteria-section-title,
.quality-section-header {
    font-size: 11px !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--app-text-secondary) !important;
    margin-bottom: 6px;
}

/* Vue d'ensemble : lecture du CV, score principal, score secondaire */
.reading-status { font-size: 14px; font-weight: 600; margin-bottom: 0.9rem; }
.reading-status.ok { color: var(--match-strong-text); }
.reading-status.warn { color: var(--match-partial-text); font-weight: 500; }
.overview-explain { font-size: 13px; color: var(--body-text-color); }
.overview-secondary { font-size: 12px; color: var(--app-text-secondary); margin-top: 4px; }

/* Zone de dépôt : un texte d'appel centré, hauteur réduite */
.cv-upload button .wrap {
    font-size: 0 !important;
    display: flex !important;
    flex-direction: column;
    align-items: center;
    gap: 8px;
}
.cv-upload button .wrap .or { display: none !important; }
.cv-upload button .wrap::after,
.cv-upload .empty::after {
    content: "Glissez votre CV (PDF) ici ou cliquez pour le choisir";
    font-size: 15px;
    font-weight: 500;
    color: var(--body-text-color);
    text-align: center;
    padding: 0 1rem;
}
.cv-upload .icon-wrap,
.cv-upload .empty .icon {
    width: 28px !important;
    height: 28px !important;
}
.cv-upload .empty {
    display: flex !important;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 8px;
}
/* Même hauteur réduite, verrouillée ou non (140 px au lieu de 240) */
.cv-upload .empty,
.cv-upload button.center {
    height: 140px !important;
    min-height: 140px !important;
}
.cv-upload { height: auto !important; min-height: 0 !important; }

/* Carte d'offre : contenu à gauche, action secondaire à droite */
.job-slot {
    border: 0.5px solid var(--app-border) !important;
    border-radius: 12px !important;
    background: var(--app-card-bg) !important;
    margin-bottom: 0.75rem;
    overflow: hidden;
}
.job-slot-row {
    align-items: center !important;
    padding: 1rem 1.25rem !important;
    gap: 1rem !important;
    background: var(--app-card-bg) !important;
}
.job-slot-card, .job-slot-action { background: transparent !important; }
.job-slot-action { align-self: center !important; }
.job-slot-feedback { padding: 0 1.25rem 1rem !important; background: var(--app-card-bg) !important; }
.job-card { display: flex; gap: 1rem; align-items: flex-start; }
.job-slot-card { flex: 1 1 auto !important; min-width: 0 !important; }
/* Mobile : badge au-dessus du titre, bouton sous la carte, pleine largeur */
@media (max-width: 640px) {
    .job-slot-row { flex-direction: column !important; align-items: stretch !important; }
    .job-slot-action { width: 100% !important; }
    .job-card { flex-direction: column; gap: 0.5rem; }
    /* Le score principal avant le profil et les compétences */
    .overview-col { order: -1; }
}
"""


# ── Phase C — Sector detection UI ────────────────────────────────────────────

_JOB_TITLE_TO_PROFILE_ID: dict[str, str] = {
    p.job_title: pid for pid, p in ALL_PROFILES.items()
}


def _build_sector_dropdown_choices() -> list[str]:
    choices: list[str] = []
    for sector_key, display_name in SECTOR_DISPLAY_NAMES.items():
        pids = PROFILE_BY_SECTOR.get(display_name, [])
        if not pids:
            continue
        choices.append(f"── {display_name} ──")
        for pid in pids:
            choices.append(ALL_PROFILES[pid].job_title)
    return choices


_SECTOR_DROPDOWN_CHOICES: list[str] = _build_sector_dropdown_choices()


def _format_sector_detection_html(
    sector_result: "SectorDetectionResult",
    is_forced: bool = False,
    ai_badge: bool = False,
) -> str:
    if sector_result is None:
        return ""

    is_generic = sector_result.profile_id == "non_detecte"

    if is_forced:
        badge = '<span class="skill-badge" style="background:#eef2ff;color:#4338ca">✏️ Corrigé</span>'
    elif ai_badge:
        badge = '<span class="skill-badge" style="background:#fef3c7;color:#92400e">🤖 Critères IA</span>'
    elif is_generic:
        badge = '<span class="skill-badge" style="background:#fee2e2;color:#991b1b">⚠️ Non identifié</span>'
    else:
        if sector_result.confidence >= 0.7:
            bg, txt, label = "#dcfce7", "#166534", "Fiable"
        elif sector_result.confidence >= 0.4:
            bg, txt, label = "#fef3c7", "#92400e", "Probable"
        else:
            bg, txt, label = "#fee2e2", "#991b1b", "Incertain"
        # Pas de pourcentage : la confiance de détection du métier serait lue
        # à tort comme un score d'adéquation CV/offre.
        badge = f'<span class="skill-badge" style="background:{bg};color:{txt}">{label}</span>'


    alts_html = ""
    if not is_forced and not is_generic and sector_result.confidence < 0.7 and sector_result.alternatives:
        parts = []
        # Sans pourcentage, comme le badge : ce sont des scores de détection
        # du métier, pas d'adéquation CV/offre. L'ordre de la liste suffit.
        for alt_id, _alt_score in sector_result.alternatives[:3]:
            p = ALL_PROFILES.get(alt_id)
            if p:
                parts.append(p.job_title)
        if parts:
            alts_html = f'<div class="sector-alternatives">Autres possibilités : {" · ".join(parts)}</div>'

    hint_html = ""
    if is_generic:
        hint_html = (
            '<div class="sector-alternatives" style="margin-top:6px">'
            "Utilisez le menu ci-dessous pour préciser votre métier et obtenir des critères adaptés."
            "</div>"
        )

    return (
        '<div class="sector-card">'
        '<div class="section-label">Métier détecté</div>'
        '<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">'
        f'<span class="sector-card-title">{sector_result.job_title}</span>'
        f"{badge}"
        "</div>"
        f'<div class="sector-card-sub">{sector_result.sector}</div>'
        f"{alts_html}"
        f"{hint_html}"
        "</div>"
    )


def _format_criteria_html(criteria_results: list) -> str:
    if not criteria_results:
        return ""

    required = [r for r in criteria_results if r.required]
    optional = [r for r in criteria_results if not r.required]

    def _row(r: "CriterionResult") -> str:
        if r.score == 100:
            icon = "✅"
        elif r.required:
            icon = "❌"
        else:
            icon = "⚠️"
        bar_color = "#22c55e" if r.score == 100 else ("#ef4444" if r.required else "#f59e0b")
        ev_html = (
            f'<div class="criterion-evidence">{" · ".join(r.evidence)}</div>'
            if r.evidence
            else ""
        )
        return (
            '<div class="criterion-row">'
            f'<span class="criterion-icon">{icon}</span>'
            '<div class="criterion-body">'
            f'<div class="criterion-label">{r.label}</div>'
            f"{ev_html}"
            "</div>"
            '<div class="criterion-score">'
            '<div class="criterion-bar">'
            f'<div class="criterion-fill" style="width:{r.score}%;background:{bar_color}"></div>'
            "</div>"
            f'<span class="criterion-pts">{int(r.weighted_score)}/{r.weight} pts</span>'
            "</div>"
            "</div>"
        )

    def _section(title: str, rows: list) -> str:
        if not rows:
            return ""
        return (
            '<div class="criteria-section">'
            f'<div class="criteria-section-title">{title}</div>'
            + "".join(_row(r) for r in rows)
            + "</div>"
        )

    score = job_score(criteria_results)
    level = score_level(score)

    return (
        '<div class="criteria-container">'
        '<h2 class="section-title">Critères du métier</h2>'
        + _section("Obligatoires", required)
        + _section("Recommandés", optional)
        + f'<div class="criteria-footer">Score pour ce métier : <strong>{score}/100</strong> · {level}</div>'
        "</div>"
    )


def _generate_ai_criteria(job_title: str) -> list | None:
    """Call Claude Haiku to generate adaptive criteria for an undetected job title.

    Consumes one budget_guard slot. Returns None on any failure.
    """
    if not settings.anthropic_api_key or not job_title:
        return None
    if not budget_guard.check_and_increment():
        return None
    try:
        import anthropic
        import json
        import re as _re

        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        prompt = (
            f"Métier : {job_title}\n"
            "Génère exactement 5 critères d'évaluation CV pertinents pour ce métier.\n"
            "Réponds UNIQUEMENT avec un tableau JSON valide (pas de texte avant ni après).\n"
            'Format : [{"id":"c1","label":"...","weight":20,"required":true,"keywords":["..."]}]\n'
            "Contrainte absolue : somme des weight = 100 exactement. Réponds en français."
        )
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=600,
            messages=[{"role": "user", "content": prompt}],
        )
        if not response.content or not hasattr(response.content[0], "text"):
            budget_guard.release()
            return None
        raw = response.content[0].text.strip()
        m = _re.search(r"\[.+\]", raw, _re.DOTALL)
        if not m:
            budget_guard.release()
            return None
        data = json.loads(m.group())
        from src.core.sector_profiles import Criterion as _Criterion

        criteria = [
            _Criterion(
                id=item["id"],
                label=item["label"],
                weight=int(item["weight"]),
                required=bool(item.get("required", False)),
                detection_fn="has_ai_criterion",
                keywords=item.get("keywords", []),
            )
            for item in data
        ]
        if sum(c.weight for c in criteria) != 100:
            budget_guard.release()
            return None
        # Never the title itself: it is read from the CV header.
        logger.info("_generate_ai_criteria | %d critères IA générés (intitulé de %d caractères)",
                    len(criteria), len(job_title))
        return criteria
    except Exception as exc:
        logger.warning("_generate_ai_criteria | erreur : %s", type(exc).__name__)
        budget_guard.release()
        return None


def _score_color(score: float) -> str:
    return "🟢" if score >= 70 else ("🟡" if score >= 45 else "🔴")


def _score_color_hex(score: float) -> str:
    if score >= 70:
        return "#22c55e"
    if score >= 50:
        return "#f59e0b"
    return "#ef4444"


def _progress_bar_html(label: str, value: int, color: str = "#6366f1", max_val: int = 100) -> str:
    pct = max(0, min(100, round(value / max_val * 100)))
    return (
        '<div style="display:flex;align-items:center;gap:10px;margin-bottom:8px">'
        f'<span style="width:80px;font-size:12px;color:var(--app-text-secondary)">{label}</span>'
        '<div style="flex:1;height:6px;background:var(--app-border);border-radius:3px">'
        f'<div style="width:{pct}%;height:100%;background:{color};border-radius:3px"></div>'
        "</div>"
        f'<span style="font-size:12px;font-weight:500;width:32px;text-align:right">{value}</span>'
        "</div>"
    )


def _metric_card(label: str, value: str, sub: str) -> str:
    return (
        '<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-sub">{sub}</div>'
        "</div>"
    )


def _source_card_html(provider_name: str, status: tuple[bool, float] | None) -> str:
    label, sub = _PROVIDER_LABELS[provider_name]
    if status is None:
        icon, color, text = "⏳", "#f59e0b", "Vérification…"
    else:
        available, latency_ms = status
        if available:
            # Adzuna is not called to check (each call counts against its quota).
            text = f"Disponible · {latency_ms:.0f} ms" if latency_ms else "Disponible"
            icon, color = "✅", "#22c55e"
        elif provider_name == "adzuna" and _adzuna_quota_reached():
            icon, color, text = "⏸️", "#f59e0b", "Quota du jour atteint"
        else:
            icon, color, text = "❌", "#ef4444", "Indisponible"
    return (
        '<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value" style="font-size:15px;color:{color}">{icon} {text}</div>'
        f'<div class="metric-sub">{sub}</div>'
        "</div>"
    )


def _format_sources_html(status_map: dict[str, tuple[bool, float]] | None) -> str:
    status_map = status_map or {}
    cards = "".join(_source_card_html(name, status_map.get(name)) for name in _PROVIDER_LABELS)
    return f'<div class="metrics-grid">{cards}</div>'


def _adzuna_quota_reached() -> bool:
    return bool(settings.adzuna_id and settings.adzuna_api_key) and adzuna_quota().is_exhausted()


def on_load_check_providers():
    status_map = _orchestrator.check_all_availability()
    return _format_sources_html(status_map), status_map


def _extraction_badge_html(report: CVQualityReport) -> str:
    m, c = report.extraction_method, report.extraction_confidence
    if m == "pdfplumber":
        bg, color, label = "#dcfce7", "#16a34a", "✅ Extraction native"
    elif m == "ocr":
        bg, color, label = "#fef3c7", "#b45309", "⚠️ Extraction OCR"
    else:
        bg, color, label = "#e0e7ff", "#4338ca", "🤖 Extraction Vision IA"
    return (
        f'<span class="extraction-badge" style="background:{bg};color:{color}">'
        f"{label} · confiance {c:.0%}</span>"
    )


def _skill_badge(skill: str) -> str:
    return f'<span class="skill-badge">{skill}</span>'


_SKILL_CATEGORY_LABELS = {
    "ml": "ML",
    "mlops": "MLOps",
    "cloud": "Cloud",
    "data": "Data",
    "languages": "Langages",
    "other": "Autres",
    "commerce": "Commerce",
}


def _format_skill_badges(cv: NormalizedCV) -> str:
    skills_dict = cv.skills.model_dump()
    parts = []
    for key, label in _SKILL_CATEGORY_LABELS.items():
        values = skills_dict.get(key, [])
        if not values:
            continue
        badges = "".join(_skill_badge(s) for s in values)
        parts.append(f'<div style="margin-bottom:8px"><div class="section-label">{label}</div>{badges}</div>')
    title = '<h2 class="section-title">Compétences repérées</h2>'
    if not parts:
        return title + '<div class="overview-secondary">Aucune compétence repérée.</div>'
    return title + "".join(parts)


def _format_quality_report(cv: NormalizedCV, report: CVQualityReport) -> str:
    lines: list[str] = []

    if report.career_gaps:
        lines += ["## Périodes sans activité"]
        lines.extend(f"- {gap}" for gap in report.career_gaps)
        lines.append("")

    if report.recommendations:
        _impact_emoji = {"Fort": "🔴", "Moyen": "🟠", "Faible": "🟡"}
        recs_sorted = sorted(report.recommendations, key=lambda r: r.priority)
        lines.append("## Actions prioritaires")
        for i, rec in enumerate(recs_sorted, 1):
            emoji = _impact_emoji.get(rec.impact, "⚪")
            lines.append(f"{i}. {emoji} **{rec.action}** — {rec.why}")
        lines.append("")

    return "\n".join(lines)


def _format_metrics_html(
    cv: NormalizedCV,
    report: CVQualityReport,
    criteria_results: list | None = None,
    job_label: str | None = None,
) -> str:
    """Overview: how the CV was read, one main score (for the job), the job
    keywords, experience; the writing-quality score in small grey text."""
    ats = report.ats_readability
    ps = report.profile_strength
    criteria = criteria_results if criteria_results is not None else report.criteria_results

    read_ok, read_text = reading_status(report.extraction_method, cv.word_count)
    reading_html = (
        f'<div class="reading-status ok">✓ {read_text}</div>'
        if read_ok
        else f'<div class="reading-status warn">⚠️ {read_text}</div>'
    )

    one_column = ats.layout == "single_column"
    cards = [
        _metric_card(
            "Mise en page",
            "1 colonne" if one_column else "2 colonnes",
            "lue sans difficulté" if one_column else "lecture parfois difficile",
        ),
    ]
    score = job_score(criteria)
    if score is not None:
        cards.append(_metric_card("Score pour ce métier", f"{score}/100", score_level(score)))
    coverage = keyword_coverage(criteria)
    if coverage is not None:
        found, expected = coverage
        cards.append(_metric_card("Mots-clés du métier", f"{found} sur {expected}", "trouvés dans votre CV"))
    cards.append(_metric_card(
        "Expérience",
        years_label(report.total_experience_years),
        f"depuis {report.career_start_year}" if report.career_start_year else "",
    ))

    job = f"« {escape(job_label)} »" if job_label else "votre métier"
    notes = []
    if score is not None:
        notes.append(
            f'<div class="overview-explain">Score pour ce métier : part des critères attendus '
            f"pour {job} que votre CV remplit (détail plus bas).</div>"
        )
    notes.append(
        f'<div class="overview-secondary">Qualité de rédaction (longueur, verbes d\'action, '
        f"chiffres, dates) : {ps.score}/100.</div>"
    )
    return (
        '<div class="result-card" style="margin-bottom:0">'
        '<h2 class="section-title">Vue d\'ensemble</h2>'
        + reading_html
        + f'<div class="metrics-grid">{"".join(cards)}</div>'
        + "".join(notes)
        + "</div>"
    )


def _format_ats_section(cv: NormalizedCV, report: CVQualityReport) -> str:
    ats = report.ats_readability
    ps = report.profile_strength

    sections_str = " · ".join(ats.sections_found) if ats.sections_found else "—"
    readable_label = (
        "✅ Oui" if ats.is_machine_readable
        else f"⚠️ Non ({cv.word_count} mots < 150)"
    )
    level_emoji = {"Solide": "🟢", "Correct": "🟡", "À renforcer": "🔴"}.get(ps.level, "")

    def _row(label: str, value: str) -> str:
        return (
            '<div style="display:flex;justify-content:space-between;'
            'align-items:baseline;padding:5px 0;'
            'border-bottom:0.5px solid var(--app-border);font-size:13px">'
            f'<span style="color:var(--app-text-secondary)">{label}</span>'
            f"<span>{value}</span>"
            "</div>"
        )

    rows = [
        _row("Format", ats.layout_label),
        _row("Sections trouvées", f"✅ {sections_str}"),
    ]
    if ats.sections_missing:
        rows.append(_row("Sections manquantes", f'❌ {" · ".join(ats.sections_missing)}'))
    rows.append(_row("Lisibilité machine", readable_label))

    bar = _progress_bar_html(
        f"{level_emoji} {ps.level}", ps.score, color=_score_color_hex(ps.score)
    )
    return (
        '<div class="result-card" style="margin-bottom:0">'
        '<div class="quality-section-header">Compatibilité ATS</div>'
        + "".join(rows)
        + f'<div style="margin-top:12px">{bar}</div>'
        + "</div>"
    )


def _timeline_entry_html(dot_color: str, title: str, meta: str, badge: str = "") -> str:
    badge_html = f'<span class="timeline-badge">{badge}</span>' if badge else ""
    return (
        '<div class="timeline-entry">'
        f'<div class="timeline-dot" style="background:{dot_color}"></div>'
        '<div style="flex:1">'
        f'<div class="timeline-title">{title}</div>'
        f'<div class="timeline-meta">{meta}</div>'
        "</div>"
        f"{badge_html}"
        "</div>"
    )


def _format_timeline(cv: NormalizedCV, report: CVQualityReport) -> str:
    if not cv.experience and not cv.education:
        return ""

    header_lines = ["## Parcours"]
    summary = []
    if report.total_experience_years > 0:
        summary.append(f"**Expérience totale : {years_label(report.total_experience_years)}**")
    if report.career_start_year:
        summary.append(f"premier poste en {report.career_start_year}")
    if summary:
        header_lines.append(" · ".join(summary))

    events: list[tuple[int, int, str]] = []
    for e in cv.experience:
        label_parts = [p for p in [e.title, e.company] if p]
        title = " @ ".join(label_parts) if label_parts else "Poste non détecté"
        badge = years_label(e.years) if e.years else ""
        period = e.period or (
            f"{e.date_start or '?'} – {'présent' if e.is_current else (e.date_end or '?')}"
        )
        s_year = int(e.date_start.split("-")[0]) if e.date_start else 0
        s_month = int(e.date_start.split("-")[1]) if e.date_start and "-" in e.date_start else 1
        events.append((s_year, s_month, _timeline_entry_html("#22c55e", title, period, badge)))

    for e in cv.education:
        title = " — ".join(p for p in [e.degree, e.school] if p) or "Formation (intitulé non lu)"
        badge = years_label(e.duration_months / 12) if e.duration_months else ""
        period = e.year or (
            f"{e.date_start or '?'} – {'présent' if e.is_current else (e.date_end or '?')}"
        )
        s_year = int(e.date_start.split("-")[0]) if e.date_start else 0
        s_month = int(e.date_start.split("-")[1]) if e.date_start and "-" in e.date_start else 1
        events.append((s_year, s_month, _timeline_entry_html("#6366f1", title, period, badge)))

    events.sort(key=lambda x: (x[0], x[1]), reverse=True)
    entries_html = [html for _, _, html in events]

    for gap in report.career_gaps:
        entries_html.append(
            _timeline_entry_html("#f59e0b", "⚠️ Période sans activité détectée", gap)
        )

    return "\n".join(header_lines) + "\n\n" + "".join(entries_html)


def _format_profile_summary(parsed_cv, normalized_cv: NormalizedCV) -> str:
    """Profil détecté affiché dans l'onglet Analyse."""
    name = normalized_cv.header.name or ""
    title = parsed_cv.job_title or normalized_cv.header.title or ""
    location = parsed_cv.location or normalized_cv.header.location or ""

    header = " · ".join(p for p in [name, title] if p) or "Profil détecté"
    meta = []
    if location:
        meta.append(f"📍 {location}")

    lines = [f"## {header}"]
    if meta:
        lines.append("  ·  ".join(meta))
    return "\n".join(lines)


def _format_cv_context_strip(parsed_cv, report: CVQualityReport) -> str:
    """Bandeau de contexte compact affiché en haut de l'onglet Recherche.

    Sans score : le score principal dépend du métier, corrigeable dans
    l'onglet 1 ; le bandeau ne le suivrait pas."""
    parts = []
    if parsed_cv.job_title:
        parts.append(f"**{parsed_cv.job_title}**")
    if parsed_cv.location:
        parts.append(f"📍 {parsed_cv.location}")
    return "✓ CV analysé" + (" : " + " · ".join(parts) if parts else "")


# ── Handler 1 : traitement du CV ─────────────────────────────────────────────

# Processing diagram: open during the analysis, folded once it is done.
_PIPELINE_RUNNING_LABEL = "Analyse en cours…"
_PIPELINE_DONE_LABEL = "✓ Analyse terminée — revoir les étapes"
_REGION_INFO_DEFAULT = "Remplace la ville lue sur votre CV."


def on_analysis_started(cv_file):
    """Before on_cv_upload: show the diagram, open, and the results area."""
    if cv_file is None:
        return gr.update(), gr.update()
    return gr.update(visible=True, open=True, label=_PIPELINE_RUNNING_LABEL), gr.update(visible=True)


def on_analysis_finished(parsed_cv, quality_md):
    """After on_cv_upload: fold the diagram into one line; the region field
    says which city of the CV it would replace."""
    if parsed_cv is None:
        # Cleared, refused or failed: no diagram; the results area stays only
        # to show an error message.
        return (
            gr.update(visible=False),
            gr.update(visible=bool(quality_md)),
            gr.update(info=_REGION_INFO_DEFAULT),
        )
    city = cv_location_label(parsed_cv)
    info = (
        f"Ville du CV : {city}"
        if city
        else "Aucune ville lue sur votre CV : recherche dans toute la France."
    )
    return (
        gr.update(visible=True, open=False, label=_PIPELINE_DONE_LABEL),
        gr.update(visible=True),
        gr.update(info=info),
    )


# Search tab, while no CV is analysed: why the search button is disabled.
_NO_CV_MD = "Déposez d'abord votre CV dans l'onglet « Analyse du CV » pour lancer une recherche."
# The sector correction only appears once the CV is analysed.
_PHASE_C_RESET = ("", "", gr.update(value=None, visible=False), None, None)
# Title tags of the search tab, emptied with the analysis.
_TITLES_RESET = gr.update(value=[], choices=[])


def _title_plan(title: str | None) -> TitlePlan:
    """Title(s) of the CV and equivalents from the profile registry (lot 5)."""
    return build_title_plan(title or "", _sector_detector.nearest_profile_by_title)


def _title_chips_update(parsed_cv: NormalizedCV):
    """Tags filled once, at upload: the title aimed for and its equivalents."""
    titles = _title_plan(parsed_cv.target_title).all
    return gr.update(choices=titles, value=titles)


def _upload_error_outputs(cv_file, vision_calls, consent):
    """Outputs of on_cv_upload after an unexpected error: analysis reset,
    generic message, uploaded file deleted if still there."""
    name = getattr(cv_file, "name", None)
    if name:
        delete_uploaded_file(name, remove_empty_parent=True)
    return (
        UNEXPECTED_ERROR_MD, "", "",
        None, None, None,
        UNEXPECTED_ERROR_MD,
        gr.update(interactive=False),
        _TITLES_RESET,
        vision_calls, None, "", "",
        *_PHASE_C_RESET,
        get_pipeline_html(active_stage=None),
        "",
    )


@safe_handler(_upload_error_outputs)
def on_cv_upload(cv_file, vision_calls, consent):
    _reset = (
        "", "", "",          # quality_md, timeline_md, profile_md
        None, None, None,    # parsed_cv_state, normalized_cv_state, quality_report_state
        _NO_CV_MD,  # cv_context_md
        gr.update(interactive=False),                         # search_btn
        _TITLES_RESET,                                        # title_chips
        vision_calls,                                         # vision_calls_state
        None,                                                  # cv_embedding_state
        "", "",                                               # metrics_html, skills_html
        *_PHASE_C_RESET,                                      # sector_detection_html, sector_criteria_html,
                                                              # sector_override_dropdown, sector_result_state, ai_criteria_state
        get_pipeline_html(active_stage=None),                 # pipeline_diagram_html
        "",                                                   # stage_signal_html
    )

    if cv_file is None:
        yield _reset
        return

    # Server-side guard: the upload is disabled in the UI until consent, but an
    # API call could still reach this handler. The file is deleted unread.
    if not consent:
        delete_uploaded_file(cv_file.name, remove_empty_parent=True)
        yield _reset[:6] + (CONSENT_REQUIRED_MD,) + _reset[7:]
        return

    # ── yield 1 : rendu unique du schéma + signal "extract" ──────────
    yield (
        "", "", "",
        None, None, None,
        _NO_CV_MD,
        gr.update(interactive=False),
        _TITLES_RESET,
        vision_calls, None, "", "",
        *_PHASE_C_RESET,
        get_pipeline_html(active_stage="extract"),   # rendu une seule fois
        get_stage_signal("extract"),                 # JS bridge → cv01 animation
    )

    # ── Traitement 1 : extraction PDF ────────────────────────────────
    # latency_ms (MLflow) = temps de traitement seul : ni les time.sleep de
    # garantie d'animation, ni le temps passé hors du générateur aux yield.
    _t_step = time.perf_counter()
    allow_vision = vision_calls < MAX_VISION_CALLS_PER_SESSION
    # The PDF is deleted right after extraction, even if it fails.
    normalized_cv = transform_then_delete(
        _cv_transformer.transform, cv_file.name, allow_vision=allow_vision
    )
    _processing_s = time.perf_counter() - _t_step
    if normalized_cv.extraction_method == "vision_llm":
        vision_calls += 1

    if not normalized_cv.raw_text:
        yield (
            "❌ Impossible d'extraire le texte du PDF.",
            "", "",
            None, None, None,
            "❌ Échec de l'extraction PDF — vérifiez que le fichier n'est pas protégé.",
            gr.update(interactive=False),
            _TITLES_RESET,
            vision_calls, None, "", "",
            *_PHASE_C_RESET,
            get_pipeline_html(active_stage=None),    # remasquer le schéma
            "",
        )
        return

    # ── yield 2 : signal "nlp" → JS transition cv12 ─────────────────
    yield (
        "", "", "",
        None, None, None,
        _NO_CV_MD,
        gr.update(interactive=False),
        _TITLES_RESET,
        vision_calls, None, "", "",
        *_PHASE_C_RESET,
        gr.update(),                                 # schéma intact, pas de remplacement
        get_stage_signal("nlp"),
    )

    # ── Traitement 2 : NLP (+ garantie 2s pour l'animation cv-12) ───
    _t_step = time.perf_counter()
    parsed_cv = _nlp_pipeline.parse_normalized(normalized_cv)
    _step_s = time.perf_counter() - _t_step
    _processing_s += _step_s
    time.sleep(max(0.0, 2.0 - _step_s))

    # ── yield 3 : signal "sector" → JS transition fork-in ───────────
    yield (
        "", "", "",
        None, None, None,
        _NO_CV_MD,
        gr.update(interactive=False),
        _TITLES_RESET,
        vision_calls, None, "", "",
        *_PHASE_C_RESET,
        gr.update(),
        get_stage_signal("sector"),
    )

    # ── Traitement 3 : secteur + qualité (+ garantie 2s fork-in) ────
    _t_step = time.perf_counter()
    sector_result = _sector_detector.detect(parsed_cv)
    quality_report = _cv_quality_scorer.score(parsed_cv, sector_result=sector_result)
    _step_s = time.perf_counter() - _t_step
    _processing_s += _step_s
    time.sleep(max(0.0, 2.0 - _step_s))

    # ── yield 4 : signal "quality" → JS transition fork-out ─────────
    yield (
        "", "", "",
        None, None, None,
        _NO_CV_MD,
        gr.update(interactive=False),
        _TITLES_RESET,
        vision_calls, None, "", "",
        *_PHASE_C_RESET,
        gr.update(),
        get_stage_signal("quality"),
    )

    # ── Traitements finaux (+ garantie 2s pour l'animation fork-out) ─
    _t_step = time.perf_counter()
    _latency_ms = _processing_s * 1000
    try:
        _experiment_tracker.log_cv_analysis(
            sector_result=sector_result,
            quality_report=quality_report,
            extraction_method=normalized_cv.extraction_method,
            latency_ms=_latency_ms,
            word_count=normalized_cv.word_count,
        )
    except Exception:
        pass
    cv_embedding = _semantic_scorer.encode_cv(normalized_cv.raw_text)

    # Phase C — AI criteria for undetected sectors
    ai_criteria = None
    ai_badge = False
    if sector_result.profile_id == "non_detecte" and parsed_cv.job_title:
        ai_criteria = _generate_ai_criteria(parsed_cv.job_title)
        if ai_criteria:
            ai_badge = True

    # Build criteria HTML (AI-generated or sector-detected); the overview
    # shows the same criteria, hence the same score.
    if ai_criteria:
        from src.services.criteria_evaluator import has_ai_criterion as _has_ai
        shown_criteria = [_has_ai(normalized_cv, c) for c in ai_criteria]
    else:
        shown_criteria = quality_report.criteria_results
    criteria_html = _format_criteria_html(shown_criteria)

    quality_md = _format_quality_report(normalized_cv, quality_report)
    if not allow_vision and normalized_cv.extraction_confidence < 0.85:
        quality_md += f"\n\n---\n\n{_DEMO_LIMIT_MD}"

    time.sleep(max(0.0, 2.0 - (time.perf_counter() - _t_step)))

    # ── yield final : résultats complets ────────────────────────────
    yield (
        quality_md,
        _format_timeline(normalized_cv, quality_report),
        _format_profile_summary(parsed_cv, normalized_cv),
        parsed_cv,
        normalized_cv,
        quality_report,
        _format_cv_context_strip(parsed_cv, quality_report),
        gr.update(interactive=bool(_title_plan(parsed_cv.target_title).all)),  # needs a title
        _title_chips_update(parsed_cv),  # header title only, never a past position
        vision_calls,
        cv_embedding,
        _format_metrics_html(normalized_cv, quality_report, shown_criteria, _job_label(sector_result)),
        _format_skill_badges(normalized_cv),
        # Phase C outputs:
        _format_sector_detection_html(sector_result, ai_badge=ai_badge),
        criteria_html,
        gr.update(value=None, visible=True),  # correction offered once analysed
        sector_result,
        ai_criteria,
        gr.update(),                   # schéma intact — JS bridge gère l'état done
        get_stage_signal("done"),
    )


def on_cv_clear():
    return (
        "", "", "",
        None, None, None,
        _NO_CV_MD,
        gr.update(interactive=False),
        _TITLES_RESET,
        0,
        None,
        "", "",
        *_PHASE_C_RESET,
        get_pipeline_html(active_stage=None),
        "",
    )


_CV_INPUT_LABEL = "Votre CV (PDF)"


def on_consent_change(consent):
    """Unlock the upload on consent. On withdrawal, lock it and erase the CV,
    its analysis and the offers found (tabs 1 and 2)."""
    upload_reset = list(on_cv_clear())
    upload_reset[9] = gr.update()  # keep vision_calls_state: toggling must not reset the quota
    search_reset = _search_reset_outputs("")
    if consent:
        keep = [gr.update()] * (len(upload_reset) + len(search_reset))
        unlocked = gr.update(interactive=True, elem_classes=["cv-upload"])
        return [unlocked, gr.update(visible=False)] + keep
    locked = gr.update(value=None, interactive=False, elem_classes=["cv-upload", "cv-upload-locked"])
    return [locked, gr.update(visible=True), *upload_reset, *search_reset]


# ── Handler 1b : correction manuelle du secteur ──────────────────────────────

def _job_label(sector_result) -> str | None:
    """Job named in the overview; None when no job was recognised."""
    if sector_result is None or sector_result.profile_id == "non_detecte":
        return None
    return sector_result.job_title


def on_sector_override(choice, normalized_cv, parsed_cv):
    unchanged = (gr.update(),) * 5
    if not choice or choice.startswith("──"):
        return unchanged
    profile_id = _JOB_TITLE_TO_PROFILE_ID.get(choice)
    if not profile_id:
        return unchanged
    forced = SectorDetector.make_forced_result(profile_id)
    if normalized_cv is None:
        return _format_sector_detection_html(forced, is_forced=True), "", forced, gr.update(), gr.update()
    # parsed_cv has skills_flat populated (NLP); fall back to normalized_cv if missing.
    cv_for_scoring = parsed_cv if parsed_cv is not None else normalized_cv
    quality_report = _cv_quality_scorer.score(cv_for_scoring, sector_result=forced)
    return (
        _format_sector_detection_html(forced, is_forced=True),
        _format_criteria_html(quality_report.criteria_results),
        forced,
        quality_report,
        # The main score follows the job: the overview is recomputed with it.
        _format_metrics_html(normalized_cv, quality_report, quality_report.criteria_results, forced.job_title),
    )


# ── Handler 2 : recherche et scoring des offres ───────────────────────────────

def _empty_job_slots() -> list:
    result = []
    for _ in range(MAX_JOB_RESULTS):
        result += _slot_updates()
    return result


def _source_pill_html(job) -> str:
    label = _PROVIDER_LABELS.get(job.source, (job.source, ""))[0]
    return (
        f'<span class="source-pill" style="background:{job.source_color}1a;'
        f'color:{job.source_color}">{label}</span>'
    )


def _format_job_card(rank: int, match) -> str:
    job, result = match.job, match.scoring_result
    score = result.overall_score

    meta = [
        part
        for part in (
            f"<strong>{job.company}</strong>" if job.company else None,
            f"📍 {job.location}" if job.location else None,
            job.contract_type,
        )
        if part
    ]
    if job.salary_min or job.salary_max:
        lo = f"{int(job.salary_min):,}".replace(",", " ") if job.salary_min else "?"
        hi = f"{int(job.salary_max):,}".replace(",", " ") if job.salary_max else "?"
        meta.append(f"💰 {lo} – {hi} €/an")

    return (
        '<div class="job-card">'
        f"{match_score_html(score)}"
        '<div style="flex:1">'
        f'<div style="font-weight:600;margin-bottom:4px">#{rank} — {job.title}{_source_pill_html(job)}</div>'
        f'<div style="font-size:13px;color:var(--app-text-secondary);margin-bottom:6px">{" · ".join(meta)}</div>'
        f'<a href="{job.url}" target="_blank">Voir l\'offre complète ↗</a>'
        "</div>"
        "</div>"
    )


def _slot_updates(rank: int | None = None, match=None):
    if match is None:
        return [
            gr.update(visible=False),
            gr.update(value=""),
            gr.update(visible=False),
            gr.update(value="", visible=False),
        ]
    return [
        gr.update(visible=True),
        gr.update(value=_format_job_card(rank, match)),
        gr.update(visible=True),
        gr.update(value="", visible=False),
    ]


_SOURCE_FILTER_ALL = "Toutes sources"


def _source_filter_choices() -> list[str]:
    return [_SOURCE_FILTER_ALL] + [label for label, _ in _PROVIDER_LABELS.values()]


_PROVIDER_NAME_BY_LABEL = {label: key for key, (label, _) in _PROVIDER_LABELS.items()}


def _render_job_slots(matches, source_filter, salary_only):
    filtered = matches or []
    if source_filter and source_filter != _SOURCE_FILTER_ALL:
        provider_name = _PROVIDER_NAME_BY_LABEL.get(source_filter)
        filtered = [m for m in filtered if m.job.source == provider_name]
    if salary_only:
        filtered = [m for m in filtered if m.job.salary_min or m.job.salary_max]

    outputs = []
    for i in range(MAX_JOB_RESULTS):
        outputs += _slot_updates(rank=i + 1, match=filtered[i]) if i < len(filtered) else _slot_updates()
    return outputs


def on_filter_change(matches, source_filter, salary_only):
    return _render_job_slots(matches, source_filter, salary_only)


def _search_reset_outputs(status: str) -> list:
    """Outputs of on_search with no result: status, empty offers, hidden slots."""
    outputs = [
        status, [], "",
        gr.update(value=_SOURCE_FILTER_ALL, visible=False),
        gr.update(value=False, visible=False),
    ]
    return outputs + _empty_job_slots()


def _location_display(result) -> str:
    """Where the offers were searched: exactly what the providers received."""
    if not result.location_used:
        return "France entière (aucune localisation reconnue sur le CV)"
    radius = f" (rayon {result.radius_km} km)" if result.radius_km else ""
    return f"{result.location_used}{radius}"


_NO_TITLE_MD = "Ajoutez au moins un intitulé de poste pour lancer la recherche."  # also title_hint_md


def _quota_note(result) -> str:
    if "adzuna" not in result.quota_skipped:
        return ""
    return (
        "⏸️ Adzuna a atteint sa limite de recherches pour aujourd'hui : "
        "les offres viennent des autres sources."
    )


def on_titles_change(titles, parsed_cv):
    """Search controls follow the tags: the suggestion button shows only when
    it can add a title, and the search button is disabled, with a one-line
    reason, while there is no title (only titles leave for the job sites)."""
    selected = [t for t in (titles or []) if str(t).strip()]
    can_suggest = can_suggest_titles(selected) and any(
        t not in selected for t in _title_plan(selected[0]).equivalents
    )
    if parsed_cv is None:
        return gr.update(visible=can_suggest), gr.update(), gr.update(visible=False)
    return (
        gr.update(visible=can_suggest),
        gr.update(interactive=bool(selected)),
        gr.update(visible=not selected),
    )


def on_suggest_titles(titles):
    """Add the equivalents of the first title (button): the user asked for them."""
    selected = [t for t in (titles or []) if str(t).strip()]
    if not selected:
        return gr.update(), []
    plan = _title_plan(selected[0])
    merged = list(dict.fromkeys([*selected, *plan.equivalents]))[:MAX_SEARCH_TITLES]
    return gr.update(choices=merged, value=merged), plan.equivalents


@safe_handler(lambda *args, **kwargs: _search_reset_outputs(UNEXPECTED_ERROR_MD))
def on_search(parsed_cv, region, titles, cv_embedding, active_providers, consent,
              suggested_equivalents=None):
    if not consent:
        return _search_reset_outputs(CONSENT_REQUIRED_MD)
    if parsed_cv is None:
        return _search_reset_outputs(_NO_CV_MD)

    # The tags kept (or typed) by the user are the titles searched. A tag that
    # was suggested as an equivalent is searched adaptively; any other is primary.
    known = [*_title_plan(parsed_cv.target_title).equivalents, *(suggested_equivalents or [])]
    plan = plan_from_selection(titles or [], known_equivalents=known)
    if not plan.primary:
        # Only job titles leave for the job sites (privacy notice): no search
        # on the CV skills.
        return _search_reset_outputs(_NO_TITLE_MD)

    result = find_matching_jobs(
        parsed_cv,
        _orchestrator,
        _semantic_scorer,
        cv_embedding=cv_embedding,
        region=region or None,
        active_providers=active_providers,
        title_plan=plan,
    )
    matches = result.matches
    location = region or _location_display(result)

    notes = [note for note in (_quota_note(result),) if note]
    if matches and result.few_results:
        notes.append(
            "Peu d'offres proches de votre profil : ajoutez un intitulé ou choisissez une région."
        )
    if not matches:
        notes.insert(0, (
            "## Aucune offre trouvée pour le moment\n"
            f"Recherche : {', '.join(plan.all)} · 📍 {location}. "
            "Ajoutez un intitulé, choisissez une région, ou réessayez plus tard."
        ))
    status = "\n\n".join(notes)

    show_filters = bool(matches)
    outputs = [
        status,
        matches,
        search_summary_html(result, location, MAX_JOB_RESULTS),
        gr.update(value=_SOURCE_FILTER_ALL, visible=show_filters),
        gr.update(value=False, visible=show_filters),
    ]
    for i in range(MAX_JOB_RESULTS):
        outputs += _slot_updates(rank=i + 1, match=matches[i]) if i < len(matches) else _slot_updates()
    return outputs


# ── Handler 3 : feedback Claude par offre (à la demande) ─────────────────────

_ANALYZE_LOADING_MD = (
    "⏳ **Analyse en cours…** Claude examine cette offre au regard de votre "
    "profil — merci de patienter quelques secondes."
)
# Messages d'étape du feedback vérifié (lot 4c) : une régénération ajoute
# 5 à 10 s aux ~12 s du premier appel.
_ANALYZE_STAGE_MD = {
    "drafting": _ANALYZE_LOADING_MD,
    "verifying": (
        "🔍 **Vérification des suggestions…** Chaque reformulation est confrontée "
        "au texte de votre CV, ligne par ligne."
    ),
    "regenerating": (
        "🔍 **Vérification des suggestions…** Certaines reprenaient des éléments "
        "absents de votre CV : Claude les corrige — encore quelques secondes."
    ),
}


def _analyze_error_outputs(parsed_cv, matches, feedback_calls, *args, **kwargs):
    return gr.update(value=UNEXPECTED_ERROR_MD, visible=True), feedback_calls


def _make_analyze_handler(index: int):
    @safe_handler(_analyze_error_outputs)
    def _analyze_one(parsed_cv, matches, feedback_calls, sector_result, quality_report, consent):
        if not consent:
            yield gr.update(value=CONSENT_REQUIRED_MD, visible=True), feedback_calls
            return

        if not matches or index >= len(matches):
            yield gr.update(value="", visible=False), feedback_calls
            return

        if feedback_calls >= MAX_FEEDBACK_CALLS_PER_SESSION:
            yield gr.update(value=_DEMO_LIMIT_MD, visible=True), feedback_calls
            return

        yield gr.update(value=_ANALYZE_LOADING_MD, visible=True), feedback_calls

        match = matches[index]
        criteria = quality_report.criteria_results if quality_report else None
        feedback = ""
        try:
            cf = ClaudeFeedback()
            for progress in cf.iter_feedback(
                parsed_cv,
                match.job.description,
                match.scoring_result,
                sector_result=sector_result,
                criteria_results=criteria,
                company=match.job.company,
            ):
                if progress.result is not None:
                    feedback = progress.result.markdown
                elif progress.stage != "drafting":
                    yield gr.update(value=_ANALYZE_STAGE_MD[progress.stage], visible=True), feedback_calls
            feedback_calls += 1
        except ValueError:
            feedback = (
                "⚠️ Configurez `ANTHROPIC_API_KEY` dans le fichier `.env` pour générer "
                "un feedback personnalisé pour cette offre."
            )
        except ClaudeBudgetExceeded:
            feedback = "⚠️ Service IA temporairement indisponible — réessayez plus tard."
        except ClaudeServiceError as exc:
            feedback = f"⚠️ {exc}"
        except Exception as exc:
            logger.warning("analyze_one | erreur inattendue lors du feedback Claude : %s",
                           type(exc).__name__)
            feedback = "⚠️ Feedback Claude indisponible pour le moment — réessayez plus tard."
        yield gr.update(value=feedback, visible=True), feedback_calls

    return _analyze_one


# ── Interface Gradio ──────────────────────────────────────────────────────────

with gr.Blocks(
    title="ATS CV Scorer",
    analytics_enabled=False,  # with GRADIO_ANALYTICS_ENABLED above: no telemetry
    theme=THEME,
    css=CUSTOM_CSS,
    head=f"<script>{BRIDGE_JS}</script>",
    # Safety net for uploads that never reach on_cv_upload (which deletes the
    # PDF right after extraction): every hour, delete cached files older than
    # one hour, so no file stays more than two hours.
    delete_cache=(3600, 3600),
) as demo:
    gr.Markdown(
        "# ATS CV Scorer\n"
        "Vérifiez comment les logiciels de recrutement lisent votre CV, "
        "puis trouvez les offres qui vous correspondent.",
        elem_id="hero",
    )

    parsed_cv_state = gr.State(None)
    normalized_cv_state = gr.State(None)
    quality_report_state = gr.State(None)
    matches_state = gr.State([])
    vision_calls_state = gr.State(0)
    feedback_calls_state = gr.State(0)
    cv_embedding_state = gr.State(None)
    provider_status_state = gr.State({})
    suggested_equivalents_state = gr.State([])
    # Phase C
    sector_result_state = gr.State(None)
    ai_criteria_state = gr.State(None)
    pipeline_stage_state = gr.State(None)

    with gr.Tabs():

        # ── Onglet 1 : Analyse du CV ──────────────────────────────────────────
        with gr.Tab("📋 Analyse du CV"):
            # Step 1, one action: read what happens to the data, accept, drop the PDF.
            gr.Markdown(PRIVACY_SUMMARY_MD, elem_id="privacy-notice")
            with gr.Accordion(PRIVACY_DETAILS_LABEL, open=False):
                gr.Markdown(PRIVACY_DETAILS_MD)
            with gr.Group(elem_id="upload-block"):
                consent_checkbox = gr.Checkbox(label=CONSENT_LABEL, value=False, container=True)
                upload_hint_md = gr.Markdown(f"🔒 {UPLOAD_LOCKED_MD}", elem_classes=["upload-hint"])
                cv_input = gr.File(
                    label=_CV_INPUT_LABEL,
                    file_types=[".pdf"],
                    height=150,
                    elem_classes=["cv-upload", "cv-upload-locked"],
                    interactive=False,  # unlocked by consent_checkbox
                )
            # Shown during the analysis, folded into one line once it is done.
            with gr.Accordion(
                _PIPELINE_RUNNING_LABEL, open=True, visible=False, elem_id="pipeline-accordion",
            ) as pipeline_accordion:
                pipeline_diagram_html = gr.HTML(
                    value=get_pipeline_html(active_stage=None),
                    elem_id="pipeline-diagram",
                )
            stage_signal_html = gr.HTML(
                value="",
                elem_id="ats-stage-signal",
                visible=False,
            )
            # Results: hidden until a CV is dropped (no empty space under the zone).
            with gr.Column(visible=False) as results_column:
                with gr.Row():
                    with gr.Column(scale=1):
                        profile_md = gr.Markdown()
                        skills_html = gr.HTML()
                    with gr.Column(scale=3, elem_classes=["overview-col"]):
                        metrics_html = gr.HTML()
                        quality_md = gr.Markdown()
                        timeline_md = gr.Markdown()

                # Phase C — Profil détecté + critères adaptatifs
                with gr.Row():
                    with gr.Column(scale=1):
                        sector_detection_html = gr.HTML()
                        sector_override_dropdown = gr.Dropdown(
                            choices=_SECTOR_DROPDOWN_CHOICES,
                            label="Corriger le secteur / métier",
                            info="Si le métier détecté ne correspond pas à votre CV.",
                            value=None,
                            interactive=True,
                            visible=False,  # shown once the CV is analysed
                        )
                    with gr.Column(scale=2):
                        sector_criteria_html = gr.HTML()

        # ── Onglet 2 : Recherche d'offres ─────────────────────────────────────
        with gr.Tab("🔍 Recherche d'offres"):
            gr.Markdown("Trouvez les offres proches de votre CV, classées de la plus à la moins proche.")
            with gr.Accordion("Sources d'offres et données envoyées", open=False):
                gr.Markdown(
                    "La recherche envoie à **Adzuna** et **France Travail** les intitulés "
                    "ci-dessous (celui de votre CV et, si besoin, des intitulés équivalents "
                    "tirés de notre liste interne de métiers) et votre localisation. "
                    "**Jooble** (siège en Ukraine) est désactivée par défaut : cochez-la "
                    "ci-dessous pour l'interroger aussi ; elle ne reçoit que le premier "
                    "intitulé. Chaque clic sur « Analyser cette offre » envoie le texte de "
                    "votre CV (sans vos coordonnées) et celui de l'offre à Anthropic "
                    "(États-Unis)."
                )
                sources_html = gr.HTML()
                active_providers_checkbox = gr.CheckboxGroup(
                    choices=[(f"{label} ({sub})", key) for key, (label, sub) in _PROVIDER_LABELS.items()],
                    value=_default_active_providers(),
                    label="Sources interrogées",
                )

            cv_context_md = gr.Markdown(_NO_CV_MD)
            with gr.Row(equal_height=False):
                with gr.Column(scale=2, min_width=280):
                    job_title_input = gr.Dropdown(
                        label=f"Intitulés recherchés · {MAX_SEARCH_TITLES} max",
                        info="Les équivalents ne sont interrogés que si nécessaire.",
                        choices=[],
                        value=[],
                        multiselect=True,
                        allow_custom_value=True,
                        max_choices=MAX_SEARCH_TITLES,
                        elem_classes=["title-chips"],
                    )
                    title_hint_md = gr.Markdown(
                        f"✏️ {_NO_TITLE_MD} Tapez-le puis appuyez sur Entrée.",
                        elem_classes=["upload-hint"],
                        visible=False,  # on_titles_change
                    )
                    suggest_titles_btn = gr.Button(
                        "✨ Proposer des intitulés équivalents",
                        size="sm",
                        elem_classes=["analyze-outline"],
                        visible=False,  # on_titles_change
                    )
                with gr.Column(scale=1, min_width=200):
                    region_dropdown = gr.Dropdown(
                        choices=FRANCE_REGIONS,
                        label="Région",
                        info=_REGION_INFO_DEFAULT,
                        value=None,
                    )
                    search_btn = gr.Button(
                        "🔍 Rechercher des offres",
                        variant="primary",
                        interactive=False,
                        elem_classes=["primary-cta"],
                    )
            search_summary = gr.HTML()
            search_status_md = gr.Markdown()

            with gr.Row():
                source_filter_dropdown = gr.Dropdown(
                    choices=_source_filter_choices(),
                    value=_SOURCE_FILTER_ALL,
                    label="Filtrer par source",
                    scale=2,
                    visible=False,  # shown with the results
                )
                salary_filter_checkbox = gr.Checkbox(
                    label="Salaire connu uniquement", value=False, scale=1, visible=False,
                )

            job_slots = []
            for _ in range(MAX_JOB_RESULTS):
                with gr.Group(visible=False, elem_classes=["job-slot"]) as group:
                    # Offer card, its secondary action on the right.
                    with gr.Row(equal_height=False, elem_classes=["job-slot-row"]):
                        job_md = gr.Markdown(elem_classes=["job-slot-card"])
                        slot_analyze_btn = gr.Button(
                            "🔎 Analyser cette offre",
                            size="sm",
                            visible=False,
                            scale=0,
                            min_width=190,
                            elem_classes=["analyze-outline", "job-slot-action"],
                        )
                    slot_feedback_md = gr.Markdown(visible=False, elem_classes=["job-slot-feedback"])
                job_slots.append((group, job_md, slot_analyze_btn, slot_feedback_md))

    # ── Câblage des événements ────────────────────────────────────────────────

    _upload_outputs = [
        quality_md,
        timeline_md,
        profile_md,
        parsed_cv_state,
        normalized_cv_state,
        quality_report_state,
        cv_context_md,
        search_btn,
        job_title_input,
        vision_calls_state,
        cv_embedding_state,
        metrics_html,
        skills_html,
        # Phase C:
        sector_detection_html,
        sector_criteria_html,
        sector_override_dropdown,
        sector_result_state,
        ai_criteria_state,
        pipeline_diagram_html,
        stage_signal_html,
    ]

    # Search controls once the tags are set (a CV without a title leaves them
    # empty: no change event, hence the .then).
    _titles_controls = dict(
        fn=on_titles_change,
        inputs=[job_title_input, parsed_cv_state],
        outputs=[suggest_titles_btn, search_btn, title_hint_md],
        show_progress="hidden",
    )
    _analysis_finished = dict(
        fn=on_analysis_finished,
        inputs=[parsed_cv_state, quality_md],
        outputs=[pipeline_accordion, results_column, region_dropdown],
        show_progress="hidden",
    )
    cv_input.upload(
        fn=on_analysis_started,
        inputs=[cv_input],
        outputs=[pipeline_accordion, results_column],
        show_progress="hidden",
    ).then(
        fn=on_cv_upload,
        inputs=[cv_input, vision_calls_state, consent_checkbox],
        outputs=_upload_outputs,
    ).then(**_analysis_finished).then(**_titles_controls)
    cv_input.clear(fn=on_cv_clear, outputs=_upload_outputs).then(**_analysis_finished).then(
        **_titles_controls
    )

    sector_override_dropdown.change(
        fn=on_sector_override,
        inputs=[sector_override_dropdown, normalized_cv_state, parsed_cv_state],
        outputs=[sector_detection_html, sector_criteria_html, sector_result_state, quality_report_state,
                 metrics_html],
    )

    _search_outputs = [
        search_status_md,
        matches_state,
        search_summary,
        source_filter_dropdown,
        salary_filter_checkbox,
    ]
    for group, job_md, slot_analyze_btn, slot_feedback_md in job_slots:
        _search_outputs += [group, job_md, slot_analyze_btn, slot_feedback_md]

    search_btn.click(
        fn=on_search,
        inputs=[
            parsed_cv_state,
            region_dropdown,
            job_title_input,
            cv_embedding_state,
            active_providers_checkbox,
            consent_checkbox,
            suggested_equivalents_state,
        ],
        outputs=_search_outputs,
    )

    job_title_input.change(**_titles_controls)
    suggest_titles_btn.click(
        fn=on_suggest_titles,
        inputs=[job_title_input],
        outputs=[job_title_input, suggested_equivalents_state],
    )

    consent_checkbox.change(
        fn=on_consent_change,
        inputs=[consent_checkbox],
        outputs=[cv_input, upload_hint_md, *_upload_outputs, *_search_outputs],
    ).then(**_analysis_finished).then(**_titles_controls)

    _filter_outputs = []
    for group, job_md, slot_analyze_btn, slot_feedback_md in job_slots:
        _filter_outputs += [group, job_md, slot_analyze_btn, slot_feedback_md]

    for filter_component in (source_filter_dropdown, salary_filter_checkbox):
        filter_component.change(
            fn=on_filter_change,
            inputs=[matches_state, source_filter_dropdown, salary_filter_checkbox],
            outputs=_filter_outputs,
        )

    for idx, (_, _, slot_analyze_btn, slot_feedback_md) in enumerate(job_slots):
        slot_analyze_btn.click(
            fn=_make_analyze_handler(idx),
            inputs=[
                parsed_cv_state,
                matches_state,
                feedback_calls_state,
                sector_result_state,
                quality_report_state,
                consent_checkbox,
            ],
            outputs=[slot_feedback_md, feedback_calls_state],
        )

    demo.load(
        fn=on_load_check_providers,
        outputs=[sources_html, provider_status_state],
    )

if __name__ == "__main__":
    # show_api=False: no « Use via API » link in the footer.
    demo.launch(server_name="0.0.0.0", server_port=7860, show_api=False)
