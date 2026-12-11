"""No emoji in the interface (Règles d'interface, CLAUDE.md): line icons
(src/ui/icons.py) where a pictogram helps, nothing elsewhere.

Three levels: the code that writes the interface (static scan), the Gradio
page itself (component labels, values, choices) and the HTML fragments the
handlers produce. The feedback: tests/test_claude_feedback.py (TestRendering).
benchmarks/ui_screenshots.py checks the page in the browser at each step.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.core.emoji import find_emoji, strip_emoji

ROOT = Path(__file__).resolve().parents[1]

# Code that writes what the user sees. Not here: PDF parsing tables
# (pdf_glyphs, cv_transformer bullets), which read the CV, never display.
UI_SOURCES = [
    ROOT / "app.py",
    *sorted((ROOT / "src" / "ui").glob("*.py")),
    *sorted((ROOT / "src" / "ui").glob("*.css")),
    ROOT / "src" / "services" / "claude_feedback.py",
    ROOT / "src" / "services" / "cv_quality_scorer.py",
]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("### ✅ 1. Points forts", ["✅"]),
        ("⚠️ Attention", ["⚠", "️"]),
        ("📍 Lille · 💰 35 000 €/an", ["📍", "💰"]),
        ("⏸ Quota", ["⏸"]),
        ("✓ Vérifié · ✕ manquant · ! recommandé", []),
        ("Voir l'offre complète ↗ · lecture directe → OCR", []),
        ("Ingénieur·e IA — 5 mois", []),
    ],
)
def test_find_emoji(text, expected):
    assert find_emoji(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("### ✅ 1. Points forts", "### 1. Points forts"),
        ("- 🚀 Projet RAG", "- Projet RAG"),
        ("un 👨‍💻 développeur", "un développeur"),
        ("fin🚀.", "fin."),
        ("✓ _Vérifié automatiquement_", "✓ _Vérifié automatiquement_"),
        ("  - _Mots-clés : RAG_", "  - _Mots-clés : RAG_"),
    ],
)
def test_strip_emoji(text, expected):
    assert strip_emoji(text) == expected


@pytest.mark.parametrize("path", UI_SOURCES, ids=lambda p: str(p.relative_to(ROOT)))
def test_interface_code_writes_no_emoji(path):
    found = [
        f"{path.name}:{n}: {''.join(find_emoji(line))}"
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if find_emoji(line)
    ]
    assert found == []


# ── The page and the handlers' HTML (app.py imported once) ───────────────────


@pytest.fixture(scope="module")
def ui():
    import app

    return app


def test_gradio_page_has_no_emoji(ui):
    # Labels, values, choices, info texts and initial HTML of every component.
    config = json.dumps(ui.demo.config, ensure_ascii=False, default=str)
    assert find_emoji(config) == []
    assert find_emoji(ui.CUSTOM_CSS) == []


def _match(contract_type="permanent", contract_time="full_time", salary_min=15000.0, salary_max=None, score=36.0):
    from src.core.schemas import JobListing

    job = JobListing(
        title="Ingénieur IA", company="Exemple SA", location="Lille, Nord", description="…",
        url="https://example.com/offre", salary_min=salary_min, salary_max=salary_max,
        contract_type=contract_type, contract_time=contract_time, source="adzuna",
    )
    return SimpleNamespace(job=job, scoring_result=SimpleNamespace(overall_score=score))


def test_job_card_uses_icons_and_french_labels(ui):
    html = ui._format_job_card(1, _match())
    assert find_emoji(html) == []
    assert 'class="ico ico-cyan"' in html  # place and salary
    assert "CDI" in html and "temps plein" in html
    assert "dès 15 000 €/an" in html
    assert "?" not in html.split("Voir l'offre")[0]
    assert ">36<" not in html  # raw score: tooltip only


@pytest.mark.parametrize("status", [None, (True, 0.0), (True, 120.0), (False, 0.0)])
def test_source_cards_have_no_emoji(ui, status):
    assert find_emoji(ui._source_card_html("adzuna", status)) == []


def test_messages_have_no_emoji(ui):
    messages = [
        ui._DEMO_LIMIT_MD,
        ui._NO_CV_MD,
        ui._NO_TITLE_MD,
        ui._PIPELINE_DONE_LABEL,
        *ui._ANALYZE_STAGE_MD.values(),
        ui._quota_note(SimpleNamespace(quota_skipped=["adzuna"])),
        ui.CONSENT_REQUIRED_MD,
        ui.UNEXPECTED_ERROR_MD,
    ]
    assert [m for m in messages if find_emoji(m)] == []


def test_sector_card_and_criteria_have_no_emoji(ui):
    for forced, generic in ((True, False), (False, True), (False, False)):
        sector = SimpleNamespace(
            profile_id="non_detecte" if generic else "ml_engineer", confidence=0.5,
            alternatives=[("data_scientist", 0.4)], job_title="Machine Learning Engineer",
            sector="Informatique & Digital",
        )
        assert find_emoji(ui._format_sector_detection_html(sector, is_forced=forced)) == []
    criteria = [
        SimpleNamespace(score=100, required=True, evidence=["Python"], label="Langage", weighted_score=20, weight=20),
        SimpleNamespace(score=0, required=True, evidence=[], label="Cloud", weighted_score=0, weight=20),
        SimpleNamespace(score=0, required=False, evidence=[], label="MLOps", weighted_score=0, weight=10),
    ]
    html = ui._format_criteria_html(criteria)
    assert find_emoji(html) == []
    assert "✓" in html and "✕" in html  # typographic marks kept
