"""Tests for section_lines (lot 4a): line-level sections, entries, Vision lines."""

import re
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.core.schemas import (
    CVEducation,
    CVExperience,
    CVHeader,
    CVProject,
    CVLine,
    CVSkills,
    NormalizedCV,
)
from src.services.cv_evidence import (
    CVEvidence,
    get_section_lines,
    keyword_evidence,
    origin_of,
    pseudonymize_lines,
    section_lines_from_structured,
)
from src.services.cv_transformer import (
    CVTransformer,
    _build_section_lines,
    _Line,
    _match_section_name,
)
from src.services.vision_extractor import VisionExtractor, _normalize_projects

FIXTURES = Path(__file__).parent / "fixtures"


def _line(text: str, column: str = "full", bold: bool = False, size: float = 10.0) -> _Line:
    return _Line(text=text, max_size=size, is_bold=bold, x0=0.0, top=0.0, column=column)


@pytest.fixture(scope="module")
def transformer():
    return CVTransformer()


def _pdfplumber_cv(transformer: CVTransformer, path: Path) -> NormalizedCV:
    return transformer._transform_from_words(
        transformer._extract_words(str(path)), "pdfplumber", 1.0
    )


# ── Section headings ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "heading, expected",
    [
        ("COMPETENCES", "skills"),
        ("Compétences", "skills"),
        ("CENTRES D'INTERETS", "interests"),
        ("EXPERIENCES PROFESSIONNELLES", "experience"),
        ("Projets", "projects"),
        ("FORMATION", "education"),
    ],
)
def test_section_heading_matched_without_accents(heading, expected):
    """synth_reconversion_fr : « COMPETENCES » sans accent n'était pas reconnu,
    et la liste de compétences restait dans la section Projets."""
    assert _match_section_name(heading) == expected


def test_unaccented_skills_heading_does_not_leak_into_projects(transformer):
    lines = [
        _line("PROJETS"),
        _line("Gestionnaire de budget personnel"),
        _line("- Application web en React et Node.js"),
        _line("COMPETENCES"),
        _line("JavaScript, React, Node.js, PostgreSQL"),
    ]
    assigned = transformer._assign_sections(lines, body_size=10.0)
    by_text = {ln.text: sec for ln, sec in assigned}
    assert by_text["JavaScript, React, Node.js, PostgreSQL"] == "skills"
    assert by_text["COMPETENCES"] is None  # a heading, not content


# ── Two-column reading order ─────────────────────────────────────────────────


def test_right_column_does_not_inherit_left_section(transformer):
    lines = [
        _line("FORMATION", column="left"),
        _line("Master Data Science", column="left"),
        _line("Jean DUPONT", column="right"),  # no heading before it
        _line("EXPERIENCE", column="right"),
        _line("ML Engineer — Acme", column="right"),
    ]
    assigned = dict((ln.text, sec) for ln, sec in transformer._assign_sections(lines, 10.0))
    assert assigned["Master Data Science"] == "education"
    assert assigned["Jean DUPONT"] == "unknown"
    assert assigned["ML Engineer — Acme"] == "experience"


def test_each_column_resumes_its_own_section_on_next_page(transformer):
    lines = [
        _line("COMPETENCES", column="left"),
        _line("Python, SQL", column="left"),
        _line("EXPERIENCE", column="right"),
        _line("Data Analyst — Acme", column="right"),
        # page 2: left column first again, then right
        _line("Docker, Airflow", column="left"),
        _line("- Built dashboards", column="right"),
    ]
    assigned = dict((ln.text, sec) for ln, sec in transformer._assign_sections(lines, 10.0))
    assert assigned["Docker, Airflow"] == "skills"
    assert assigned["- Built dashboards"] == "experience"


def test_sidebar_fixture_name_fragment_no_longer_in_languages(transformer):
    """synth_two_columns_sidebar : « VOSS » (haut de la colonne droite) était lu
    comme une langue, dernière section de la colonne gauche."""
    cv = _pdfplumber_cv(transformer, FIXTURES / "synth_two_columns_sidebar.pdf")
    pen = next(ln for ln in cv.section_lines if ln.text == "VOSS")
    assert pen.section == "unknown"


# ── Entries ──────────────────────────────────────────────────────────────────


def _entries(lines: list[_Line], section: str = "experience") -> list[tuple[str, int]]:
    assigned = [(ln, section) for ln in lines]
    return [(cl.text, cl.entry) for cl in _build_section_lines(assigned, body_size=10.0)]


def test_entry_split_on_second_date_moves_title_lines():
    got = _entries([
        _line("Data Analyst — FreightLink"),
        _line("2021 - Present"),
        _line("- Built a Tableau dashboard"),
        _line("Junior Data Analyst"),
        _line("RetailPlus Nantes"),
        _line("2019 - 2021"),
        _line("- Analyzed churn"),
    ])
    assert got == [
        ("Data Analyst — FreightLink", 0),
        ("2021 - Present", 0),
        ("- Built a Tableau dashboard", 0),
        ("Junior Data Analyst", 1),
        ("RetailPlus Nantes", 1),
        ("2019 - 2021", 1),
        ("- Analyzed churn", 1),
    ]


def test_wrapped_lines_do_not_start_entries():
    got = dict(_entries([
        _line("Data Analyst - FreightLink (Nantes) 2019 -"),
        _line("2021"),  # date range wrapped
        _line("- Built a dashboard tracking KPIs across"),
        _line("12 warehouses, reducing late deliveries by 14%."),  # wrapped bullet
        _line("- Automated weekly reporting"),
    ]))
    assert set(got.values()) == {0}


def test_project_titles_in_plain_text_start_entries():
    got = dict(_entries([
        _line("Gestionnaire de budget"),
        _line("- Application web en React"),
        _line("Site vitrine pour artisan"),
        _line("- Site responsive en HTML"),
    ], section="projects"))
    assert got["Gestionnaire de budget"] == 0
    assert got["Site vitrine pour artisan"] == 1


def test_line_ids_are_sequential_and_headings_skipped(transformer):
    lines = [_line("EXPERIENCE"), _line("ML Engineer"), _line("FORMATION"), _line("Master")]
    out = _build_section_lines(transformer._assign_sections(lines, 10.0), 10.0)
    assert [(c.id, c.text, c.section) for c in out] == [
        ("L01", "ML Engineer", "experience"),
        ("L02", "Master", "education"),
    ]


# ── Coverage on committed fixtures ───────────────────────────────────────────


@pytest.mark.parametrize(
    "pdf",
    [
        "synth_two_columns_simple.pdf",
        "synth_two_columns_sidebar.pdf",
        "sample_cv_ml_engineer_junior.pdf",
        "synth_ai_engineer_genai.pdf",
    ],
)
def test_section_lines_cover_the_cv_body(transformer, pdf):
    cv = _pdfplumber_cv(transformer, FIXTURES / pdf)
    words = lambda s: re.findall(r"\w+", s.lower())  # noqa: E731
    total = len(words(cv.raw_text))
    body = sum(
        len(words(ln.text)) for ln in cv.section_lines if ln.section not in ("header", "unknown")
    )
    assert total and body / total >= 0.70


# ── Origins ──────────────────────────────────────────────────────────────────


def test_origin_mapping():
    assert origin_of("experience") == "practice"
    assert origin_of("projects") == "practice"
    assert origin_of("education") == "training"
    assert origin_of("certifications") == "training"
    assert origin_of("skills") == "listed"
    assert origin_of("summary") == "profile"
    assert origin_of("unknown") == "other"
    assert origin_of("interests") == "other"


# ── Structured CVs (Vision LLM, hand-built) ──────────────────────────────────


def _structured_cv() -> NormalizedCV:
    return NormalizedCV(
        header=CVHeader(name="Alice Martin", title="Data Scientist", email="a@x.fr", phone="0612345678"),
        summary="Data Scientist orientée NLP.",
        skills=CVSkills(ml=["pytorch"], mlops=["docker"]),
        experience=[
            CVExperience(title="Data Scientist", company="TechCorp", date_start="2021-01",
                         date_end="2024-06", bullets=["Développé des modèles NLP"]),
        ],
        education=[
            CVEducation(degree="Master ML", school="Sorbonne", year="2019 - 2021",
                        details=["Module MLOps : Docker, MLflow"]),
        ],
        projects=[CVProject(name="Chatbot", description="Assistant FAQ", stack=["FastAPI"])],
        languages=["Français"],
    )


def test_section_lines_from_structured_fields():
    lines = section_lines_from_structured(_structured_cv())
    got = [(ln.section, ln.text, ln.entry) for ln in lines]
    assert ("experience", "Data Scientist — TechCorp", 0) in got
    assert ("experience", "2021-01 – 2024-06", 0) in got
    assert ("experience", "Développé des modèles NLP", 0) in got
    assert ("education", "Module MLOps : Docker, MLflow", 0) in got
    assert ("projects", "FastAPI", 0) in got
    assert ("skills", "pytorch, docker", 0) in got
    # contact details are not evidence
    assert not any("0612345678" in t or "a@x.fr" in t for _, t, _ in got)
    assert [ln.id for ln in lines] == [f"L{i:02d}" for i in range(1, len(lines) + 1)]


def test_get_section_lines_falls_back_to_structured():
    cv = _structured_cv()
    assert cv.section_lines == []
    assert get_section_lines(cv) == section_lines_from_structured(cv)


def test_normalize_vision_projects():
    got = _normalize_projects([
        "Projet nu",
        {"name": "RAG", "description": ["Indexation", "Recherche"], "stack": "FastAPI"},
        42,
    ])
    assert got[0]["name"] == "Projet nu"
    assert got[1]["description"] == "Indexation Recherche"
    assert got[1]["stack"] == ["FastAPI"]
    assert len(got) == 2


def test_vision_extract_sets_section_lines():
    vision_json = """{
  "header": {"name": "Alice Martin", "title": "Data Scientist"},
  "skills": {"mlops": ["docker"]},
  "experience": [{"title": "Data Scientist", "company": "TechCorp",
                  "date_start": "2021", "date_end": "2024", "bullets": ["Développé des modèles NLP"]}],
  "education": [{"degree": "Master ML", "school": "Sorbonne", "details": "Docker, MLflow"}],
  "projects": [{"name": "Chatbot", "description": ["FAQ", "RAG"], "stack": ["FastAPI"]}],
  "languages": []
}"""
    mock_response = MagicMock()
    mock_response.content = [MagicMock(text=vision_json)]
    mock_client = MagicMock()
    mock_client.messages.create.return_value = mock_response
    mock_img = MagicMock()
    mock_img.save = lambda buf, format: buf.write(b"\x89PNG")
    mock_pdf2image = MagicMock()
    mock_pdf2image.convert_from_path.return_value = [mock_img]

    with patch("src.services.vision_extractor.settings") as mock_settings, \
         patch.dict(sys.modules, {"pdf2image": mock_pdf2image}), \
         patch("anthropic.Anthropic", return_value=mock_client):
        mock_settings.anthropic_api_key = "sk-test-key"
        mock_settings.claude_model = "claude-sonnet-4-6"
        cv = VisionExtractor().extract("dummy.pdf")

    by_section = {(ln.section, ln.text) for ln in cv.section_lines}
    assert ("experience", "2021 – 2024") in by_section
    assert ("education", "Docker, MLflow") in by_section
    assert ("projects", "FAQ RAG") in by_section
    assert cv.projects[0].description == "FAQ RAG"


# ── Lot 4c: planned lines and multi-word keywords ────────────────────────────


def test_planned_line_origin_is_never_practice():
    from src.services.cv_evidence import line_origin

    done = CVLine(id="L01", text="Pipeline d'ingestion en production", section="projects", entry=0)
    planned = CVLine(id="L02", text="Génération des réponses non codée", section="projects", entry=0)
    assert line_origin(done) == "practice"
    assert line_origin(planned) == "planned"
    ev = CVEvidence.from_lines([done, planned])
    status = {k.keyword: k.status for k in keyword_evidence(["génération", "production"], ev)}
    assert status == {"génération": "planned", "production": "practice"}


def test_planned_status_kept_when_given():
    line = CVLine(id="L01", text="Pipeline livré", section="projects", status="planned")
    assert line.status == "planned"
    assert CVLine.model_validate(line.model_dump()).status == "planned"


def test_multi_word_keyword_needs_all_words_on_one_line():
    ev = CVEvidence.from_lines(
        [
            CVLine(id="L01", text="Machine learning appliqué au churn", section="projects", entry=0),
            CVLine(id="L02", text="Deep learning", section="education", entry=0),
        ]
    )
    status = {k.keyword: (k.status, k.line_ids) for k in keyword_evidence(["machine learning", "deep machine"], ev)}
    assert status["machine learning"] == ("practice", ["L01"])
    assert status["deep machine"] == ("absent", [])


# ── Elisions (lot 4c recette) ────────────────────────────────────────────────


@pytest.mark.parametrize("word", ["qu", "jusqu", "lorsqu", "puisqu"])
def test_french_elisions_are_stop_words(word):
    from src.services.cv_evidence import terms

    assert [t.surface for t in terms(f"{word}'il livre les commandes")] == ["livre", "commandes"]


def test_rewrite_adding_an_elision_is_not_a_new_term():
    from src.services.rewrite_verifier import Rewrite, verify_rewrite

    ev = CVEvidence.from_lines([
        CVLine(id="L01", text="Préparation des commandes et contrôle qualité", section="experience", entry=0),
    ])
    rw = Rewrite(("L01",), "Préparation des commandes et contrôle qualité",
                 "Contrôle qualité des commandes jusqu'à la préparation, lorsqu'il y a préparation")
    assert verify_rewrite(rw, ev, []) == []


# ── Pseudonymisation of the lines sent to Claude (audit RGPD 2026-12-08) ─────


def _identity_cv(**header) -> NormalizedCV:
    rows = [
        ("header", "Alex MARTIN", None),
        ("header", "Data Analyst - Croix, France", None),
        ("header", "alex.martin@example.com · 06 00 00 00 00 · 59170 Croix", None),
        ("contact", "linkedin.com/in/alex-martin-demo", None),
        ("summary", "Data analyst, portfolio sur alexmartin.dev, joignable au 06 00 00 00 00.", 0),
        ("experience", "Data Analyst - Distrinord", 0),
        ("experience", "- Tableaux de bord Power BI pour 12 magasins", 0),
        ("experience", "- Référent : M. MARTIN", 0),
        ("unknown", "alex.martin@example.com", None),
    ]
    return NormalizedCV(
        raw_text="x",
        header=CVHeader(name="Alex MARTIN", **header),
        job_title="Data Analyst",
        section_lines=[CVLine(id=f"L{i:02d}", text=t, section=s, entry=e) for i, (s, t, e) in enumerate(rows, 1)],
    )


def test_pseudonymize_keeps_only_the_title_of_the_header():
    cv = _identity_cv(location="Croix")
    out = {ln.id: ln for ln in pseudonymize_lines(cv.section_lines, cv)}

    assert "L01" not in out and "L03" not in out and "L04" not in out  # name, contact line, contact section
    assert out["L02"].text == "Data Analyst"  # city and country dropped
    assert "L09" not in out  # a line that held nothing but an e-mail


def test_pseudonymize_scrubs_every_other_line_and_keeps_ids():
    cv = _identity_cv()
    out = {ln.id: ln for ln in pseudonymize_lines(cv.section_lines, cv)}

    assert out["L05"].text == "Data analyst, portfolio sur [URL], joignable au [TÉL]."
    assert out["L07"].text == "- Tableaux de bord Power BI pour 12 magasins"  # unchanged
    assert out["L08"].text == "- Référent : M. [NOM]"
    assert out["L06"].entry == 0 and out["L06"].section == "experience"
    assert cv.section_lines[4].text.startswith("Data analyst, portfolio sur alexmartin.dev")  # input untouched


def test_pseudonymize_falls_back_to_the_line_after_the_name_without_job_title():
    cv = _identity_cv().model_copy(update={"job_title": None})
    out = {ln.id: ln for ln in pseudonymize_lines(cv.section_lines, cv)}
    assert out["L02"].text == "Data Analyst"


def test_pseudonymize_drops_whole_header_when_the_name_is_unknown():
    # hf corpus: header.name is a category, the real name sits in a header line.
    cv = _identity_cv().model_copy(
        update={"job_title": None, "header": CVHeader(name="Data Science")}
    )
    kept = {ln.section for ln in pseudonymize_lines(cv.section_lines, cv)}
    assert "header" not in kept and "contact" not in kept


@pytest.mark.parametrize(
    "pdf",
    ["sample_cv_ml_engineer_junior.pdf", "synth_two_columns_simple.pdf", "synth_ai_engineer_genai.pdf"],
)
def test_pseudonymized_fixture_lines_hold_no_contact_detail(transformer, pdf):
    from src.core.lexicons import init_lexicons
    from src.services.nlp_pipeline import NLPPipeline

    init_lexicons()
    cv = NLPPipeline().parse_normalized(transformer.transform(str(FIXTURES / pdf), allow_vision=False))
    text = "\n".join(ln.text for ln in pseudonymize_lines(get_section_lines(cv), cv))
    surname = cv.header.name.split()[-1]

    assert "@" not in text
    assert not re.search(r"\d{2}[ .]\d{2}[ .]\d{2}[ .]\d{2}", text)
    assert "linkedin.com" not in text
    assert surname.lower() not in text.lower()
