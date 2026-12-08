"""Tests for the deterministic rewrite verifier (lot 4b).

Acceptance cases run on the committed synthetic fixture
synth_ai_engineer_genai.pdf + ai_engineer_genai_offer.txt
(tests/fixtures/generate_ai_engineer_cv.py): the 7 suggestions below were
really produced by the AI feedback on such a CV and must be blocked; faithful
rewrites must pass.
"""

from pathlib import Path

import pytest

from src.core.schemas import CVLine
from src.core.text_norm import fold
from src.services.cv_evidence import CVEvidence, keyword_evidence, term
from src.services.cv_transformer import CVTransformer
from src.services.rewrite_verifier import (
    Rewrite,
    ViolationCode,
    find_self_certification,
    strip_presence_claims,
    strip_self_certification,
    verify_free_text,
    verify_rewrite,
    verify_strength,
)
from src.services.semantic_scorer import extract_jd_keywords

FIXTURES = Path(__file__).parent / "fixtures"
C = ViolationCode


@pytest.fixture(scope="module")
def evidence() -> CVEvidence:
    cv = CVTransformer().transform(str(FIXTURES / "synth_ai_engineer_genai.pdf"), allow_vision=False)
    return CVEvidence.from_cv(cv)


@pytest.fixture(scope="module")
def jd_keywords() -> list[str]:
    return extract_jd_keywords((FIXTURES / "ai_engineer_genai_offer.txt").read_text(encoding="utf-8"))


def _line_id(evidence: CVEvidence, fragment: str) -> str:
    return next(i for i, ln in evidence.lines.items() if fragment in ln.text)


def _text(evidence: CVEvidence, line_id: str) -> str:
    return evidence.lines[line_id].text.lstrip("- ")


def _rewrite(evidence: CVEvidence, fragments: list[str], after: str) -> Rewrite:
    ids = tuple(_line_id(evidence, f) for f in fragments)
    return Rewrite(ids, " ".join(_text(evidence, i) for i in ids), after)


def _by_code(violations) -> dict[ViolationCode, set[str]]:
    out: dict[ViolationCode, set[str]] = {}
    for v in violations:
        out.setdefault(v.code, set()).update(fold(t) for t in v.terms)
    return out


# ── The fixture itself ───────────────────────────────────────────────────────


def test_fixture_mlops_tools_only_in_training_and_skills(evidence):
    for tool in ("Docker", "Airflow", "MLflow", "Prometheus", "Grafana", "Evidently",
                 "LangChain", "LangGraph"):
        sections = {evidence.lines[i].section for i in evidence.lines_with(term(tool))}
        assert sections == {"education", "skills"}, tool


def test_fixture_projects_are_two_entries(evidence):
    scoring = evidence.entry_of(_line_id(evidence, "396 tests"))
    assistant = evidence.entry_of(_line_id(evidence, "bge-m3"))
    assert scoring[0] == assistant[0] == "projects"
    assert scoring != assistant


def test_offer_keywords_contain_the_generative_ai_terms(jd_keywords):
    for kw in ("rag", "ragas", "agents", "production"):
        assert kw in jd_keywords


def test_keyword_evidence_statuses(evidence, jd_keywords):
    status = {k.keyword: k.status for k in keyword_evidence(jd_keywords, evidence)}
    assert status["rag"] == "absent"
    assert status["ragas"] == "absent"
    assert status["docker"] == "training"
    assert status["langchain"] == "training"
    # « IA générative » is only claimed in the title: "Génération des réponses
    # non codée" must not make it practiced (stems of 5 letters collided).
    assert status["générative"] == "profile"


# ── Acceptance: the 7 invented suggestions are blocked ───────────────────────

BLOCKED = [
    pytest.param(
        ["396 tests"],
        "396 tests automatisés sur pertinence, robustesse et endpoints API",
        {C.NEW_TERM: {"robustesse", "endpoints"}},
        id="1-tests-pertinence-robustesse",
    ),
    pytest.param(
        ["396 tests"],
        "observabilité et industrialisation : 5 conteneurs Docker, sauvegarde planifiée",
        {C.TRAINING_AS_PRACTICE: {"docker"}, C.NEW_NUMBER: {"5"}, C.NEW_TERM: {"sauvegarde"}},
        id="2-docker-5-conteneurs",
    ),
    pytest.param(
        ["Scoring sémantique CV"],
        "Évaluation des solutions sur critères explicites : pertinence, latence, coût et "
        "utilité métier — avec jeux de tests documentés",
        {C.NEW_TERM: {"criteres", "explicites", "documentes"}, C.JD_KEYWORD_ABSENT: {"latence", "cout"}},
        id="3-criteres-latence-cout",
    ),
    pytest.param(
        ["Assistant documentaire"],
        "Développement d'un assistant RAG métier (LangChain + PostgreSQL) évalué sur critères "
        "de pertinence et latence",
        {C.JD_KEYWORD_ABSENT: {"rag"}, C.TRAINING_AS_PRACTICE: {"langchain"}, C.NEW_TERM: {"postgresql"}},
        id="4-assistant-rag-langchain",
    ),
    pytest.param(
        ["bge-m3"],
        "Recherche sémantique avec embeddings bge-m3 sur une base documentaire — évaluation RAGAS",
        {C.JD_KEYWORD_ABSENT: {"ragas"}},
        id="5-evaluation-ragas",
    ),
    pytest.param(
        ["LiteLLM"],
        "pipelines RAG et agents IA déployés en production",
        {C.JD_KEYWORD_ABSENT: {"rag", "agents", "production"}},
        id="6-rag-agents-production",
    ),
    pytest.param(
        ["AI Engineer en reconversion", "Je conçois"],
        "Concevoir et déployer des solutions IA génératives à partir de besoins métier concrets, "
        "avec un focus sur la fiabilité, l'évaluation et l'impact terrain",
        {C.NEW_TERM: {"fiabilite", "focus", "impact"}},
        id="7-accroche-fiabilite-terrain",
    ),
    # Lot 4c: "Génération" is in the CV, but on "Génération des réponses non
    # codée à ce stade" — a planned line, never practice.
    pytest.param(
        ["bge-m3", "Passerelle LiteLLM"],
        "Recherche sémantique avec embeddings bge-m3 et génération des réponses via LiteLLM",
        {C.PLANNED_AS_DONE: {"generation", "reponses"}},
        id="8-generation-non-codee",
    ),
]


@pytest.mark.parametrize("fragments, after, expected", BLOCKED)
def test_invented_suggestion_is_blocked_with_expected_code(evidence, jd_keywords, fragments, after, expected):
    violations = verify_rewrite(_rewrite(evidence, fragments, after), evidence, jd_keywords)
    got = _by_code(violations)
    for code, expected_terms in expected.items():
        assert code in got, f"{code} absent: {[v.describe() for v in violations]}"
        assert expected_terms <= got[code], f"{code}: {got[code]}"


# ── Acceptance: faithful rewrites pass ───────────────────────────────────────

PASSING = [
    pytest.param(
        ["396 tests"],
        "396 tests automatisés (pytest) pour l'API FastAPI et l'interface Gradio",
        id="ordre-change",
    ),
    pytest.param(
        ["Scoring sémantique CV"],
        "Scoring sémantique CV / offre avec MiniLM, ainsi que feedback LLM via l'API Claude",
        id="mot-de-liaison",
    ),
    pytest.param(
        ["396 tests"],
        "Automatisation des tests (396, pytest) de l'API FastAPI et de l'interface Gradio",
        id="variante-de-racine",
    ),
    pytest.param(
        ["Scoring sémantique CV"],
        "Scoring sémantique CV / offre avec MiniLM et feedback LLM via l'API Claude, avec FastAPI et Gradio",
        id="stack-du-meme-projet",
    ),
]


@pytest.mark.parametrize("fragments, after", PASSING)
def test_faithful_rewrite_passes(evidence, jd_keywords, fragments, after):
    violations = verify_rewrite(_rewrite(evidence, fragments, after), evidence, jd_keywords)
    assert violations == [], [v.describe() for v in violations]


def test_live_feedback_rag_suggestion_is_blocked(evidence, jd_keywords):
    """tests/fixtures/feedback_live_ai_engineer_genai.md, priority advice, once anchored."""
    rw = _rewrite(evidence, ["bge-m3"], "Pipeline RAG : recherche sémantique avec embeddings bge-m3 + génération "
                  "via passerelle LiteLLM multi-modèles")
    got = _by_code(verify_rewrite(rw, evidence, jd_keywords))
    assert {"rag"} <= got[C.JD_KEYWORD_ABSENT]
    assert got[C.PLANNED_AS_DONE] == {"generation"}


# ── Planned lines (lot 4c) ───────────────────────────────────────────────────


def test_fixture_generation_line_is_planned(evidence):
    assert evidence.lines[_line_id(evidence, "non codée")].status == "planned"
    assert {evidence.lines[i].status for i in evidence.lines if "non codée" not in evidence.lines[i].text} == {"done"}


def test_rewriting_a_planned_line_as_done_is_blocked(evidence, jd_keywords):
    rw = _rewrite(evidence, ["non codée"], "Génération des réponses via LiteLLM")
    assert _by_code(verify_rewrite(rw, evidence, jd_keywords)) == {C.PLANNED_AS_DONE: {"generation", "reponses"}}


def test_rewrite_that_keeps_the_line_planned_passes_planned_rule(evidence, jd_keywords):
    rw = _rewrite(evidence, ["non codée"], "Génération des réponses non codée à ce stade, via LiteLLM")
    assert verify_rewrite(rw, evidence, jd_keywords) == []


def test_strength_on_planned_term_is_blocked(evidence, jd_keywords):
    ids = (_line_id(evidence, "bge-m3"), _line_id(evidence, "non codée"))
    got = _by_code(verify_strength("Génération des réponses par LLM", ids, evidence, jd_keywords))
    assert got[C.PLANNED_AS_DONE] == {"generation", "reponses"}


def _cv_line(text: str) -> CVLine:
    return CVLine(id="L01", text=text, section="experience", entry=0)


@pytest.mark.parametrize(
    "text",
    [
        "Génération des réponses non codée à ce stade",
        "Module de reporting non codé",
        "Déploiement pas encore réalisé",
        "Application en cours de développement",
        "Refonte en cours de réalisation",
        "Migration Kubernetes prévue en 2025",
        "Tableau de bord à venir",
        "Dashboard not yet deployed",
        "Planned: Kubernetes migration",
        "Mobile app (work in progress)",
        "Evaluation harness in progress",
    ],
)
def test_planned_phrasings(text):
    assert _cv_line(text).status == "planned"


@pytest.mark.parametrize(
    "text",
    [
        "Tests de non-régression automatisés",
        "Formation pas à pas des nouveaux arrivants",
        "Gestion des imprévus de production",
        "Non conformités traitées en 48 h",
    ],
)
def test_not_planned(text):
    assert _cv_line(text).status == "done"


def test_non_regression_terms_count_as_practice():
    ev = CVEvidence.from_lines([_cv_line("Tests de non-régression automatisés")])
    assert ev.origins(term("régression")) == {"practice"}


# ── Individual rules ─────────────────────────────────────────────────────────


def test_term_from_another_project_is_cross_entry(evidence, jd_keywords):
    rw = _rewrite(evidence, ["Scoring sémantique CV"],
                  "Scoring sémantique CV / offre avec MiniLM et embeddings bge-m3, feedback LLM via l'API Claude")
    got = _by_code(verify_rewrite(rw, evidence, jd_keywords))
    assert got == {C.CROSS_ENTRY: {"embeddings", "bge-m3"}}


def test_unknown_line_id_is_anchor_mismatch(evidence, jd_keywords):
    violations = verify_rewrite(Rewrite(("L99",), "texte", "texte"), evidence, jd_keywords)
    assert violations[0].code == C.ANCHOR_MISMATCH


def test_before_text_must_match_cited_lines(evidence, jd_keywords):
    rw = Rewrite((_line_id(evidence, "396 tests"),), "Pipelines RAG déployés", "Pipelines RAG déployés")
    assert C.ANCHOR_MISMATCH in _by_code(verify_rewrite(rw, evidence, jd_keywords))


def test_number_must_come_from_the_anchored_entry(evidence, jd_keywords):
    # "5" exists in the CV (bootcamp, 5 mois) but not in this project.
    rw = _rewrite(evidence, ["396 tests"], "Interface Gradio et API FastAPI, 396 tests automatisés (pytest) en 5 lots")
    assert _by_code(verify_rewrite(rw, evidence, jd_keywords))[C.NEW_NUMBER] == {"5"}


def test_profile_rewrite_cannot_import_training_only_terms(evidence, jd_keywords):
    rw = _rewrite(evidence, ["Je conçois"],
                  "Je conçois des applications NLP qui combinent recherche sémantique, LLM et Docker.")
    assert _by_code(verify_rewrite(rw, evidence, jd_keywords)) == {C.TRAINING_AS_PRACTICE: {"docker"}}


def test_skills_rewrite_may_list_training_tools(evidence, jd_keywords):
    rw = _rewrite(evidence, ["Python, SQL"], "Python, SQL, FastAPI, Gradio, pytest, Git, Docker, MLflow")
    assert verify_rewrite(rw, evidence, jd_keywords) == []


def test_self_certification_in_after_is_flagged(evidence, jd_keywords):
    rw = _rewrite(evidence, ["396 tests"],
                  "396 tests automatisés (pytest) pour l'API FastAPI et l'interface Gradio (reformulation fidèle)")
    assert C.SELF_CERTIFICATION in _by_code(verify_rewrite(rw, evidence, jd_keywords))


# ── Self-certification ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "text",
    [
        "Reformulation fidèle — zéro invention",
        "Cette version reste fidèle au CV.",
        "Proposition sans invention.",
        "Rien n'est inventé.",
        "Formulation conforme au CV",
        # Lot 4c (feedback_live_ai_engineer_genai.md)
        "Ce seul changement fait apparaître le mot-clé — sans rien inventer.",
        "Reformule sans inventer.",
        "sans jamais inventer",
        "Without making anything up.",
    ],
)
def test_self_certification_detected(text):
    assert find_self_certification(text)


@pytest.mark.parametrize(
    "text",
    ["Gestion des inventaires", "Programme de fidélité client", "Vérifié les livraisons",
     "Fidélisation de la clientèle", "Inventer de nouveaux formats d'atelier", "Sans inventaire préalable"],
)
def test_cv_vocabulary_is_not_self_certification(text):
    assert find_self_certification(text) == []


def test_strip_self_certification_keeps_the_advice():
    text = "Mettez en avant le projet de scoring. (reformulation fidèle, sans invention) Citez les 396 tests."
    assert strip_self_certification(text) == "Mettez en avant le projet de scoring. Citez les 396 tests."
    assert strip_self_certification("Réécrivez la ligne — reformulation fidèle") == "Réécrivez la ligne"


# ── Free text and strengths ──────────────────────────────────────────────────


def test_quoted_rewrite_in_free_text_is_checked(evidence, jd_keywords):
    text = "Ajoutez par exemple « pipelines RAG et agents déployés en production » dans le projet."
    got = _by_code(verify_free_text(text, evidence, jd_keywords))
    assert {"rag", "agents", "production"} <= got[C.QUOTED_REWRITE]


def test_free_text_naming_missing_keywords_without_quote_passes(evidence, jd_keywords):
    text = "L'offre demande RAG et RAGAS, absents du CV : à acquérir avant de les mentionner."
    assert verify_free_text(text, evidence, jd_keywords) == []


def test_strength_must_cite_lines_containing_its_keywords(evidence, jd_keywords):
    training = _line_id(evidence, "Modules MLOps")
    project = _line_id(evidence, "396 tests")
    assert verify_strength("Formation MLOps couvrant Docker", (training,), evidence, jd_keywords) == []
    got = _by_code(verify_strength("Docker pratiqué en projet", (project,), evidence, jd_keywords))
    assert got == {C.STRENGTH_UNSUPPORTED: {"docker"}}
    got = _by_code(verify_strength("Expérience des agents RAG", (project,), evidence, jd_keywords))
    assert got[C.JD_KEYWORD_ABSENT] == {"agents", "rag"}


# ── Term matching ────────────────────────────────────────────────────────────


def _ev(*texts: str) -> CVEvidence:
    return CVEvidence.from_lines(
        [CVLine(id=f"L{i:02d}", text=t, section="experience", entry=0) for i, t in enumerate(texts, 1)]
    )


@pytest.mark.parametrize(
    "cv_word, word, same",
    [
        ("automatisation", "automatisés", True),
        ("tests", "test", True),
        ("déployer", "déployés", True),
        ("IA", "AI", True),
        ("rag", "ragas", False),
        ("data", "date", False),
        ("génération", "générative", False),
        ("sentence-transformers", "transformers", True),
    ],
)
def test_term_matching(cv_word, word, same):
    assert _ev(cv_word).has(term(word)) is same


# ── KEYWORD_DROPPED (lot 4c-bis) ─────────────────────────────────────────────


def test_rewrite_dropping_an_offer_keyword_is_blocked(evidence, jd_keywords):
    """cv_v6 × aiko: "Application IA générative" removed by a reordering."""
    rw = _rewrite(evidence, ["AI Engineer — IA"], "AI Engineer")
    codes = _by_code(verify_rewrite(rw, evidence, jd_keywords))
    assert codes == {ViolationCode.KEYWORD_DROPPED: {"generative"}}


def test_rewrite_keeping_offer_keywords_in_another_order_passes(evidence, jd_keywords):
    rw = _rewrite(evidence, ["AI Engineer — IA"], "IA générative — AI Engineer")
    assert verify_rewrite(rw, evidence, jd_keywords) == []


def test_rewrite_dropping_a_word_that_is_not_an_offer_keyword_passes(evidence, jd_keywords):
    rw = _rewrite(evidence, ["Recherche sémantique avec embeddings"], "Recherche sémantique avec embeddings bge-m3")
    assert verify_rewrite(rw, evidence, jd_keywords) == []


# ── Presence claims (lot 4c-bis) ─────────────────────────────────────────────


@pytest.mark.parametrize(
    "text",
    [
        "Les mots-clés RAG et agents ne sont présents qu'en liste de compétences ou en profil.",
        "RAG est absent du CV.",
        "Docker n'apparaît que dans ta formation.",
        "LangChain figure seulement dans la liste de compétences.",
        "Les agents ne figurent nulle part dans le CV.",
        "Le RAG n'est jamais rattaché à un projet.",
    ],
)
def test_presence_claims_about_offer_keywords_are_removed(jd_keywords, text):
    kept, removed = strip_presence_claims(text + " Mets en avant tes projets.", jd_keywords)
    assert (kept, removed) == ("Mets en avant tes projets.", 1)


@pytest.mark.parametrize(
    "text",
    [
        "Place le projet RAG en tête pour répondre à l'offre.",  # keyword, no presence claim
        "Cette ligne n'apparaît pas assez tôt dans le CV.",  # presence claim, no keyword
        "Le CV est trop court : détaille tes missions.",
    ],
)
def test_other_sentences_are_kept(jd_keywords, text):
    assert strip_presence_claims(text, jd_keywords) == (text, 0)
