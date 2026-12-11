"""Tests of the verified AI feedback (lot 4c).

A fake client returns `FeedbackReport` objects from `messages.parse`, so the
whole flow runs offline: first call, verification, single regeneration,
removal, rendering, budget and logs.
"""

import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import anthropic
import httpx2
import pydantic
import pytest

from src.core.budget_guard import BudgetGuard
from src.core.schemas import (
    CriterionResult,
    CVLine,
    FeedbackReport,
    ImprovementItem,
    NormalizedCV,
    PriorityAdvice,
    RewriteItem,
    ScoreBreakdown,
    ScoringResult,
    StrengthItem,
)
from src.services import claude_feedback
from src.services.cv_evidence import CVEvidence
from src.services.claude_feedback import ClaudeBudgetExceeded, ClaudeFeedback, ClaudeServiceError

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _isolated_budget_guard(tmp_path, monkeypatch):
    """Isole le BudgetGuard partagé (fichier + état) entre chaque test."""
    guard = BudgetGuard(limit=300, path=tmp_path / "claude_quota.json")
    monkeypatch.setattr(claude_feedback, "budget_guard", guard)
    yield guard


# ── CV and report builders ───────────────────────────────────────────────────

_LINES = [
    ("header", "Sam Leroy", 0),
    ("header", "AI Engineer — IA générative", 0),
    ("summary", "Je conçois des applications NLP qui combinent recherche sémantique et LLM.", 0),
    ("projects", "ATS CV Scorer — scoring sémantique de CV", 0),
    ("projects", "- Scoring sémantique CV / offre avec MiniLM et feedback LLM via l'API Claude", 0),
    ("projects", "- Interface Gradio et API FastAPI, 396 tests automatisés (pytest)", 0),
    ("projects", "Assistant documentaire — recherche sémantique", 1),
    ("projects", "- Recherche sémantique avec embeddings bge-m3 sur une base documentaire", 1),
    ("projects", "- Passerelle LiteLLM vers plusieurs modèles de langage", 1),
    ("projects", "- Génération des réponses non codée à ce stade", 1),
    ("education", "Bootcamp Machine Learning Engineer — École fictive (5 mois)", 0),
    ("education", "- Modules MLOps : Docker, Airflow, MLflow, Prometheus, Grafana", 0),
    ("skills", "Python, SQL, FastAPI, Gradio, pytest, Docker, LangChain", 0),
]
L = {text.split()[0] if not text.startswith("-") else text.split()[1]: f"L{i:02d}" for i, (_, text, _) in enumerate(_LINES, 1)}

OFFER = (
    "AI Engineer IA générative chez NovaData. Concevoir des pipelines RAG et des agents. "
    "Docker, Prometheus, Grafana. RAG en production, évaluation RAGAS, latence et coût."
)


def _make_parsed_cv() -> NormalizedCV:
    return NormalizedCV(
        raw_text="\n".join(t for _, t, _ in _LINES),
        sections={"experience": "..."},
        skills_flat=["python", "docker"],
        experience_years=3.0,
        section_lines=[
            CVLine(id=f"L{i:02d}", text=t, section=s, entry=e) for i, (s, t, e) in enumerate(_LINES, 1)
        ],
    )


def _line(n: int) -> str:
    return _LINES[n - 1][1].lstrip("- ")


def _rw(n: int, apres: str) -> RewriteItem:
    return RewriteItem(lignes=[f"L{n:02d}"], avant=_line(n), apres=apres)


# Rewrites of L06 (project #1) and L08 (project #2).
GOOD_RW = _rw(6, "396 tests automatisés (pytest) pour l'API FastAPI et l'interface Gradio")
GOOD_RW_2 = _rw(8, "Recherche sémantique sur une base documentaire avec embeddings bge-m3")
BAD_RW = _rw(6, "396 tests automatisés sur la robustesse des endpoints, déployés avec Docker")


def _report(
    rewrite: RewriteItem = GOOD_RW,
    advice: RewriteItem = GOOD_RW_2,
    advice_constat: str = "Mets en avant la recherche sémantique du projet documentaire.",
    strengths: list[StrengthItem] | None = None,
) -> FeedbackReport:
    return FeedbackReport(
        points_forts=strengths
        or [
            StrengthItem(texte="Projet de scoring sémantique avec MiniLM et API FastAPI", lignes=["L05", "L06"]),
            StrengthItem(texte="Formation MLOps couvrant Docker et Prometheus", lignes=["L12"]),
        ],
        points_a_ameliorer=[
            ImprovementItem(type="reformulation", constat="Ordonne la ligne de tests autour de l'API.", reformulation=rewrite),
            ImprovementItem(type="hors_cv", mots_cles=["RAG", "RAGAS"], constat="L'offre demande RAG et RAGAS.",
                            action="Réaliser un projet RAG évalué avec RAGAS."),
            ImprovementItem(type="structure", constat="Place les projets avant la formation."),
        ],
        conseil_prioritaire=PriorityAdvice(constat=advice_constat, reformulation=advice),
    )


def _response(report: FeedbackReport, stop_reason: str = "end_turn", cache_write: int = 0, cache_read: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        parsed_output=report,
        stop_reason=stop_reason,
        usage=SimpleNamespace(
            input_tokens=3000, output_tokens=800,
            cache_creation_input_tokens=cache_write, cache_read_input_tokens=cache_read,
        ),
        _request_id="req_test",
    )


def _validation_error() -> pydantic.ValidationError:
    try:
        FeedbackReport.model_validate_json("{not json")
    except pydantic.ValidationError as exc:
        return exc
    raise AssertionError("unreachable")


def _make_scoring_result() -> ScoringResult:
    return ScoringResult(
        overall_score=72.5,
        breakdown=ScoreBreakdown(semantic_similarity=70.0, keyword_match=65.0, structure_completeness=80.0),
        matched_keywords=["python"],
        missing_keywords=["kubernetes"],
    )


def _make_sector_result() -> SimpleNamespace:
    return SimpleNamespace(
        profile_id="devops", job_title="DevOps Engineer", sector="Informatique & Digital", confidence=0.70, alternatives=[]
    )


def _make_criteria_results() -> list[CriterionResult]:
    return [
        CriterionResult(criterion_id="eval_formation", label="Formation informatique", weight=15, required=True,
                        score=0, evidence=["Aucune formation détectée"], weighted_score=0.0),
        CriterionResult(criterion_id="eval_experience", label="Expérience professionnelle", weight=20, required=True,
                        score=100, evidence=["2 expérience(s) détectée(s)"], weighted_score=20.0),
        CriterionResult(criterion_id="eval_projects", label="Projets documentés", weight=15, required=False,
                        score=0, evidence=["Aucun projet documenté"], weighted_score=0.0),
    ]


def _run(side_effect, sector=True, cv=None, method="generate_result", **kwargs):
    """Run the feedback against a fake client; return (result, fake client)."""
    with patch("src.services.claude_feedback.anthropic.Anthropic") as mock_anthropic:
        client = MagicMock()
        client.messages.parse.side_effect = side_effect
        mock_anthropic.return_value = client
        cf = ClaudeFeedback(api_key="sk-test")
        result = getattr(cf, method)(
            cv or _make_parsed_cv(),
            OFFER,
            _make_scoring_result(),
            sector_result=_make_sector_result() if sector else None,
            criteria_results=_make_criteria_results() if sector else None,
            **kwargs,
        )
    return result, client


def _user_msg(client, call: int = 0) -> str:
    content = client.messages.parse.call_args_list[call].kwargs["messages"][0]["content"]
    return content if isinstance(content, str) else content[0]["text"]


# ── The 6 scenarios of the plan ──────────────────────────────────────────────


class TestFlow:
    def test_clean_feedback_is_one_call(self, _isolated_budget_guard):
        result, client = _run([_response(_report())])
        assert client.messages.parse.call_count == 1
        assert _isolated_budget_guard.get_remaining() == 299
        assert result.report.suggestions_retirees == 0
        assert result.report.regeneration is False
        assert result.stats.rewrites_verified == result.stats.rewrites_final == 2
        assert "retirée" not in result.markdown

    def test_violation_corrected_by_one_regeneration(self, _isolated_budget_guard):
        result, client = _run([_response(_report(rewrite=BAD_RW)), _response(_report())])
        assert client.messages.parse.call_count == 2
        assert _isolated_budget_guard.get_remaining() == 298  # regeneration counted
        second = client.messages.parse.call_args_list[1].kwargs
        roles = [m["role"] for m in second["messages"]]
        assert roles == ["user", "assistant", "user"]
        assert second["messages"][1]["content"] == _report(rewrite=BAD_RW).model_dump_json()
        request = second["messages"][2]["content"]
        assert "points_a_ameliorer[0]" in request
        assert "NEW_TERM" in request and "robustesse" in request
        assert "TRAINING_AS_PRACTICE" in request and "Docker" in request
        assert "hors_cv" in request
        assert second["output_format"] is FeedbackReport
        assert result.report.regeneration is True
        assert result.report.suggestions_retirees == 0
        assert result.stats.first_flagged == 1 and result.stats.final_flagged == 0

    def test_persistent_violation_is_removed_with_footer(self):
        result, client = _run([_response(_report(rewrite=BAD_RW))] * 2)
        assert client.messages.parse.call_count == 2
        assert "robustesse" not in result.markdown
        assert result.report.suggestions_retirees == 1
        assert result.stats.rewrites_final == 2 and result.stats.rewrites_verified == 1
        assert result.markdown.rstrip().endswith(
            "_1 suggestion retirée : elle attribuait au CV des éléments qu'il ne contient pas._"
        )

    def test_strength_violation_removes_the_strength_without_regeneration(self, _isolated_budget_guard):
        strengths = [
            StrengthItem(texte="Projet de scoring sémantique avec MiniLM et API FastAPI", lignes=["L05", "L06"]),
            # Docker is in the CV, but not on the cited line: STRENGTH_UNSUPPORTED.
            StrengthItem(texte="Tests automatisés et conteneurs Docker", lignes=["L06"]),
        ]
        result, client = _run([_response(_report(strengths=strengths))])
        assert client.messages.parse.call_count == 1
        assert _isolated_budget_guard.get_remaining() == 299
        assert result.report.regeneration is False
        assert [s.texte for s in result.report.points_forts] == [strengths[0].texte]
        assert result.stats.strengths_removed == 1
        # A strength is not a suggestion: no footer.
        assert result.report.suggestions_retirees == 0
        assert "retirée" not in result.markdown

    def test_strength_violation_sent_when_a_suggestion_forces_the_regeneration(self):
        strengths = [StrengthItem(texte="Tests automatisés et conteneurs Docker", lignes=["L06"])]
        _, client = _run([_response(_report(rewrite=BAD_RW, strengths=strengths)), _response(_report())])
        request = client.messages.parse.call_args_list[1].kwargs["messages"][2]["content"]
        assert "points_forts[0]" in request and "STRENGTH_UNSUPPORTED" in request

    def test_quota_exhausted_before_regeneration(self, _isolated_budget_guard):
        for _ in range(_isolated_budget_guard.limit - 1):
            assert _isolated_budget_guard.check_and_increment()
        result, client = _run([_response(_report(rewrite=BAD_RW))])
        assert client.messages.parse.call_count == 1
        assert _isolated_budget_guard.get_remaining() == 0
        assert result.stats.regen_skipped_budget
        assert result.report.suggestions_retirees == 1
        assert "robustesse" not in result.markdown

    def test_self_certification_stripped_without_regeneration(self):
        rw = _rw(6, "396 tests automatisés (pytest) pour l'API FastAPI et l'interface Gradio (reformulation fidèle)")
        report = _report(rewrite=rw, advice_constat="Mets en avant la recherche sémantique — sans rien inventer.")
        result, client = _run([_response(report)])
        assert client.messages.parse.call_count == 1
        assert result.report.suggestions_retirees == 0
        md = result.markdown
        assert "fidèle" not in md and "inventer" not in md
        assert "l'interface Gradio »" in md
        assert "Mets en avant la recherche sémantique" in md
        assert result.stats.self_certifications == 2

    def test_invalid_json_twice_raises_service_error(self, _isolated_budget_guard):
        with pytest.raises(ClaudeServiceError, match="inexploitable"):
            _run([_validation_error(), _validation_error()])
        # Both calls were billed: no release.
        assert _isolated_budget_guard.get_remaining() == 298

    def test_invalid_json_then_valid_report(self):
        result, client = _run([_validation_error(), _response(_report())])
        assert client.messages.parse.call_count == 2
        # Nothing to show back: the same request is sent again.
        assert len(client.messages.parse.call_args_list[1].kwargs["messages"]) == 1
        assert result.stats.invalid_json == 1
        assert result.report.regeneration is True

    @pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
    def test_cut_or_refused_output_counts_as_invalid_json(self, stop_reason):
        with pytest.raises(ClaudeServiceError):
            _run([_response(_report(), stop_reason)] * 2)

    def test_regeneration_invalid_keeps_first_report_verified(self):
        result, _ = _run([_response(_report(rewrite=BAD_RW)), _validation_error()])
        assert result.report.suggestions_retirees == 1
        assert "robustesse" not in result.markdown

    def test_quota_released_on_api_error(self, _isolated_budget_guard):
        request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        error = anthropic.RateLimitError("rate limited", response=httpx2.Response(429, request=request), body=None)
        with pytest.raises(ClaudeServiceError, match="surchargé"):
            _run([error])
        assert _isolated_budget_guard.get_remaining() == 300

    def test_api_error_on_regeneration_releases_its_slot_and_keeps_first_report(self, _isolated_budget_guard):
        request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        error = anthropic.APIStatusError("server error", response=httpx2.Response(500, request=request), body=None)
        result, _ = _run([_response(_report(rewrite=BAD_RW)), error])
        assert _isolated_budget_guard.get_remaining() == 299
        assert result.stats.regen_failed and result.report.regeneration is False
        assert result.report.suggestions_retirees == 1

    def test_generic_branch_uses_same_schema_and_verification(self):
        result, client = _run([_response(_report(rewrite=BAD_RW))] * 2, sector=False)
        kwargs = client.messages.parse.call_args_list[0].kwargs
        assert kwargs["output_format"] is FeedbackReport
        msg = _user_msg(client)
        assert "Métier de référence" not in msg
        assert "## CV (lignes numérotées)" in msg
        assert result.report.suggestions_retirees == 1

    def test_removed_priority_advice_is_replaced_by_first_verified_rewrite(self):
        bad_advice = _rw(8, "Pipeline RAG avec embeddings bge-m3 sur une base documentaire")
        result, _ = _run([_response(_report(advice=bad_advice))] * 2)
        advice = result.report.conseil_prioritaire
        assert advice is not None and advice.reformulation == GOOD_RW
        assert not any(it.type == "reformulation" for it in result.report.points_a_ameliorer)

    def test_no_verifiable_advice(self):
        bad_advice = _rw(8, "Pipeline RAG avec embeddings bge-m3 sur une base documentaire")
        result, _ = _run([_response(_report(rewrite=BAD_RW, advice=bad_advice))] * 2)
        assert result.report.conseil_prioritaire is None
        assert "Aucun conseil vérifiable" in result.markdown
        assert "2 suggestions retirées : elles attribuaient" in result.markdown

    def test_generate_feedback_returns_markdown(self):
        md, _ = _run([_response(_report())], method="generate_feedback")
        assert isinstance(md, str) and "### 1. Points forts" in md

    def test_iter_feedback_yields_stages(self):
        with patch("src.services.claude_feedback.anthropic.Anthropic") as mock_anthropic:
            client = MagicMock()
            client.messages.parse.side_effect = [_response(_report(rewrite=BAD_RW)), _response(_report())]
            mock_anthropic.return_value = client
            stages = [
                p.stage for p in ClaudeFeedback(api_key="sk-test").iter_feedback(
                    _make_parsed_cv(), OFFER, _make_scoring_result()
                )
            ]
        assert stages == ["drafting", "verifying", "regenerating", "done"]

    def test_log_has_codes_and_counters_only(self, caplog):
        with caplog.at_level(logging.INFO, logger="src.services.claude_feedback"):
            _run([_response(_report(rewrite=BAD_RW))] * 2)
        line = next(r.getMessage() for r in caplog.records if "verify" in r.getMessage())
        assert "first=1 final=1 dropped=1 regen=True" in line
        assert "NEW_TERM" in line
        for cv_word in ("robustesse", "Gradio", "Sam", "Leroy", "bge-m3", "Docker"):
            assert cv_word not in line


# ── Rendering ────────────────────────────────────────────────────────────────


class TestRendering:
    def test_rendered_feedback_has_no_emoji_even_when_claude_writes_some(self):
        from src.core.emoji import find_emoji

        strengths = [
            StrengthItem(texte="🚀 Projet de scoring sémantique avec MiniLM et API FastAPI ✅", lignes=["L05", "L06"]),
        ]
        result, _ = _run([_response(_report(advice_constat="📌 Mets en avant la recherche sémantique.",
                                            strengths=strengths))])
        md = result.markdown
        assert find_emoji(md) == []
        assert "- Projet de scoring sémantique avec MiniLM et API FastAPI _(projet)_" in md
        assert "Mets en avant la recherche sémantique." in md
        # Typographic marks are kept.
        assert "✓ _Vérifié automatiquement" in md

    def test_section_titles_are_plain_and_in_sentence_case(self):
        result, _ = _run([_response(_report())])
        titles = [line for line in result.markdown.splitlines() if line.startswith("#")]
        assert titles == [
            "### 1. Points forts",
            "### 2. Points à améliorer",
            "#### À acquérir (hors CV)",
            "### 3. Conseil prioritaire",
        ]

    def test_reference_markdown(self):
        result, _ = _run([_response(_report())])
        md = result.markdown
        assert md.index("### 1. Points forts") < md.index("### 2. Points à améliorer") < md.index(
            "### 3. Conseil prioritaire"
        )
        assert "- Projet de scoring sémantique avec MiniLM et API FastAPI _(projet)_" in md
        assert "- Formation MLOps couvrant Docker et Prometheus _(formation)_" in md
        assert f"**Avant :** « {_line(6)} »" in md
        assert "**Après :** « 396 tests automatisés (pytest) pour l'API FastAPI et l'interface Gradio »" in md
        assert md.count("✓ _Vérifié automatiquement : n'ajoute aucun terme, chiffre ou outil absent") == 2
        assert "#### À acquérir (hors CV)" in md
        # hors_cv: the finding is the system's facts, Claude's constat is not shown.
        assert "- le mot « RAG » est absent du CV ; le mot « RAGAS » est absent du CV → Réaliser un projet RAG évalué avec RAGAS." in md
        assert "L'offre demande RAG et RAGAS." not in md
        assert "- Place les projets avant la formation." in md

    def test_badge_only_on_rewrites_that_passed(self):
        result, _ = _run([_response(_report(rewrite=BAD_RW))] * 2)
        assert result.markdown.count("✓ _Vérifié automatiquement") == 1

    def test_avant_text_is_not_counted(self):
        long_line = " ".join(["Gestion des commandes et des stocks"] * 30)
        cv = _make_parsed_cv()
        cv.section_lines[5] = cv.section_lines[5].model_copy(update={"text": long_line})
        rw = RewriteItem(lignes=["L06"], avant=long_line, apres="Gestion des stocks et des commandes")
        result, _ = _run([_response(_report(rewrite=rw))], cv=cv)
        assert result.report.suggestions_retirees == 0
        assert result.stats.trimmed == 0
        assert claude_feedback._display_words(result.report) < 100

    def test_word_limit_cut_order(self):
        """Kept: advice, first strength, off-CV actions, rewrites, other strengths, structure."""
        long = "Place les projets avant la formation et détaille chaque projet " * 6  # 60 words
        report = _report(strengths=[
            StrengthItem(texte="Projet de scoring sémantique avec MiniLM et API FastAPI " * 4, lignes=["L05", "L06"]),
            StrengthItem(texte="Formation MLOps couvrant Docker et Prometheus " * 6, lignes=["L12"]),
        ])
        report.points_a_ameliorer = [
            ImprovementItem(type="reformulation", constat=long * 3, reformulation=GOOD_RW),
            ImprovementItem(type="structure", constat=long),
            ImprovementItem(type="hors_cv", mots_cles=["RAG"], action="Réaliser un projet RAG évalué. " * 8),
            ImprovementItem(type="structure", constat=long),
        ]
        result, _ = _run([_response(report)])
        r = result.report
        # Both structure items, then the second strength, then the rewrite go first.
        assert [it.type for it in r.points_a_ameliorer] == ["hors_cv"]
        assert len(r.points_forts) == 1 and r.conseil_prioritaire is not None
        assert r.elements_non_affiches == result.stats.trimmed == 4
        assert claude_feedback._display_words(r) <= 250
        assert result.markdown.rstrip().endswith("_4 éléments non affichés (limite de longueur)._")

    def test_section_2_cut_for_length_never_says_nothing_verifiable(self):
        long = "Place les projets avant la formation et détaille chaque projet " * 24
        report = _report()
        report.points_a_ameliorer = [ImprovementItem(type="structure", constat=long)]
        result, _ = _run([_response(report)])
        md = result.markdown
        assert "Aucun point à améliorer vérifiable" not in md
        section_2 = md.split("### 2. Points à améliorer")[1].split("### 3.")[0]
        assert "_1 élément non affiché (limite de longueur)._" in section_2
        assert md.count("non affiché") == 1

    def test_priority_advice_repeating_a_rewrite_is_shown_once(self):
        report = _report(rewrite=GOOD_RW, advice=GOOD_RW.model_copy(update={"lignes": ["6"]}))
        result, _ = _run([_response(report)])
        assert [it.type for it in result.report.points_a_ameliorer] == ["hors_cv", "structure"]
        assert result.stats.duplicates_removed == 1
        assert result.markdown.count("**Après :** « 396 tests automatisés (pytest)") == 1
        assert result.report.suggestions_retirees == 0

    def test_displayed_text_is_at_most_250_words(self):
        long = "Ordonne la ligne de tests autour de l'API " * 12
        report = _report()
        report.points_a_ameliorer = [
            ImprovementItem(type="structure", constat=long) for _ in range(4)
        ]
        result, _ = _run([_response(report)])
        assert claude_feedback._display_words(result.report) <= 250
        assert result.stats.trimmed >= 1

    def test_multi_line_rewrite_rendered_on_one_line(self):
        rw = RewriteItem(lignes=["L04", "L05"], avant=f"{_LINES[3][1]}\n{_LINES[4][1]}",
                         apres="ATS CV Scorer — scoring sémantique CV / offre\n- Scoring avec MiniLM et feedback LLM via l'API Claude")
        result, _ = _run([_response(_report(rewrite=rw))])
        assert result.report.suggestions_retirees == 0
        assert ("**Après :** « ATS CV Scorer — scoring sémantique CV / offre / Scoring avec MiniLM et feedback LLM "
                "via l'API Claude »") in result.markdown

    def test_line_ids_are_normalised(self):
        report = _report(rewrite=RewriteItem(lignes=["6"], avant=_line(6), apres=GOOD_RW.apres))
        result, _ = _run([_response(report)])
        assert result.report.suggestions_retirees == 0


# ── What Claude receives ─────────────────────────────────────────────────────


class TestPrompt:
    def _msg(self, sector=True, **kwargs) -> str:
        _, client = _run([_response(_report())] * 2, sector=sector, **kwargs)
        return _user_msg(client)

    def test_cv_sent_as_numbered_lines_grouped_by_section(self):
        msg = self._msg()
        assert "L05 [projet #1] - Scoring sémantique CV / offre avec MiniLM" in msg
        assert "L11 [formation #1] Bootcamp Machine Learning Engineer" in msg
        assert "### Projet" in msg and "### Formation" in msg

    def test_planned_line_is_marked(self):
        assert "L10 [projet #2] - Génération des réponses non codée à ce stade (prévu, non réalisé)" in self._msg()

    def test_keyword_table_with_status(self):
        msg = self._msg()
        assert "| rag | ABSENT du CV | — |" in msg
        assert "| docker | formation seulement | L12, L13 |" in msg

    def test_company_name_excluded_from_keywords(self):
        assert "| novadata |" in self._msg()
        assert "| novadata |" not in self._msg(company="NovaData")

    def test_skills_tagged_by_origin(self):
        msg = self._msg()
        assert "## Compétences détectées dans le CV, par origine" in msg
        assert "- Citées en formation : " in msg and "docker" in msg.split("- Citées en formation : ")[1].split("\n")[0]

    def test_cv_lines_capped_at_6000_chars(self):
        cv = _make_parsed_cv()
        cv.section_lines = [CVLine(id=f"L{i:02d}", text="x" * 1000, section="projects", entry=0) for i in range(1, 9)]
        msg = self._msg(cv=cv)
        assert claude_feedback._CV_EXCERPT_MAX_CHARS >= 6000
        assert "L06 [projet #1]" in msg and "L07 [projet #1]" not in msg
        assert "(… 2 lignes non affichées)" in msg

    def test_lines_rebuilt_from_structured_fields_when_missing(self):
        cv = NormalizedCV(raw_text="x", summary="Data analyst confirmé")
        assert "L01 [profil] Data analyst confirmé" in self._msg(cv=cv)

    def test_system_prompt_contains_no_fabrication_rule(self):
        rule = claude_feedback._NO_FABRICATION_RULE
        assert rule in claude_feedback._SYSTEM_PROMPT
        assert "Une reformulation doit rester fidèle au CV" in rule
        assert "action hors CV (formation, projet à réaliser)" in rule
        assert "ne présente jamais le second comme une pratique" in rule

    def test_system_prompt_forbids_self_qualification(self):
        _, client = _run([_response(_report())])
        system = client.messages.parse.call_args.kwargs["system"]
        assert "ne qualifie jamais toi-même tes suggestions" in system[0]["text"]

    def test_first_message_is_cached_and_reused_by_the_regeneration(self):
        result, client = _run([
            _response(_report(rewrite=BAD_RW), cache_write=4800),
            _response(_report(), cache_read=4800),
        ])
        first, second = (c.kwargs["messages"] for c in client.messages.parse.call_args_list)
        block = first[0]["content"][0]
        assert block["cache_control"] == {"type": "ephemeral"}
        assert "## CV (lignes numérotées)" in block["text"]
        # Same prefix, byte for byte: the regeneration reads it from the cache.
        assert second[0] == first[0]
        assert "cache_control" not in str(second[1:])
        assert result.stats.cache_write_tokens == 4800
        assert result.stats.cache_read_tokens == 4800
        assert result.stats.input_tokens == 6000

    def test_rewrites_stay_in_the_cv_language(self):
        system = claude_feedback._SYSTEM_PROMPT
        assert "« avant » et « apres » : ils sont dans la langue du CV" in system
        assert "ne le traduit jamais" in system

    def test_rewrite_style_with_accepted_and_refused_example(self):
        msg = self._msg()
        assert "Style attendu d'une reformulation : réordonner les mots, condenser" in msg
        assert "accepté : « Inventaire mensuel, suivi des stocks et gestion des commandes fournisseurs »" in msg
        assert "refusé : « Pilotage rigoureux de la chaîne d'approvisionnement »" in msg

    def test_whole_sentence_lines_are_cited(self):
        msg = self._msg()
        assert "cite toutes les lignes de la phrase" in msg
        assert "jamais un fragment" in msg

    def test_instructions_forbid_self_qualification_and_planned_as_done(self):
        msg = self._msg()
        assert "Ne qualifie jamais tes suggestions" in msg
        assert "ne la présente jamais comme réalisée" in msg

    def test_sector_prompt_separates_cv_title_from_reference_profile(self):
        cv = _make_parsed_cv().model_copy(update={"job_title": "AI Engineer"})
        msg = self._msg(cv=cv)
        assert "**Intitulé figurant en tête du CV** : AI Engineer" in msg
        assert "**Métier de référence** : DevOps Engineer" in msg
        assert "ce n'est pas un intitulé écrit dans le CV" in msg

    def test_sector_prompt_lists_ko_criteria(self):
        msg = self._msg()
        assert "Formation informatique" in msg
        assert "Expérience professionnelle" not in msg
        assert "Projets documentés" in msg

    @pytest.mark.parametrize("sector", [True, False])
    def test_prompt_never_sends_detection_confidence(self, sector):
        msg = self._msg(sector=sector)
        assert "onfiance" not in msg
        assert "70%" not in msg and "70 %" not in msg

    @pytest.mark.parametrize("sector", [True, False])
    def test_prompt_details_score_with_scale_marks(self, sector):
        msg = self._msg(sector=sector)
        assert msg.startswith("## Score de compatibilité CV / offre : 72/100")
        assert "Proximité sémantique entre le CV et l'offre : 70/100" in msg
        assert "Mots-clés de l'offre absents du CV : kubernetes" in msg
        assert "80/100" not in msg
        assert f"à partir de {claude_feedback.MATCH_SCORE_MIN:g}" in msg


# ── Facts come from the system (lot 4c-bis) ──────────────────────────────────


class TestSystemFacts:
    def test_off_cv_finding_is_written_by_the_system(self):
        """Non-regression of cv_v6 × aiko: Claude said LLM was only listed, it is in a project."""
        report = _report()
        report.points_a_ameliorer[1] = ImprovementItem(
            type="hors_cv",
            mots_cles=["RAG", "LLM", "Docker"],
            constat="Les mots-clés RAG, LLM et Docker ne sont présents qu'en liste de compétences ou en profil.",
            action="Développe un projet RAG documenté.",
        )
        result, _ = _run([_response(report)])
        md = result.markdown
        assert ("- le mot « RAG » est absent du CV ; le mot « LLM » apparaît en projet et dans le profil ; "
                "le mot « Docker » n'apparaît qu'en formation et en liste de compétences "
                "→ Développe un projet RAG documenté.") in md
        assert "ne sont présents qu'en" not in md
        item = next(it for it in result.report.points_a_ameliorer if it.type == "hors_cv")
        assert item.constat == "" and item.faits[1] == "le mot « LLM » apparaît en projet et dans le profil"

    def test_planned_keyword_fact(self):
        facts = claude_feedback.keyword_facts(["génération"], CVEvidence.from_cv(_make_parsed_cv()))
        assert facts == ["le mot « génération » n'apparaît que sur une ligne prévue, non réalisée (en projet)"]

    def test_fact_is_about_the_word_not_the_capability(self):
        ev = CVEvidence.from_cv(_make_parsed_cv())
        assert claude_feedback.keyword_facts(["RAG"], ev) == ["le mot « RAG » est absent du CV"]
        assert claude_feedback.keyword_facts(["Docker"], ev) == [
            "le mot « Docker » n'apparaît qu'en formation et en liste de compétences"
        ]

    def test_multi_word_keyword_is_an_expression(self):
        facts = claude_feedback.keyword_facts(["cuisine indienne"], CVEvidence.from_cv(_make_parsed_cv()))
        assert facts == ["l'expression « cuisine indienne » est absente du CV"]

    def test_variants_with_the_same_root_are_one_fact(self):
        """Cuisinier and reconversion cases of recette 3: indienne / indiens, accompagner / accompagnement."""
        facts = claude_feedback.keyword_facts(
            ["indienne", "pakistanaise", "indiens", "accompagner", "pakistanais", "accompagnement", "équipe"],
            CVEvidence.from_cv(_make_parsed_cv()),
        )
        assert facts == [
            "les mots « indienne » et « indiens » sont absents du CV",
            "les mots « pakistanaise » et « pakistanais » sont absents du CV",
            "les mots « accompagner » et « accompagnement » sont absents du CV",
            "le mot « équipe » est absent du CV",
        ]

    def test_present_variants_are_one_fact(self):
        facts = claude_feedback.keyword_facts(["documentaire", "documentaires"], CVEvidence.from_cv(_make_parsed_cv()))
        assert facts == ["les mots « documentaire » et « documentaires » apparaissent en projet"]

    def test_first_spelling_given_is_kept(self):
        facts = claude_feedback.keyword_facts(["pytest", "Pytest"], CVEvidence.from_cv(_make_parsed_cv()))
        assert facts == ["le mot « pytest » apparaît en projet et en liste de compétences"]

    def test_presence_claims_in_claude_text_are_stripped(self):
        report = _report(advice_constat="Mets en avant la recherche sémantique. RAG n'apparaît nulle part dans ton CV.")
        report.points_a_ameliorer[0] = report.points_a_ameliorer[0].model_copy(update={
            "constat": "Docker n'est cité qu'en formation. Ordonne la ligne de tests autour de l'API.",
            "mots_cles": ["pytest"],
        })
        result, client = _run([_response(report)])
        md = result.markdown
        assert client.messages.parse.call_count == 1  # stripped, no regeneration
        assert "n'apparaît nulle part" not in md and "qu'en formation" not in md
        assert "- Ordonne la ligne de tests autour de l'API." in md
        assert "Mets en avant la recherche sémantique." in md
        assert "  - _Mots-clés de l'offre : le mot « pytest » apparaît en projet et en liste de compétences_" in md
        assert result.stats.presence_claims_stripped == 2

    def test_instructions_leave_keyword_presence_to_the_tool(self):
        msg = TestPrompt()._msg()
        assert "n'écris jamais toi-même dans « constat » ou « action » qu'un mot-clé est présent" in msg
        assert "« constat » vide" in msg
        assert "Un « apres » garde tous les mots-clés de l'offre présents dans son « avant »" in msg

    def test_keyword_dropped_forces_regeneration_with_word_limit_reminder(self):
        # "IA générative" (L02) is in the offer: dropping it is a violation.
        dropped = RewriteItem(lignes=["L02"], avant=_LINES[1][1], apres="AI Engineer")
        result, client = _run([_response(_report(advice=dropped)), _response(_report())])
        assert client.messages.parse.call_count == 2
        request = client.messages.parse.call_args_list[1].kwargs["messages"][2]["content"]
        assert "conseil_prioritaire : KEYWORD_DROPPED" in request
        assert "générative" in request
        assert "200 mots au plus, sans compter « avant »" in request
        assert result.report.suggestions_retirees == 0


# ── Budget and errors ────────────────────────────────────────────────────────


class TestBudgetAndErrors:
    def test_init_raises_without_api_key(self):
        with patch("src.services.claude_feedback.settings") as mock_settings:
            mock_settings.anthropic_api_key = ""
            with pytest.raises(ValueError):
                ClaudeFeedback()

    def test_raises_when_budget_exceeded(self, _isolated_budget_guard):
        for _ in range(_isolated_budget_guard.limit):
            assert _isolated_budget_guard.check_and_increment()
        with pytest.raises(ClaudeBudgetExceeded):
            _run([_response(_report())])
        assert _isolated_budget_guard.get_remaining() == 0

    def test_connection_error(self, _isolated_budget_guard):
        request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        with pytest.raises(ClaudeServiceError, match="contacter"):
            _run([anthropic.APIConnectionError(request=request)])
        assert _isolated_budget_guard.get_remaining() == 300

    def test_unexpected_error_rolls_back(self, _isolated_budget_guard):
        with pytest.raises(RuntimeError):
            _run([RuntimeError("boom")])
        assert _isolated_budget_guard.get_remaining() == 300


# ── Acceptance: the live feedback of tests/fixtures/feedback_live_ai_engineer_genai.md ──


@pytest.fixture(scope="module")
def fixture_cv() -> NormalizedCV:
    from src.services.cv_transformer import CVTransformer

    return CVTransformer().transform(str(FIXTURES / "synth_ai_engineer_genai.pdf"), allow_vision=False)


def _live_report(cv: NormalizedCV) -> FeedbackReport:
    """The live feedback's three defects, anchored on lines as 4c requires."""
    ids = {ln.text.lstrip("- ")[:20]: ln.id for ln in cv.section_lines}

    def lid(prefix: str) -> str:
        return next(i for k, i in ids.items() if k.startswith(prefix))

    def text(line_id: str) -> str:
        return next(ln.text.lstrip("- ") for ln in cv.section_lines if ln.id == line_id)

    stack = StrengthItem(
        texte="Stack technique très alignée : Python, FastAPI, LangChain, Docker, Prometheus, Grafana "
        "— la quasi-totalité de la pile technique demandée est présente dans ton CV",
        lignes=[lid("Scoring sémantique C"), lid("Interface Gradio")],
    )
    doc = StrengthItem(
        texte="Projet Assistant documentaire : recherche sémantique avec embeddings, passerelle LiteLLM",
        lignes=[lid("Recherche sémantique"), lid("Passerelle LiteLLM")],
    )
    rag = _rw_live(lid("Recherche sémantique"), text,
                   "Pipeline RAG : recherche sémantique avec embeddings bge-m3 + génération via passerelle "
                   "LiteLLM multi-modèles")
    return FeedbackReport(
        points_forts=[stack, doc],
        points_a_ameliorer=[
            ImprovementItem(type="hors_cv", constat="Le mot RAG n'apparaît pas dans ton CV.",
                            action="Construire et documenter un pipeline RAG complet."),
        ],
        conseil_prioritaire=PriorityAdvice(
            constat="Dans le projet Assistant documentaire, nomme explicitement l'architecture RAG. "
            "Ce seul changement fait apparaître le mot-clé central de l'offre — sans rien inventer.",
            reformulation=rag,
        ),
    )


def _rw_live(line_id: str, text, apres: str) -> RewriteItem:
    return RewriteItem(lignes=[line_id], avant=text(line_id), apres=apres)


def test_live_feedback_defects_are_all_treated(fixture_cv):
    offer = (FIXTURES / "ai_engineer_genai_offer.txt").read_text(encoding="utf-8")
    with patch("src.services.claude_feedback.anthropic.Anthropic") as mock_anthropic:
        client = MagicMock()
        client.messages.parse.side_effect = [_response(_live_report(fixture_cv))] * 2
        mock_anthropic.return_value = client
        result = ClaudeFeedback(api_key="sk-test").generate_result(
            fixture_cv, offer, _make_scoring_result(), company="NovaData"
        )
    request = client.messages.parse.call_args_list[1].kwargs["messages"][2]["content"]
    # 3. the stack strength cites project lines without LangChain, Docker, Prometheus, Grafana
    assert "points_forts[0] : STRENGTH_UNSUPPORTED" in request
    assert "langchain, docker, prometheus, grafana" in request
    # 2. "génération via LiteLLM": RAG is absent and the generation is not coded
    assert "conseil_prioritaire : JD_KEYWORD_ABSENT" in request
    assert "PLANNED_AS_DONE" in request and "génération" in request
    md = result.markdown
    assert "LangChain, Docker" not in md
    assert "Pipeline RAG" not in md
    # 1. "sans rien inventer" never displayed, and never a reason to regenerate on its own
    assert "inventer" not in md
    assert "SELF_CERTIFICATION" not in request
    assert "Projet Assistant documentaire" in md
    # The advice is a removed suggestion; the strength is removed but not
    # announced as a suggestion.
    assert result.report.suggestions_retirees == 1
    assert result.stats.strengths_removed == 1


# ── Pseudonymisation of what is sent (audit RGPD 2026-12-08) ─────────────────


def _identity_cv() -> NormalizedCV:
    from src.core.schemas import CVHeader

    # Same ids as _LINES (the reports cite them); the contact line comes last.
    rows = [("header", "Sam LEROY", 0)] + _LINES[1:] + [
        ("contact", "sam.leroy@example.com | 06 00 00 00 00 | 59000 Lille | linkedin.com/in/sam-leroy-demo", None),
    ]
    rows[4] = ("projects", "- Scoring sémantique CV / offre avec MiniLM, démo sur samleroy.dev", 0)
    return _make_parsed_cv().model_copy(
        update={
            "header": CVHeader(name="Sam LEROY", email="sam.leroy@example.com", phone="06 00 00 00 00"),
            "job_title": "AI Engineer",
            "section_lines": [
                CVLine(id=f"L{i:02d}", text=t, section=s, entry=e) for i, (s, t, e) in enumerate(rows, 1)
            ],
        }
    )


class TestPseudonymisation:
    def test_prompt_holds_no_identity_but_keeps_the_title(self):
        _, client = _run([_response(_report())], cv=_identity_cv())
        sent = _user_msg(client) + str(client.messages.parse.call_args.kwargs["system"])

        for secret in ("LEROY", "Leroy", "sam.leroy", "06 00 00 00 00", "59000", "linkedin.com", "samleroy.dev"):
            assert secret not in sent
        assert "L02 [en-tête] AI Engineer — IA générative" in sent
        assert "L01 " not in sent and "L14 " not in sent
        assert "- Scoring sémantique CV / offre avec MiniLM, démo sur [URL]" in sent

    def test_rewrite_is_verified_against_the_pseudonymised_line(self):
        # Claude saw "[URL]": a rewrite citing that text is anchored, not a mismatch.
        rw = RewriteItem(
            lignes=["L05"],
            avant="Scoring sémantique CV / offre avec MiniLM, démo sur [URL]",
            apres="Scoring sémantique avec MiniLM, CV / offre, démo sur [URL]",
        )
        result, client = _run([_response(_report(rewrite=rw))], cv=_identity_cv())
        assert client.messages.parse.call_count == 1
        assert result.stats.first_flagged == 0
        assert result.report.suggestions_retirees == 0

    def test_criteria_evidence_is_scrubbed(self):
        criteria = _make_criteria_results()
        criteria[0] = criteria[0].model_copy(update={"evidence": ["Contact : sam.leroy@example.com"]})
        with patch("src.services.claude_feedback.anthropic.Anthropic") as mock_anthropic:
            client = MagicMock()
            client.messages.parse.side_effect = [_response(_report())]
            mock_anthropic.return_value = client
            ClaudeFeedback(api_key="sk-test").generate_result(
                _identity_cv(), OFFER, _make_scoring_result(),
                sector_result=_make_sector_result(), criteria_results=criteria,
            )
        assert "sam.leroy@example.com" not in _user_msg(client)
        assert "Contact : [E-MAIL]" in _user_msg(client)
