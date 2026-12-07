from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import anthropic
import httpx2
import pytest

from src.core.budget_guard import BudgetGuard
from src.core.schemas import CriterionResult, NormalizedCV, ScoreBreakdown, ScoringResult
from src.services import claude_feedback
from src.services.claude_feedback import ClaudeBudgetExceeded, ClaudeFeedback, ClaudeServiceError


@pytest.fixture(autouse=True)
def _isolated_budget_guard(tmp_path, monkeypatch):
    """Isole le BudgetGuard partagé (fichier + état) entre chaque test."""
    guard = BudgetGuard(limit=300, path=tmp_path / "claude_quota.json")
    monkeypatch.setattr(claude_feedback, "budget_guard", guard)
    yield guard


def _make_parsed_cv() -> NormalizedCV:
    return NormalizedCV(
        raw_text="Some CV text",
        sections={"experience": "..."},
        skills_flat=["python", "docker"],
        experience_years=3.0,
    )


def _make_scoring_result() -> ScoringResult:
    return ScoringResult(
        overall_score=72.5,
        breakdown=ScoreBreakdown(
            semantic_similarity=70.0,
            keyword_match=65.0,
            structure_completeness=80.0,
        ),
        matched_keywords=["python"],
        missing_keywords=["kubernetes"],
    )


def _mock_anthropic_response(text: str = "feedback en français") -> MagicMock:
    response = MagicMock()
    response.content = [MagicMock(text=text)]
    return response


def _make_sector_result() -> SimpleNamespace:
    return SimpleNamespace(
        profile_id="devops",
        job_title="DevOps Engineer",
        sector="Informatique & Digital",
        confidence=0.70,
        alternatives=[],
    )


def _make_criteria_results() -> list[CriterionResult]:
    return [
        CriterionResult(
            criterion_id="eval_formation",
            label="Formation informatique",
            weight=15,
            required=True,
            score=0,
            evidence=["Aucune formation détectée"],
            weighted_score=0.0,
        ),
        CriterionResult(
            criterion_id="eval_experience",
            label="Expérience professionnelle",
            weight=20,
            required=True,
            score=100,
            evidence=["2 expérience(s) détectée(s)"],
            weighted_score=20.0,
        ),
        CriterionResult(
            criterion_id="eval_projects",
            label="Projets documentés",
            weight=15,
            required=False,
            score=0,
            evidence=["Aucun projet documenté"],
            weighted_score=0.0,
        ),
    ]


class TestClaudeFeedbackSectoriel:
    def _run_feedback(self, mock_client, sector_result=None, criteria_results=None):
        cf = ClaudeFeedback(api_key="sk-test")
        return cf.generate_feedback(
            _make_parsed_cv(),
            "Job description en anglais",
            _make_scoring_result(),
            sector_result=sector_result,
            criteria_results=criteria_results,
        )

    def test_with_sector_result_prompt_contains_job_title(self, _isolated_budget_guard):
        with patch("src.services.claude_feedback.anthropic.Anthropic") as mock_anthropic:
            mock_client = MagicMock()
            mock_client.messages.create.return_value = _mock_anthropic_response("feedback sectoriel")
            mock_anthropic.return_value = mock_client

            self._run_feedback(mock_client, sector_result=_make_sector_result())

        call_kwargs = mock_client.messages.create.call_args.kwargs
        user_msg = call_kwargs["messages"][0]["content"]
        assert "DevOps Engineer" in user_msg

    def test_with_sector_result_prompt_lists_required_ko_criteria(self, _isolated_budget_guard):
        with patch("src.services.claude_feedback.anthropic.Anthropic") as mock_anthropic:
            mock_client = MagicMock()
            mock_client.messages.create.return_value = _mock_anthropic_response("feedback sectoriel")
            mock_anthropic.return_value = mock_client

            self._run_feedback(
                mock_client,
                sector_result=_make_sector_result(),
                criteria_results=_make_criteria_results(),
            )

        call_kwargs = mock_client.messages.create.call_args.kwargs
        user_msg = call_kwargs["messages"][0]["content"]
        # Critère required KO doit apparaître
        assert "Formation informatique" in user_msg
        # Critère required OK ne doit pas apparaître dans la section KO
        assert "Expérience professionnelle" not in user_msg
        # Critère optional KO doit apparaître (section recommandés)
        assert "Projets documentés" in user_msg

    def test_without_sector_result_uses_generic_prompt(self, _isolated_budget_guard):
        with patch("src.services.claude_feedback.anthropic.Anthropic") as mock_anthropic:
            mock_client = MagicMock()
            mock_client.messages.create.return_value = _mock_anthropic_response("feedback générique")
            mock_anthropic.return_value = mock_client

            self._run_feedback(mock_client, sector_result=None)

        call_kwargs = mock_client.messages.create.call_args.kwargs
        user_msg = call_kwargs["messages"][0]["content"]
        # Le prompt générique n'a pas la structure en 3 parties sectorielles
        assert "POINTS FORTS" not in user_msg
        # Mais il contient les éléments du prompt original
        assert "Job Description" in user_msg


class TestClaudeFeedbackPromptRules:
    def _sent_kwargs(self, sector_result=None, parsed_cv=None) -> dict:
        with patch("src.services.claude_feedback.anthropic.Anthropic") as mock_anthropic:
            mock_client = MagicMock()
            mock_client.messages.create.return_value = _mock_anthropic_response()
            mock_anthropic.return_value = mock_client
            ClaudeFeedback(api_key="sk-test").generate_feedback(
                parsed_cv or _make_parsed_cv(),
                "Job description",
                _make_scoring_result(),
                sector_result=sector_result,
                criteria_results=_make_criteria_results() if sector_result else None,
            )
        return mock_client.messages.create.call_args.kwargs

    def test_system_prompt_contains_no_fabrication_rule(self):
        rule = claude_feedback._NO_FABRICATION_RULE
        assert rule in claude_feedback._SYSTEM_PROMPT
        assert "Ne suggère jamais d'ajouter une expérience, un projet, un diplôme" in rule
        # Reformulation fidèle : pas de capacité / méthode / mesure / résultat non démontré
        assert "Une reformulation doit rester fidèle au CV" in rule
        assert "une capacité, une méthode, une mesure ou un résultat" in rule
        # Mot-clé non démontré → uniquement action hors CV signalée
        assert "action hors CV (formation, projet à réaliser)" in rule
        # Origine : liste de compétences / formation ≠ pratique
        assert "ne présente jamais le second comme une pratique" in rule

    @pytest.mark.parametrize("with_sector", [True, False])
    def test_cv_excerpt_no_longer_truncated_at_2000_chars(self, with_sector):
        # Marqueur au-delà de l'ancienne limite (2000 / 3000), sous la nouvelle (6000)
        tail_marker = "FORMATION_EN_FIN_DE_CV"
        beyond_marker = "AU_DELA_DE_LA_LIMITE"
        raw = "x" * 5000 + tail_marker + "y" * 2000 + beyond_marker
        cv = _make_parsed_cv().model_copy(update={"raw_text": raw})
        user_msg = self._sent_kwargs(
            _make_sector_result() if with_sector else None, parsed_cv=cv
        )["messages"][0]["content"]
        assert claude_feedback._CV_EXCERPT_MAX_CHARS >= 6000
        assert tail_marker in user_msg
        assert beyond_marker not in user_msg

    @pytest.mark.parametrize("with_sector", [True, False])
    def test_no_fabrication_rule_sent_in_both_branches(self, with_sector):
        kwargs = self._sent_kwargs(_make_sector_result() if with_sector else None)
        system_text = kwargs["system"][0]["text"]
        assert claude_feedback._NO_FABRICATION_RULE in system_text

    def test_sector_prompt_separates_cv_title_from_reference_profile(self):
        """Recette 35fbbe5: the profile name was read as the CV's current title."""
        cv = _make_parsed_cv().model_copy(update={"job_title": "AI Engineer"})
        sector = _make_sector_result()
        sector.job_title = "Machine Learning Engineer"
        user_msg = self._sent_kwargs(sector, parsed_cv=cv)["messages"][0]["content"]
        assert "**Intitulé figurant en tête du CV** : AI Engineer" in user_msg
        assert "**Métier de référence** : Machine Learning Engineer" in user_msg
        assert "ce n'est pas un intitulé écrit dans le CV" in user_msg
        assert "**Intitulé** : Machine Learning Engineer" not in user_msg

    def test_sector_prompt_without_cv_title(self):
        user_msg = self._sent_kwargs(_make_sector_result())["messages"][0]["content"]
        assert "**Intitulé figurant en tête du CV** : non repéré" in user_msg

    @pytest.mark.parametrize("with_sector", [True, False])
    def test_prompt_never_sends_detection_confidence(self, with_sector):
        """Offer-independent: Claude read it as an ATS grade (recette 35fbbe5)."""
        sector = _make_sector_result() if with_sector else None
        user_msg = self._sent_kwargs(sector)["messages"][0]["content"]
        assert "onfiance" not in user_msg
        assert "70%" not in user_msg and "70 %" not in user_msg

    def test_sector_prompt_leads_with_compatibility_score(self):
        user_msg = self._sent_kwargs(_make_sector_result())["messages"][0]["content"]
        assert user_msg.startswith("## Score de compatibilité CV / offre : 72/100")

    def test_sector_prompt_omits_score_breakdown_until_keyword_fix(self):
        # TODO(lot 3) : inverser ce test quand le détail sera réintroduit.
        user_msg = self._sent_kwargs(_make_sector_result())["messages"][0]["content"]
        assert "Similarité sémantique" not in user_msg
        assert "Correspondance mots-clés" not in user_msg
        assert "Complétude de la structure" not in user_msg

    def test_sector_prompt_priority_advice_targets_existing_content(self):
        user_msg = self._sent_kwargs(_make_sector_result())["messages"][0]["content"]
        assert "action concrète sur le contenu existant" in user_msg

    def test_generic_prompt_no_longer_asks_for_keywords_to_incorporate(self):
        user_msg = self._sent_kwargs(None)["messages"][0]["content"]
        assert "keywords to incorporate" not in user_msg.lower()


class TestClaudeFeedbackInit:
    def test_init_raises_without_api_key(self):
        with patch("src.services.claude_feedback.settings") as mock_settings:
            mock_settings.anthropic_api_key = ""
            with pytest.raises(ValueError):
                ClaudeFeedback()


class TestClaudeFeedbackBudget:
    def test_generate_feedback_increments_counter(self, _isolated_budget_guard):
        with patch(
            "src.services.claude_feedback.anthropic.Anthropic"
        ) as mock_anthropic:
            mock_client = MagicMock()
            mock_client.messages.create.return_value = _mock_anthropic_response()
            mock_anthropic.return_value = mock_client

            cf = ClaudeFeedback(api_key="sk-test")
            feedback = cf.generate_feedback(
                _make_parsed_cv(), "Job description", _make_scoring_result()
            )

        assert feedback == "feedback en français"
        assert _isolated_budget_guard.get_remaining() == 299

    def test_generate_feedback_raises_when_budget_exceeded(self, _isolated_budget_guard):
        for _ in range(_isolated_budget_guard.limit):
            assert _isolated_budget_guard.check_and_increment()

        with patch(
            "src.services.claude_feedback.anthropic.Anthropic"
        ) as mock_anthropic:
            mock_client = MagicMock()
            mock_anthropic.return_value = mock_client

            cf = ClaudeFeedback(api_key="sk-test")
            with pytest.raises(ClaudeBudgetExceeded):
                cf.generate_feedback(
                    _make_parsed_cv(), "Job description", _make_scoring_result()
                )

        mock_client.messages.create.assert_not_called()
        assert _isolated_budget_guard.get_remaining() == 0

    def test_generate_feedback_raises_service_error_on_rate_limit(self, _isolated_budget_guard):
        request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        response = httpx2.Response(429, request=request)
        rate_limit_error = anthropic.RateLimitError("rate limited", response=response, body=None)

        with patch(
            "src.services.claude_feedback.anthropic.Anthropic"
        ) as mock_anthropic:
            mock_client = MagicMock()
            mock_client.messages.create.side_effect = rate_limit_error
            mock_anthropic.return_value = mock_client

            cf = ClaudeFeedback(api_key="sk-test")
            with pytest.raises(ClaudeServiceError, match="surchargé"):
                cf.generate_feedback(
                    _make_parsed_cv(), "Job description", _make_scoring_result()
                )

        assert _isolated_budget_guard.get_remaining() == _isolated_budget_guard.limit

    def test_generate_feedback_raises_service_error_on_connection_error(self, _isolated_budget_guard):
        request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        connection_error = anthropic.APIConnectionError(request=request)

        with patch(
            "src.services.claude_feedback.anthropic.Anthropic"
        ) as mock_anthropic:
            mock_client = MagicMock()
            mock_client.messages.create.side_effect = connection_error
            mock_anthropic.return_value = mock_client

            cf = ClaudeFeedback(api_key="sk-test")
            with pytest.raises(ClaudeServiceError, match="contacter"):
                cf.generate_feedback(
                    _make_parsed_cv(), "Job description", _make_scoring_result()
                )

        assert _isolated_budget_guard.get_remaining() == _isolated_budget_guard.limit

    def test_generate_feedback_raises_service_error_on_api_status_error(self, _isolated_budget_guard):
        request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        response = httpx2.Response(500, request=request)
        status_error = anthropic.APIStatusError("server error", response=response, body=None)

        with patch(
            "src.services.claude_feedback.anthropic.Anthropic"
        ) as mock_anthropic:
            mock_client = MagicMock()
            mock_client.messages.create.side_effect = status_error
            mock_anthropic.return_value = mock_client

            cf = ClaudeFeedback(api_key="sk-test")
            with pytest.raises(ClaudeServiceError, match="erreur"):
                cf.generate_feedback(
                    _make_parsed_cv(), "Job description", _make_scoring_result()
                )

        assert _isolated_budget_guard.get_remaining() == _isolated_budget_guard.limit

    def test_generate_feedback_rolls_back_counter_on_api_error(self, _isolated_budget_guard):
        with patch(
            "src.services.claude_feedback.anthropic.Anthropic"
        ) as mock_anthropic:
            mock_client = MagicMock()
            mock_client.messages.create.side_effect = RuntimeError("boom")
            mock_anthropic.return_value = mock_client

            cf = ClaudeFeedback(api_key="sk-test")
            with pytest.raises(RuntimeError):
                cf.generate_feedback(
                    _make_parsed_cv(), "Job description", _make_scoring_result()
                )

        assert _isolated_budget_guard.get_remaining() == _isolated_budget_guard.limit


class TestScoreBreakdownInPrompt:
    """Lot 3 : le détail du score (sémantique, mots-clés) est réintroduit, sans structure."""

    def _user_msg(self, with_sector: bool) -> str:
        return TestClaudeFeedbackPromptRules()._sent_kwargs(
            _make_sector_result() if with_sector else None
        )["messages"][0]["content"]

    @pytest.mark.parametrize("with_sector", [True, False])
    def test_prompt_details_semantic_and_keyword_scores(self, with_sector):
        user_msg = self._user_msg(with_sector)
        assert "Score de compatibilité CV / offre : 72/100" in user_msg
        assert "Proximité sémantique entre le CV et l'offre : 70/100" in user_msg
        assert "Mots-clés de l'offre présents dans le CV : 65/100" in user_msg
        assert "Mots-clés de l'offre absents du CV : kubernetes" in user_msg

    @pytest.mark.parametrize("with_sector", [True, False])
    def test_prompt_excludes_structure_and_gives_scale_marks(self, with_sector):
        user_msg = self._user_msg(with_sector)
        assert "80/100" not in user_msg  # structure_completeness is not sent
        assert "CV structure" not in user_msg
        assert "la structure du CV n'en fait pas partie" in user_msg
        assert f"à partir de {claude_feedback.MATCH_SCORE_MIN:g}" in user_msg
        assert f"à partir de {claude_feedback.MATCH_SCORE_GOOD:g}" in user_msg
        assert "TODO" not in user_msg
