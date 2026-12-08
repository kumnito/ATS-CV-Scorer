from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from src.api.server import app
from src.core.schemas import JobListing
from src.services.sector_detector import SectorDetectionResult

FIXTURE_PDF = Path(__file__).parent / "fixtures" / "sample_cv_ml_engineer_junior.pdf"


def _fake_orchestrator_search(
    query, location=None, distance=None, max_results=20, active_providers=None
):
    return [
        JobListing(
            title="ML Engineer",
            company="Acme",
            location="Lille",
            description="Build and deploy machine learning models.",
            url="https://example.com/job/ml-engineer",
        )
    ]


def _fake_sector_result() -> SectorDetectionResult:
    return SectorDetectionResult(
        profile_id="ml_engineer",
        sector="Informatique & Digital",
        job_title="Machine Learning Engineer",
        confidence=0.72,
        alternatives=[],
    )


def test_health_returns_budget_remaining():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "claude_budget_remaining" in data
    assert isinstance(data["claude_budget_remaining"], int)


def test_find_jobs_returns_ranked_job_match_list():
    client = TestClient(app)

    with patch("src.api.server._orchestrator.search", side_effect=_fake_orchestrator_search):
        with open(FIXTURE_PDF, "rb") as fh:
            response = client.post(
                "/find-jobs",
                files={"cv_file": ("cv.pdf", fh, "application/pdf")},
                data={"max_results": "5"},
            )

    assert response.status_code == 200
    payload = response.json()
    assert isinstance(payload, list)
    assert len(payload) >= 1
    for match in payload:
        assert "job" in match
        assert "scoring_result" in match
        assert match["job"]["title"]
        assert "overall_score" in match["scoring_result"]


def test_score_returns_detected_sector():
    client = TestClient(app)

    fake_sector = _fake_sector_result()
    mock_quality = MagicMock()
    mock_quality.criteria_results = []

    with (
        patch("src.api.server._sector_detector.detect", return_value=fake_sector),
        patch("src.api.server._cv_quality_scorer.score", return_value=mock_quality),
    ):
        with open(FIXTURE_PDF, "rb") as fh:
            response = client.post(
                "/score",
                files={"cv_file": ("cv.pdf", fh, "application/pdf")},
                data={"job_description": "Machine learning engineer role", "include_feedback": "false"},
            )

    assert response.status_code == 200
    data = response.json()
    assert data["detected_sector"] == "Informatique & Digital"
    assert data["detected_profile"] == "ml_engineer"
    assert data["detection_confidence"] == 0.72
    assert "criteria_results" in data


def test_find_jobs_uses_orchestrator_not_legacy_service():
    """Vérifie que /find-jobs passe par _orchestrator (multi-sources) et non job_search legacy."""
    client = TestClient(app)
    call_count = {"n": 0}
    seen_providers = []

    def _tracking_search(query, location=None, distance=None, max_results=20, active_providers=None):
        call_count["n"] += 1
        seen_providers.append(active_providers)
        return [
            JobListing(
                title="DevOps Engineer",
                company="Tech Corp",
                location="Paris",
                description="CI/CD pipeline management.",
                url="https://example.com/job/devops",
                source="adzuna",
                source_color="#10b981",
            )
        ]

    with (
        patch("src.api.server._orchestrator.search", side_effect=_tracking_search),
        patch("src.api.server.settings.jooble_enabled_by_default", False),
    ):
        with open(FIXTURE_PDF, "rb") as fh:
            response = client.post(
                "/find-jobs",
                files={"cv_file": ("cv.pdf", fh, "application/pdf")},
                data={"max_results": "5"},
            )

    assert response.status_code == 200
    assert call_count["n"] >= 1
    payload = response.json()
    assert len(payload) >= 1
    # Jooble désactivée par défaut : /find-jobs ne l'interroge pas.
    assert all("jooble" not in providers for providers in seen_providers)


def test_score_returns_503_when_claude_feedback_fails():
    """Une erreur du service Claude (rate limit, réseau, API) renvoyait un 500 brut."""
    from src.services.claude_feedback import ClaudeServiceError

    client = TestClient(app)
    mock_quality = MagicMock()
    mock_quality.criteria_results = []
    failing = MagicMock()
    failing.generate_result.side_effect = ClaudeServiceError("Le service IA est surchargé.")

    with (
        patch("src.api.server._sector_detector.detect", return_value=_fake_sector_result()),
        patch("src.api.server._cv_quality_scorer.score", return_value=mock_quality),
        patch("src.api.server.settings.anthropic_api_key", "sk-test"),
        patch("src.api.server.ClaudeFeedback", return_value=failing),
    ):
        with open(FIXTURE_PDF, "rb") as fh:
            response = client.post(
                "/score",
                files={"cv_file": ("cv.pdf", fh, "application/pdf")},
                data={"job_description": "Machine learning engineer role", "include_feedback": "true"},
            )

    assert response.status_code == 503
    assert response.json()["detail"] == "Le service IA est surchargé."


def test_score_feedback_stays_text_and_adds_structured_report():
    """Lot 4c: `feedback` is still the markdown, `feedback_report` the verified report."""
    from src.core.schemas import StrengthItem, VerifiedFeedbackReport
    from src.services.claude_feedback import FeedbackResult, FeedbackStats

    client = TestClient(app)
    mock_quality = MagicMock()
    mock_quality.criteria_results = []
    report = VerifiedFeedbackReport(
        points_forts=[StrengthItem(texte="Projet de scoring", lignes=["L05"])], suggestions_retirees=1
    )
    service = MagicMock()
    service.generate_result.return_value = FeedbackResult(
        report=report, markdown="### ✅ 1. POINTS FORTS", stats=FeedbackStats()
    )

    with (
        patch("src.api.server._sector_detector.detect", return_value=_fake_sector_result()),
        patch("src.api.server._cv_quality_scorer.score", return_value=mock_quality),
        patch("src.api.server.settings.anthropic_api_key", "sk-test"),
        patch("src.api.server.ClaudeFeedback", return_value=service),
    ):
        with open(FIXTURE_PDF, "rb") as fh:
            response = client.post(
                "/score",
                files={"cv_file": ("cv.pdf", fh, "application/pdf")},
                data={"job_description": "Machine learning engineer role", "include_feedback": "true"},
            )

    assert response.status_code == 200
    scoring = response.json()["scoring_result"]
    assert scoring["feedback"] == "### ✅ 1. POINTS FORTS"
    assert scoring["feedback_report"]["points_forts"][0]["lignes"] == ["L05"]
    assert scoring["feedback_report"]["suggestions_retirees"] == 1


def test_score_without_feedback_has_no_report():
    from src.core.schemas import ScoreBreakdown, ScoringResult

    result = ScoringResult(
        overall_score=40, breakdown=ScoreBreakdown(semantic_similarity=40, keyword_match=40, structure_completeness=0)
    )
    assert result.feedback is None and result.feedback_report is None
