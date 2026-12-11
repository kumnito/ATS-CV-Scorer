"""Vue d'ensemble de l'analyse du CV (src/ui/cv_overview.py)."""

from src.core.schemas import CriterionResult
from src.ui.cv_overview import job_score, keyword_coverage, reading_status, score_level, years_label


def _crit(cid, weight, ok, **kw):
    return CriterionResult(criterion_id=cid, label=cid, weight=weight, required=False,
                           score=100 if ok else 0, weighted_score=weight if ok else 0, **kw)


def test_years_are_agreed_in_french():
    assert years_label(1) == "1 an"
    assert years_label(8.0) == "8 ans"
    assert years_label(0.3) == "4 mois"
    assert years_label(0.97) == "1 an"
    # Exact months (dates known) win over the rounded years.
    assert years_label(1, months=5) == "5 mois"
    assert years_label(None, 5) == "5 mois"
    assert years_label(None, 11) == "11 mois"
    assert years_label(None, 12) == "1 an"
    assert years_label(None, 30) == "2 ans"
    assert years_label(0.01) == "1 mois"
    assert years_label(0) == "—"


def test_main_score_is_the_sum_of_the_job_criteria():
    results = [_crit("eval_experience", 60, True), _crit("eval_profile_keywords", 10, False,
                                                         found=2, expected=14),
               _crit("eval_projects", 30, True)]
    assert job_score(results) == 90
    assert score_level(90) == "Solide" and score_level(60) == "Correct" and score_level(10) == "À renforcer"
    assert job_score([]) is None


def test_keyword_coverage_reads_the_job_keywords_criterion():
    results = [_crit("eval_profile_keywords", 10, False, found=2, expected=14)]
    assert keyword_coverage(results) == (2, 14)
    assert keyword_coverage([_crit("eval_experience", 60, True)]) is None


def test_reading_status_is_plain_and_ignores_the_length_based_confidence():
    assert reading_status("pdfplumber", 195) == (True, "CV lu correctement")
    ok, text = reading_status("ocr", 400)
    assert not ok and "image" in text and "%" not in text
    ok, text = reading_status("pdfplumber", 80)
    assert not ok and "80 mots" in text


def test_keyword_criterion_states_counts_in_plain_words():
    from src.core.schemas import NormalizedCV
    from src.services.criteria_evaluator import has_profile_keywords
    from src.core.sector_profiles import Criterion

    criterion = Criterion(id="eval_profile_keywords", label="Mots-clés du métier", weight=10,
                          required=False, detection_fn="has_profile_keywords",
                          keywords=["python", "docker", "kubernetes"])
    result = has_profile_keywords(NormalizedCV(raw_text="Python et Docker au quotidien"), criterion)
    assert result.evidence == ["2 mots-clés du métier sur 3"]
    assert (result.found, result.expected) == (2, 3)


def test_keyword_card_is_in_alert_when_the_keyword_criterion_fails():
    from src.ui.cv_overview import keyword_alert

    assert keyword_alert([_crit("eval_profile_keywords", 10, False, found=2, expected=14)])
    assert not keyword_alert([_crit("eval_profile_keywords", 10, True, found=9, expected=14)])
    assert not keyword_alert([_crit("eval_experience", 60, False)])
