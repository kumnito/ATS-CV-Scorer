"""Barre de synthèse des résultats de recherche (src/ui/search_summary.py)."""

from types import SimpleNamespace

from src.services.semantic_scorer import MATCH_SCORE_GOOD, MATCH_SCORE_MIN
from src.ui.search_summary import match_counts, search_summary_html

def _match(score):
    return SimpleNamespace(scoring_result=SimpleNamespace(overall_score=score))


def _result(scores, title_counts):
    return SimpleNamespace(matches=[_match(s) for s in scores], title_counts=title_counts)


def test_counts_use_the_card_thresholds():
    matches = [_match(MATCH_SCORE_GOOD), _match(MATCH_SCORE_GOOD - 0.1), _match(MATCH_SCORE_MIN),
               _match(MATCH_SCORE_MIN - 0.1)]
    assert match_counts(matches) == (1, 2)


def test_summary_states_counts_then_one_pill_per_title():
    # 10 offers found (pills: 7 + 3), 3 shown, 7 below the threshold.
    result = _result([40, 30, 29], [("AI Engineer", 7), ("ingénieur IA", 3), ("ML Engineer", None)])
    html = search_summary_html(result, "59000 Lille (rayon 30 km)", max_shown=10)
    assert "<b>10</b> offres" in html
    assert "<b>1</b> correspondance forte<" in html
    assert "<b>2</b> partielles" in html
    assert html.count('class="title-pill"') == 2
    assert 'class="title-pill skipped"' in html and "non interrogé" in html
    assert "AI Engineer <b>7</b>" in html
    assert "59000 Lille (rayon 30 km) · 7 offres moins proches écartées" in html
    assert "plus proches affichées" not in html


def test_summary_says_when_only_the_closest_cards_are_shown():
    html = search_summary_html(_result([40] * 12, [("AI Engineer", 12)]), "France", max_shown=10)
    assert "<b>12</b> offres" in html and "les 10 plus proches affichées" in html


def test_summary_escapes_titles_typed_by_the_user():
    html = search_summary_html(_result([40], [("<script>", 1)]), "France", max_shown=10)
    assert "<script>" not in html and "&lt;script&gt;" in html


def test_no_summary_without_offers():
    assert search_summary_html(_result([], [("AI Engineer", 0)]), "France", max_shown=10) == ""

