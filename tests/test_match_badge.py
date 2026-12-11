import pytest

from src.services.semantic_scorer import MATCH_SCORE_GOOD, MATCH_SCORE_MIN
from src.ui.match_badge import (
    PARTIAL,
    SCORE_TOOLTIP,
    STRONG,
    match_badge,
    match_score_html,
)


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (100.0, STRONG),
        (MATCH_SCORE_GOOD, STRONG),  # boundary included
        (MATCH_SCORE_GOOD - 0.1, PARTIAL),
        (MATCH_SCORE_MIN, PARTIAL),  # boundary included
        (MATCH_SCORE_MIN - 0.1, None),  # fallback offers: no badge
        (0.0, None),
    ],
)
def test_match_badge_follows_calibrated_thresholds(score, expected):
    assert match_badge(score) == expected


def test_thresholds_come_from_the_single_source():
    assert (MATCH_SCORE_MIN, MATCH_SCORE_GOOD) == (28.5, 33.5)
    assert STRONG.label == "Correspondance forte"
    assert PARTIAL.label == "Correspondance partielle"


def test_card_shows_the_badge_and_keeps_the_raw_score_in_its_tooltip_only():
    html = match_score_html(36.6)
    assert "Correspondance forte" in html
    # Not displayed: only in the title attribute of the badge.
    assert ">37<" not in html
    assert 'title="Score 37. ' in html
    assert "/100" not in html
    assert "ce n&#x27;est pas un pourcentage de chances" in html
    assert html.count("<span") == 1


def test_offer_below_threshold_gets_a_neutral_weak_badge():
    html = match_score_html(20.0)
    assert "Correspondance faible" in html
    assert 'class="match-badge weak"' in html
    assert ">20<" not in html and 'title="Score 20. ' in html


def test_tooltip_text():
    assert SCORE_TOOLTIP == (
        "Proximité entre votre CV et l'offre (sens du texte et mots-clés). "
        "Sert à comparer les offres entre elles, ce n'est pas un pourcentage de chances."
    )
