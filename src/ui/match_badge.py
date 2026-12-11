"""Badge de correspondance CV/offre affiché sur les cartes d'offres.

Le score brut (overall_score, 0-100) d'une offre adaptée vaut typiquement
28-44 : affiché seul, « 37/100 » se lit comme un échec. La carte montre donc un
libellé tiré des repères calibrés au lot 3 (semantic_scorer.MATCH_SCORE_MIN /
MATCH_SCORE_GOOD, source unique) ; le score brut n'est que dans l'infobulle du
badge (revue de design du 2026-12-11 : le badge et le rang suffisent). Pas d'échelle recalculée : la calibration ne repose que sur 12 paires
adaptées, un score transformé afficherait une fausse précision.
"""

from dataclasses import dataclass
from html import escape

from src.services.semantic_scorer import MATCH_SCORE_GOOD, MATCH_SCORE_MIN

SCORE_TOOLTIP = (
    "Proximité entre votre CV et l'offre (sens du texte et mots-clés). "
    "Sert à comparer les offres entre elles, ce n'est pas un pourcentage de chances."
)


@dataclass(frozen=True)
class MatchBadge:
    label: str
    color: str          # hue: tint and border ("Grille néon" theme)
    text_var: str       # CSS variable of the text colour (app CSS)
    text_fallback: str  # outside app.py (tests, API)
    css_class: str      # .match-badge.<css_class> (neon_theme.css)


# Cyan for a strong match, orange for a partial one (theme accent and alert).
STRONG = MatchBadge("Correspondance forte", "#3DF2FF", "--match-strong-text", "#3DF2FF", "strong")
PARTIAL = MatchBadge("Correspondance partielle", "#FF9F43", "--match-partial-text", "#FFB877", "partial")
# Fallback offers (below the filter threshold): neutral, secondary grey.
WEAK = MatchBadge("Correspondance faible", "#8FB3C2", "--neon-text-2", "#8FB3C2", "weak")


def match_badge(score: float) -> MatchBadge | None:
    """Badge d'une offre ; None sous le seuil de filtrage.

    Les offres sous MATCH_SCORE_MIN ne sont affichées qu'en repli, quand aucune
    n'atteint le seuil : elles n'ont pas de badge, seulement leur score.
    """
    if score >= MATCH_SCORE_GOOD:
        return STRONG
    if score >= MATCH_SCORE_MIN:
        return PARTIAL
    return None


def match_score_html(score: float) -> str:
    """Badge of the card; the raw score only in its tooltip (title).

    Below MATCH_SCORE_MIN (fallback offers, shown only when none reaches it):
    a grey « Correspondance faible » badge, so that every card has one."""
    badge = match_badge(score)
    tooltip = escape(f"Score {score:.0f}. {SCORE_TOOLTIP}", quote=True)
    if badge is None:
        return (
            f'<span class="match-badge {WEAK.css_class}" title="{tooltip}">'
            f"{escape(WEAK.label)}</span>"
        )
    # Light text on a dark tint of the hue: ≥ 4.5:1 (tests/test_neon_theme.py).
    return (
        f'<span class="match-badge {badge.css_class}" title="{tooltip}" '
        f"style=\"color:var({badge.text_var}, {badge.text_fallback});"
        f'background:{badge.color}1a;border:1px solid {badge.color}8c">'
        f"{escape(badge.label)}</span>"
    )
