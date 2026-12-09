"""Badge de correspondance CV/offre affiché sur les cartes d'offres.

Le score brut (overall_score, 0-100) d'une offre adaptée vaut typiquement
28-44 : affiché seul, « 37/100 » se lit comme un échec. La carte montre donc un
libellé tiré des repères calibrés au lot 3 (semantic_scorer.MATCH_SCORE_MIN /
MATCH_SCORE_GOOD, source unique), et le score en petit, sans « /100 », avec une
infobulle. Pas d'échelle recalculée : la calibration ne repose que sur 12 paires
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
    color: str          # hue: tint and border
    text_var: str       # CSS variable of the text colour (light / dark)
    text_fallback: str  # outside app.py (tests, API)


STRONG = MatchBadge("Correspondance forte", "#22c55e", "--match-strong-text", "#15803d")
PARTIAL = MatchBadge("Correspondance partielle", "#f59e0b", "--match-partial-text", "#b45309")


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
    """Badge (s'il y en a un) + score en petit, gris, avec infobulle."""
    badge = match_badge(score)
    # Text in a darker shade of the badge hue (app.py CSS variables, with a
    # dark-mode value): #22c55e on its pale tint is only 2.3:1.
    badge_html = (
        f'<span style="display:inline-block;padding:2px 10px;border-radius:999px;'
        f"font-size:12px;font-weight:600;color:var({badge.text_var}, {badge.text_fallback});"
        f'background:{badge.color}1a;border:1px solid {badge.color}55">'
        f"{escape(badge.label)}</span>"
        if badge
        else ""
    )
    score_html = (
        f'<span title="{escape(SCORE_TOOLTIP, quote=True)}" '
        'style="font-size:12px;color:var(--body-text-color-subdued);cursor:help">'
        f"{score:.0f}</span>"
    )
    return (
        '<div style="display:flex;flex-direction:column;align-items:center;gap:4px;'
        f'min-width:110px">{badge_html}{score_html}</div>'
    )
