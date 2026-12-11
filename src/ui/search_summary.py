"""Barre de synthèse en tête des résultats de recherche d'offres.

Première ligne, en évidence : « N offres · X correspondances fortes · Y
partielles » (mêmes seuils et mêmes teintes que le badge des cartes,
`match_badge`). Deuxième ligne : une pastille par intitulé avec le nombre
d'offres qu'il a apportées (après dédoublonnage) ; un intitulé non interrogé
(élargissement adaptatif) reste visible, en gris. Troisième ligne, en petit et
en gris : où la recherche a porté, combien de cartes sont affichées et combien
d'offres moins proches (sous MATCH_SCORE_MIN) sont écartées.
"""

from html import escape

from src.services.semantic_scorer import MATCH_SCORE_GOOD, MATCH_SCORE_MIN
from src.ui.icons import icon

SKIPPED_TOOLTIP = "Non interrogé : votre intitulé a déjà donné assez d'offres proches de votre profil."


def match_counts(matches) -> tuple[int, int]:
    """(strong, partial) among the offers shown, with the card thresholds."""
    scores = [m.scoring_result.overall_score for m in matches]
    strong = sum(s >= MATCH_SCORE_GOOD for s in scores)
    partial = sum(MATCH_SCORE_MIN <= s < MATCH_SCORE_GOOD for s in scores)
    return strong, partial


def _title_pill(title: str, count: int | None) -> str:
    if count is None:
        return (
            f'<span class="title-pill skipped" title="{escape(SKIPPED_TOOLTIP, quote=True)}">'
            f"{escape(title)} <small>non interrogé</small></span>"
        )
    return f'<span class="title-pill">{escape(title)} <b>{count}</b></span>'


def search_summary_html(result, location: str, max_shown: int) -> str:
    """Summary bar of a search with at least one offer; "" otherwise.

    N is every offer found (after deduplication): the sum of the title pills.
    Strong and partial count the offers kept (>= MATCH_SCORE_MIN, or all of
    them when none reaches it); the grey line says how many cards are shown
    (`max_shown` at most) and how many offers were set aside as less close.
    """
    matches = result.matches
    if not matches:
        return ""
    found = sum(count for _, count in result.title_counts if count is not None)
    total = max(found, len(matches))
    strong, partial = match_counts(matches)
    counts = (
        f'<span class="summary-total"><b>{total}</b> offre{"s" if total > 1 else ""}</span>'
        f'<span class="summary-sep">·</span>'
        f'<span class="summary-strong"><b>{strong}</b> '
        f'correspondance{"s" if strong > 1 else ""} forte{"s" if strong > 1 else ""}</span>'
        f'<span class="summary-sep">·</span>'
        f'<span class="summary-partial"><b>{partial}</b> partielle{"s" if partial > 1 else ""}</span>'
    )
    pills = "".join(_title_pill(title, count) for title, count in result.title_counts)
    meta = [f"{icon('pin')} {escape(location)}"]
    if len(matches) > max_shown:
        meta.append(f"les {max_shown} plus proches affichées")
    set_aside = total - len(matches)
    if set_aside > 0:
        s = "s" if set_aside > 1 else ""
        meta.append(f"{set_aside} offre{s} moins proche{s} écartée{s}")
    return (
        '<div class="search-summary">'
        f'<div class="summary-counts">{counts}</div>'
        f'<div class="summary-titles">{pills}</div>'
        f'<div class="summary-meta">{" · ".join(meta)}</div>'
        "</div>"
    )
