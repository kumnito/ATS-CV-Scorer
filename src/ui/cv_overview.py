"""Vue d'ensemble de l'analyse du CV : un score principal, une mesure des
mots-clés, l'état de la lecture du PDF, en clair (fonctions pures).

Deux scores existent (relecture du 2026-12-09) :

- **score pour le métier** (principal) : somme des critères pondérés du profil
  détecté ou corrigé (`criteria_results`, chacun 0 ou 100 × poids, total 100) ;
  il suit la correction du métier et c'est celui que détaille la liste des
  critères ;
- **qualité de rédaction** (secondaire) : `ProfileStrength.score`, grille
  identique pour tous les métiers (longueur, compétences, expérience, accroche,
  dates, verbes d'action, chiffres, projets).

Une seule mesure des mots-clés : les mots-clés du profil trouvés dans le CV
(critère `eval_profile_keywords`), « 2 mots-clés du métier sur 14 ». L'ancienne
« densité » (compétences / mots du CV) n'est plus affichée.
"""

from __future__ import annotations

from src.core.durations import duration_label

KEYWORDS_CRITERION = "eval_profile_keywords"
GOOD_SCORE = 75
FAIR_SCORE = 50
MIN_READABLE_WORDS = 150  # ATSReadability.is_machine_readable


def years_label(years: float | None, months: int | None = None) -> str:
    """« 5 mois » under a year, « 1 an », « 8 ans » ; « — » when unknown.

    `months` (exact, when the dates are known) wins over `years`."""
    if not months and not years:
        return "—"
    return duration_label(years=years, months=months or None)


def job_score(criteria_results) -> int | None:
    """Score for the job (0-100): weighted criteria of the profile."""
    if not criteria_results:
        return None
    return round(sum(r.weighted_score for r in criteria_results))


def score_level(score: int) -> str:
    if score >= GOOD_SCORE:
        return "Solide"
    if score >= FAIR_SCORE:
        return "Correct"
    return "À renforcer"


def keyword_coverage(criteria_results) -> tuple[int, int] | None:
    """(found, expected) job keywords; None without that criterion."""
    for r in criteria_results or []:
        if r.criterion_id == KEYWORDS_CRITERION and r.expected:
            return r.found or 0, r.expected
    return None


def keyword_alert(criteria_results) -> bool:
    """True when the job keywords criterion is not met: its overview card
    turns orange (alert) and suggests working on it first."""
    for r in criteria_results or []:
        if r.criterion_id == KEYWORDS_CRITERION and r.expected:
            return r.score < 100
    return False


def reading_status(extraction_method: str, word_count: int) -> tuple[bool, str]:
    """(read well, message): how the PDF was read, without technical terms.

    The former badge showed `extraction_confidence`, which is only
    min(1, words / 450): a short CV read perfectly showed « confiance 43 % ».
    """
    if extraction_method in ("ocr", "vision_llm"):
        return False, (
            "Votre CV semble être une image : nous avons pu le lire, mais beaucoup de "
            "logiciels de recrutement n'y arriveront pas. Exportez-le en PDF depuis "
            "votre traitement de texte."
        )
    if word_count < MIN_READABLE_WORDS:
        return False, (
            f"Peu de texte lu sur votre CV ({word_count} mots). S'il contient des images "
            "de texte, exportez-le en PDF depuis votre traitement de texte."
        )
    return True, "CV lu correctement"
