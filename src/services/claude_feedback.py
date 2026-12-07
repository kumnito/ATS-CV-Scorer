from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import anthropic

from src.core.budget_guard import budget_guard
from src.core.config import settings
from src.core.schemas import CriterionResult, NormalizedCV, ScoringResult
from src.services.semantic_scorer import MATCH_SCORE_GOOD, MATCH_SCORE_MIN

if TYPE_CHECKING:
    from src.services.sector_detector import SectorDetectionResult

logger = logging.getLogger(__name__)

_NO_FABRICATION_RULE = (
    "Ne suggère jamais d'ajouter une expérience, un projet, un diplôme ou une "
    "compétence absents du CV. Une reformulation doit rester fidèle au CV : elle "
    "peut changer les mots, l'ordre ou la mise en valeur, mais ne doit jamais "
    "attribuer au candidat une capacité, une méthode, une mesure ou un résultat "
    "que le CV ne démontre pas. Si un mot-clé de l'offre correspond à une "
    "capacité que le CV ne démontre pas, présente-le uniquement comme une action "
    "hors CV (formation, projet à réaliser), explicitement signalée comme telle. "
    "Distingue ce que le CV présente comme expérience professionnelle ou projet "
    "réalisé de ce qui figure seulement dans une liste de compétences ou une "
    "formation, et ne présente jamais le second comme une pratique."
)

# Assez long pour couvrir un CV de 1-2 pages en entier (formation, projets en
# fin de CV) : sans cela, Claude ne peut pas vérifier la fidélité de ses
# reformulations à la règle ci-dessus.
_CV_EXCERPT_MAX_CHARS = 6000

_SYSTEM_PROMPT = f"""Tu es un expert en recrutement et optimisation de CV pour le marché français.
Tu fournis des conseils précis, actionnables et bienveillants.
Réponds toujours en français, quelle que soit la langue du CV ou de l'offre.
Sois direct et spécifique. Formate ta réponse en markdown.

RÈGLE ABSOLUE : {_NO_FABRICATION_RULE}"""


def _build_score_block(scoring_result: ScoringResult) -> str:
    """Score CV/offre détaillé + repères de lecture de son échelle.

    overall_score = proximité sémantique + mots-clés (la structure du CV n'en
    fait plus partie depuis le lot 3). Sans repères, Claude jugerait « faible »
    un 37/100 qui est une bonne correspondance sur cette échelle.
    """
    b = scoring_result.breakdown
    missing = ", ".join(scoring_result.missing_keywords[:15]) or "aucun"
    return f"""## Score de compatibilité CV / offre : {scoring_result.overall_score:.0f}/100
- Proximité sémantique entre le CV et l'offre : {b.semantic_similarity:.0f}/100
- Mots-clés de l'offre présents dans le CV : {b.keyword_match:.0f}/100
- Mots-clés de l'offre absents du CV : {missing}

Repères de lecture : ce score combine uniquement la proximité sémantique et les \
mots-clés ; la structure du CV n'en fait pas partie. Sur cette échelle, une offre \
est jugée pertinente à partir de {MATCH_SCORE_MIN:g} et en bonne correspondance à \
partir de {MATCH_SCORE_GOOD:g} : un score inférieur à 50 n'est pas faible en soi. \
Les mots-clés sont les mots les plus fréquents de l'offre : certains sont \
génériques ou propres à l'entreprise. Ne recommande d'utiliser un mot-clé absent \
que si le CV démontre déjà la capacité correspondante (règle absolue).
"""


def _build_sector_block(
    sector_result: "SectorDetectionResult",
    criteria_results: list[CriterionResult],
    cv_title: Optional[str] = None,
) -> str:
    # sector_result.job_title is the display name of the matched profile (e.g.
    # "Machine Learning Engineer" for a CV titled "AI Engineer", via the
    # profile's aliases), not a title written in the CV. Labelled "Intitulé",
    # Claude took it for the CV's current title and advised replacing it
    # (recette 35fbbe5): send the CV's own title and name the profile as an
    # internal reference category.
    lines = [
        "## Métier de référence utilisé par l'outil",
        f"- **Intitulé figurant en tête du CV** : {cv_title or 'non repéré'}",
        f"- **Métier de référence** : {sector_result.job_title} — catégorie "
        "interne qui sert à choisir les critères d'évaluation ; ce n'est pas un "
        "intitulé écrit dans le CV, ne le présente jamais comme tel",
        f"- **Secteur** : {sector_result.sector}",
        # La confiance de détection n'est pas envoyée : indépendante de l'offre,
        # Claude la réinterprétait comme une note ATS (« confiance de détection :
        # 45 % → titre peu visible »), même avec un libellé explicite. Elle reste
        # affichée dans l'UI.
        "",
    ]
    ko_req = [r for r in criteria_results if r.score == 0 and r.required]
    ko_opt = [r for r in criteria_results if r.score == 0 and not r.required]

    if ko_req:
        lines.append("## Critères obligatoires non satisfaits (priorité absolue)")
        for r in ko_req:
            ev = r.evidence[0] if r.evidence else "—"
            lines.append(f"- **{r.label}** ({r.weight} pts) : {ev}")
        lines.append("")

    if ko_opt:
        lines.append("## Critères recommandés non satisfaits")
        for r in ko_opt:
            lines.append(f"- {r.label} ({r.weight} pts)")
        lines.append("")

    return "\n".join(lines)


class ClaudeBudgetExceeded(Exception):
    """Levée quand le quota global de budget_guard a été atteint."""


class ClaudeServiceError(Exception):
    """Levée quand l'appel à l'API Claude échoue (rate limit, erreur serveur, réseau).

    Le message porté par cette exception est destiné à l'utilisateur final
    (français, non technique) ; le détail technique est loggé séparément.
    """


class ClaudeFeedback:
    def __init__(self, api_key: str = "") -> None:
        key = api_key or settings.anthropic_api_key
        if not key:
            raise ValueError("ANTHROPIC_API_KEY is required for AI feedback.")
        self.client = anthropic.Anthropic(api_key=key)

    def generate_feedback(
        self,
        parsed_cv: NormalizedCV,
        job_description: str,
        scoring_result: ScoringResult,
        sector_result: Optional["SectorDetectionResult"] = None,
        criteria_results: Optional[list[CriterionResult]] = None,
    ) -> str:
        if not budget_guard.check_and_increment():
            raise ClaudeBudgetExceeded(
                f"Claude calls limit reached ({budget_guard.limit})."
            )

        if sector_result is not None:
            sector_block = _build_sector_block(
                sector_result, criteria_results or [], cv_title=parsed_cv.job_title
            )
            user_content = f"""{_build_score_block(scoring_result)}
{sector_block}
## Offre d'emploi
{job_description[:2000]}

## Compétences détectées dans le CV
{", ".join(parsed_cv.skills_flat[:25]) or "aucune"}

## Extrait du CV
{parsed_cv.raw_text[:_CV_EXCERPT_MAX_CHARS]}

---
Génère un feedback structuré en 3 parties :

**1. POINTS FORTS** (2-3 éléments positifs spécifiques au métier de référence {sector_result.job_title})

**2. POINTS À AMÉLIORER** (basé sur les critères obligatoires non satisfaits — sois précis et actionnable, pas générique)

**3. CONSEIL PRIORITAIRE** (une action concrète sur le contenu existant du CV, à faire MAINTENANT pour ce poste spécifique)

Ton : professionnel, bienveillant, direct. Maximum 250 mots. En français."""
        else:
            user_content = f"""## Job Description
{job_description[:2000]}

## CV Analysis
**Detected skills:** {", ".join(parsed_cv.skills_flat[:25]) or "none"}
**Sections found:** {", ".join(parsed_cv.sections.keys())}
**Years of experience:** {parsed_cv.experience_years or "undetermined"}

{_build_score_block(scoring_result)}
## CV Text (excerpt)
{parsed_cv.raw_text[:_CV_EXCERPT_MAX_CHARS]}

---
Provide:
1. A 2-3 sentence fit assessment for this role
2. Top 5 specific improvements ranked by ATS impact
3. One structural improvement suggestion"""

        try:
            response = self.client.messages.create(
                model=settings.claude_model,
                max_tokens=1024,
                system=[
                    {
                        "type": "text",
                        "text": _SYSTEM_PROMPT,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                messages=[{"role": "user", "content": user_content}],
            )
        except anthropic.RateLimitError as exc:
            budget_guard.release()
            logger.warning("claude_feedback | rate limit Claude : %s", exc)
            raise ClaudeServiceError(
                "Le service IA est temporairement surchargé. Réessayez dans quelques instants."
            ) from exc
        except anthropic.APIConnectionError as exc:
            budget_guard.release()
            logger.warning("claude_feedback | erreur de connexion Claude : %s", exc)
            raise ClaudeServiceError(
                "Impossible de contacter le service IA. Vérifiez votre connexion et réessayez."
            ) from exc
        except anthropic.APIStatusError as exc:
            budget_guard.release()
            logger.warning("claude_feedback | erreur API Claude (%s) : %s", exc.status_code, exc)
            raise ClaudeServiceError(
                "Le service IA a rencontré une erreur. Réessayez plus tard."
            ) from exc
        except Exception:
            budget_guard.release()
            raise
        if not response.content or not hasattr(response.content[0], "text"):
            budget_guard.release()
            raise ClaudeServiceError("Le service IA a renvoyé une réponse inattendue.")
        return response.content[0].text
