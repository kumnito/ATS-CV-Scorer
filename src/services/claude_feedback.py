"""AI feedback on a CV for one job offer, verified line by line (lot 4c).

Claude no longer writes free markdown: it fills a `FeedbackReport` (native
structured output, `messages.parse`) whose rewrites cite CV line ids. A
deterministic verifier (`rewrite_verifier.py`) then checks every element
against the CV. Flow:

  1. first call — the CV as numbered lines, the offer keywords with their
     status in the CV, the skills tagged by origin;
  2. verification of every element;
  3. one regeneration at most, as a second conversation turn (previous JSON
     + violations), when a suggestion has a violation other than
     self-certification and `budget_guard` allows it (a failing strength is
     removed, never regenerated); the first message is cached, so the
     regeneration reads it at 0.1 × the input price;
  4. second verification: what still fails is removed, self-certification
     is stripped, the report is rendered to markdown.

An invalid JSON twice raises `ClaudeServiceError`: there is no fallback to
free text, which would not be verified.
"""

from __future__ import annotations

import logging
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterator, Literal, Optional

import anthropic
import pydantic

from src.core.budget_guard import budget_guard
from src.core.config import settings
from src.core.schemas import (
    CriterionResult,
    CVLine,
    FeedbackReport,
    ImprovementItem,
    NormalizedCV,
    RewriteItem,
    ScoringResult,
    StrengthItem,
    VerifiedFeedbackReport,
    VerifiedImprovement,
    VerifiedPriorityAdvice,
)
from src.core import pii
from src.core.emoji import strip_emoji
from src.core.text_norm import WORD_RE, fold
from src.services.cv_evidence import (
    ORIGIN_RANK,
    CVEvidence,
    KeywordEvidence,
    get_section_lines,
    keyword_evidence,
    line_origin,
    origin_of,
    pseudonymize_lines,
    term,
)
from src.services.rewrite_verifier import (
    Rewrite,
    Violation,
    ViolationCode,
    find_self_certification,
    strip_presence_claims,
    strip_self_certification,
    verify_free_text,
    verify_rewrite,
    verify_strength,
)
from src.services.semantic_scorer import MATCH_SCORE_GOOD, MATCH_SCORE_MIN, extract_jd_keywords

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

# Characters of CV line content sent to Claude. Lines beyond are not sent, but
# the verification covers the whole CV.
_CV_EXCERPT_MAX_CHARS = 6000
_JD_MAX_CHARS = 2000
_MAX_TOKENS = 2048
_MAX_STRENGTHS = 3
_MAX_IMPROVEMENTS = 4
# Displayed text (fixed labels, badge and footer excluded).
_MAX_DISPLAY_WORDS = 250

_SYSTEM_PROMPT = f"""Tu es un expert en recrutement et optimisation de CV pour le marché français.
Tu fournis des conseils précis, actionnables et bienveillants.
Réponds toujours en français, quelle que soit la langue du CV ou de l'offre, sauf \
« avant » et « apres » : ils sont dans la langue du CV. « avant » est le texte exact des \
lignes citées, et « apres » ne le traduit jamais (un CV en anglais garde une \
reformulation en anglais).
Sois direct et spécifique. Ta réponse est un objet JSON conforme au schéma imposé ; \
le texte des autres champs est en français, sans markdown.

RÈGLE ABSOLUE : {_NO_FABRICATION_RULE}

Le CV t'est fourni en lignes numérotées (L01, L02…). Une reformulation n'est \
acceptée que si elle cite des lignes existantes, reprend leur texte exact dans \
« avant », et n'utilise dans « après » que des mots de ces lignes ou du même \
poste ou projet, plus des mots de liaison. Un outil automatique vérifie chaque \
suggestion contre le CV : ne qualifie jamais toi-même tes suggestions (fidèle, \
vérifiée, exacte, sans invention, sans rien inventer…)."""

_SECTION_LABELS = {
    "experience": "expérience",
    "projects": "projet",
    "education": "formation",
    "certifications": "certification",
    "skills": "compétences",
    "languages": "langues",
    "summary": "profil",
    "header": "en-tête",
    "interests": "intérêts",
    "contact": "contact",
}
_NUMBERED_SECTIONS = {"experience", "projects", "education", "certifications"}

_STATUS_LABELS = {
    "practice": "pratiqué (expérience/projet)",
    "training": "formation seulement",
    "listed": "liste de compétences seulement",
    "profile": "profil/en-tête seulement",
    "planned": "prévu, non réalisé",
    "other": "autre section seulement",
    "absent": "ABSENT du CV",
}

# Extra instruction per code in the regeneration request.
_REGEN_HINTS = {
    ViolationCode.ANCHOR_MISMATCH: "« avant » doit reprendre exactement le texte des lignes citées, qui doivent exister",
    ViolationCode.JD_KEYWORD_ABSENT: "le CV ne contient pas ces mots : passe l'élément en hors_cv ou retire-les",
    ViolationCode.NEW_TERM: "le CV ne contient pas ces mots : retire-les",
    ViolationCode.NEW_NUMBER: "ces chiffres ne figurent pas dans ce poste ou projet : retire-les",
    ViolationCode.TRAINING_AS_PRACTICE: "le CV ne montre pas ces termes en pratique : retire-les ou passe l'élément en hors_cv",
    ViolationCode.CROSS_ENTRY: "ces termes appartiennent à un autre poste ou projet : retire-les",
    ViolationCode.PLANNED_AS_DONE: "le CV dit que ce n'est pas réalisé : ne le présente pas comme fait",
    ViolationCode.QUOTED_REWRITE: "ne cite pas entre guillemets un texte à ajouter au CV qui contient ces mots",
    ViolationCode.STRENGTH_UNSUPPORTED: "cite les lignes qui contiennent ces mots, ou retire-les du point fort",
    ViolationCode.KEYWORD_DROPPED: "garde dans « apres » ces mots-clés de l'offre, présents dans « avant »",
}

_VERIFIED_BADGE = (
    "✓ _Vérifié automatiquement : n'ajoute aucun terme, chiffre ou outil absent "
    "de la ligne d'origine._"
)
_NO_ADVICE_MD = "_Aucun conseil vérifiable pour cette offre._"
_LINE_ID_RE = re.compile(r"^\s*L?0*(\d+)\s*$", re.IGNORECASE)

FeedbackStage = Literal["drafting", "verifying", "regenerating", "done"]


# ── Prompt blocks ────────────────────────────────────────────────────────────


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
        # Claude la réinterprétait comme une note ATS. Elle reste affichée dans l'UI.
        "",
    ]
    ko_req = [r for r in criteria_results if r.score == 0 and r.required]
    ko_opt = [r for r in criteria_results if r.score == 0 and not r.required]

    if ko_req:
        lines.append("## Critères obligatoires non satisfaits (priorité absolue)")
        for r in ko_req:
            ev = pii.scrub(r.evidence[0]) if r.evidence else "—"
            lines.append(f"- **{r.label}** ({r.weight} pts) : {ev}")
        lines.append("")

    if ko_opt:
        lines.append("## Critères recommandés non satisfaits")
        for r in ko_opt:
            lines.append(f"- {r.label} ({r.weight} pts)")
        lines.append("")

    return "\n".join(lines)


def _line_label(line: CVLine) -> str:
    label = _SECTION_LABELS.get(line.section, "autre")
    if line.section in _NUMBERED_SECTIONS and line.entry is not None:
        label = f"{label} #{line.entry + 1}"
    return label


def _build_cv_lines_block(lines: list[CVLine], max_chars: int = _CV_EXCERPT_MAX_CHARS) -> str:
    """CV lines grouped by section, in order of first appearance."""
    order: list[str] = []
    for ln in lines:
        if ln.section not in order:
            order.append(ln.section)
    kept, used = [], 0
    for ln in lines:
        if used + len(ln.text) > max_chars:
            break
        kept.append(ln)
        used += len(ln.text)
    out = ["## CV (lignes numérotées)"]
    for section in order:
        rows = [ln for ln in kept if ln.section == section]
        if not rows:
            continue
        out.append(f"### {_SECTION_LABELS.get(section, 'autre').capitalize()}")
        for ln in rows:
            planned = " (prévu, non réalisé)" if ln.status == "planned" else ""
            out.append(f"{ln.id} [{_line_label(ln)}] {ln.text}{planned}")
    if len(kept) < len(lines):
        out.append(f"(… {len(lines) - len(kept)} lignes non affichées)")
    return "\n".join(out) + "\n"


def _build_keyword_block(kw_evidence: list[KeywordEvidence]) -> str:
    out = [
        "## Mots-clés de l'offre et leur présence dans le CV",
        "| Mot-clé | Dans le CV | Lignes |",
        "|---|---|---|",
    ]
    for k in kw_evidence:
        out.append(f"| {k.keyword} | {_STATUS_LABELS[k.status]} | {', '.join(k.line_ids) or '—'} |")
    return "\n".join(out) + "\n"


def _build_skills_block(parsed_cv: NormalizedCV, kw_evidence: list[KeywordEvidence], evidence: CVEvidence) -> str:
    """Skills of the CV grouped by origin (offer keywords found + skills_flat).

    Computed from the CV lines, so it is not empty for non-tech CVs whose
    skills_flat is.
    """
    seen: set[str] = set()
    items: list[KeywordEvidence] = []
    for k in kw_evidence + keyword_evidence(parsed_cv.skills_flat[:25], evidence):
        if k.status in ("absent", "other") or fold(k.keyword) in seen:
            continue
        seen.add(fold(k.keyword))
        items.append(k)
    groups = [
        ("Pratiquées (expérience/projet)", "practice"),
        ("Citées en formation", "training"),
        ("Listées seulement", "listed"),
        ("Affirmées dans le profil seulement", "profile"),
        ("Prévues, non réalisées", "planned"),
    ]
    out = ["## Compétences détectées dans le CV, par origine"]
    for label, status in groups:
        words = [k.keyword for k in items if k.status == status]
        out.append(f"- {label} : {', '.join(words) or 'aucune'}")
    return "\n".join(out) + "\n"


def _build_instructions(reference_title: Optional[str]) -> str:
    target = f" spécifiques au métier de référence {reference_title}" if reference_title else ""
    return f"""---
Produis le rapport (schéma imposé), en tutoyant le candidat :

- points_forts : 2 à 3 éléments positifs{target}. Chacun cite dans « lignes » les \
identifiants des lignes du CV qui le prouvent ; ne nomme un mot-clé de l'offre que s'il \
figure dans ces lignes.
- points_a_ameliorer : 2 à 4 éléments, en priorité les critères obligatoires non \
satisfaits, précis et actionnables. Pour chacun, « type » vaut :
  - "reformulation" : réécriture de lignes existantes du CV. « lignes » = identifiants \
des lignes réécrites, « avant » = leur texte exact, « apres » = la nouvelle version, \
avec les seuls mots de ces lignes, du même poste ou projet, et des mots de liaison ; \
aucun mot, chiffre, outil ou date qui n'y figure pas. Une phrase du CV peut couvrir \
plusieurs lignes numérotées (une ligne qui s'arrête sur « de », « et », « une »…, la \
suivante qui commence en minuscule) : cite toutes les lignes de la phrase et reprends \
leur texte complet dans « avant », jamais un fragment ;
  - "hors_cv" : un mot-clé ou une capacité attendue par l'offre que le CV ne démontre \
pas (ABSENT, formation seulement, liste seulement, profil seulement ou prévu). \
« mots_cles » = ces mots-clés, recopiés du tableau ; « constat » vide ; « action » = ce \
que le candidat doit acquérir ou réaliser (formation, projet), jamais une phrase à \
copier dans le CV ;
  - "structure" : organisation ou présentation du CV, « constat » seul.
- conseil_prioritaire : l'action la plus utile MAINTENANT pour ce poste, sous forme \
d'une reformulation de lignes existantes (mêmes règles).
- « mots_cles » (points à améliorer, conseil) : les mots-clés de l'offre concernés. \
L'outil affiche lui-même, à partir du tableau, où chacun figure dans le CV (pratiqué, \
formation, liste, profil, absent) : n'écris jamais toi-même dans « constat » ou \
« action » qu'un mot-clé est présent, absent ou seulement dans une section.

Style attendu d'une reformulation : réordonner les mots, condenser, regrouper des \
lignes d'un même poste ou projet, placer en tête les mots-clés de l'offre déjà présents \
dans ces lignes. Aucun mot nouveau : ni nom, ni adjectif, ni verbe absent des lignes \
citées et de leur poste ou projet, même s'il paraît évident (un synonyme ou un verbe \
conjugué autrement est refusé). Exemple (fictif) :
  avant : « Gestion des commandes fournisseurs et suivi des stocks, inventaire mensuel »
  accepté : « Inventaire mensuel, suivi des stocks et gestion des commandes fournisseurs »
  refusé : « Pilotage rigoureux de la chaîne d'approvisionnement » (pilotage, rigoureux, \
chaîne et approvisionnement ne figurent pas dans ces lignes)

Règles :
- Un mot ABSENT du CV, ou vu seulement en formation, en liste, en profil ou dans une \
ligne prévue, n'apparaît jamais dans un « apres » ancré sur une ligne d'expérience ou \
de projet, sauf s'il figure déjà dans ce poste ou projet.
- Une ligne marquée (prévu, non réalisé) décrit ce qui n'est pas fait : ne la présente \
jamais comme réalisée.
- Un « apres » garde tous les mots-clés de l'offre présents dans son « avant ».
- Dans « constat » et « action », ne mets pas entre guillemets un texte à ajouter au CV.
- Ne qualifie jamais tes suggestions (fidèle, vérifiée, exacte, sans invention…).
- Ton professionnel, bienveillant, direct. 200 mots maximum au total, sans compter \
« avant ». En français, sauf « avant » et « apres » (langue du CV)."""


def _build_user_content(
    parsed_cv: NormalizedCV,
    job_description: str,
    scoring_result: ScoringResult,
    lines: list[CVLine],
    kw_evidence: list[KeywordEvidence],
    evidence: CVEvidence,
    sector_result: Optional["SectorDetectionResult"],
    criteria_results: Optional[list[CriterionResult]],
) -> str:
    # job_title is cleaned at its creation (nlp_pipeline); scrubbed again here
    # in case a CV reaches this point without going through it.
    cv_title = pii.clean_job_title(parsed_cv.job_title, name=parsed_cv.header.name)
    parts = [_build_score_block(scoring_result)]
    if sector_result is not None:
        parts.append(_build_sector_block(sector_result, criteria_results or [], cv_title=cv_title))
    else:
        parts.append(f"- **Intitulé figurant en tête du CV** : {cv_title or 'non repéré'}\n")
    parts += [
        f"## Offre d'emploi\n{job_description[:_JD_MAX_CHARS]}\n",
        _build_keyword_block(kw_evidence),
        _build_skills_block(parsed_cv, kw_evidence, evidence),
        _build_cv_lines_block(lines),
        _build_instructions(sector_result.job_title if sector_result is not None else None),
    ]
    return "\n".join(parts)


# ── Verification ─────────────────────────────────────────────────────────────


def _norm_ids(ids: list[str]) -> tuple[str, ...]:
    """"L7", "l07", "07" → "L07"; anything else is kept and will not match."""
    out = []
    for raw in ids:
        m = _LINE_ID_RE.match(raw or "")
        out.append(f"L{int(m.group(1)):02d}" if m else raw)
    return tuple(out)


def _self_cert(text: str) -> list[Violation]:
    certs = find_self_certification(text)
    return [Violation(ViolationCode.SELF_CERTIFICATION, tuple(dict.fromkeys(certs)))] if certs else []


def _verify_rw(item: RewriteItem, evidence: CVEvidence, jd_keywords: list[str]) -> list[Violation]:
    """Checked once self-certification is stripped: its words ("reformulation
    fidèle") would otherwise count as new terms and force a regeneration."""
    rw = Rewrite(_norm_ids(item.lignes), item.avant, strip_self_certification(item.apres))
    return verify_rewrite(rw, evidence, jd_keywords) + _self_cert(item.apres)


def _verify_text(text: str, evidence: CVEvidence, jd_keywords: list[str]) -> list[Violation]:
    return verify_free_text(strip_self_certification(text), evidence, jd_keywords) + _self_cert(text)


@dataclass
class ItemCheck:
    """Violations of one element of the report, e.g. "points_a_ameliorer[1]"."""

    path: str
    violations: list[Violation]

    @property
    def blocking(self) -> list[Violation]:
        # Self-certification is stripped, never a reason to remove or regenerate.
        return [v for v in self.violations if v.code != ViolationCode.SELF_CERTIFICATION]

    @property
    def is_strength(self) -> bool:
        return self.path.startswith("points_forts")


def _needs_regeneration(checks: list[ItemCheck]) -> bool:
    """A blocking violation on a suggestion (improvement, priority advice).

    A strength is not a suggestion: when it fails, it is removed, without a
    regeneration (recette 4c: 3 regenerations out of 14 were for strengths
    only). If a regeneration happens for another reason, the strength
    violations are still sent, so that Claude can fix them at no extra cost.
    """
    return any(c.blocking and not c.is_strength for c in checks)


def _check_report(report: FeedbackReport, evidence: CVEvidence, jd_keywords: list[str]) -> list[ItemCheck]:
    checks: list[ItemCheck] = []
    for i, s in enumerate(report.points_forts):
        v = verify_strength(strip_self_certification(s.texte), _norm_ids(s.lignes), evidence, jd_keywords)
        checks.append(ItemCheck(f"points_forts[{i}]", v + _self_cert(s.texte)))
    for i, it in enumerate(report.points_a_ameliorer):
        # A hors_cv constat is never displayed: the system's facts replace it.
        v = [] if it.type == "hors_cv" else _verify_text(it.constat, evidence, jd_keywords)
        if it.type == "reformulation":
            if it.reformulation is None:
                v.append(Violation(ViolationCode.ANCHOR_MISMATCH, ("(aucune reformulation)",)))
            else:
                v += _verify_rw(it.reformulation, evidence, jd_keywords)
        elif it.type == "hors_cv" and it.action:
            v += _verify_text(it.action, evidence, jd_keywords)
        checks.append(ItemCheck(f"points_a_ameliorer[{i}]", v))
    c = report.conseil_prioritaire
    v = _verify_text(c.constat, evidence, jd_keywords) + _verify_rw(c.reformulation, evidence, jd_keywords)
    checks.append(ItemCheck("conseil_prioritaire", v))
    return checks


def _regen_request(checks: list[ItemCheck]) -> str:
    rows = []
    for c in checks:
        for v in c.blocking:
            hint = _REGEN_HINTS.get(v.code, "")
            rows.append(f"- {c.path} : {v.describe()}" + (f" ({hint})" if hint else ""))
    return (
        "Le vérificateur automatique a relevé ces violations dans ton rapport :\n"
        + "\n".join(rows)
        + "\n\nRenvoie le rapport complet, au même format. Corrige chaque élément signalé en "
        "n'utilisant que les mots des lignes citées, du même poste ou projet, et des mots de "
        "liaison ; si le CV ne démontre pas la capacité, transforme l'élément en type "
        "\"hors_cv\" (action à acquérir). Ne modifie pas les éléments non signalés. Ne qualifie "
        "pas tes suggestions. Le rapport complet tient en 200 mots au plus, sans compter « avant »."
    )


def _strip_rewrite(rw: RewriteItem) -> RewriteItem:
    return rw.model_copy(update={"lignes": list(_norm_ids(rw.lignes)), "apres": strip_self_certification(rw.apres)})


_FACT_PLACES = {
    "experience": "en expérience",
    "projects": "en projet",
    "education": "en formation",
    "certifications": "en certification",
    "skills": "en liste de compétences",
    "languages": "dans les langues",
    "summary": "dans le profil",
    "header": "dans le profil",
}
_MAX_FACT_KEYWORDS = 4


def _join_fr(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " et " + parts[-1]


def _keyword_lines(keyword: str, evidence: CVEvidence) -> list[str]:
    """Lines holding a keyword, as `keyword_evidence` finds them."""
    return evidence.lines_with(term(keyword)) if len(keyword.split()) == 1 else evidence.phrase_lines(keyword)


def _group_by_root(keywords: list[str]) -> list[list[str]]:
    """Keywords sharing a key (same folded form, plural or Snowball root) form
    one group: « indienne » / « indiens », « accompagner » / « accompagnement »."""
    groups: list[tuple[set[str], list[str]]] = []
    for kw in keywords:
        keys = set(term(kw).keys) if len(kw.split()) == 1 else {f"phrase:{fold(kw)}"}
        hits = [g for g in groups if not g[0].isdisjoint(keys)]
        merged_keys, merged_words = keys, []
        for g in hits:
            merged_keys |= g[0]
            merged_words += g[1]
            groups.remove(g)
        groups.append((merged_keys, merged_words + [kw]))
    # Order of first appearance.
    order = {kw: i for i, kw in enumerate(keywords)}
    return sorted((g[1] for g in groups), key=lambda words: min(order[w] for w in words))


def _que(places: list[str]) -> str:
    """ "que dans le profil", "qu'en projet et dans le profil" """
    text = _join_fr(places)
    return f"qu'{text}" if text.startswith("en ") else f"que {text}"


def keyword_facts(keywords: list[str], evidence: CVEvidence) -> list[str]:
    """Where each keyword appears in the CV, written by the system (lot 4c-bis).

    A fact is about the word, not the capability: a CV can show a capability
    with other words. Keywords with the same root are one fact.

    le mot « LLM » apparaît en projet, en liste de compétences et dans le profil
    le mot « RAG » n'apparaît qu'en liste de compétences et dans le profil
    les mots « indienne » et « indiens » sont absents du CV
    """
    first: dict[str, str] = {}
    for k in keywords:
        if k and k.strip():
            first.setdefault(fold(k).strip(), k.strip())
    facts = []
    for words in _group_by_root(list(first.values()))[:_MAX_FACT_KEYWORDS]:
        plural = len(words) > 1
        quoted = _join_fr([f"« {w} »" for w in words])
        expression = not plural and len(words[0].split()) > 1
        if plural:
            label = f"les mots {quoted}"
        else:
            label = f"l'expression {quoted}" if expression else f"le mot {quoted}"
        ids = list(dict.fromkeys(i for w in words for i in _keyword_lines(w, evidence)))
        if not ids:
            absent = "sont absents" if plural else "est absente" if expression else "est absent"
            facts.append(f"{label} {absent} du CV")
            continue
        origins = {line_origin(evidence.lines[i]) for i in ids}
        status = next(o for o in ORIGIN_RANK if o in origins)
        sections = sorted({evidence.lines[i].section for i in ids}, key=lambda sec: ORIGIN_RANK.index(origin_of(sec)))
        places = list(dict.fromkeys(_FACT_PLACES.get(sec, "dans une autre section") for sec in sections))
        verb = "apparaissent" if plural else "apparaît"
        if status == "practice":
            facts.append(f"{label} {verb} {_join_fr(places)}")
        elif status == "planned":
            facts.append(f"{label} n'{verb} que sur une ligne prévue, non réalisée ({_join_fr(places)})")
        else:
            facts.append(f"{label} n'{verb} {_que(places)}")
    return facts


def _rewrite_words(rw: RewriteItem) -> tuple[str, ...]:
    return tuple(fold(w) for w in WORD_RE.findall(rw.apres or ""))


def _same_rewrite(a: RewriteItem, b: RewriteItem) -> bool:
    """Same "after" text, or the same lines rewritten with the same words."""
    wa, wb = _rewrite_words(a), _rewrite_words(b)
    return wa == wb or (set(_norm_ids(a.lignes)) == set(_norm_ids(b.lignes)) and sorted(wa) == sorted(wb))


@dataclass
class _CleanStats:
    presence_claims: int = 0
    duplicates: int = 0


def _clean_report(
    report: FeedbackReport,
    checks: list[ItemCheck],
    regenerated: bool,
    evidence: CVEvidence,
    jd_keywords: list[str],
) -> tuple[VerifiedFeedbackReport, _CleanStats]:
    """Remove what still fails, strip self-certification and presence claims,
    add the system's keyword facts, remove duplicates, enforce item counts."""
    by_path = {c.path: c for c in checks}
    removed = 0  # suggestions only: a removed strength is not announced in the footer
    cs = _CleanStats()

    def claude_text(text: str, keywords: list[str]) -> str:
        text, n = strip_presence_claims(strip_self_certification(text), jd_keywords + keywords)
        cs.presence_claims += n
        return text

    strengths = []
    for i, s in enumerate(report.points_forts):
        if by_path[f"points_forts[{i}]"].blocking:
            continue
        strengths.append(StrengthItem(texte=strip_self_certification(s.texte), lignes=list(_norm_ids(s.lignes))))

    improvements: list[VerifiedImprovement] = []
    for i, it in enumerate(report.points_a_ameliorer):
        if by_path[f"points_a_ameliorer[{i}]"].blocking:
            removed += 1
            continue
        item = {
            "type": it.type,
            "mots_cles": it.mots_cles,
            "faits": keyword_facts(it.mots_cles, evidence),
            # hors_cv: Claude's constat is replaced by the facts.
            "constat": "" if it.type == "hors_cv" else claude_text(it.constat, it.mots_cles),
            "reformulation": _strip_rewrite(it.reformulation) if it.type == "reformulation" else None,
            "action": claude_text(it.action, it.mots_cles) if it.type == "hors_cv" and it.action else None,
        }
        improvements.append(VerifiedImprovement(**item))

    advice: Optional[VerifiedPriorityAdvice] = None
    if by_path["conseil_prioritaire"].blocking:
        removed += 1
        # The first verified rewrite takes its place.
        promoted = next((it for it in improvements if it.type == "reformulation"), None)
        if promoted is not None:
            improvements.remove(promoted)
            advice = VerifiedPriorityAdvice(
                constat=promoted.constat, mots_cles=promoted.mots_cles, faits=promoted.faits,
                reformulation=promoted.reformulation,
            )
    else:
        c = report.conseil_prioritaire
        advice = VerifiedPriorityAdvice(
            constat=claude_text(c.constat, c.mots_cles),
            mots_cles=c.mots_cles,
            faits=keyword_facts(c.mots_cles, evidence),
            reformulation=_strip_rewrite(c.reformulation),
        )

    # The priority advice repeating a rewrite of section 2: shown once, as the advice.
    if advice is not None:
        kept = [
            it for it in improvements
            if not (it.type == "reformulation" and _same_rewrite(it.reformulation, advice.reformulation))
        ]
        cs.duplicates = len(improvements) - len(kept)
        improvements = kept

    while len(improvements) > _MAX_IMPROVEMENTS:
        improvements.pop(_drop_index(improvements))

    return VerifiedFeedbackReport(
        points_forts=strengths[:_MAX_STRENGTHS],
        points_a_ameliorer=improvements,
        conseil_prioritaire=advice,
        suggestions_retirees=removed,
        regeneration=regenerated,
    ), cs


# Improvements dropped first when there are too many: same order as the word
# limit (structure, then rewrites, then off-CV actions).
_DROP_ORDER = ("structure", "reformulation", "hors_cv")


def _drop_index(improvements: list[ImprovementItem]) -> int:
    """Index of the improvement to drop first: the last one of the first type in _DROP_ORDER."""
    for kind in _DROP_ORDER:
        idx = [i for i, it in enumerate(improvements) if it.type == kind]
        if idx:
            return idx[-1]
    return len(improvements) - 1


def _count_rewrites(report: FeedbackReport) -> int:
    return sum(1 for it in report.points_a_ameliorer if it.type == "reformulation") + 1


def _verified_rewrites(report: VerifiedFeedbackReport) -> int:
    n = sum(1 for it in report.points_a_ameliorer if it.type == "reformulation")
    return n + (1 if report.conseil_prioritaire else 0)


# ── Rendering ────────────────────────────────────────────────────────────────


# Last resort, at display: a "(cid:N)" or private-use glyph that extraction
# could not repair (embedded font without ToUnicode). Known cases are fixed at
# extraction (src/core/pdf_glyphs.py).
_EXTRACTION_ARTEFACT_RE = re.compile(r"\(cid:\d+\)|[\ue000-\uf8ff]")


def _clean_text(text: str) -> str:
    """One display line: CV lines joined by " / ", without their bullets."""
    text = _EXTRACTION_ARTEFACT_RE.sub("", text or "")
    parts = [re.sub(r"^[\s\-•*]+", "", ln).strip() for ln in text.splitlines()]
    return " / ".join(re.sub(r"\s{2,}", " ", p) for p in parts if p)


def _strength_origin(line_ids: list[str], evidence: CVEvidence) -> str:
    labels: list[str] = []
    for i in line_ids:
        ln = evidence.lines.get(i)
        if ln is None:
            continue
        label = "prévu" if ln.status == "planned" else _SECTION_LABELS.get(ln.section, "autre")
        if label not in labels:
            labels.append(label)
    return ", ".join(labels)


def _rewrite_md(rw: RewriteItem, indent: str) -> list[str]:
    return [
        f"{indent}- **Avant :** « {_clean_text(rw.avant)} »",
        f"{indent}- **Après :** « {_clean_text(rw.apres)} »",
        f"{indent}- {_VERIFIED_BADGE}",
    ]


def _display_words(report: VerifiedFeedbackReport) -> int:
    """Words written by Claude. The "Avant" text is quoted from the CV and not
    counted: with it, 12 verified elements were cut in the recette 4c."""
    texts = [s.texte for s in report.points_forts]
    for it in report.points_a_ameliorer:
        texts += [it.constat, it.action or ""]
        if it.reformulation:
            texts.append(it.reformulation.apres)
    if report.conseil_prioritaire:
        c = report.conseil_prioritaire
        texts += [c.constat, c.reformulation.apres]
    return sum(len(WORD_RE.findall(t)) for t in texts)


def _next_cut(report: VerifiedFeedbackReport) -> Optional[VerifiedFeedbackReport]:
    """The report without its least useful element, or None if nothing can go.

    Kept in this order (lot 4c-bis): priority advice, first strength, off-CV
    actions, verified rewrites, other strengths, structure items. So cut:
    structure, other strengths, rewrites, off-CV actions, first strength. The
    priority advice is never cut.
    """
    items = report.points_a_ameliorer

    def without_last(kind: str) -> Optional[VerifiedFeedbackReport]:
        idx = [i for i, it in enumerate(items) if it.type == kind]
        if not idx:
            return None
        return report.model_copy(update={"points_a_ameliorer": items[: idx[-1]] + items[idx[-1] + 1:]})

    strengths = report.points_forts
    return (
        without_last("structure")
        or (report.model_copy(update={"points_forts": strengths[:-1]}) if len(strengths) > 1 else None)
        or without_last("reformulation")
        or without_last("hors_cv")
        or (report.model_copy(update={"points_forts": []}) if strengths else None)
    )


def _trim_to_word_limit(report: VerifiedFeedbackReport) -> tuple[VerifiedFeedbackReport, int]:
    """Cut the least useful elements (`_next_cut`) until ≤ 250 words."""
    trimmed = 0
    while _display_words(report) > _MAX_DISPLAY_WORDS:
        cut = _next_cut(report)
        if cut is None:
            break
        report = cut
        trimmed += 1
    return report.model_copy(update={"elements_non_affiches": trimmed}), trimmed


def _facts_md(facts: list[str]) -> str:
    return " ; ".join(facts)


def _length_note(n: int) -> str:
    return (
        "_1 élément non affiché (limite de longueur)._"
        if n == 1
        else f"_{n} éléments non affichés (limite de longueur)._"
    )


# Section titles of the feedback: sentence case, no emoji (the capitals come
# from the CSS of the interface: title system, CLAUDE.md).
SECTION_TITLES = ("1. Points forts", "2. Points à améliorer", "3. Conseil prioritaire")
OUT_OF_CV_TITLE = "À acquérir (hors CV)"


def render_markdown(report: VerifiedFeedbackReport, evidence: CVEvidence) -> str:
    md = [f"### {SECTION_TITLES[0]}", ""]
    if report.points_forts:
        for s in report.points_forts:
            origin = _strength_origin(s.lignes, evidence)
            md.append(f"- {s.texte}" + (f" _({origin})_" if origin else ""))
    else:
        md.append("_Aucun point fort vérifiable._")

    md += ["", f"### {SECTION_TITLES[1]}", ""]
    in_cv = [it for it in report.points_a_ameliorer if it.type != "hors_cv"]
    out_cv = [it for it in report.points_a_ameliorer if it.type == "hors_cv"]
    for it in in_cv:
        md.append(f"- {it.constat or 'Reformulation de lignes existantes.'}")
        if it.faits:
            md.append(f"  - _Mots-clés de l'offre : {_facts_md(it.faits)}_")
        if it.type == "reformulation" and it.reformulation:
            md += _rewrite_md(it.reformulation, "  ")
    if out_cv:
        md += ["", f"#### {OUT_OF_CV_TITLE}", ""]
        for it in out_cv:
            # The finding is the system's facts, never Claude's text.
            parts = [p for p in (_facts_md(it.faits), it.action) if p]
            md.append("- " + " → ".join(parts))
    trimmed = report.elements_non_affiches
    note_in_section_2 = False
    if not report.points_a_ameliorer:
        if trimmed:
            md.append(_length_note(trimmed))
            note_in_section_2 = True
        elif report.suggestions_retirees:
            md.append("_Aucun point à améliorer vérifiable._")
        else:
            md.append("_Rien d'autre à signaler : voir le conseil prioritaire._")

    md += ["", f"### {SECTION_TITLES[2]}", ""]
    if report.conseil_prioritaire:
        c = report.conseil_prioritaire
        if c.constat:
            md += [c.constat, ""]
        if c.faits:
            md += [f"_Mots-clés de l'offre : {_facts_md(c.faits)}_", ""]
        md += _rewrite_md(c.reformulation, "")
    else:
        md.append(_NO_ADVICE_MD)

    footer = []
    n = report.suggestions_retirees
    if n:
        footer.append(
            f"_{n} suggestion retirée : elle attribuait au CV des éléments qu'il ne contient pas._"
            if n == 1
            else f"_{n} suggestions retirées : elles attribuaient au CV des éléments qu'il ne contient pas._"
        )
    if trimmed and not note_in_section_2:
        footer.append(_length_note(trimmed))
    if footer:
        md += ["", "---"] + footer
    # No emoji in the interface: Claude's texts may hold some.
    return strip_emoji("\n".join(md))


# ── Service ──────────────────────────────────────────────────────────────────


class ClaudeBudgetExceeded(Exception):
    """Levée quand le quota global de budget_guard a été atteint."""


class ClaudeServiceError(Exception):
    """Levée quand l'appel à l'API Claude échoue (rate limit, erreur serveur, réseau).

    Le message porté par cette exception est destiné à l'utilisateur final
    (français, non technique) ; le détail technique est loggé séparément.
    """


@dataclass
class FeedbackStats:
    """Codes and counters only: no CV content (Space logs must hold no personal data)."""

    calls: int = 0
    regenerated: bool = False
    regen_skipped_budget: bool = False
    regen_failed: bool = False      # API error on the regeneration
    invalid_json: int = 0
    first_flagged: int = 0          # elements with a blocking violation, first report
    final_flagged: int = 0          # same, report finally used
    removed: int = 0                # suggestions removed by the verifier
    strengths_removed: int = 0      # strengths removed by the verifier (no regeneration)
    presence_claims_stripped: int = 0  # Claude sentences about keyword presence, removed
    duplicates_removed: int = 0     # section-2 rewrites repeating the priority advice
    trimmed: int = 0                # dropped to fit the 250-word limit
    rewrites_final: int = 0         # rewrites in the report finally used
    rewrites_verified: int = 0      # rewrites displayed
    rewrites_removed: int = 0       # rewrites removed by the verifier
    self_certifications: int = 0
    first_codes: Counter = field(default_factory=Counter)
    codes: Counter = field(default_factory=Counter)
    input_tokens: int = 0           # uncached input (usage.input_tokens)
    output_tokens: int = 0
    cache_write_tokens: int = 0     # usage.cache_creation_input_tokens (1.25 × input price)
    cache_read_tokens: int = 0      # usage.cache_read_input_tokens (0.1 × input price)
    latency_s: float = 0.0
    request_ids: list[str] = field(default_factory=list)


def _fmt_codes(codes: Counter) -> str:
    return ",".join(f"{c}:{n}" for c, n in sorted(codes.items())) or "-"


@dataclass
class FeedbackResult:
    report: VerifiedFeedbackReport
    markdown: str
    stats: FeedbackStats
    # Claude's raw reports (first, then regenerated) and the first-round
    # violations, for local review (recette). Never logged nor sent by the API.
    drafts: list[FeedbackReport] = field(default_factory=list)
    first_violations: list[str] = field(default_factory=list)


@dataclass
class FeedbackProgress:
    stage: FeedbackStage
    result: Optional[FeedbackResult] = None


class ClaudeFeedback:
    def __init__(self, api_key: str = "") -> None:
        key = api_key or settings.anthropic_api_key
        if not key:
            raise ValueError("ANTHROPIC_API_KEY is required for AI feedback.")
        self.client = anthropic.Anthropic(api_key=key)

    def _call(self, messages: list[dict], stats: FeedbackStats) -> Optional[FeedbackReport]:
        """One billed call (its budget slot is already reserved). None = invalid JSON."""
        start = time.perf_counter()
        stats.calls += 1
        try:
            response = self.client.messages.parse(
                model=settings.claude_model,
                max_tokens=_MAX_TOKENS,
                system=[{"type": "text", "text": _SYSTEM_PROMPT}],
                messages=messages,
                output_format=FeedbackReport,
            )
        except pydantic.ValidationError:
            # Billed, so the slot is kept. Usage is lost with the response.
            stats.latency_s += time.perf_counter() - start
            stats.invalid_json += 1
            return None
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
        stats.latency_s += time.perf_counter() - start
        usage = getattr(response, "usage", None)
        stats.input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
        stats.output_tokens += int(getattr(usage, "output_tokens", 0) or 0)
        stats.cache_write_tokens += int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
        stats.cache_read_tokens += int(getattr(usage, "cache_read_input_tokens", 0) or 0)
        request_id = getattr(response, "_request_id", None)
        if isinstance(request_id, str):
            stats.request_ids.append(request_id)
        # A cut or refused output may not follow the schema.
        if getattr(response, "stop_reason", None) in ("max_tokens", "refusal"):
            stats.invalid_json += 1
            return None
        report = getattr(response, "parsed_output", None)
        if not isinstance(report, FeedbackReport):
            stats.invalid_json += 1
            return None
        return report

    def iter_feedback(
        self,
        parsed_cv: NormalizedCV,
        job_description: str,
        scoring_result: ScoringResult,
        sector_result: Optional["SectorDetectionResult"] = None,
        criteria_results: Optional[list[CriterionResult]] = None,
        company: str = "",
    ) -> Iterator[FeedbackProgress]:
        """Yield the progress stages, then "done" with the result.

        The UI shows a message per stage: the first call takes ~12 s and a
        regeneration adds 5 to 10 s.
        """
        if not budget_guard.check_and_increment():
            raise ClaudeBudgetExceeded(f"Claude calls limit reached ({budget_guard.limit}).")
        yield FeedbackProgress("drafting")

        # Pseudonymised once, for the prompt and the verifier alike: a rewrite
        # anchored on a line is checked against the text Claude saw.
        lines = pseudonymize_lines(get_section_lines(parsed_cv), parsed_cv)
        evidence = CVEvidence.from_lines(lines)
        jd_keywords = extract_jd_keywords(job_description, company)
        kw_ev = keyword_evidence(jd_keywords, evidence)
        user_content = _build_user_content(
            parsed_cv, job_description, scoring_result, lines, kw_ev, evidence, sector_result, criteria_results
        )
        # Cache breakpoint on the first user message: system prompt + CV +
        # offer + keywords (~5 000 tokens, above the 1 024-token minimum of
        # Sonnet 4.6). The regeneration resends this exact prefix and reads it
        # at 0.1 × the input price; the write costs 1.25 × on the first call.
        messages: list[dict] = [
            {"role": "user", "content": [{"type": "text", "text": user_content, "cache_control": {"type": "ephemeral"}}]}
        ]
        stats = FeedbackStats()

        first = self._call(messages, stats)
        yield FeedbackProgress("verifying")
        first_checks = _check_report(first, evidence, jd_keywords) if first else []
        stats.first_flagged = sum(1 for c in first_checks if c.blocking)
        stats.first_codes = Counter(v.code.value for c in first_checks for v in c.violations)

        report, checks, second = first, first_checks, None
        if first is None or _needs_regeneration(first_checks):
            if budget_guard.check_and_increment():
                stats.regenerated = True
                yield FeedbackProgress("regenerating")
                if first is None:
                    second = self._call(messages, stats)
                else:
                    try:
                        second = self._call(
                            messages
                            + [
                                {"role": "assistant", "content": first.model_dump_json()},
                                {"role": "user", "content": _regen_request(first_checks)},
                            ],
                            stats,
                        )
                    except ClaudeServiceError:
                        # Slot already released by _call. The first report is
                        # still verifiable: what fails is removed below.
                        stats.regen_failed = True
                        second = None
                if second is not None:
                    report, checks = second, _check_report(second, evidence, jd_keywords)
            else:
                stats.regen_skipped_budget = True

        if report is None:
            self._log(stats)
            raise ClaudeServiceError(
                "Le service IA a renvoyé une réponse inexploitable. Réessayez dans quelques instants."
            )

        stats.final_flagged = sum(1 for c in checks if c.blocking)
        stats.codes = Counter(v.code.value for c in checks for v in c.violations)
        stats.self_certifications = stats.codes.get(ViolationCode.SELF_CERTIFICATION.value, 0)
        stats.rewrites_final = _count_rewrites(report)
        blocked = {c.path for c in checks if c.blocking}
        stats.rewrites_removed = sum(
            1 for i, it in enumerate(report.points_a_ameliorer)
            if it.type == "reformulation" and f"points_a_ameliorer[{i}]" in blocked
        ) + ("conseil_prioritaire" in blocked)
        verified, clean = _clean_report(
            report, checks, stats.regenerated and not stats.regen_failed, evidence, jd_keywords
        )
        stats.presence_claims_stripped = clean.presence_claims
        stats.duplicates_removed = clean.duplicates
        verified, stats.trimmed = _trim_to_word_limit(verified)
        stats.removed = verified.suggestions_retirees
        stats.strengths_removed = sum(1 for c in checks if c.is_strength and c.blocking)
        stats.rewrites_verified = _verified_rewrites(verified)
        self._log(stats)
        yield FeedbackProgress(
            "done",
            FeedbackResult(
                report=verified,
                markdown=render_markdown(verified, evidence),
                stats=stats,
                drafts=[r for r in (first, second) if r is not None],
                first_violations=[f"{c.path} : {v.describe()}" for c in first_checks for v in c.violations],
            ),
        )

    @staticmethod
    def _log(stats: FeedbackStats) -> None:
        logger.info(
            "claude_feedback | verify first=%d final=%d dropped=%d regen=%s invalid_json=%d "
            "rewrites=%d/%d strengths_dropped=%d presence_stripped=%d duplicates=%d trimmed=%d "
            "first_codes=%s codes=%s tokens_in=%d tokens_out=%d "
            "cache_write=%d cache_read=%d latency=%.1fs",
            stats.first_flagged,
            stats.final_flagged,
            stats.removed,
            "skipped_budget" if stats.regen_skipped_budget else "api_error" if stats.regen_failed else stats.regenerated,
            stats.invalid_json,
            stats.rewrites_verified,
            stats.rewrites_final,
            stats.strengths_removed,
            stats.presence_claims_stripped,
            stats.duplicates_removed,
            stats.trimmed,
            _fmt_codes(stats.first_codes),
            _fmt_codes(stats.codes),
            stats.input_tokens,
            stats.output_tokens,
            stats.cache_write_tokens,
            stats.cache_read_tokens,
            stats.latency_s,
        )

    def generate_result(self, *args, **kwargs) -> FeedbackResult:
        result = None
        for progress in self.iter_feedback(*args, **kwargs):
            result = progress.result or result
        assert result is not None
        return result

    def generate_report(self, *args, **kwargs) -> VerifiedFeedbackReport:
        return self.generate_result(*args, **kwargs).report

    def generate_feedback(
        self,
        parsed_cv: NormalizedCV,
        job_description: str,
        scoring_result: ScoringResult,
        sector_result: Optional["SectorDetectionResult"] = None,
        criteria_results: Optional[list[CriterionResult]] = None,
        company: str = "",
    ) -> str:
        """The verified feedback rendered to markdown (UI and API compatible)."""
        return self.generate_result(
            parsed_cv, job_description, scoring_result, sector_result, criteria_results, company
        ).markdown
