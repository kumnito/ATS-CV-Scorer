"""Deterministic verification of AI rewrite suggestions against the CV (lot 4b).

The LLM no longer judges whether a suggestion is faithful: these pure
functions do. A rewrite ("before" → "after", anchored on CV line ids) is
rejected when its "after" text:

  JD_KEYWORD_ABSENT     uses a keyword of the offer that the CV does not contain;
  NEW_TERM              adds a content word found nowhere in the CV;
  NEW_NUMBER            adds a number or date absent from the anchored entry
                        (a "5" elsewhere in the CV does not justify "5 containers");
  TRAINING_AS_PRACTICE  brings into an experience/project line a term the CV
                        only shows in training, a skills list or the profile —
                        or into the profile a term shown only in training/lists;
  CROSS_ENTRY           brings into an experience/project line a term from
                        another job or project;
  ANCHOR_MISMATCH       cites line ids that do not exist, or a "before" text
                        that is not the text of those lines;
  PLANNED_AS_DONE       presents as done a term the CV only shows on a line
                        that says it is not done yet ("non codée", "prévu");
  KEYWORD_DROPPED       removes an offer keyword that its "before" text holds
                        (lot 4c-bis: "Application IA générative" dropped);
  SELF_CERTIFICATION    calls itself faithful / verified / invention-free.

Free text (findings, actions) is checked for SELF_CERTIFICATION and for
quoted rewrites (QUOTED_REWRITE). Strengths must cite lines that contain the
offer keywords they name (STRENGTH_UNSUPPORTED).

Scope: content words are compared, not meaning. Two words of the same entry
recombined into a false claim ("tests on relevance" when the project mentions
both tests and relevance) are not detected.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from src.core.text_norm import fold, is_planned
from src.services.cv_evidence import CVEvidence, Term, numbers, origin_of, term, terms


class ViolationCode(StrEnum):
    ANCHOR_MISMATCH = "ANCHOR_MISMATCH"
    JD_KEYWORD_ABSENT = "JD_KEYWORD_ABSENT"
    NEW_TERM = "NEW_TERM"
    NEW_NUMBER = "NEW_NUMBER"
    TRAINING_AS_PRACTICE = "TRAINING_AS_PRACTICE"
    CROSS_ENTRY = "CROSS_ENTRY"
    PLANNED_AS_DONE = "PLANNED_AS_DONE"
    KEYWORD_DROPPED = "KEYWORD_DROPPED"
    SELF_CERTIFICATION = "SELF_CERTIFICATION"
    QUOTED_REWRITE = "QUOTED_REWRITE"
    STRENGTH_UNSUPPORTED = "STRENGTH_UNSUPPORTED"


_MESSAGES = {
    ViolationCode.ANCHOR_MISMATCH: "lignes citées introuvables ou texte « avant » différent du CV",
    ViolationCode.JD_KEYWORD_ABSENT: "mots-clés de l'offre absents du CV",
    ViolationCode.NEW_TERM: "termes absents du CV",
    ViolationCode.NEW_NUMBER: "chiffres ou dates absents de ce poste ou projet",
    ViolationCode.TRAINING_AS_PRACTICE: (
        "termes que le CV ne montre qu'en formation, en liste de compétences ou en profil, "
        "présentés comme pratiqués"
    ),
    ViolationCode.CROSS_ENTRY: "termes venant d'un autre poste ou projet",
    ViolationCode.PLANNED_AS_DONE: (
        "termes que le CV présente comme prévus ou non réalisés, présentés comme réalisés"
    ),
    ViolationCode.KEYWORD_DROPPED: "mots-clés de l'offre présents dans « avant » et retirés de « après »",
    ViolationCode.SELF_CERTIFICATION: "auto-qualification de la suggestion (fidèle, vérifiée…)",
    ViolationCode.QUOTED_REWRITE: "texte cité contenant des termes absents du CV",
    ViolationCode.STRENGTH_UNSUPPORTED: "mots-clés non présents dans les lignes citées",
}


@dataclass(frozen=True)
class Violation:
    code: ViolationCode
    terms: tuple[str, ...] = ()

    def describe(self) -> str:
        """French description, used in the regeneration request."""
        base = _MESSAGES[self.code]
        return f"{self.code} — {base} : {', '.join(self.terms)}" if self.terms else f"{self.code} — {base}"


@dataclass(frozen=True)
class Rewrite:
    line_ids: tuple[str, ...]
    before: str
    after: str


# Words a rewrite may add without claiming anything (connectors). No
# capability verb here (deploy, design, lead…): those are claims.
NEUTRAL_WORDS = frozenset(
    fold(w)
    for w in (
        "notamment", "incluant", "inclus", "incluse", "dont", "via", "grâce", "ainsi",
        "également", "principalement", "comprenant", "including", "using", "notably",
        "mainly", "such", "etc",
    )
)

# An anchored "before" must reuse at least this share of its words from the cited lines.
_ANCHOR_MIN_OVERLAP = 0.8
# Quoted text shorter than this is a term, not a rewrite.
_QUOTE_MIN_WORDS = 4

# Matched on folded text. Phrase-based on purpose: "inventaire", "programme de
# fidélité" or "vérifié les livraisons" are CV content, not self-certification.
_SELF_CERT_RE = re.compile(
    r"\b(?:reformulation|formulation|suggestion|proposition|version|phrase)s?\s+"
    r"(?:\w+\s+){0,2}?(?:fideles?|verifiees?|exactes?)\b"
    r"|\bfideles?\s+(?:au|a votre|a ton)\s+cv\b"
    r"|\b(?:sans|zero|aucune|0)\s+(?:aucune\s+)?invention\b"
    r"|\bsans\s+(?:rien\s+|jamais\s+)?(?:y\s+)?inventer\b"
    r"|\bn'?\s*invente\s+rien\b|\brien\s+(?:n'est\s+|d')?invente\b"
    r"|\bconforme\s+(?:au|a votre|a ton)\s+cv\b"
    r"|\b100\s*%\s*(?:fidele|exact|vrai)"
    r"|\bfaithful\b|\bno\s+fabrication\b|\bwithout\s+(?:inventing|fabricat)"
    r"|\bwithout\s+making\s+(?:anything|things)\s+up\b|\bnothing\s+(?:is\s+)?invented\b"
)
_QUOTE_RE = re.compile(r"«\s*([^»]+?)\s*»|“([^”]+)”|\"([^\"]+)\"")
_PARENS_RE = re.compile(r"\s*\([^()]*\)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CLAUSE_SPLIT_RE = re.compile(r"\s+[—–-]\s+")


# ── Self-certification ───────────────────────────────────────────────────────


def find_self_certification(text: str) -> list[str]:
    return [m.group(0) for m in _SELF_CERT_RE.finditer(fold(text or ""))]


def strip_self_certification(text: str) -> str:
    """Remove the parentheses, dash clauses or sentences that self-certify."""
    if not find_self_certification(text):
        return text
    text = _PARENS_RE.sub(lambda m: "" if find_self_certification(m.group(0)) else m.group(0), text)
    kept_sentences = []
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        clauses = [c for c in _CLAUSE_SPLIT_RE.split(sentence) if not find_self_certification(c)]
        if clauses:
            kept_sentences.append(" — ".join(clauses))
    return " ".join(kept_sentences).strip()


# ── Presence claims (lot 4c-bis) ─────────────────────────────────────────────
#
# Whether an offer keyword is in the CV is a fact the system displays, from
# KeywordEvidence. Claude wrote "LLM is only in the skills list" while four
# project lines name it. A sentence of Claude's text that names an offer
# keyword together with an absence or restriction marker is removed, like
# self-certification: no regeneration. Explicit markers only; a looser claim
# ("sans les ancrer") is not caught.

_PRESENCE_CLAIM_RE = re.compile(
    r"\babsente?s?\b|\bn'?\s*appara\w*|\bne\s+figuren?t?\s+(?:pas|nulle|jamais)"
    r"|\bne\s+(?:sont|est)\s+(?:pas\s+)?(?:present|mentionne|cite)\w*\s+(?:qu|nulle|dans)"
    r"|\bnulle\s+part\b|\b(?:seulement|uniquement)\s+(?:en|dans|comme|cite|liste|mentionne)"
    r"|\bqu'?\s*en\s+(?:liste|profil|formation|competences?)\b"
    r"|\bjamais\s+(?:rattache|cite|mentionne|demontre|associe|relie)\w*"
    r"|\baucune?\s+(?:mention|trace|occurrence)\b|\bne\s+mentionne\s+(?:pas|jamais|nulle)"
)


def strip_presence_claims(text: str, keywords: list[str]) -> tuple[str, int]:
    """Remove the sentences that state where (or whether) a keyword is in the CV.

    Returns the text left and the number of sentences removed.
    """
    if not text:
        return text, 0
    kw_terms = [t for kw in keywords for t in terms(kw)]
    kept, removed = [], 0
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        names_keyword = any(any(t.matches(k.keys) for k in kw_terms) for t in terms(sentence))
        if names_keyword and _PRESENCE_CLAIM_RE.search(fold(sentence)):
            removed += 1
            continue
        kept.append(sentence)
    return " ".join(kept).strip(), removed


# ── Helpers ──────────────────────────────────────────────────────────────────


def _absent_keywords(jd_keywords: list[str], evidence: CVEvidence) -> list[Term]:
    out = []
    for kw in jd_keywords:
        candidates = terms(kw)
        if len(candidates) == 1 and not evidence.has(candidates[0]):
            out.append(candidates[0])
    return out


def _dedupe(words: list[str]) -> tuple[str, ...]:
    seen: dict[str, str] = {}
    for w in words:
        seen.setdefault(fold(w), w)
    return tuple(seen.values())


def _target_origin(line_ids: list[str], evidence: CVEvidence) -> str:
    """Origin of the anchored lines; the strictest one when they differ."""
    origins = {origin_of(evidence.lines[i].section) for i in line_ids}
    for strictest in ("practice", "profile", "training", "listed"):
        if strictest in origins:
            return strictest
    return "other"


def _check_anchor(line_ids: tuple[str, ...], before: str, evidence: CVEvidence) -> list[str]:
    """Missing line ids, or [""] when "before" is not the text of the lines."""
    missing = [i for i in line_ids if i not in evidence.lines]
    if missing or not line_ids:
        return missing or ["(aucune ligne)"]
    before_terms = terms(before) + [term(n) for n in numbers(before)]
    if not before_terms:
        return ["(avant vide)"]
    found = sum(1 for t in before_terms if evidence.in_lines(t, list(line_ids)))
    if found / len(before_terms) < _ANCHOR_MIN_OVERLAP:
        return ["(avant ≠ lignes citées)"]
    return []


# ── Rules ────────────────────────────────────────────────────────────────────


def verify_rewrite(rw: Rewrite, evidence: CVEvidence, jd_keywords: list[str]) -> list[Violation]:
    """Every violation of one anchored rewrite; empty list = verified."""
    violations: list[Violation] = []

    anchor_problems = _check_anchor(rw.line_ids, rw.before, evidence)
    if anchor_problems:
        violations.append(Violation(ViolationCode.ANCHOR_MISMATCH, tuple(anchor_problems)))
    anchors = [i for i in rw.line_ids if i in evidence.lines]
    entry = evidence.entry_lines(anchors)

    before_keys: set[str] = set()
    for t in terms(rw.before):
        before_keys |= t.keys
    after_terms = terms(rw.after)
    new = [t for t in after_terms if not t.matches(before_keys) and fold(t.surface) not in NEUTRAL_WORDS]

    absent_kw = _absent_keywords(jd_keywords, evidence)
    jd_hits = [t for t in after_terms if any(t.matches(k.keys) for k in absent_kw)]
    if jd_hits:
        violations.append(
            Violation(ViolationCode.JD_KEYWORD_ABSENT, _dedupe([t.surface for t in jd_hits]))
        )
    flagged = {fold(t.surface) for t in jd_hits}

    unknown = [t for t in new if fold(t.surface) not in flagged and not evidence.has(t)]
    if unknown:
        violations.append(Violation(ViolationCode.NEW_TERM, _dedupe([t.surface for t in unknown])))
    flagged |= {fold(t.surface) for t in unknown}

    after_keys: set[str] = set()
    for t in after_terms:
        after_keys |= t.keys
    dropped = []
    for kw in jd_keywords:
        kw_terms = terms(kw)
        if kw_terms and all(t.matches(before_keys) for t in kw_terms) and not all(
            t.matches(after_keys) for t in kw_terms
        ):
            dropped.append(kw)
    if dropped:
        violations.append(Violation(ViolationCode.KEYWORD_DROPPED, _dedupe(dropped)))

    new_numbers = numbers(rw.after) - evidence.numbers_in(entry) - numbers(rw.before)
    if new_numbers:
        violations.append(Violation(ViolationCode.NEW_NUMBER, tuple(sorted(new_numbers))))

    if anchors:
        target = _target_origin(anchors, evidence)
        # A planned line of the entry ("Génération des réponses non codée")
        # does not make its terms practiced: only done lines vouch for them.
        done_entry = [i for i in entry if not evidence.is_planned(i)]
        after_planned = is_planned(rw.after)
        training, cross, planned = [], [], []
        for t in new:
            if fold(t.surface) in flagged:
                continue
            origins = evidence.origins(t)
            if target == "practice" and not evidence.in_lines(t, done_entry):
                if "practice" in origins:
                    cross.append(t.surface)
                elif "planned" in origins and not after_planned:
                    planned.append(t.surface)
                else:
                    training.append(t.surface)
            elif target == "profile" and not origins & {"practice", "profile"}:
                (planned if "planned" in origins and not after_planned else training).append(t.surface)
        # Rewriting a planned line itself: dropping "non codée" makes it a claim.
        planned_anchors = [i for i in anchors if evidence.is_planned(i)]
        if planned_anchors and not after_planned:
            for t in after_terms:
                if (
                    fold(t.surface) not in flagged
                    and fold(t.surface) not in NEUTRAL_WORDS
                    and evidence.in_lines(t, planned_anchors)
                    and "practice" not in evidence.origins(t)
                ):
                    planned.append(t.surface)
        if training:
            violations.append(Violation(ViolationCode.TRAINING_AS_PRACTICE, _dedupe(training)))
        if cross:
            violations.append(Violation(ViolationCode.CROSS_ENTRY, _dedupe(cross)))
        if planned:
            violations.append(Violation(ViolationCode.PLANNED_AS_DONE, _dedupe(planned)))

    certs = find_self_certification(rw.after)
    if certs:
        violations.append(Violation(ViolationCode.SELF_CERTIFICATION, _dedupe(certs)))
    return violations


def verify_free_text(text: str, evidence: CVEvidence, jd_keywords: list[str]) -> list[Violation]:
    """Findings and actions: no self-certification, no unanchored quoted rewrite."""
    violations: list[Violation] = []
    absent_kw = _absent_keywords(jd_keywords, evidence)
    bad: list[str] = []
    for groups in _QUOTE_RE.findall(text or ""):
        quote = next(g for g in groups if g)
        if len(quote.split()) < _QUOTE_MIN_WORDS:
            continue
        for t in terms(quote, NEUTRAL_WORDS):
            if any(t.matches(k.keys) for k in absent_kw) or not evidence.has(t):
                bad.append(t.surface)
    if bad:
        violations.append(Violation(ViolationCode.QUOTED_REWRITE, _dedupe(bad)))
    certs = find_self_certification(text)
    if certs:
        violations.append(Violation(ViolationCode.SELF_CERTIFICATION, _dedupe(certs)))
    return violations


def verify_strength(
    text: str, line_ids: tuple[str, ...], evidence: CVEvidence, jd_keywords: list[str]
) -> list[Violation]:
    """A strength must cite existing lines that contain the offer keywords it names."""
    violations: list[Violation] = []
    missing = [i for i in line_ids if i not in evidence.lines]
    if missing or not line_ids:
        violations.append(Violation(ViolationCode.ANCHOR_MISMATCH, tuple(missing or ["(aucune ligne)"])))
    cited = [i for i in line_ids if i in evidence.lines]

    text_terms = terms(text)
    absent_kw = _absent_keywords(jd_keywords, evidence)
    absent_hits = [t.surface for t in text_terms if any(t.matches(k.keys) for k in absent_kw)]
    if absent_hits:
        violations.append(Violation(ViolationCode.JD_KEYWORD_ABSENT, _dedupe(absent_hits)))

    unsupported = []
    for kw in jd_keywords:
        kw_terms = terms(kw)
        if len(kw_terms) != 1 or not evidence.has(kw_terms[0]):
            continue
        if any(t.matches(kw_terms[0].keys) for t in text_terms) and not evidence.in_lines(kw_terms[0], cited):
            unsupported.append(kw)
    if unsupported:
        violations.append(Violation(ViolationCode.STRENGTH_UNSUPPORTED, _dedupe(unsupported)))

    if not is_planned(text):
        planned = [
            t.surface for t in text_terms
            if fold(t.surface) not in NEUTRAL_WORDS and evidence.origins(t) == {"planned"}
        ]
        if planned:
            violations.append(Violation(ViolationCode.PLANNED_AS_DONE, _dedupe(planned)))

    certs = find_self_certification(text)
    if certs:
        violations.append(Violation(ViolationCode.SELF_CERTIFICATION, _dedupe(certs)))
    return violations
