"""Text normalisation shared by parsing, scoring and rewrite verification."""

import re
import unicodedata

# Unicode word, optionally joined by "." or "-" ("node.js", "aide-soignant",
# "e-commerce"), "+" / "#" allowed inside ("c++", "c#"). Apostrophes split
# French elisions ("d'expérience" → "d", "expérience").
WORD_RE = re.compile(r"[^\W\d_][\w+#]*(?:[.\-][^\W_][\w+#]*)*")


def fold(text: str) -> str:
    """Casefold and strip diacritics: "Développeur" → "developpeur"."""
    return "".join(
        c
        for c in unicodedata.normalize("NFKD", text.casefold())
        if not unicodedata.combining(c)
    )


# Explicit "not done yet" phrasings (lot 4c), matched on folded text. Whole
# phrases only: a bare "non" or "pas" would mark "tests de non-régression" or
# "pas à pas" as planned. Terms of such a line never count as practice.
_PLANNED_RE = re.compile(
    r"\bnon\s+(?:code|implemente)e?s?\b"
    r"|\bpas\s+encore\b"
    r"|\ben\s+cours\s+de\s+(?:developpement|realisation)\b"
    r"|\bprevue?s?\b"
    r"|\ba\s+venir\b"
    r"|\bnot\s+yet\b"
    r"|\bplanned\b"
    r"|\b(?:work\s+)?in\s+progress\b"
)


def is_planned(text: str) -> bool:
    """True when a line explicitly says it is not done yet ("non codée", "planned")."""
    return _PLANNED_RE.search(fold(text or "")) is not None
