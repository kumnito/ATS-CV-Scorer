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
