"""Text normalisation shared by parsing, scoring and rewrite verification."""

import unicodedata


def fold(text: str) -> str:
    """Casefold and strip diacritics: "Développeur" → "developpeur"."""
    return "".join(
        c
        for c in unicodedata.normalize("NFKD", text.casefold())
        if not unicodedata.combining(c)
    )
