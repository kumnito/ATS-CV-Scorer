"""Polices du thème « Grille néon », intégrées en base64 dans un CSS (aucun binaire suivi).

Orbitron (titres, étiquettes, chiffres clés) et Inter (texte courant), licence
SIL Open Font License 1.1 (assets/fonts/OFL-*.txt). Les fichiers woff2
d'origine (Fontsource 5.3.1, sous-ensemble latin) restent hors de git, dans
assets/fonts/src/ ; scripts/embed_fonts.py les encode, sans les modifier, dans
assets/fonts/fonts.css, servi par l'application sous /neon-assets/ (fichier
suivi par git, en texte). Raison : le compte Hugging Face gratuit a dépassé son
quota de stockage, qui refuse tout objet LFS (2026-12-11).

Graisses : celles que le navigateur charge sur le parcours complet
(benchmarks/ui_screenshots.py, relevé `document.fonts`). Le latin étendu
d'Inter est retiré : il ne se chargeait que pour « œ », déjà dans le latin
(plages recouvrantes). Un caractère hors de la plage latine s'affiche dans la
police système.
"""

from __future__ import annotations

import base64
import hashlib
from collections.abc import Callable

from src.ui.self_hosted import ASSETS_DIR, ASSETS_URL

FONT_DIR = ASSETS_DIR / "fonts"
FONT_SRC_DIR = FONT_DIR / "src"
FONTS_CSS_PATH = FONT_DIR / "fonts.css"

# Plage du sous-ensemble latin de Fontsource.
LATIN_RANGE = (
    "U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,"
    "U+0329,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD"
)

# (famille, graisse, fichier d'origine, SHA-256 du fichier d'origine)
FONT_FILES: list[tuple[str, int, str, str]] = [
    ("Orbitron", 500, "orbitron-latin-500-normal.woff2",
     "c13360768270c65d6c97701b100a88993885671dfdfd2a400aa58ea0195381ea"),
    ("Orbitron", 700, "orbitron-latin-700-normal.woff2",
     "ee6acc5ad5349018f9ca71fab8118144160e110838931874150a1ac3f97db38d"),
    ("Orbitron", 900, "orbitron-latin-900-normal.woff2",
     "ce87e6a1b1955bbc7b1d2d1c30fb5b53af5e34edb5b93a33e28068054892ef74"),
    ("Inter", 400, "inter-latin-400-normal.woff2",
     "8909904ab6c872eb994093482a88a28eca2cd95912d7b6fecd72103b0dc07edc"),
    ("Inter", 500, "inter-latin-500-normal.woff2",
     "f3779f1efccc4bdcdf9c0a02ab95bf6bd092ed09c48c08cedc725889edd1d19f"),
    ("Inter", 600, "inter-latin-600-normal.woff2",
     "f9a06e79cd3a2a20951c0f0e28f66dd0e6d3fda73911d640a2125c8fcb78f21a"),
]

_HEADER = (
    "/* Généré par scripts/embed_fonts.py : ne pas modifier à la main.\n"
    "   Inter et Orbitron (Fontsource 5.3.1, sous-ensemble latin), SIL Open Font\n"
    "   License 1.1 : voir OFL-Inter.txt et OFL-Orbitron.txt. */\n"
)


def _read_source(name: str) -> bytes:
    return (FONT_SRC_DIR / name).read_bytes()


def font_face_css(read: Callable[[str], bytes] = _read_source) -> str:
    """@font-face of every font, its file in a data: URL. Checks each SHA-256."""
    rules = []
    for family, weight, name, sha256 in FONT_FILES:
        data = read(name)
        digest = hashlib.sha256(data).hexdigest()
        if digest != sha256:
            raise ValueError(f"{name}: SHA-256 {digest}, expected {sha256}")
        encoded = base64.b64encode(data).decode("ascii")
        rules.append(
            "@font-face {\n"
            f"  font-family: '{family}';\n"
            "  font-style: normal;\n"
            f"  font-weight: {weight};\n"
            "  font-display: swap;\n"
            f"  src: url(data:font/woff2;base64,{encoded}) format('woff2');\n"
            f"  unicode-range: {LATIN_RANGE};\n"
            "}\n"
        )
    return _HEADER + "".join(rules)


def fonts_css_url() -> str:
    """URL of fonts.css, versioned by its content (served with a one-year cache)."""
    version = hashlib.sha256(FONTS_CSS_PATH.read_bytes()).hexdigest()[:12]
    return f"{ASSETS_URL}/fonts/fonts.css?v={version}"
