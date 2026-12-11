"""Génère assets/fonts/fonts.css : les polices woff2 d'origine, encodées en base64.

Usage :
    .venv/bin/python scripts/embed_fonts.py           # écrit assets/fonts/fonts.css
    .venv/bin/python scripts/embed_fonts.py --check   # vérifie qu'il est à jour

Les fichiers d'origine (assets/fonts/src/, non suivis par git) sont décrits
dans assets/fonts/README.md (paquets, version, SHA-256). Ils sont encodés tels
quels : aucun sous-ensemble ni conversion. Chaque empreinte est vérifiée
avant l'encodage (src/ui/fonts.py, FONT_FILES).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ui.fonts import FONT_SRC_DIR, FONTS_CSS_PATH, font_face_css  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="vérifie sans écrire")
    args = ap.parse_args()
    try:
        css = font_face_css()
    except FileNotFoundError as exc:
        print(f"Police d'origine absente : {exc.filename}\n"
              f"Voir {FONT_SRC_DIR.parent / 'README.md'} pour la récupérer.", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Empreinte inattendue : {exc}", file=sys.stderr)
        return 1
    if args.check:
        current = FONTS_CSS_PATH.read_text(encoding="utf-8") if FONTS_CSS_PATH.exists() else ""
        if current != css:
            print(f"{FONTS_CSS_PATH.relative_to(ROOT)} n'est pas à jour.", file=sys.stderr)
            return 1
        print(f"{FONTS_CSS_PATH.relative_to(ROOT)} est à jour.")
        return 0
    FONTS_CSS_PATH.write_text(css, encoding="utf-8")
    print(f"{FONTS_CSS_PATH.relative_to(ROOT)} : {len(css.encode()) // 1024} Ko")
    return 0


if __name__ == "__main__":
    sys.exit(main())
