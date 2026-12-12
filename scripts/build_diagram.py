"""Génère docs/images/architecture.svg depuis docs/architecture.mmd (make diagram).

mermaid-cli (npx, version épinglée) rend le schéma avec le Chromium de
Playwright (aucun téléchargement de Chrome par puppeteer), puis le script :
- donne au SVG une largeur et une hauteur fixes (mermaid-cli écrit
  width="100%", ce qui donne une taille intrinsèque fausse dans une balise
  <img>, comme sur GitHub et huggingface.co) ;
- vérifie que les libellés sont du texte SVG pur (aucun <foreignObject>,
  ignoré quand le SVG est affiché en image) et qu'il n'appelle aucune
  ressource externe.

Prérequis : Node.js (npx), make install-dev, puis
.venv/bin/python -m playwright install chromium.

    .venv/bin/python scripts/build_diagram.py
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "architecture.mmd"
TARGET = ROOT / "docs" / "images" / "architecture.svg"
CONFIG = ROOT / "docs" / "mermaid-config.json"
PUPPETEER_CONFIG = ROOT / "docs" / "puppeteer-config.json"
MERMAID_CLI = "@mermaid-js/mermaid-cli@12.2.0"
BACKGROUND = "#05070D"  # fond du thème « Grille néon » : lisible en clair comme en sombre

_SVG_NAMESPACES = ("http://www.w3.org/2000/svg", "http://www.w3.org/1999/xlink")


def _chromium_path() -> str:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        return p.chromium.executable_path


def fix_size(svg: str) -> str:
    """Replace width="100%" by the viewBox size, so <img> gets the right ratio."""
    match = re.search(r'<svg[^>]*?viewBox="([-\d.]+) ([-\d.]+) ([\d.]+) ([\d.]+)"', svg)
    if not match:
        raise ValueError("SVG without viewBox")
    width, height = round(float(match.group(3))), round(float(match.group(4)))
    return re.sub(r'(<svg[^>]*?) width="100%"', rf'\1 width="{width}" height="{height}"', svg, count=1)


def check(svg: str) -> None:
    if "<foreignObject" in svg:
        raise SystemExit("architecture.svg contient <foreignObject> : htmlLabels doit rester à false")
    if not re.search(r"<text\b", svg):
        raise SystemExit("architecture.svg ne contient aucun libellé <text>")
    external = set(re.findall(r'https?://[^"\')\s]+', svg)) - set(_SVG_NAMESPACES)
    if external:
        raise SystemExit(f"architecture.svg appelle des ressources externes : {sorted(external)}")


def main() -> None:
    env = dict(os.environ, PUPPETEER_SKIP_DOWNLOAD="1", PUPPETEER_EXECUTABLE_PATH=_chromium_path())
    subprocess.run(
        [
            "npx", "-y", MERMAID_CLI,
            "-i", str(SOURCE), "-o", str(TARGET),
            "-c", str(CONFIG), "-p", str(PUPPETEER_CONFIG), "-b", BACKGROUND,
        ],
        check=True,
        env=env,
    )
    svg = fix_size(TARGET.read_text(encoding="utf-8"))
    check(svg)
    TARGET.write_text(svg, encoding="utf-8")
    print(f"{TARGET.relative_to(ROOT)} : {len(svg.encode()) // 1024} Ko")


if __name__ == "__main__":
    sys.exit(main())
