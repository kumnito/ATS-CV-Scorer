"""Calibration du seuil intitulé → profil (lot 5, title_expansion.TITLE_MATCH_MIN).

Pour chaque intitulé étiqueté (tests/fixtures/title_calibration.json) :
profil le plus proche par SectorDetector.nearest_profile_by_title, puis, pour
chaque seuil, trois issues :
  - juste   : similarité ≥ seuil et profil parmi les profils attendus ;
  - fausse  : similarité ≥ seuil et profil non attendu (ou aucun attendu) :
              des intitulés hors sujet seraient proposés ;
  - manquée : similarité < seuil alors qu'un profil était attendu : aucun
              équivalent, comme aujourd'hui.
Une fausse suggestion coûte plus qu'une manquée (appels et offres hors sujet) :
score = justes − 2 × fausses. Aucun appel externe (MiniLM local).

Usage : .venv/bin/python benchmarks/calibrate_title_threshold.py [--show]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.core.logging_setup import configure_logging  # noqa: E402

configure_logging(logging.WARNING)

from src.core.lexicons import init_lexicons  # noqa: E402

init_lexicons()

from src.services.sector_detector import SectorDetector  # noqa: E402
from src.services.title_expansion import TITLE_MATCH_MIN, matching_form  # noqa: E402

DATA = ROOT / "tests" / "fixtures" / "title_calibration.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true", help="détail par intitulé")
    args = ap.parse_args()

    items = json.loads(DATA.read_text(encoding="utf-8"))["titles"]
    detector = SectorDetector()
    rows = []
    for item in items:
        # Same form as build_title_plan: first part, seniority removed, untrimmed.
        pid, sim = detector.nearest_profile_by_title(matching_form(item["title"]))
        rows.append((item["title"], set(item["profiles"]), pid, sim))

    if args.show:
        for title, expected, pid, sim in sorted(rows, key=lambda r: -r[3]):
            mark = "ok" if pid in expected else ("--" if not expected else "KO")
            print(f"{sim:5.2f} {mark} {title!r} → {pid} (attendu : {sorted(expected) or 'aucun'})")

    n_pos = sum(bool(e) for _, e, _, _ in rows)
    print(f"{len(rows)} intitulés ({n_pos} avec profil, {len(rows) - n_pos} sans) · seuil actuel {TITLE_MATCH_MIN}")
    print("seuil | justes | fausses | manquées | score (justes − 2 × fausses)")
    best = None
    for t in sorted({x / 100 for x in range(40, 91, 5)} | {x / 100 for x in range(66, 80)}):
        right = sum(sim >= t and pid in e for _, e, pid, sim in rows)
        wrong = sum(sim >= t and pid not in e for _, e, pid, sim in rows)
        missed = sum(sim < t and bool(e) for _, e, pid, sim in rows)
        score = right - 2 * wrong
        if best is None or score > best[1]:
            best = (t, score)
        print(f"{t:5.2f} | {right:>6} | {wrong:>7} | {missed:>8} | {score:>5}")
    print(f"meilleur seuil : {best[0]:.2f} (score {best[1]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
