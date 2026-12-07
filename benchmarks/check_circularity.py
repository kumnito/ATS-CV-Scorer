"""Lot 3 — contrôle de circularité du jeu d'évaluation français.

Les CV synthétiques (tests/fixtures/generate_fr_cvs.py) ont été écrits par le
modèle qui avait lu les offres : s'ils reprennent le vocabulaire de leur offre
adaptée plus qu'un vrai CV ne le fait, le score mots-clés est gonflé et la
séparation mesurée à l'étape 2 est optimiste.

Référence : le CV réel benchmarks/private/cv_v6.pdf face à son offre réelle
benchmarks/private/offre_aiko.txt.

Mesures (mots pleins : lettres Unicode, ≥ 3 caractères, minuscules, mots vides
spaCy FR + EN retirés) :
  jaccard    |CV ∩ offre| / |CV ∪ offre| avec l'offre adaptée
  couverture |CV ∩ offre| / |offre| : part du vocabulaire de l'offre reprise
             dans le CV (ce que mesure keyword_match)
  lift       jaccard(offre adaptée) / jaccard moyen avec les offres des autres
             secteurs du jeu : neutralise l'effet de la longueur des textes

Seuls des agrégats sont affichés et écrits (benchmarks/private/results/).

Usage :
    .venv/bin/python benchmarks/check_circularity.py
"""

from __future__ import annotations

import csv
import json
import re
import statistics
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from spacy.lang.en.stop_words import STOP_WORDS as EN_STOP  # noqa: E402
from spacy.lang.fr.stop_words import STOP_WORDS as FR_STOP  # noqa: E402

from tests.fixtures.ensure_corpus import ensure_sample_cvs  # noqa: E402

PRIVATE = ROOT / "benchmarks" / "private"
OFFERS_DIR = PRIVATE / "offres_fr"
SAMPLE_DIR = ROOT / "tests" / "fixtures" / "sample_cvs"
LABELS = json.loads((ROOT / "tests" / "fixtures" / "corpus_labels.json").read_text())["cvs"]
OUT_CSV = PRIVATE / "results" / "circularity.csv"

_WORD_RE = re.compile(r"[^\W\d_]{3,}")
_STOP = {w.lower() for w in FR_STOP | EN_STOP}
# Sector of the real offer (offre_aiko: data operations role).
REAL_SECTOR = "Informatique & Digital"


def content_words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOP}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def pdf_text(path: Path) -> str:
    from src.services.cv_transformer import CVTransformer

    with patch("src.core.config.settings.anthropic_api_key", ""):
        return CVTransformer().transform(str(path)).raw_text


def measure(cv_words: set[str], own: set[str], others: list[set[str]]) -> dict:
    j = jaccard(cv_words, own)
    j_others = statistics.mean(jaccard(cv_words, o) for o in others)
    return {
        "cv_mots": len(cv_words),
        "offre_mots": len(own),
        "communs": len(cv_words & own),
        "jaccard": round(j, 3),
        "couverture": round(len(cv_words & own) / len(own), 3),
        "jaccard_autres": round(j_others, 3),
        "lift": round(j / j_others, 2) if j_others else float("nan"),
    }


def main() -> None:
    ensure_sample_cvs()
    offers = {
        p.stem: json.loads(p.read_text(encoding="utf-8"))
        for p in OFFERS_DIR.glob("*.json")
        if p.name != "manifest.json"
    }
    offer_words = {k: content_words(v["description"]) for k, v in offers.items()}

    rows = []
    for name, lab in sorted(LABELS.items()):
        if not name.startswith("synth_fr_"):
            continue
        own_id = lab["offer"]
        sector = offers[own_id]["expected_sector"]
        others = [w for k, w in offer_words.items() if offers[k]["expected_sector"] != sector]
        cv_words = content_words(pdf_text(SAMPLE_DIR / name))
        rows.append(
            {"cv": name, "type": "synthétique", **measure(cv_words, offer_words[own_id], others)}
        )

    real_others = [
        w for k, w in offer_words.items() if offers[k]["expected_sector"] != REAL_SECTOR
    ]
    real = measure(
        content_words(pdf_text(PRIVATE / "cv_v6.pdf")),
        content_words((PRIVATE / "offre_aiko.txt").read_text(encoding="utf-8")),
        real_others,
    )
    rows.append({"cv": "cv_v6 (réel)", "type": "réel", **real})

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    cols = ["cv_mots", "offre_mots", "communs", "jaccard", "couverture", "jaccard_autres", "lift"]
    print(f"{'CV':<38} " + " ".join(f"{c:>14}" for c in cols))
    for r in rows:
        print(f"{r['cv']:<38} " + " ".join(f"{r[c]:>14}" for c in cols))
    synth = [r for r in rows if r["type"] == "synthétique"]
    for c in ("jaccard", "couverture", "lift"):
        vals = [r[c] for r in synth]
        print(
            f"\n{c:<11} synthétiques : médiane {statistics.median(vals):.3f} "
            f"[{min(vals):.3f} – {max(vals):.3f}]  ·  réel : {real[c]:.3f}"
        )
    print(f"\nCSV : {OUT_CSV}")


if __name__ == "__main__":
    main()
