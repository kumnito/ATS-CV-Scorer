"""Benchmark sectoriel — justesse de la détection + scoring générique vs adaptatif.

Pour chaque CV du corpus (sample_cvs/), mesure :
  secteur_ok  : le secteur détecté fait partie des secteurs attendus
                (tests/fixtures/corpus_labels.json) ; `non_detecte` compte faux
  profil_ok   : idem pour le profile_id, quand l'étiquetage en précise
  score_avant : ProfileStrength.score  (scoring universel 8 critères, pré-Phase B)
  score_apres : somme pondérée des criteria_results  (scoring adaptatif, Phase B)
  delta       : score_apres - score_avant

L'objectif porte sur la justesse (secteur juste / CV étiquetés), et non plus
sur le seul taux de détection (part des CV ≠ non_detecte) : un CV détecté dans
le mauvais secteur comptait auparavant comme un succès.

Génère tests/fixtures/benchmark_sectoriel.csv.

Usage :
    python tests/benchmark_sectoriel.py
    make benchmark          # lance aussi benchmark_ats.py
    make benchmark-sectoriel
"""

import csv
import json
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent))

# Lexicons must be initialised before any service import.
from src.core.lexicons import init_lexicons

init_lexicons()

from src.core.sector_registry import ALL_PROFILES, SECTOR_DISPLAY_NAMES  # noqa: E402
from src.services.cv_quality_scorer import CVQualityScorer  # noqa: E402
from src.services.cv_transformer import CVTransformer  # noqa: E402
from src.services.nlp_pipeline import NLPPipeline  # noqa: E402
from src.services.sector_detector import SectorDetector  # noqa: E402
from tests.fixtures.ensure_corpus import ensure_sample_cvs  # noqa: E402

SAMPLE_DIR = Path(__file__).parent / "fixtures" / "sample_cvs"
OUTPUT_CSV = Path(__file__).parent / "fixtures" / "benchmark_sectoriel.csv"
LABELS_JSON = Path(__file__).parent / "fixtures" / "corpus_labels.json"

FIELDNAMES = [
    "cv_name",
    "langue",
    "secteurs_attendus",
    "secteur_detecte",
    "confidence",
    "profile_id",
    "secteur_ok",
    "profil_ok",
    "score_avant",
    "score_apres",
    "level_avant",
    "level_apres",
    "delta",
]

# ---------------------------------------------------------------------------
# Ground truth (manual labelling shared with benchmarks/measure_scoring.py)
# ---------------------------------------------------------------------------

TARGET_ACCURACY = 80.0  # % of labelled CVs whose detected sector is correct


def load_labels(path: Path = LABELS_JSON) -> dict[str, dict]:
    """Load corpus_labels.json and fail fast on an unknown sector or profile id."""
    labels = json.loads(path.read_text(encoding="utf-8"))["cvs"]
    known_sectors = set(SECTOR_DISPLAY_NAMES.values())
    for name, lab in labels.items():
        unknown = set(lab["sectors"]) - known_sectors
        unknown |= set(lab["profiles"] or []) - set(ALL_PROFILES)
        if unknown:
            raise ValueError(f"{path.name}: {name} → libellés inconnus {sorted(unknown)}")
    return labels


LABELS = load_labels()


def judge(cv_name: str, sector: str, profile_id: str) -> tuple[str, str]:
    """Return (secteur_ok, profil_ok) as "oui" / "non" / "" (not labelled)."""
    lab = LABELS.get(cv_name)
    if lab is None:
        return "", ""
    sector_ok = profile_id != "non_detecte" and sector in lab["sectors"]
    if lab["profiles"] is None:
        profile_ok = ""
    else:
        profile_ok = "oui" if profile_id in lab["profiles"] else "non"
    return ("oui" if sector_ok else "non"), profile_ok


def _level(score: int) -> str:
    return "Solide" if score >= 75 else ("Correct" if score >= 50 else "À renforcer")


# ---------------------------------------------------------------------------
# Core benchmark
# ---------------------------------------------------------------------------


def run_benchmark(sample_dir: Path = SAMPLE_DIR) -> list[dict]:
    """Run the sectoriel benchmark on all PDFs in *sample_dir*."""
    # Disable Vision LLM to avoid billing (keeps extraction to pdfplumber/OCR).
    patcher = patch("src.core.config.settings.anthropic_api_key", "")
    patcher.start()

    transformer = CVTransformer()
    nlp = NLPPipeline()
    scorer = CVQualityScorer()
    detector = SectorDetector()  # MiniLM loaded lazily on first detect() call

    rows: list[dict] = []
    pdf_paths = sorted(sample_dir.glob("*.pdf"))

    for pdf_path in pdf_paths:
        try:
            cv = transformer.transform(str(pdf_path))
            parsed_cv = nlp.parse_normalized(cv)
            sector_result = detector.detect(parsed_cv)
            report = scorer.score(parsed_cv, sector_result=sector_result)

            score_avant = report.profile_strength.score
            level_avant = report.profile_strength.level
            score_apres = int(sum(r.weighted_score for r in report.criteria_results))
            level_apres = _level(score_apres)

            sector_ok, profile_ok = judge(
                pdf_path.name, sector_result.sector, sector_result.profile_id)
            rows.append({
                "cv_name": pdf_path.name,
                "langue": LABELS.get(pdf_path.name, {}).get("lang", "?"),
                "secteurs_attendus": " | ".join(LABELS.get(pdf_path.name, {}).get("sectors", [])),
                "secteur_detecte": sector_result.sector,
                "confidence": round(sector_result.confidence, 2),
                "profile_id": sector_result.profile_id,
                "secteur_ok": sector_ok,
                "profil_ok": profile_ok,
                "score_avant": score_avant,
                "score_apres": score_apres,
                "level_avant": level_avant,
                "level_apres": level_apres,
                "delta": score_apres - score_avant,
            })
        except Exception as exc:
            rows.append({
                "cv_name": pdf_path.name,
                "langue": LABELS.get(pdf_path.name, {}).get("lang", "?"),
                "secteurs_attendus": " | ".join(LABELS.get(pdf_path.name, {}).get("sectors", [])),
                "secteur_detecte": "ERREUR",
                "confidence": 0.0,
                "profile_id": "error",
                "secteur_ok": "non" if pdf_path.name in LABELS else "",
                "profil_ok": "",
                "score_avant": 0,
                "score_apres": 0,
                "level_avant": "ERREUR",
                "level_apres": f"ERREUR : {exc}",
                "delta": 0,
            })

    patcher.stop()
    return rows


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def write_csv(rows: list[dict], output_path: Path = OUTPUT_CSV) -> None:
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def _pad(s: str, w: int) -> str:
    return str(s).ljust(w)


def print_table(rows: list[dict]) -> None:
    col_w = {f: max(len(f), *(len(str(r[f])) for r in rows)) for f in FIELDNAMES}
    header = " | ".join(_pad(f, col_w[f]) for f in FIELDNAMES)
    sep = "-+-".join("-" * col_w[f] for f in FIELDNAMES)
    print(header)
    print(sep)
    for row in rows:
        print(" | ".join(_pad(row[f], col_w[f]) for f in FIELDNAMES))


def _pct(num: int, den: int) -> str:
    return f"{num / den * 100:.0f}% ({num}/{den})" if den else "n/a"


def accuracy_stats(rows: list[dict]) -> dict[str, tuple[int, int]]:
    """(correct, total) per metric. Errors count as wrong; unlabelled CVs are excluded."""
    labelled = [r for r in rows if r["secteur_ok"]]
    detected = [r for r in labelled if r["profile_id"] not in ("non_detecte", "error")]
    with_profile = [r for r in labelled if r["profil_ok"]]
    ok = lambda lst, key: sum(1 for r in lst if r[key] == "oui")  # noqa: E731
    stats = {
        "detection": (len(detected), len(labelled)),
        "secteur_juste": (ok(labelled, "secteur_ok"), len(labelled)),
        "precision_detectes": (ok(detected, "secteur_ok"), len(detected)),
        "profil_juste": (ok(with_profile, "profil_ok"), len(with_profile)),
    }
    for lang in sorted({r["langue"] for r in labelled}):
        sub = [r for r in labelled if r["langue"] == lang]
        stats[f"secteur_juste_{lang}"] = (ok(sub, "secteur_ok"), len(sub))
    return stats


def print_summary(rows: list[dict]) -> None:
    ok_rows = [r for r in rows if r["profile_id"] != "error"]
    if not ok_rows:
        print("\n⚠️  Aucun CV traité sans erreur.")
        return

    def group(name: str) -> list[dict]:
        return [r for r in ok_rows if LABELS.get(r["cv_name"], {}).get("group") == name]

    tech, nontech, other = group("tech"), group("non_tech"), group("autre")

    def avg(lst, key):
        return round(sum(r[key] for r in lst) / len(lst), 1) if lst else 0.0

    print("\n" + "=" * 66)
    print("RÉSUMÉ BENCHMARK SECTORIEL")
    print("=" * 66)

    print(f"\n{'Groupe':<14} {'N':>3} {'avg avant':>9} {'avg après':>9} {'avg Δ':>7} "
          f"{'détectés':>9} {'justes':>7}")
    print("-" * 66)
    for label, grp in [("Tech", tech), ("Non-tech", nontech), ("Autre", other), ("TOTAL", ok_rows)]:
        n = len(grp)
        if n == 0:
            continue
        det = sum(1 for r in grp if r["profile_id"] != "non_detecte")
        just = sum(1 for r in grp if r["secteur_ok"] == "oui")
        print(f"{label:<14} {n:>3} {avg(grp,'score_avant'):>9} {avg(grp,'score_apres'):>9} "
              f"{avg(grp,'delta'):>7} {det:>5}/{n:<3} {just:>3}/{n:<3}")

    stats = accuracy_stats(rows)
    print("\n── Justesse de la détection (CV étiquetés, non_detecte = faux) ──")
    print(f"{'Secteur juste':40} {_pct(*stats['secteur_juste'])}")
    for key in sorted(k for k in stats if k.startswith("secteur_juste_")):
        print(f"{'  dont CV ' + key.rsplit('_', 1)[1].upper():40} {_pct(*stats[key])}")
    print(f"{'Profil juste (CV à profil étiqueté)':40} {_pct(*stats['profil_juste'])}")
    print(f"{'Précision parmi les CV détectés':40} {_pct(*stats['precision_detectes'])}")
    print(f"{'Taux de détection (≠ non_detecte, info)':40} {_pct(*stats['detection'])}")
    unlabelled = [r["cv_name"] for r in rows if not r["secteur_ok"]]
    if unlabelled:
        print(f"⚠️  Non étiquetés (exclus) : {', '.join(unlabelled)}")

    # Objectifs
    print("\n── Objectifs ──")

    nt_avg_apres = avg(nontech, "score_apres") if nontech else 0
    obj1 = "✅" if nt_avg_apres >= 50 else "❌"
    print(f"{obj1} CVs non-tech : score_apres moyen = {nt_avg_apres}/100 (cible ≥ 50)")

    if tech:
        regressions = [r for r in tech if r["delta"] < -10]
        obj2 = "✅" if not regressions else f"⚠️  ({len(regressions)} régressions)"
        print(f"{obj2} CVs tech : pas de régression > -10 pts")

    correct, total = stats["secteur_juste"]
    acc = correct / total * 100 if total else 0.0
    obj3 = "✅" if acc >= TARGET_ACCURACY else f"❌ ({acc:.0f}% < {TARGET_ACCURACY:.0f}%)"
    print(f"{obj3} Secteur juste ≥ {TARGET_ACCURACY:.0f}% des CVs étiquetés : {acc:.0f}%")

    print("=" * 66)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    ensure_sample_cvs(SAMPLE_DIR)  # PDFs are git-ignored: rebuild what is missing
    if not SAMPLE_DIR.exists():
        print(f"⚠️  Dossier introuvable : {SAMPLE_DIR}")
        sys.exit(1)

    rows = run_benchmark()
    print_table(rows)
    write_csv(rows)
    print_summary(rows)
    print(f"\nRapport CSV : {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
