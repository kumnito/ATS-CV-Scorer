"""Lot 3 — évaluation du scoring CV/offre sur le jeu français.

Appelé par measure_scoring.py (--fr-set, --kw-explore, --cost, --compare).

Jeu :
  CV          ceux de corpus_labels.json qui ont une offre adaptée (champ offer)
  calibration les 10 offres retenues (benchmarks/private/offres_fr/*.json)
  validation  le réservoir pool.jsonl, moins les 10 offres de calibration
  vérité      une offre est adaptée à un CV quand son code ROME appartient
              à l'ensemble des codes du métier du CV (corpus_labels.json →
              metiers), fixé avant tout calcul de score

Mesures :
  séparation  AUC (probabilité qu'une paire adaptée ait un score supérieur à
              une paire non adaptée), écart des moyennes, top-1 (l'offre la
              mieux classée parmi les 10 est adaptée)
  seuil       calibré sur les 10 offres, validé sur le réservoir
"""

from __future__ import annotations

import csv
import inspect
import json
import re
import statistics
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
LABELS_JSON = ROOT / "tests" / "fixtures" / "corpus_labels.json"
CORPUS_DIR = ROOT / "tests" / "fixtures" / "sample_cvs"

# Both overall formulas are recomputed from the breakdown, whatever the version
# measured: overall_struct = former formula (35/40/25), overall_ns = semantic +
# keywords only (35/40 ratio, 0-100), the production formula since lot 3.
# "overall" is always the production score of the code under test.
W_SEM, W_KW, W_STRUCT = 35, 40, 25
SCORE_KEYS = ("overall", "overall_ns", "overall_struct", "semantic", "keyword", "structure")
TARGET_RECALL = 0.90


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@dataclass
class CV:
    name: str
    metier: str
    rome: set[str]
    parsed: object  # NormalizedCV


@dataclass
class Dataset:
    cvs: list[CV]
    calib: list[dict]
    pool: list[dict]


def load_dataset(private_dir: Path) -> Dataset:
    from src.core.lexicons import init_lexicons

    init_lexicons()
    from src.services.cv_transformer import CVTransformer
    from src.services.nlp_pipeline import NLPPipeline

    labels = json.loads(LABELS_JSON.read_text(encoding="utf-8"))
    metiers = labels["metiers"]
    offers_dir = private_dir / "offres_fr"
    calib = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(offers_dir.glob("*.json"))
        if p.name != "manifest.json"
    ]
    calib_urls = {o["url"] for o in calib}
    pool = [
        json.loads(line)
        for line in (offers_dir / "pool.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    pool = [o for o in pool if o["url"] not in calib_urls]
    missing = [o["url"] for o in calib + pool if not o.get("rome_code")]
    if missing:
        sys.exit(f"{len(missing)} offres sans code ROME : lancer fetch_offres_fr.py --enrich-rome")

    transformer, nlp = CVTransformer(), NLPPipeline()
    cvs = []
    with patch("src.core.config.settings.anthropic_api_key", ""):
        for name, lab in sorted(labels["cvs"].items()):
            if not lab.get("offer"):
                continue
            parsed = nlp.parse_normalized(transformer.transform(str(CORPUS_DIR / name)))
            cvs.append(CV(name, lab["offer"], set(metiers[lab["offer"]]["rome"]), parsed))
    return Dataset(cvs, calib, pool)


def is_adapted(cv: CV, offer: dict) -> bool:
    return offer["rome_code"] in cv.rome


# ---------------------------------------------------------------------------
# Scoring through the production SemanticScorer
# ---------------------------------------------------------------------------


def _score_many(scorer, parsed, offers: list[dict], cv_embedding=None):
    kwargs = {"cv_embedding": cv_embedding}
    if "company_names" in inspect.signature(scorer.score_many).parameters:
        kwargs["company_names"] = [o["company"] for o in offers]
    return scorer.score_many(parsed, [o["description"] for o in offers], **kwargs)


def score_rows(scorer, ds: Dataset, offers: list[dict], split: str) -> list[dict]:
    rows = []
    for cv in ds.cvs:
        emb = scorer.encode_cv(cv.parsed.raw_text)
        for offer, res in zip(offers, _score_many(scorer, cv.parsed, offers, emb)):
            b = res.breakdown
            sem, kw, st = b.semantic_similarity, b.keyword_match, b.structure_completeness
            rows.append({
                "split": split,
                "cv": cv.name,
                "cv_metier": cv.metier,
                "offer": offer.get("id") or offer["url"].rsplit("/", 1)[-1],
                "offer_title": offer["title"][:60],
                "rome": offer["rome_code"],
                "adapted": int(is_adapted(cv, offer)),
                "semantic": sem,
                "keyword": kw,
                "structure": st,
                "overall": res.overall_score,
                "overall_ns": round((sem * W_SEM + kw * W_KW) / (W_SEM + W_KW), 1),
                "overall_struct": round((sem * W_SEM + kw * W_KW + st * W_STRUCT) / 100, 1),
            })
    return rows


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def auc(pos: list[float], neg: list[float]) -> float:
    """Mann-Whitney AUC: P(score of an adapted pair > score of a non-adapted one)."""
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def _split(rows: list[dict], key: str) -> tuple[list[float], list[float]]:
    pos = [r[key] for r in rows if r["adapted"]]
    neg = [r[key] for r in rows if not r["adapted"]]
    return pos, neg


def quantiles(values: list[float]) -> dict:
    if not values:
        return {}
    qs = statistics.quantiles(values, n=10, method="inclusive") if len(values) > 1 else values * 9
    return {"min": min(values), "p10": qs[0], "p50": statistics.median(values),
            "p90": qs[8], "max": max(values), "mean": round(statistics.mean(values), 1)}


def at_threshold(rows: list[dict], key: str, t: float) -> dict:
    pos, neg = _split(rows, key)
    tp = sum(v >= t for v in pos)
    fp = sum(v >= t for v in neg)
    return {
        "threshold": t,
        "recall": round(tp / len(pos), 3) if pos else float("nan"),
        "fpr": round(fp / len(neg), 3) if neg else float("nan"),
        "precision": round(tp / (tp + fp), 3) if tp + fp else float("nan"),
        "kept_per_cv": round((tp + fp) / len({r["cv"] for r in rows}), 1),
    }


def calibrate(rows: list[dict], key: str) -> dict:
    """Highest threshold keeping ≥ TARGET_RECALL of adapted pairs, and the Youden optimum."""
    grid = [x / 2 for x in range(0, 201)]
    evals = [at_threshold(rows, key, t) for t in grid]
    recall_ok = [e for e in evals if e["recall"] >= TARGET_RECALL]
    youden = max(evals, key=lambda e: (e["recall"] - e["fpr"], e["threshold"]))
    return {"t_recall": recall_ok[-1]["threshold"] if recall_ok else 0.0,
            "t_youden": youden["threshold"]}


def top1(rows: list[dict], key: str) -> float:
    by_cv: dict[str, list[dict]] = {}
    for r in rows:
        by_cv.setdefault(r["cv"], []).append(r)
    hits = [max(rs, key=lambda r: r[key])["adapted"] for rs in by_cv.values()]
    return round(sum(hits) / len(hits), 3)


def summarize(calib_rows: list[dict], pool_rows: list[dict], current_threshold: float) -> dict:
    out: dict = {}
    for key in SCORE_KEYS:
        cp, cn = _split(calib_rows, key)
        pp, pn = _split(pool_rows, key)
        entry = {
            "auc_calib": round(auc(cp, cn), 3),
            "auc_pool": round(auc(pp, pn), 3),
            "gap_calib": round(statistics.mean(cp) - statistics.mean(cn), 1),
            "gap_pool": round(statistics.mean(pp) - statistics.mean(pn), 1),
            "top1_calib": top1(calib_rows, key),
            "dist_calib_adapted": quantiles(cp),
            "dist_calib_other": quantiles(cn),
            "dist_pool_adapted": quantiles(pp),
            "dist_pool_other": quantiles(pn),
        }
        if key.startswith("overall"):
            cal = calibrate(calib_rows, key)
            entry["calibration"] = cal
            for name, t in (("current", current_threshold), ("t_recall", cal["t_recall"]),
                            ("t_youden", cal["t_youden"])):
                entry[f"calib@{name}"] = at_threshold(calib_rows, key, t)
                entry[f"pool@{name}"] = at_threshold(pool_rows, key, t)
        out[key] = entry
    out["n"] = {
        "cvs": len({r["cv"] for r in calib_rows}),
        "calib_pairs": len(calib_rows), "calib_adapted": sum(r["adapted"] for r in calib_rows),
        "pool_pairs": len(pool_rows), "pool_adapted": sum(r["adapted"] for r in pool_rows),
    }
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(label: str, s: dict) -> None:
    n = s["n"]
    print(f"\n=== {label} — {n['cvs']} CV · calibration {n['calib_pairs']} paires "
          f"({n['calib_adapted']} adaptées) · réservoir {n['pool_pairs']} paires "
          f"({n['pool_adapted']} adaptées) ===")
    print(f"{'score':<11} {'AUC cal':>8} {'AUC pool':>9} {'écart cal':>10} {'écart pool':>11} "
          f"{'top1':>6}   adaptées p10/p50/p90  ·  autres p10/p50/p90 (réservoir)")
    for key in SCORE_KEYS:
        e = s[key]
        a, o = e["dist_pool_adapted"], e["dist_pool_other"]
        print(f"{key:<11} {e['auc_calib']:>8} {e['auc_pool']:>9} {e['gap_calib']:>10} "
              f"{e['gap_pool']:>11} {e['top1_calib']:>6}   "
              f"{a['p10']:.0f}/{a['p50']:.0f}/{a['p90']:.0f}  ·  {o['p10']:.0f}/{o['p50']:.0f}/{o['p90']:.0f}")
    for key in ("overall", "overall_ns", "overall_struct"):
        e = s[key]
        print(f"\n{key} — seuils (calibration → validation réservoir)")
        for name in ("current", "t_recall", "t_youden"):
            c, p = e[f"calib@{name}"], e[f"pool@{name}"]
            print(f"  {name:<9} t={c['threshold']:>5}  calib rappel {c['recall']:.2f} FPR "
                  f"{c['fpr']:.2f} préc {c['precision']:.2f}  |  réservoir rappel "
                  f"{p['recall']:.2f} FPR {p['fpr']:.2f} préc {p['precision']:.2f} "
                  f"gardées/CV {p['kept_per_cv']}")


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------


def run_fr_set(label: str, private_dir: Path, out_dir: Path, current_threshold: float) -> dict:
    from src.services.semantic_scorer import SemanticScorer

    ds = load_dataset(private_dir)
    scorer = SemanticScorer()
    calib_rows = score_rows(scorer, ds, ds.calib, "calib")
    pool_rows = score_rows(scorer, ds, ds.pool, "pool")
    summary = summarize(calib_rows, pool_rows, current_threshold)
    import src.services.semantic_scorer as mod

    summary["src"] = str(Path(mod.__file__).resolve())
    write_csv(out_dir / label / "fr_set_scores.csv", calib_rows + pool_rows)
    (out_dir / label / "fr_set_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print_summary(label, summary)
    print(f"\nsrc : {summary['src']}")
    return summary


def compare(out_dir: Path, labels: list[str]) -> None:
    sums = {lab: json.loads((out_dir / lab / "fr_set_summary.json").read_text()) for lab in labels}
    metrics = [("auc_calib", "AUC calibration"), ("auc_pool", "AUC réservoir"),
               ("gap_calib", "écart moyen calibration"), ("gap_pool", "écart moyen réservoir"),
               ("top1_calib", "top-1 (10 offres)")]
    print(f"{'':<34}" + "".join(f"{lab:>14}" for lab in labels))
    for key in ("overall", "overall_ns", "overall_struct", "semantic", "keyword"):
        print(f"── {key}")
        for m, name in metrics:
            cells = [sums[lab].get(key, {}).get(m, "—") for lab in labels]
            print(f"  {name:<32}" + "".join(f"{c:>14}" for c in cells))


# --- H3 exploration: keyword extractors compared on the keyword score alone ---

_OLD_STOP = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by",
    "from", "as", "is", "was", "are", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "could", "should", "may", "might", "shall", "can",
    "that", "this", "these", "those", "we", "you", "they", "it", "he", "she", "our", "your",
    "their", "its",
}


def kw_old(jd: str, company: str) -> list[str]:
    words = re.findall(r"\b[a-zA-Z][a-zA-Z0-9+#.]+\b", jd)
    filtered = [w for w in words if w.lower() not in _OLD_STOP and len(w) > 2]
    return [w for w, _ in Counter(w.lower() for w in filtered).most_common(40)]


def match_old(cv_text: str, kws: list[str]) -> float:
    if not kws:
        return 0.5
    low = cv_text.lower()
    return sum(1 for k in kws if k in low) / len(kws)


def _fold(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c)
    )


_WORD_RE = re.compile(r"[^\W\d_][\w+#]*(?:[.\-][^\W_][\w+#]*)*")

# Job-ad boilerplate: present in almost every offer, says nothing about the job.
JOB_AD_STOP = {
    "poste", "postes", "profil", "mission", "missions", "entreprise", "societe", "candidat",
    "candidate", "candidats", "candidature", "recrute", "recrutons", "recrutement",
    "recherchons", "recherche", "rejoindre", "rejoignez", "offre", "contrat", "cdi", "cdd",
    "interim", "temps", "plein", "partiel", "salaire", "remuneration", "horaires", "heures",
    "semaine", "mois", "ans", "annee", "annees", "experience", "experiences", "souhaitee",
    "souhaite", "exigee", "exige", "debutant", "accepte", "acceptee", "avantages", "prime",
    "primes", "mutuelle", "sein", "agence", "groupe", "job", "role", "position", "company",
    "team", "salary", "benefits", "years",
}


def _stop_folded() -> set[str]:
    from spacy.lang.en.stop_words import STOP_WORDS as EN
    from spacy.lang.fr.stop_words import STOP_WORDS as FR

    return {_fold(w) for w in FR | EN}


def make_kw_freq(extra_stop: set[str] | None = None, top_n: int = 40):
    stop = _stop_folded() | (extra_stop or set())

    def extract(jd: str, company: str) -> list[str]:
        company_tokens = {_fold(w) for w in _WORD_RE.findall(company or "")}
        counts = Counter(
            f for w in _WORD_RE.findall(jd)
            if len(f := _fold(w)) > 2 and f not in stop and f not in company_tokens
        )
        return [w for w, _ in counts.most_common(top_n)]

    return extract


def match_whole(cv_text: str, kws: list[str]) -> float:
    if not kws:
        return 0.5
    folded = _fold(cv_text)
    return sum(1 for k in kws if re.search(rf"(?<!\w){re.escape(k)}(?!\w)", folded)) / len(kws)


def make_kw_lexicon():
    from src.core import lexicons as L
    from src.services.semantic_skill_matcher import match_semantic_skills

    terms = sorted({_fold(t) for cat in L.SKILL_CATEGORIES.values() for t in cat})
    cache: dict[str, set[str]] = {}

    def skills(text: str) -> set[str]:
        if text not in cache:
            folded = _fold(text)
            found = {t for t in terms if re.search(rf"(?<!\w){re.escape(t)}(?!\w)", folded)}
            cache[text] = found | {f"esco:{p}" for p in match_semantic_skills(text)}
        return cache[text]

    def score(cv_text: str, jd: str) -> tuple[float, int]:
        jd_sk = skills(jd)
        if not jd_sk:
            return 0.5, 0
        return len(jd_sk & skills(cv_text)) / len(jd_sk), len(jd_sk)

    return score


def run_kw_explore(private_dir: Path, out_dir: Path) -> None:
    ds = load_dataset(private_dir)
    freq_i = make_kw_freq()
    freq_i_plus = make_kw_freq(JOB_AD_STOP)
    lexicon = make_kw_lexicon()
    variants = {
        "ancienne": lambda cv, o: match_old(cv, kw_old(o["description"], o["company"])),
        "(i) fréquence corrigée": lambda cv, o: match_whole(
            cv, freq_i(o["description"], o["company"])),
        "(i+) + mots génériques d'offre": lambda cv, o: match_whole(
            cv, freq_i_plus(o["description"], o["company"])),
        "(ii) lexiques": lambda cv, o: lexicon(cv, o["description"])[0],
    }
    rows = []
    for split, offers in (("calib", ds.calib), ("pool", ds.pool)):
        for cv in ds.cvs:
            for o in offers:
                row = {"split": split, "cv": cv.name, "offer": o.get("id") or o["url"][-7:],
                       "adapted": int(is_adapted(cv, o))}
                for name, fn in variants.items():
                    row[name] = round(fn(cv.parsed.raw_text, o) * 100, 1)
                row["(ii) nb_compétences_offre"] = lexicon(cv.parsed.raw_text, o["description"])[1]
                rows.append(row)
    write_csv(out_dir / "kw_explore.csv", rows)

    print(f"\n{'extraction':<32} {'AUC cal':>8} {'AUC pool':>9} {'écart cal':>10} "
          f"{'écart pool':>11} {'top1':>6}  {'moy. adaptées':>14} {'moy. autres':>12}")
    for name in variants:
        cal = [r for r in rows if r["split"] == "calib"]
        pool = [r for r in rows if r["split"] == "pool"]
        cp, cn = _split(cal, name)
        pp, pn = _split(pool, name)
        print(f"{name:<32} {auc(cp, cn):>8.3f} {auc(pp, pn):>9.3f} "
              f"{statistics.mean(cp) - statistics.mean(cn):>10.1f} "
              f"{statistics.mean(pp) - statistics.mean(pn):>11.1f} {top1(cal, name):>6} "
              f"{statistics.mean(pp):>14.1f} {statistics.mean(pn):>12.1f}")
    pool_offers = [r for r in rows if r["split"] == "pool" and r["cv"] == ds.cvs[0].name]
    empty = sum(1 for r in pool_offers if r["(ii) nb_compétences_offre"] == 0)
    print(f"\n(ii) : {empty}/{len(pool_offers)} offres du réservoir sans aucune compétence "
          f"reconnue par les lexiques (score neutre 50)")

    # Keywords extracted from each calibration offer, for the report.
    print("\nExemples — 12 premiers mots-clés par offre de calibration :")
    for o in ds.calib:
        print(f"  {o['id']:<24} old : {', '.join(kw_old(o['description'], o['company'])[:12])}")
        print(f"  {'':<24} (i+): {', '.join(freq_i_plus(o['description'], o['company'])[:12])}")


def run_cost(private_dir: Path, out_dir: Path, label: str, repeats: int, n_offers: int,
             threads: list[int]) -> dict:
    import torch

    from src.services.semantic_scorer import SemanticScorer

    ds = load_dataset(private_dir)
    offers = ds.pool[:n_offers]
    tok = SemanticScorer().model.tokenizer
    tokens = [len(tok.encode(o["description"], add_special_tokens=False)) for o in offers]
    cvs = {c.name: c for c in ds.cvs}
    results: dict = {"n_offers": len(offers), "offer_tokens_mean": round(statistics.mean(tokens)),
                     "offer_tokens_max": max(tokens), "timings_ms": {}}
    scorer = SemanticScorer()
    for cv_name in ("synth_fr_data_analyst.pdf", "synth_fr_infirmier_long.pdf"):
        cv = cvs[cv_name]
        for n in threads:
            torch.set_num_threads(n)
            _score_many(scorer, cv.parsed, offers)  # warm-up
            emb = scorer.encode_cv(cv.parsed.raw_text)
            for mode in ("sans cache", "cache CV"):
                times = []
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    _score_many(scorer, cv.parsed, offers,
                                cv_embedding=emb if mode == "cache CV" else None)
                    times.append((time.perf_counter() - t0) * 1000)
                key = f"{cv_name[9:-4]} · {n} threads · {mode}"
                results["timings_ms"][key] = round(statistics.median(times))
    (out_dir / label).mkdir(parents=True, exist_ok=True)
    (out_dir / label / "cost.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\n=== coût score_many — {label} — {len(offers)} offres "
          f"(moy. {results['offer_tokens_mean']} tokens, max {results['offer_tokens_max']}) ===")
    for k, v in results["timings_ms"].items():
        print(f"  {k:<52} {v:>7} ms")
    return results
