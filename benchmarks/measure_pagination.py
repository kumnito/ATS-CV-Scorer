"""Pagination des fournisseurs d'offres : nombre d'offres obtenues et durée de score_many.

Appels réels à Adzuna et France Travail (clés du .env), Jooble exclue
(désactivée par défaut). Chaque source est interrogée UNE fois par requête, à
son maximum (Adzuna 50 par page, France Travail 150 par plage) ; les tailles
plus petites sont simulées en gardant les N premiers résultats, dans l'ordre
de pertinence de l'API (même ordre qu'avec results_per_page / range = N).
Quota consommé : (nombre de requêtes) × 2 appels par CV.

score_many est mesuré sur le processeur local, limité à --threads fils
(2 ≈ Space cpu-basic, 2 vCPU). Le Space journalise la durée réelle :
« job_matcher | score_many: N offers (… chars) in … ms ».

CV : fixtures synthétiques uniquement (données fictives). Vision désactivée.

Usage :
    VISION_LLM_ENABLED=false .venv/bin/python benchmarks/measure_pagination.py
    … --sizes 5 10 20 30 50 --threads 2 --repeats 3
"""

from __future__ import annotations

import argparse
import logging
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("VISION_LLM_ENABLED", "false")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.core.logging_setup import configure_logging  # noqa: E402

configure_logging(logging.WARNING)

import torch  # noqa: E402

from src.core.config import settings  # noqa: E402
from src.core.lexicons import init_lexicons  # noqa: E402

init_lexicons()

from src.services.cv_transformer import CVTransformer  # noqa: E402
from src.services.job_matcher import _build_queries, _search_location  # noqa: E402
from src.services.job_providers.adzuna import MAX_RESULTS_PER_PAGE, AdzunaProvider  # noqa: E402
from src.services.job_providers.france_travail import MAX_RANGE, FranceTravailProvider  # noqa: E402
from src.services.nlp_pipeline import NLPPipeline  # noqa: E402
from src.services.semantic_scorer import MATCH_SCORE_GOOD, MATCH_SCORE_MIN, SemanticScorer  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"
DEFAULT_CVS = [
    FIXTURES / "synth_ai_engineer_genai.pdf",
    FIXTURES / "sample_cvs" / "synth_fr_conseiller_vente.pdf",
    FIXTURES / "sample_cvs" / "synth_fr_data_analyst.pdf",
    FIXTURES / "sample_cvs" / "synth_single_column_backend_engineer.pdf",
]


def _fetch(cv, providers) -> dict[str, list[list]]:
    """Per provider: one list of listings per query, fetched at the provider maximum."""
    queries = _build_queries(cv)
    location, distance = _search_location(cv, None)
    out: dict[str, list[list]] = {}
    for provider, cap in providers:
        out[provider.name] = []
        for q in queries:
            listings: list = []
            for attempt in range(3):  # Adzuna answers 503 now and then
                listings = provider.search(query=q, location=location, max_results=cap, distance=distance)
                if listings:
                    break
                time.sleep(3)
            out[provider.name].append(listings)
    return out


def _pool(fetched: dict[str, list[list]], size: int) -> list:
    seen, pool = set(), []
    for per_query in fetched.values():
        for listings in per_query:
            for listing in listings[:size]:
                if listing.url not in seen:
                    seen.add(listing.url)
                    pool.append(listing)
    return pool


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[5, 10, 20, 30, 50])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cvs", type=Path, nargs="+", default=DEFAULT_CVS)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    transformer, nlp, scorer = CVTransformer(), NLPPipeline(), SemanticScorer()
    providers = [
        (AdzunaProvider(settings.adzuna_id, settings.adzuna_api_key, settings.adzuna_country),
         MAX_RESULTS_PER_PAGE),
        (FranceTravailProvider(settings.france_travail_client_id,
                               settings.france_travail_client_secret), MAX_RANGE),
    ]

    print(f"torch threads={args.threads} · repeats={args.repeats} · seuils {MATCH_SCORE_MIN}/{MATCH_SCORE_GOOD}")
    print("cv | taille | offres (adzuna+ft) | caractères | score_many ms (médiane) | ≥min | ≥good | top10 moy.")
    for path in args.cvs:
        cv = nlp.parse_normalized(transformer.transform(str(path)))
        location, distance = _search_location(cv, None)
        fetched = _fetch(cv, [p for p in providers])
        cv_emb = scorer.encode_cv(cv.raw_text)
        label = path.stem.replace("synth_", "")
        print(f"# {label} · requêtes={_build_queries(cv)} · lieu={location.label if location else 'France'}"
              f"{f' ({distance} km)' if distance else ''}")
        for size in args.sizes:
            pool = _pool(fetched, size)
            by_source = {name: len({l.url for q in lists for l in q[:size]}) for name, lists in fetched.items()}
            timings, results = [], []
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                results = scorer.score_many(
                    cv, [l.description for l in pool], cv_embedding=cv_emb,
                    company_names=[l.company for l in pool],
                )
                timings.append((time.perf_counter() - t0) * 1000)
            scores = sorted((r.overall_score for r in results), reverse=True)
            top10 = statistics.mean(scores[:10]) if scores else 0.0
            print(
                f"{label} | {size:>3} | {len(pool):>3} ({by_source.get('adzuna', 0)}+"
                f"{by_source.get('france_travail', 0)}) | {sum(len(l.description) for l in pool):>7} | "
                f"{statistics.median(timings):>7.0f} | {sum(s >= MATCH_SCORE_MIN for s in scores):>3} | "
                f"{sum(s >= MATCH_SCORE_GOOD for s in scores):>3} | {top10:5.1f}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
