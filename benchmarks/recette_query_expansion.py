"""Recette du lot 5 : recherche d'offres avec le code de production, variantes
« adaptative » et « toujours élargir ».

Même 6 cas que l'étape 1 (docs/lot5_elargissement_requetes.md) : AI Engineer
(Lille, puis toute la France), Data Analyst (Lille), Cuisinier (Caen),
Infirmier (Tours, intitulé saisi), Comptable (Nantes, intitulé saisi).

Flux identique à l'UI : plan d'intitulés (build_title_plan + SectorDetector),
find_matching_jobs, orchestrateur réel (Adzuna + France Travail, appels en
parallèle). Le cache est vidé avant chaque recherche pour que chaque variante
paie ses appels ; un dernier passage montre la recherche répétée (cache).

Quota : les appels Adzuna passent par un CallQuota DÉDIÉ (fichier du
scratchpad, plafond --adzuna-budget, 60 par défaut) : la recette ne peut pas le
dépasser, et le compteur de production n'est pas touché. Jooble exclue.

Usage :
    .venv/bin/python benchmarks/recette_query_expansion.py --quota-file /chemin/quota.json
    … --cases ai-lille ai-france --modes adaptive --adzuna-budget 30
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("VISION_LLM_ENABLED", "false")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.core.logging_setup import configure_logging  # noqa: E402

configure_logging(logging.WARNING)

import torch  # noqa: E402

from src.core.call_quota import CallQuota  # noqa: E402
from src.core.config import settings  # noqa: E402
from src.core.lexicons import init_lexicons  # noqa: E402

init_lexicons()

from src.services.cv_transformer import CVTransformer  # noqa: E402
from src.services.job_matcher import (  # noqa: E402
    EXPANSION_ADAPTIVE,
    EXPANSION_ALWAYS,
    find_matching_jobs,
)
from src.services.job_providers.adzuna import AdzunaProvider  # noqa: E402
from src.services.job_providers.france_travail import FranceTravailProvider  # noqa: E402
from src.services.job_providers.orchestrator import JobSearchOrchestrator  # noqa: E402
from src.services.nlp_pipeline import NLPPipeline  # noqa: E402
from src.services.sector_detector import SectorDetector  # noqa: E402
from src.services.semantic_scorer import MATCH_SCORE_GOOD, MATCH_SCORE_MIN, SemanticScorer  # noqa: E402
from src.services.title_expansion import build_title_plan  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"
SAMPLES = FIXTURES / "sample_cvs"
# clé → (label, CV, intitulé saisi ou None = celui du CV, toute la France ?)
CASES = {
    "ai-lille": ("AI Engineer — Lille", FIXTURES / "synth_ai_engineer_genai.pdf", None, False),
    "ai-france": ("AI Engineer — France", FIXTURES / "synth_ai_engineer_genai.pdf", None, True),
    "data-analyst": ("Data Analyst — Lille", SAMPLES / "synth_fr_data_analyst.pdf", None, False),
    "cuisinier": ("Cuisinier — Caen", SAMPLES / "synth_fr_cuisinier.pdf", None, False),
    "infirmier": ("Infirmier — Tours", SAMPLES / "synth_fr_infirmier.pdf", "Infirmier", False),
    "comptable": ("Comptable — Nantes", SAMPLES / "synth_fr_comptable.pdf", "Comptable", False),
}
_SCORE_MANY_RE = re.compile(r"score_many: (\d+) offers .* in (\d+) ms")


class _ScoreManyTimer(logging.Handler):
    """Reads the score_many duration that find_matching_jobs logs."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.last_ms = 0.0

    def emit(self, record: logging.LogRecord) -> None:
        m = _SCORE_MANY_RE.search(record.getMessage())
        if m:
            self.last_ms = float(m.group(2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quota-file", type=Path, required=True, help="compteur Adzuna dédié à la recette")
    ap.add_argument("--adzuna-budget", type=int, default=60)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    ap.add_argument("--modes", nargs="+", choices=[EXPANSION_ADAPTIVE, EXPANSION_ALWAYS],
                    default=[EXPANSION_ADAPTIVE, EXPANSION_ALWAYS])
    ap.add_argument("--repeat", action="store_true", help="recherche répétée (cache) sur le 1er cas")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    timer = _ScoreManyTimer()
    matcher_log = logging.getLogger("src.services.job_matcher")
    matcher_log.setLevel(logging.INFO)
    matcher_log.addHandler(timer)
    matcher_log.propagate = False

    quota = CallQuota(args.adzuna_budget, args.adzuna_budget, args.quota_file)
    orchestrator = JobSearchOrchestrator([
        AdzunaProvider(settings.adzuna_id, settings.adzuna_api_key, settings.adzuna_country, quota=quota),
        FranceTravailProvider(settings.france_travail_client_id, settings.france_travail_client_secret),
    ])
    transformer, nlp, detector, scorer = CVTransformer(), NLPPipeline(), SectorDetector(), SemanticScorer()
    providers = ["adzuna", "france_travail"]
    print(f"Adzuna : {quota.remaining()[0]} appels de recette disponibles · seuils "
          f"{MATCH_SCORE_MIN}/{MATCH_SCORE_GOOD} · torch threads={args.threads}")

    cvs: dict[Path, object] = {}
    print("cas | variante | motif (fortes avant) | intitulés envoyés (apport) | offres | fortes | partielles"
          " | appels adzuna/ft | erreurs | recherche ms | dont score_many ms")
    first_case = None
    for label, path, typed, france in (CASES[k] for k in args.cases):
        if path not in cvs:
            cvs[path] = nlp.parse_normalized(transformer.transform(str(path)))
        cv = cvs[path]
        if typed:
            cv = cv.model_copy(update={"target_title": typed, "job_title": typed})
        if france:
            cv = cv.model_copy(update={"location": None, "postal_code": None, "department": None})
        plan = build_title_plan(cv.target_title or "", detector.nearest_profile_by_title)
        cv_emb = scorer.encode_cv(cv.raw_text)
        if first_case is None:
            first_case = (label, cv, plan, cv_emb)
        print(f"# {label} : plan {plan.primary} + {plan.equivalents}")
        for mode in args.modes:
            orchestrator.cache.clear()
            t0 = time.perf_counter()
            result = find_matching_jobs(
                cv, orchestrator, scorer, cv_embedding=cv_emb, title_plan=plan,
                expansion_mode=mode, active_providers=providers,
            )
            total_ms = (time.perf_counter() - t0) * 1000
            scores = [m.scoring_result.overall_score for m in result.matches]
            n_offers = sum(n or 0 for _, n in result.title_counts)
            sent = ", ".join(f"{t} +{n}" for t, n in result.title_counts if n is not None)
            calls = result.provider_calls
            errors = ",".join(f"{p}×{n}" for p, n in result.error_calls.items()) or "0"
            why = f"{result.expansion_reason or 'non élargi'} ({result.strong_before_expansion})"
            print(
                f"{label} | {mode:8} | {why} | {sent} | {n_offers} | {sum(s >= MATCH_SCORE_GOOD for s in scores)} | "
                f"{sum(MATCH_SCORE_MIN <= s < MATCH_SCORE_GOOD for s in scores)} | "
                f"{calls.get('adzuna', 0)}/{calls.get('france_travail', 0)} | {errors} | "
                f"{total_ms:.0f} | {timer.last_ms:.0f}"
                + (f" | quota atteint : {result.quota_skipped}" if result.quota_skipped else "")
            )

    if args.repeat:
        # Recherche répétée dans l'heure : réponses du cache, aucun appel.
        label, cv, plan, cv_emb = first_case
        find_matching_jobs(cv, orchestrator, scorer, cv_embedding=cv_emb, title_plan=plan,
                           expansion_mode=EXPANSION_ADAPTIVE, active_providers=providers)
        result = find_matching_jobs(cv, orchestrator, scorer, cv_embedding=cv_emb, title_plan=plan,
                                    expansion_mode=EXPANSION_ADAPTIVE, active_providers=providers)
        print(f"# {label} répétée : appels {result.provider_calls or 0}, réponses du cache {result.cached_calls}")
    day_left, _ = quota.remaining()
    print(f"Adzuna : {args.adzuna_budget - day_left} appels consommés par la recette (plafond {args.adzuna_budget})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
