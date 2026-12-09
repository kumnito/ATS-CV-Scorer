"""Élargissement des requêtes d'offres : intitulé seul contre liste d'intitulés équivalents.

Étape 1 du lot « élargissement des requêtes » : CONCEPTION ET MESURE, aucun
code de production modifié. L'expansion est prototypée ici (expand_titles).

Appels réels à Adzuna et France Travail (clés du .env), Jooble exclue
(désactivée par défaut). Chaque requête unique est envoyée UNE fois par source
(RESULTS_PER_QUERY offres), puis les deux listes sont composées :
  - « seul »   : requêtes de production actuelles (_build_queries) ;
  - « élargi » : intitulé + équivalents (expand_titles), dans l'ordre.
Apport marginal de chaque requête : offres nouvelles après dédoublonnage par URL.
France Travail : romeCode de chaque offre gardé (vérité terrain par métier de
corpus_labels.json → part des offres FT « adaptées »), et variante codeROME.

Quota consommé : (requêtes uniques) × 2 appels par CV, + 1 appel FT codeROME.

Usage :
    .venv/bin/python benchmarks/measure_query_expansion.py --dry-run
    .venv/bin/python benchmarks/measure_query_expansion.py --france   # toute la France
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("VISION_LLM_ENABLED", "false")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.core.logging_setup import configure_logging  # noqa: E402

configure_logging(logging.WARNING)

import httpx  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.core.config import settings  # noqa: E402
from src.core.lexicons import init_lexicons  # noqa: E402

init_lexicons()

from src.core.model_registry import get_minilm  # noqa: E402
from src.core.sector_registry import ALL_PROFILES, GENERIC_PROFILE  # noqa: E402
from src.core.text_norm import fold  # noqa: E402
from src.services.cv_transformer import CVTransformer  # noqa: E402
from src.services.job_matcher import (  # noqa: E402
    RESULTS_PER_QUERY,
    _build_query,
    _build_queries,
    _search_location,
)
from src.services.job_providers.adzuna import AdzunaProvider  # noqa: E402
from src.services.job_providers.france_travail import (  # noqa: E402
    _SEARCH_URL,
    FranceTravailProvider,
    _location_params,
)
from src.services.nlp_pipeline import NLPPipeline  # noqa: E402
from src.services.sector_detector import SectorDetector  # noqa: E402
from src.services.semantic_scorer import MATCH_SCORE_GOOD, MATCH_SCORE_MIN, SemanticScorer  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"
SAMPLES = FIXTURES / "sample_cvs"
DEFAULT_CVS = [
    FIXTURES / "synth_ai_engineer_genai.pdf",
    SAMPLES / "hf_data_data_science.pdf",
    SAMPLES / "synth_fr_data_analyst.pdf",
    SAMPLES / "synth_fr_comptable.pdf",
    SAMPLES / "synth_fr_infirmier.pdf",
    SAMPLES / "synth_fr_cuisinier.pdf",
]
LABELS = json.loads((FIXTURES / "corpus_labels.json").read_text(encoding="utf-8"))

# ── Prototype de l'expansion ─────────────────────────────────────────────────

TITLE_MATCH_MIN = 0.60   # similarité intitulé ↔ alias le plus proche pour adopter un profil
_EN_MARKERS = {
    "engineer", "developer", "manager", "analyst", "scientist", "researcher", "nurse",
    "cook", "worker", "operator", "accountant", "bookkeeper", "assistant", "officer",
    "designer", "architect", "consultant", "specialist", "technician", "driver",
    "reliability", "learning", "machine", "data", "software", "sales", "registered",
}
_WORD_RE = re.compile(r"[\w'-]+", re.UNICODE)


def _words(text: str) -> frozenset[str]:
    return frozenset(_WORD_RE.findall(fold(text)))


def _lang(text: str) -> str:
    """'en' si un mot anglais de métier y figure, sinon 'fr' (heuristique du prototype)."""
    ws = _words(text)
    if ws & {"ingenieur", "charge", "chargee", "chef", "de", "des", "du", "d'etat"}:
        return "fr"
    return "en" if ws & _EN_MARKERS else "fr"


def _usable(alias: str) -> bool:
    """Écarte les sigles de 2 lettres ou moins (« rn ») : trop ambigus en plein texte."""
    compact = alias.replace(" ", "")
    return len(compact) > 2


class TitleProfileMatcher:
    """Profil le plus proche de l'intitulé saisi (pas du CV entier) : même matrice
    d'alias que SectorDetector, n-grammes inutiles sur un intitulé déjà nettoyé."""

    def __init__(self) -> None:
        self.model = get_minilm()
        self.pairs = [(pid, a) for pid, p in ALL_PROFILES.items() for a in p.aliases]
        self.matrix = self.model.encode([a for _, a in self.pairs], convert_to_numpy=True,
                                        normalize_embeddings=True)

    def nearest(self, title: str) -> tuple[str, float, str]:
        emb = self.model.encode([title], convert_to_numpy=True, normalize_embeddings=True)[0]
        sims = self.matrix @ emb
        i = int(np.argmax(sims))
        return self.pairs[i][0], float(sims[i]), self.pairs[i][1]


_SPLIT_RE = re.compile(r"\s*[,/|;]\s*|\s+[-–&]\s+|\s+(?:ou|or)\s+", re.IGNORECASE)


def split_titles(base: str) -> list[str]:
    """« Cuisinier, chef de partie » → ["Cuisinier", "chef de partie"] (2 au plus)."""
    parts = [p.strip() for p in _SPLIT_RE.split(base) if p and p.strip()]
    return list(dict.fromkeys(parts))[:2] or [base]


def expand_titles(base: str, profile_id: str | None, cap: int) -> list[str]:
    """[intitulé] + équivalents du profil, plafonnés, dédoublonnés, ordonnés.

    Ordre : alias du registre (FR d'abord, puis EN), en alternant la langue en
    commençant par celle qui n'est PAS celle de l'intitulé. Écartés : doublons
    (casse, accents), sigles ≤ 2 lettres, et tout alias dont les mots incluent
    ceux d'une requête déjà retenue (« comptable général » ⊇ « comptable » :
    sous-ensemble des résultats si le moteur combine les mots en ET).
    """
    out = split_titles(base)
    profile = ALL_PROFILES.get(profile_id or "")
    if profile is None or profile is GENERIC_PROFILE:
        return out
    seen = [_words(t) for t in out]
    pool = []
    for alias in [profile.job_title, *profile.aliases]:
        w = _words(alias)
        if not _usable(alias) or any(w == s or w >= s for s in seen):
            continue
        if any(w == _words(p) for p in pool):
            continue
        pool.append(alias)
    by_lang = {"fr": [a for a in pool if _lang(a) == "fr"], "en": [a for a in pool if _lang(a) == "en"]}
    order = ["en", "fr"] if _lang(out[0]) == "fr" else ["fr", "en"]
    k = 0
    while len(out) < cap and (by_lang["fr"] or by_lang["en"]):
        lang = order[k % 2]
        k += 1
        if not by_lang[lang]:
            continue
        cand = by_lang[lang].pop(0)
        w = _words(cand)
        if any(w >= s for s in seen):   # inclut une requête retenue entre-temps
            continue
        out.append(cand)
        seen.append(w)
    return out


# ── Appels instrumentés ──────────────────────────────────────────────────────

class Capture:
    """Garde le romeCode des offres FT et le nombre total annoncé par chaque API."""

    def __init__(self) -> None:
        self.rome: dict[str, str] = {}
        self.last_total: str = "?"

    def hook(self, response: httpx.Response) -> None:
        url = str(response.request.url)
        if "token" in url:
            return
        response.read()
        if "francetravail" in url:
            cr = response.headers.get("content-range", "")
            self.last_total = cr.rsplit("/", 1)[-1] if "/" in cr else ("0" if response.status_code == 204 else "?")
            if response.status_code in (200, 206):
                for item in response.json().get("resultats", []):
                    u = (item.get("origineOffre") or {}).get("urlOrigine", "")
                    self.rome[u] = item.get("romeCode", "")
        elif "adzuna" in url and response.status_code == 200:
            self.last_total = str(response.json().get("count", "?"))


def _search(provider, cap: Capture, query, location, distance, calls: list) -> list:
    for _ in range(3):  # Adzuna répond 503 de temps en temps
        cap.last_total = "?"
        listings = provider.search(query=query, location=location, max_results=RESULTS_PER_QUERY,
                                   distance=distance)
        calls.append(provider.name)
        if listings or cap.last_total == "0":
            break
        time.sleep(3)
    return listings


def _ft_by_rome(ft: FranceTravailProvider, codes, location, distance, calls) -> list[str]:
    token = ft._token_manager.get_token()
    params = {"codeROME": ",".join(codes), "range": f"0-{RESULTS_PER_QUERY - 1}"}
    params.update(_location_params(location, distance))
    r = ft._client.get(_SEARCH_URL, params=params, headers={"Authorization": f"Bearer {token}"})
    calls.append("france_travail")
    if r.status_code not in (200, 206):
        return []
    return [i.get("romeCode", "") for i in r.json().get("resultats", [])]


def _stats(pool, scorer, cv, cv_emb, rome, ok_codes, repeats):
    timings, results = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        results = scorer.score_many(cv, [x.description for x in pool], cv_embedding=cv_emb,
                                    company_names=[x.company for x in pool])
        timings.append((time.perf_counter() - t0) * 1000)
    scores = [r.overall_score for r in results]
    ft = [x for x in pool if x.source == "france_travail"]
    ft_ok = sum(rome.get(x.url, "") in ok_codes for x in ft) if ok_codes else None
    ft_ok_kept = (sum(rome.get(x.url, "") in ok_codes for x, s in zip(pool, scores)
                      if x.source == "france_travail" and s >= MATCH_SCORE_MIN) if ok_codes else None)
    n_min = sum(s >= MATCH_SCORE_MIN for s in scores)
    return {
        "n": len(pool),
        "good": sum(s >= MATCH_SCORE_GOOD for s in scores),
        "partial": sum(MATCH_SCORE_MIN <= s < MATCH_SCORE_GOOD for s in scores),
        "kept_share": n_min / len(pool) if pool else 0.0,
        "ms": statistics.median(timings) if timings else 0.0,
        "ft": len(ft), "ft_ok": ft_ok, "ft_ok_kept": ft_ok_kept,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cvs", type=Path, nargs="+", default=DEFAULT_CVS)
    ap.add_argument("--cap", type=int, default=4, help="intitulé + (cap-1) équivalents")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--france", action="store_true", help="ignorer la localisation du CV")
    ap.add_argument("--titles", nargs="*", help="intitulés saisis à la place de celui du CV")
    ap.add_argument("--dry-run", action="store_true", help="expansion seule, aucun appel")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    transformer, nlp, detector = CVTransformer(), NLPPipeline(), SectorDetector()
    matcher = TitleProfileMatcher()
    scorer = None if args.dry_run else SemanticScorer()
    cap = Capture()
    client = httpx.Client(timeout=15.0, event_hooks={"response": [cap.hook]})
    adz = AdzunaProvider(settings.adzuna_id, settings.adzuna_api_key, settings.adzuna_country, client=client)
    ft = FranceTravailProvider(settings.france_travail_client_id, settings.france_travail_client_secret,
                               client=client)

    for path in args.cvs:
        cv0 = nlp.parse_normalized(transformer.transform(str(path)))
        sector = detector.detect(cv0)
        titles = args.titles or [None]
        for typed in titles:
            cv = cv0 if typed is None else cv0.model_copy(update={"job_title": typed, "target_title": typed})
            base = _build_query(cv)
            pid, sim, alias = matcher.nearest(split_titles(base)[0]) if base else ("", 0.0, "")
            use_pid = pid if sim >= TITLE_MATCH_MIN else None
            current = _build_queries(cv)
            expanded = expand_titles(base, use_pid, args.cap)
            label = f"{path.stem}" + (f" [{typed}]" if typed else "")
            print(f"\n# {label}")
            print(f"  target_title={cv.target_title!r} · détecté={sector.profile_id} ({sector.confidence})"
                  f" · profil par l'intitulé={pid} (sim {sim:.2f} avec « {alias} »)"
                  f"{'' if use_pid else ' → sous le seuil, pas d’élargissement'}")
            print(f"  actuel : {current}")
            print(f"  élargi : {expanded}")
            if args.dry_run:
                continue

            location, distance = (None, None) if args.france else _search_location(cv, None)
            print(f"  lieu : {location.label if location else 'France entière'}"
                  f"{f' ({distance} km)' if distance else ''}")
            calls: list[str] = []
            fetched: dict[tuple[str, str], list] = {}
            totals: dict[tuple[str, str], str] = {}
            for q in dict.fromkeys(current + expanded):
                for prov in (adz, ft):
                    fetched[(prov.name, q)] = _search(prov, cap, q, location, distance, calls)
                    totals[(prov.name, q)] = cap.last_total

            # Apport marginal, dans l'ordre de la liste élargie (puis variante actuelle)
            seen: set[str] = set()
            print("  requête | adzuna (total annoncé) | ft (total annoncé) | nouvelles après dédoublonnage")
            for q in expanded:
                new = 0
                for prov in ("adzuna", "france_travail"):
                    for x in fetched[(prov, q)]:
                        if x.url not in seen:
                            seen.add(x.url)
                            new += 1
                print(f"  {q!r:40} | {len(fetched[('adzuna', q)]):>2} ({totals[('adzuna', q)]:>5}) "
                      f"| {len(fetched[('france_travail', q)]):>2} ({totals[('france_travail', q)]:>5}) | +{new}")

            def pool_of(qs):
                s, pool = set(), []
                for q in qs:
                    for prov in ("adzuna", "france_travail"):
                        for x in fetched[(prov, q)]:
                            if x.url not in s:
                                s.add(x.url)
                                pool.append(x)
                return pool

            offer = (LABELS["cvs"].get(path.name) or {}).get("offer")
            ok_codes = set(LABELS["metiers"][offer]["rome"]) if offer else set()
            cv_emb = scorer.encode_cv(cv.raw_text)
            print("  variante | offres | fortes | partielles | part ≥ seuil | score_many ms | FT adaptées (ROME) / FT"
                  " | FT adaptées ≥ seuil")
            for name, qs in (("actuel", current), ("élargi", expanded)):
                st = _stats(pool_of(qs), scorer, cv, cv_emb, cap.rome, ok_codes, args.repeats)
                ft_txt = f"{st['ft_ok']}/{st['ft']}" if ok_codes else f"–/{st['ft']}"
                print(f"  {name:8} | {st['n']:>3} | {st['good']:>3} | {st['partial']:>3} | "
                      f"{st['kept_share']:5.0%} | {st['ms']:>6.0f} | {ft_txt:>8} | {st['ft_ok_kept'] if ok_codes else '–'}")
            if ok_codes:
                codes = _ft_by_rome(ft, sorted(ok_codes), location, distance, calls)
                print(f"  FT par codeROME {sorted(ok_codes)} : {len(codes)} offres, "
                      f"{sum(c in ok_codes for c in codes)} adaptées (1 appel)")
            print(f"  appels : {calls.count('adzuna')} adzuna, {calls.count('france_travail')} france_travail")
    return 0


if __name__ == "__main__":
    sys.exit(main())
