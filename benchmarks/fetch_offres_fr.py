"""Lot 3 — constitue le jeu d'offres françaises pour l'évaluation du scoring.

Interroge France Travail via le fournisseur du projet (FranceTravailProvider),
un métier par requête, et retient pour chaque métier une offre dont l'intitulé
correspond bien au métier attendu et dont la description est assez longue pour
être exploitable (≥ MIN_DESC_CHARS).

Sorties (jamais committées, benchmarks/private/ est ignoré par git) :
  benchmarks/private/offres_fr/<profile_id>.json  — offre retenue + métier attendu
  benchmarks/private/offres_fr/manifest.json      — index des offres retenues
  benchmarks/private/offres_fr/pool.jsonl         — toutes les offres reçues
                                                    (réservoir pour les mesures de coût
                                                    et la validation hors échantillon)

`--enrich-rome` complète sans rien resélectionner les fichiers existants avec le
code ROME de chaque offre (GET /offres/{id}) : JobListing ne le transporte pas,
et la validation hors échantillon du seuil en a besoin pour décider si une
offre du réservoir est adaptée à un CV.

Usage :
    .venv/bin/python benchmarks/fetch_offres_fr.py
    .venv/bin/python benchmarks/fetch_offres_fr.py --enrich-rome
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.core.config import settings  # noqa: E402
from src.core.sector_registry import ALL_PROFILES  # noqa: E402
from src.services.job_providers.france_travail import (  # noqa: E402
    _SEARCH_URL,
    FranceTravailProvider,
)

OUT_DIR = ROOT / "benchmarks" / "private" / "offres_fr"
MIN_DESC_CHARS = 1000
PAUSE_S = 0.6  # France Travail: quota of a few calls per second

# (expected profile_id, motsCles sent to France Travail, title must match)
OFFER_SPECS: list[tuple[str, str, str]] = [
    ("data_analyst", "data analyst", r"data\s*analyst|analyste\s+(de\s+)?donn"),
    (
        "developpeur_web",
        "developpeur web",
        r"d[ée]velopp[a-z]+.*(web|full|front|back|php|java)",
    ),
    ("infirmier", "infirmier", r"infirmi"),
    ("aide_soignant", "aide soignant", r"aide[- ]soignant"),
    ("macon", "macon", r"\bma[çc]on"),
    ("conseiller_vente", "conseiller de vente", r"vendeu|conseill[a-z]+ de vente"),
    ("cuisinier", "cuisinier", r"cuisini|commis de cuisine|chef de partie"),
    (
        "assistant_administratif",
        "assistant administratif",
        r"assistant[a-z]* administrati",
    ),
    (
        "preparateur_commandes",
        "preparateur commandes",
        r"pr[ée]parat[a-z]+ (de )?commande",
    ),
    ("comptable", "comptable", r"comptable"),
]


_GENDER_RE = re.compile(r"\([^)]*\)|\b[HFhf]/[HFhf](/[Xx])?\b")


def _title_words(title: str) -> int:
    """Words in a title, without "(H/F)"-like markers: proxy for how hybrid it is."""
    return len(re.findall(r"[^\W\d_]+", _GENDER_RE.sub(" ", title)))


def _key(job) -> str:
    return f"{job.title}|{job.company}|{job.description[:120]}"


_DETAIL_URL = _SEARCH_URL.rsplit("/", 1)[0]  # .../v2/offres/{id}
_OFFER_ID_RE = re.compile(r"/detail/([A-Za-z0-9]+)$")


def offer_id(url: str) -> str | None:
    match = _OFFER_ID_RE.search(url or "")
    return match.group(1) if match else None


def fetch_rome(provider: FranceTravailProvider, oid: str) -> dict:
    """ROME code / label of one offer; empty values when it has expired (204/404)."""
    token = provider._token_manager.get_token()
    resp = provider._client.get(
        f"{_DETAIL_URL}/{oid}", headers={"Authorization": f"Bearer {token}"}
    )
    if resp.status_code != 200 or not resp.content:
        return {"ft_id": oid, "rome_code": None, "rome_label": None, "appellation": None}
    item = resp.json()
    return {
        "ft_id": oid,
        "rome_code": item.get("romeCode"),
        "rome_label": item.get("romeLibelle"),
        "appellation": item.get("appellationlibelle"),
    }


def enrich_rome(provider: FranceTravailProvider) -> None:
    """Add ROME codes to pool.jsonl and the selected offers, in place."""
    cache: dict[str, dict] = {}

    def rome_for(url: str) -> dict:
        oid = offer_id(url)
        if oid is None:
            return {"ft_id": None, "rome_code": None, "rome_label": None, "appellation": None}
        if oid not in cache:
            cache[oid] = fetch_rome(provider, oid)
            time.sleep(PAUSE_S)
        return cache[oid]

    pool_path = OUT_DIR / "pool.jsonl"
    pool = [json.loads(line) for line in pool_path.read_text(encoding="utf-8").splitlines()]
    for rec in pool:
        if not rec.get("rome_code"):
            rec.update(rome_for(rec["url"]))
    pool_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pool), encoding="utf-8"
    )
    for path in sorted(OUT_DIR.glob("*.json")):
        if path.name == "manifest.json":
            continue
        rec = json.loads(path.read_text(encoding="utf-8"))
        rec.update(rome_for(rec["url"]))
        path.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"✓ {rec['id']:<24} {rec['rome_code']} {rec['rome_label']}")
    missing = sum(1 for r in pool if not r.get("rome_code"))
    print(f"\nRéservoir : {len(pool) - missing}/{len(pool)} offres avec code ROME")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--enrich-rome", action="store_true")
    args = parser.parse_args()
    if (
        not settings.france_travail_client_id
        or not settings.france_travail_client_secret
    ):
        sys.exit(
            "FRANCE_TRAVAIL_CLIENT_ID / FRANCE_TRAVAIL_CLIENT_SECRET absents du .env"
        )

    provider = FranceTravailProvider(
        client_id=settings.france_travail_client_id,
        client_secret=settings.france_travail_client_secret,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.enrich_rome:
        enrich_rome(provider)
        return

    pool: dict[str, dict] = {}
    manifest: list[dict] = []

    for profile_id, query, title_re in OFFER_SPECS:
        profile = ALL_PROFILES[profile_id]
        jobs = provider.search(query, max_results=15)
        time.sleep(PAUSE_S)
        for job in jobs:
            pool.setdefault(_key(job), {"query": query, **job.model_dump()})

        candidates = [
            j
            for j in jobs
            if re.search(title_re, j.title, re.IGNORECASE)
            and len(j.description) >= MIN_DESC_CHARS
        ]
        if not candidates:
            print(f"✗ {profile_id:<24} aucune offre exploitable ({len(jobs)} reçues)")
            continue
        # Plainest title first (hybrid titles such as "Aide-soignant ou AMP / AES"
        # blur the expected job), then the longest description: most content
        # beyond the 254-token truncation, which is what H1 is about.
        job = min(
            candidates, key=lambda j: (_title_words(j.title), -len(j.description))
        )
        record = {
            "id": profile_id,
            "expected_profile": profile_id,
            "expected_sector": profile.sector,
            "query": query,
            **job.model_dump(),
        }
        (OUT_DIR / f"{profile_id}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        manifest.append(
            {
                k: record[k]
                for k in (
                    "id",
                    "expected_profile",
                    "expected_sector",
                    "title",
                    "company",
                    "location",
                )
            }
            | {"desc_chars": len(job.description)}
        )
        print(f"✓ {profile_id:<24} {job.title[:60]!r} ({len(job.description)} car.)")

    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with open(OUT_DIR / "pool.jsonl", "w", encoding="utf-8") as f:
        for rec in pool.values():
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(
        f"\n{len(manifest)} offres retenues · {len(pool)} offres dans le réservoir → {OUT_DIR}"
    )


if __name__ == "__main__":
    main()
