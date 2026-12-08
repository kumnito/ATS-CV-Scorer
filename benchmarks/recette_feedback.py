"""Recette réelle du feedback vérifié (lot 4c) — appels Claude facturés.

Hors `make test`. Chaque cas suit le flux de l'UI : extraction pdfplumber
(sans Vision), NLP, détection sectorielle, critères, score CV/offre, puis
`ClaudeFeedback.generate_result` (premier appel, vérification, régénération
éventuelle).

Cas :
  fixture     tests/fixtures/synth_ai_engineer_genai.pdf + ai_engineer_genai_offer.txt
  corpus      CV du corpus qui ont une offre adaptée (corpus_labels.json),
              avec l'offre France Travail de leur métier (benchmarks/private/offres_fr/)
  cv_v6       benchmarks/private/cv_v6.pdf + offre_aiko.txt

Sorties (jamais committées) : benchmarks/private/results/recette_4c/
  <cas>.md       feedback affiché, brouillons de Claude, violations du 1er tour
  summary.json   compteurs par cas et critères d'acceptation

Usage :
  .venv/bin/python benchmarks/recette_feedback.py --dry-run   # prompts seuls, 0 appel
  .venv/bin/python benchmarks/recette_feedback.py [--only cv_v6 fixture] [--repeat 2]
  .venv/bin/python benchmarks/recette_feedback.py --only synth_two --out rgpd_b --dump-requests
      --dump-requests : écrit <cas>_requests.md, le contenu exact de chaque requête
      envoyée à l'API (system + messages), pour contrôler ce qui part vers Claude.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PRIVATE = ROOT / "benchmarks" / "private"
FIXTURES = ROOT / "tests" / "fixtures"
CORPUS = FIXTURES / "sample_cvs"
OUT = PRIVATE / "results" / "recette_4c"

# claude-sonnet-4-6, $ per million tokens. Cache: write 1.25 × input, read 0.1 × input.
PRICE_IN, PRICE_OUT = 3.0, 15.0
PRICE_CACHE_WRITE, PRICE_CACHE_READ = PRICE_IN * 1.25, PRICE_IN * 0.1


def cases() -> list[tuple[str, Path, str, str]]:
    out = [
        (
            "fixture",
            FIXTURES / "synth_ai_engineer_genai.pdf",
            (FIXTURES / "ai_engineer_genai_offer.txt").read_text(encoding="utf-8"),
            "NovaData",
        )
    ]
    labels = json.loads((FIXTURES / "corpus_labels.json").read_text(encoding="utf-8"))
    for name, lab in sorted(labels["cvs"].items()):
        if lab.get("offer"):
            offer = json.loads((PRIVATE / "offres_fr" / f"{lab['offer']}.json").read_text(encoding="utf-8"))
            out.append((Path(name).stem, CORPUS / name, offer["description"], offer.get("company") or ""))
    out.append(("cv_v6", PRIVATE / "cv_v6.pdf", (PRIVATE / "offre_aiko.txt").read_text(encoding="utf-8"), "aiko"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="noms de cas (préfixes)")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=OUT.name, help="sous-dossier de benchmarks/private/results/")
    ap.add_argument("--dump-requests", action="store_true")
    args = ap.parse_args()
    out_dir = OUT.parent / args.out

    from src.core.lexicons import init_lexicons

    init_lexicons()
    from src.core.budget_guard import BudgetGuard
    from src.services import claude_feedback
    from src.services.claude_feedback import ClaudeFeedback, _build_user_content
    from src.services.cv_evidence import CVEvidence, get_section_lines, keyword_evidence, pseudonymize_lines
    from src.services.cv_quality_scorer import CVQualityScorer
    from src.services.cv_transformer import CVTransformer
    from src.services.nlp_pipeline import NLPPipeline
    from src.services.sector_detector import SectorDetector
    from src.services.semantic_scorer import SemanticScorer, extract_jd_keywords

    out_dir.mkdir(parents=True, exist_ok=True)
    # Quota isolé : la recette ne touche pas au compteur local de l'app.
    claude_feedback.budget_guard = BudgetGuard(limit=300, path=out_dir / "quota.json")
    transformer, nlp, detector = CVTransformer(), NLPPipeline(), SectorDetector()
    quality, scorer = CVQualityScorer(), SemanticScorer()
    service = None if args.dry_run else ClaudeFeedback()
    requests: list[dict] = []
    if service is not None and args.dump_requests:
        real_parse = service.client.messages.parse

        def recording_parse(**kwargs):
            requests.append(kwargs)
            return real_parse(**kwargs)

        service.client.messages.parse = recording_parse

    rows = []
    selected = [c for c in cases() if not args.only or any(c[0].startswith(p) for p in args.only)]
    for name, pdf, offer, company in selected:
        parsed = nlp.parse_normalized(transformer.transform(str(pdf), allow_vision=False))
        sector = detector.detect(parsed)
        report = quality.score(parsed, sector_result=sector)
        scoring = scorer.score(parsed, offer, company_name=company)
        if args.dry_run:
            lines = pseudonymize_lines(get_section_lines(parsed), parsed)
            ev = CVEvidence.from_lines(lines)
            kw = keyword_evidence(extract_jd_keywords(offer, company), ev)
            prompt = _build_user_content(parsed, offer, scoring, lines, kw, ev, sector, report.criteria_results)
            planned = sum(1 for ln in lines if ln.status == "planned")
            print(f"{name:40s} lines={len(lines):3d} planned={planned} prompt_chars={len(prompt)} "
                  f"sector={sector.profile_id}")
            continue
        for run in range(args.repeat):
            tag = name if args.repeat == 1 else f"{name}_run{run + 1}"
            start = time.perf_counter()
            result = service.generate_result(
                parsed, offer, scoring, sector_result=sector,
                criteria_results=report.criteria_results, company=company,
            )
            wall = time.perf_counter() - start
            if args.dump_requests:
                (out_dir / f"{tag}_requests.md").write_text(_requests_md(tag, requests), encoding="utf-8")
                requests.clear()
            st = result.stats
            cost = (
                st.input_tokens * PRICE_IN + st.output_tokens * PRICE_OUT
                + st.cache_write_tokens * PRICE_CACHE_WRITE + st.cache_read_tokens * PRICE_CACHE_READ
            ) / 1e6
            row = {
                "case": tag, "calls": st.calls, "regenerated": st.regenerated, "invalid_json": st.invalid_json,
                "first_flagged": st.first_flagged, "final_flagged": st.final_flagged, "removed": st.removed,
                "strengths_removed": st.strengths_removed,
                "presence_claims_stripped": st.presence_claims_stripped,
                "duplicates_removed": st.duplicates_removed,
                "trimmed": st.trimmed, "rewrites_final": st.rewrites_final,
                "rewrites_verified": st.rewrites_verified, "rewrites_removed": st.rewrites_removed, "self_cert": st.self_certifications,
                "first_codes": dict(st.first_codes), "final_codes": dict(st.codes),
                "tokens_in": st.input_tokens, "tokens_out": st.output_tokens,
                "cache_write": st.cache_write_tokens, "cache_read": st.cache_read_tokens, "cost_usd": round(cost, 4),
                "api_latency_s": round(st.latency_s, 1), "wall_s": round(wall, 1), "request_ids": st.request_ids,
                "sector": sector.profile_id, "score": scoring.overall_score,
            }
            rows.append(row)
            drafts = "\n\n".join(
                f"### Brouillon {i + 1}\n```json\n{d.model_dump_json(indent=1)}\n```" for i, d in enumerate(result.drafts)
            )
            violations = "\n".join(f"- {v}" for v in result.first_violations) or "- aucune"
            (out_dir / f"{tag}.md").write_text(
                f"# {tag}\n\n```\n{json.dumps(row, ensure_ascii=False, indent=1)}\n```\n\n"
                f"## Feedback affiché\n\n{result.markdown}\n\n## Violations du premier tour\n\n{violations}\n\n"
                f"## Brouillons de Claude\n\n{drafts}\n",
                encoding="utf-8",
            )
            print(f"{tag:40s} calls={st.calls} regen={st.regenerated!s:5s} first={st.first_flagged} "
                  f"removed={st.removed} rewrites={st.rewrites_verified}/{st.rewrites_final} "
                  f"cache_w={st.cache_write_tokens} cache_r={st.cache_read_tokens} "
                  f"cost=${cost:.4f} wall={wall:.1f}s", flush=True)

    if args.dry_run or not rows:
        return
    n = len(rows)
    rewrites = sum(r["rewrites_final"] for r in rows)
    removed_rw = sum(r["rewrites_removed"] for r in rows)
    summary = {
        "feedbacks": n,
        "calls": sum(r["calls"] for r in rows),
        "regeneration_rate": round(sum(r["regenerated"] for r in rows) / n, 3),
        "invalid_json": sum(r["invalid_json"] for r in rows),
        "rewrites_removed_share": round(removed_rw / rewrites, 3) if rewrites else None,
        "elements_removed": sum(r["removed"] for r in rows),
        "feedbacks_with_verified_rewrite": round(sum(r["rewrites_verified"] >= 1 for r in rows) / n, 3),
        "strengths_removed": sum(r["strengths_removed"] for r in rows),
        "presence_claims_stripped": sum(r["presence_claims_stripped"] for r in rows),
        "duplicates_removed": sum(r["duplicates_removed"] for r in rows),
        "trimmed": sum(r["trimmed"] for r in rows),
        # Every regeneration must read the cached first message.
        "regenerations_without_cache_read": [
            r["case"] for r in rows if r["calls"] > 1 and r["cache_read"] == 0
        ],
        "first_calls_without_cache_write": [r["case"] for r in rows if r["cache_write"] == 0],
        "mean_cost_usd": round(sum(r["cost_usd"] for r in rows) / n, 4),
        "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 4),
        "mean_wall_s": round(sum(r["wall_s"] for r in rows) / n, 1),
        "max_wall_s": max(r["wall_s"] for r in rows),
        "rows": rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(block.get("text", "") for block in content)


def _requests_md(tag: str, requests: list[dict]) -> str:
    """Exact content of each request sent to the API (model, system, messages)."""
    out = [f"# {tag} — requêtes envoyées à l'API Anthropic\n"]
    for i, kw in enumerate(requests, 1):
        out.append(f"## Requête {i} — modèle {kw['model']}, max_tokens {kw['max_tokens']}, "
                   f"format {kw['output_format'].__name__}\n")
        out.append(f"### system\n\n```\n{_text_of(kw['system'])}\n```\n")
        for j, m in enumerate(kw["messages"], 1):
            out.append(f"### message {j} ({m['role']})\n\n```\n{_text_of(m['content'])}\n```\n")
    return "\n".join(out)


if __name__ == "__main__":
    main()
