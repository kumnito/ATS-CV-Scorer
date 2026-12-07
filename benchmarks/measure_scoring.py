"""Lot 2 — mesure du scoring CV/offre, sans modifier le code de production.

overall_score au lot 2 = 35 % sémantique + 40 % mots-clés + 25 % structure ;
depuis le lot 3 = sémantique + mots-clés seuls (rapport 35/40, échelle 0-100).
La formule et le seuil de filtrage sont lus dans le code mesuré
(production_refs), pour que les runs restent comparables entre versions.

Hypothèses mesurées :
  H1  _truncate_to_tokens coupe CV et offre à max_seq_length : seul le début
      du texte compte dans la similarité sémantique.
  H2  all-MiniLM-L6-v2 (anglophone) discrimine mal des CV / offres en français.
  H3  _extract_jd_keywords produit surtout du bruit sur une offre française.

Configurations :
  A  all-MiniLM-L6-v2, chemin de production exact (troncature)
  B  all-MiniLM-L6-v2, encodage par fenêtres glissantes + moyenne
  C  intfloat/multilingual-e5-small, fenêtres + moyenne,
     préfixes "query: " (CV) / "passage: " (offre)

Variantes construites à partir du NormalizedCV extrait de cv_v6 (même
extraction pdfplumber, seule la zone visée change) :
  V0    cv_v6 tel quel
  V1    cv_v6 sans la section PROJETS (modification en fin de CV)  → H1
  V2    cv_v6 avec l'intitulé « Chargé Exploitation Data » en tête → poids du titre
  V3    CV d'un autre métier (corpus benchmark_sectoriel)        → contrôle
  ORIG  cv_original (référence)

Entrées (jamais committées) : benchmarks/private/{cv_original.pdf, cv_v6.pdf,
offre_aiko.txt}. Sorties par défaut dans benchmarks/private/results/ (ignoré
par git) : CSV + store MLflow `file:` (mlflow-skinny 3.13 n'embarque pas
SQLAlchemy, donc pas de backend sqlite:).

Usage :
    .venv/bin/python benchmarks/measure_scoring.py
    .venv/bin/python benchmarks/measure_scoring.py --repeats 10 --no-mlflow
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

# CPU only, like the HF Space (cpu-basic). Must be set before torch is imported:
# otherwise get_minilm() silently lands on a local CUDA GPU (WSL) and timings
# of A/B are not comparable with C nor with production. Export
# CUDA_VISIBLE_DEVICES explicitly to override.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent.parent


def _early_arg(flag: str) -> str | None:
    """Read *flag* before argparse: the import path must be set before `src` is imported."""
    for i, arg in enumerate(sys.argv):
        if arg == flag and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if arg.startswith(flag + "="):
            return arg.split("=", 1)[1]
    return None


# --src-root: import `src` from another checkout (e.g. a git worktree of the
# commit *before* a fix) while reading data from this one → before/after
# measured on the real production code of each version.
SRC_ROOT = Path(_early_arg("--src-root") or ROOT).resolve()
sys.path.insert(0, str(ROOT))
if SRC_ROOT != ROOT:
    sys.path.insert(0, str(SRC_ROOT))

PRIVATE_DIR = ROOT / "benchmarks" / "private"
CORPUS_DIR = ROOT / "tests" / "fixtures" / "sample_cvs"
MINILM_ID = "all-MiniLM-L6-v2"
E5_ID = "intfloat/multilingual-e5-small"
V2_TITLE = "Chargé Exploitation Data"
V3_CORPUS_CV = "hf_non-tech_health_and_fitness.pdf"
EXPERIMENT_NAME = "lot2_scoring_measure"

# Production thresholds (read-only references, see report).
SECTOR_THRESHOLD = 0.30  # sector_detector._CONFIDENCE_THRESHOLD


def production_refs() -> dict:
    """overall_score formula and job-search threshold of the code under test."""
    import src.services.semantic_scorer as scorer_module
    from src.services.job_matcher import _MIN_SCORE_THRESHOLD

    lot3 = hasattr(scorer_module, "_W_SEMANTIC")
    return {
        "overall_formula": "semantic35+keyword40 (0-100)" if lot3 else "semantic35+keyword40+structure25",
        "min_score_threshold": float(_MIN_SCORE_THRESHOLD),
    }

# Ground truth for the corpus, shared with tests/benchmark_sectoriel.py
# (tests/fixtures/corpus_labels.json, manual labelling). The production
# benchmark used to measure only the share of CVs that are *not* `non_detecte`;
# this labelling allows an actual precision. Ambiguous CVs accept several
# sectors. Profiles = None → only the sector is checked.
LABELS_JSON = ROOT / "tests" / "fixtures" / "corpus_labels.json"
CORPUS_LABELS: dict[str, tuple[set[str], set[str] | None]] = {
    name: (set(lab["sectors"]), set(lab["profiles"]) if lab["profiles"] is not None else None)
    for name, lab in json.loads(LABELS_JSON.read_text(encoding="utf-8"))["cvs"].items()
}

# All-caps section header line (accents allowed), e.g. "PROJETS", "COMPÉTENCES TECHNIQUES".
_HEADER_LINE_RE = re.compile(r"^[A-ZÀ-ÖØ-Þ&' ]{4,60}$")


# ---------------------------------------------------------------------------
# RAM probe — run in a fresh subprocess so each model is measured in isolation
# ---------------------------------------------------------------------------


def _rss_mb() -> float:
    with open("/proc/self/status", encoding="ascii") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return float("nan")


def ram_probe(model_id: str) -> None:
    """Print JSON: RSS before/after loading *model_id* and after one encode."""
    import torch  # noqa: F401
    from sentence_transformers import SentenceTransformer

    base = _rss_mb()
    model = SentenceTransformer(model_id, device="cpu")
    loaded = _rss_mb()
    model.encode(["warm-up " * 200] * 4)
    after = _rss_mb()
    params = sum(p.numel() for p in model.parameters())
    print(json.dumps({
        "model_id": model_id, "rss_base_mb": round(base, 1),
        "load_delta_mb": round(loaded - base, 1),
        "load_plus_encode_delta_mb": round(after - base, 1),
        "params_m": round(params / 1e6, 1), "fp32_weights_mb": round(params * 4 / 2**20, 1),
    }))


def measure_ram(model_id: str) -> dict:
    out = subprocess.run(
        [sys.executable, __file__, "--ram-probe", model_id],
        capture_output=True, text=True, check=True,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------------------
# Embedding configurations
# ---------------------------------------------------------------------------


@dataclass
class Encoded:
    emb: "object"  # np.ndarray (aggregated, L2-normalised for chunked configs)
    chunks: "object | None"  # np.ndarray (n_chunks, dim) or None
    tokens_total: int
    tokens_encoded: int


def _truncate_to_tokens(model, text: str) -> str:
    """Pre-lot-3 production path (SemanticScorer before chunked encoding): keep
    the first max_seq_length tokens. Kept here so config A stays measurable."""
    tokenizer = model.tokenizer
    token_ids = tokenizer.encode(
        text, add_special_tokens=False, truncation=True, max_length=model.max_seq_length
    )
    return tokenizer.decode(token_ids)


class PrefixedEncoder:
    """Duck-typed SentenceTransformer that prepends an E5 prefix (for SectorDetector)."""

    def __init__(self, model, prefix: str) -> None:
        self._model = model
        self._prefix = prefix

    def encode(self, sentences, **kwargs):
        if isinstance(sentences, str):
            sentences = [sentences]
        return self._model.encode([self._prefix + s for s in sentences], **kwargs)


class EmbeddingConfig:
    def __init__(self, name: str, model, chunked: bool,
                 cv_prefix: str = "", jd_prefix: str = "", window: int | None = None) -> None:
        self.name = name
        self.model = model
        self.chunked = chunked
        self.cv_prefix = cv_prefix
        self.jd_prefix = jd_prefix
        self.tokenizer = model.tokenizer
        self.max_seq = model.max_seq_length
        # Window in content tokens: room for [CLS]/[SEP] + the prefix tokens.
        prefix_len = len(self.tokenizer.encode(cv_prefix or jd_prefix, add_special_tokens=False))
        self.window = window or min(self.max_seq - 2 - prefix_len, 254)
        self.stride = max(1, self.window // 2)

    @property
    def model_id(self) -> str:
        return E5_ID if self.cv_prefix else MINILM_ID

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def encode(self, text: str, role: str) -> Encoded:
        import numpy as np

        total = self.count_tokens(text)
        if not self.chunked:
            # Production path: SemanticScorer.encode_cv / score_many.
            truncated = _truncate_to_tokens(self.model, text)
            emb = self.model.encode([truncated], convert_to_numpy=True)[0]
            ids = self.tokenizer.encode(truncated, add_special_tokens=True,
                                        truncation=True, max_length=self.max_seq)
            return Encoded(emb, None, total, len(ids) - 2)

        prefix = self.cv_prefix if role == "cv" else self.jd_prefix
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        starts = list(range(0, max(1, len(ids) - self.window + self.stride), self.stride))
        pieces = [self.tokenizer.decode(ids[s:s + self.window]) for s in starts]
        chunks = self.model.encode([prefix + p for p in pieces], convert_to_numpy=True,
                                   normalize_embeddings=True, batch_size=16)
        mean = chunks.mean(axis=0)
        mean = mean / (np.linalg.norm(mean) or 1.0)
        return Encoded(mean, chunks, total, total)

    def timed_encode(self, text: str, role: str, repeats: int) -> tuple[Encoded, float]:
        enc = self.encode(text, role)  # warm-up
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            self.encode(text, role)
            times.append((time.perf_counter() - t0) * 1000)
        return enc, statistics.median(times)


def semantic_scores(cv: Encoded, jd: Encoded) -> tuple[float, float | None]:
    """(cosine of aggregated embeddings clipped to [0, 1] as in production, max chunk-pair sim)."""
    from src.services.semantic_scorer import _cosine

    sem = _cosine(cv.emb, jd.emb)
    if cv.chunks is None or jd.chunks is None:
        return sem, None
    return sem, float(max(0.0, (cv.chunks @ jd.chunks.T).max()))


# ---------------------------------------------------------------------------
# CV loading and variants
# ---------------------------------------------------------------------------


def make_variant_without_projects(cv):
    """V1: drop the PROJETS block (header line → next all-caps header) from raw_text."""
    lines = cv.raw_text.split("\n")
    start = next(i for i, ln in enumerate(lines) if ln.strip().upper() == "PROJETS")
    end = next((j for j in range(start + 1, len(lines))
                if _HEADER_LINE_RE.match(lines[j].strip())), len(lines))
    new_text = "\n".join(lines[:start] + lines[end:])
    prefix_len = len("\n".join(lines[:start]))
    assert new_text[:prefix_len] == cv.raw_text[:prefix_len], "V1 must only change the end"
    removed_chars = len(cv.raw_text) - len(new_text)
    return cv.model_copy(update={"raw_text": new_text, "projects": []}), removed_chars


def make_variant_title(cv, new_title: str):
    """V2: replace the header title line (raw_text + header.title)."""
    lines = cv.raw_text.split("\n")
    idx = next(i for i, ln in enumerate(lines) if cv.header.title and cv.header.title in ln)
    lines[idx] = new_title
    header = cv.header.model_copy(update={"title": new_title})
    return cv.model_copy(update={"raw_text": "\n".join(lines), "header": header})


def section_token_offsets(text: str, cfg: EmbeddingConfig) -> list[tuple[str, int]]:
    """Token offset at which each all-caps section header starts."""
    out, pos = [], 0
    for ln in text.split("\n"):
        if _HEADER_LINE_RE.match(ln.strip()):
            out.append((ln.strip(), cfg.count_tokens(text[:pos])))
        pos += len(ln) + 1
    return out


# ---------------------------------------------------------------------------
# H3 — keyword diagnostics (diagnostic only, not a production proposal)
# ---------------------------------------------------------------------------


def keyword_diagnostics(jd_text: str, cv_texts: dict[str, str]) -> tuple[list[dict], dict]:
    from spacy.lang.fr.stop_words import STOP_WORDS as FR_STOP

    from src.services.semantic_scorer import _STOP_WORDS, _extract_jd_keywords

    kws = _extract_jd_keywords(jd_text)
    jd_lower = jd_text.lower()
    rows = []
    for rank, kw in enumerate(kws, 1):
        row = {
            "rank": rank, "keyword": kw,
            "count_in_offer_substring": jd_lower.count(kw),
            "count_in_offer_word": len(re.findall(rf"(?<!\w){re.escape(kw)}(?!\w)", jd_lower)),
            "fr_stopword": kw in FR_STOP,
        }
        for name, text in cv_texts.items():
            low = text.lower()
            sub = kw in low
            word = re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", low) is not None
            row[f"{name}_match"] = "word" if word else ("substring_only" if sub else "")
        rows.append(row)

    words = re.findall(r"[^\W\d_]+", jd_text)
    accented = [w for w in words if not w.isascii()]
    accented_lower = {w.lower() for w in accented}
    extracted_any = {w.lower() for w in re.findall(r"\b[a-zA-Z][a-zA-Z0-9+#.]+\b", jd_text)}

    # Diagnostic variant: unicode-aware tokens, FR+EN stop words, whole-word matching.
    diag_words = [w.lower() for w in re.findall(r"(?<!\w)[^\W\d_][\w+#]*", jd_text)]
    stop = FR_STOP | _STOP_WORDS
    from collections import Counter
    diag_kws = [w for w, _ in Counter(
        w for w in diag_words if w not in stop and len(w) > 2).most_common(40)]

    summary = {
        "n_keywords": len(kws),
        "n_fr_stopwords": sum(r["fr_stopword"] for r in rows),
        "offer_words": len(words),
        "offer_accented_words": len(accented),
        "offer_accented_words_extracted": len(accented_lower & extracted_any),
        "top_dropped_accented": [w for w, _ in Counter(w.lower() for w in accented).most_common(12)],
        "diag_keywords": diag_kws,
    }
    for name in cv_texts:
        summary[f"{name}_substring_only"] = sum(r[f"{name}_match"] == "substring_only" for r in rows)
    return rows, summary


def keyword_score_diag(cv_text: str, diag_kws: list[str]) -> float:
    low = cv_text.lower()
    hits = sum(1 for kw in diag_kws if re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", low))
    return hits / len(diag_kws) if diag_kws else 0.5


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def detection_accuracy(rows: list[dict], cfg: str, threshold: float) -> tuple[float, float]:
    """(sector accuracy, profile accuracy) at *threshold*; non_detecte counts as wrong."""
    sec_ok = prof_ok = prof_n = 0
    for r in rows:
        if r["config"] != cfg:
            continue
        sectors, profiles = CORPUS_LABELS[r["cv"]]
        detected = r["best_score"] >= threshold
        sec_ok += detected and r["best_sector"] in sectors
        if profiles is not None:
            prof_n += 1
            prof_ok += detected and r["best_profile"] in profiles
    n = len(CORPUS_LABELS)
    return sec_ok / n, (prof_ok / prof_n if prof_n else float("nan"))


def main() -> None:  # noqa: C901 — linear measurement script
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--private-dir", type=Path, default=PRIVATE_DIR)
    ap.add_argument("--out-dir", type=Path, default=PRIVATE_DIR / "results")
    ap.add_argument("--repeats", type=int, default=5, help="timing repeats (median)")
    ap.add_argument("--mlflow-uri", default=None, help="default: file:<out-dir>/mlruns")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--ram-probe", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--src-root", type=Path, default=ROOT,
                    help="checkout whose src/ is measured (default: this one)")
    ap.add_argument("--fr-set", metavar="LABEL", default=None,
                    help="lot 3: score the French set (calibration + pool) → <out-dir>/LABEL/")
    ap.add_argument("--kw-explore", action="store_true",
                    help="lot 3: compare keyword extractors on the French set")
    ap.add_argument("--cost", metavar="LABEL", default=None,
                    help="lot 3: time score_many on --n-offers pool offers")
    ap.add_argument("--n-offers", type=int, default=50)
    ap.add_argument("--threads", default="2,6", help="torch threads for --cost")
    ap.add_argument("--compare", nargs="+", metavar="LABEL", default=None,
                    help="lot 3: compare --fr-set summaries")
    args = ap.parse_args()

    if args.ram_probe:
        ram_probe(args.ram_probe)
        return

    from tests.fixtures.ensure_corpus import ensure_sample_cvs

    ensure_sample_cvs(CORPUS_DIR)  # PDFs are git-ignored: rebuild what is missing

    if args.fr_set or args.kw_explore or args.cost or args.compare:
        import fr_set

        if args.compare:
            fr_set.compare(args.out_dir, args.compare)
        if args.kw_explore:
            fr_set.run_kw_explore(args.private_dir, args.out_dir)
        if args.fr_set:
            fr_set.run_fr_set(args.fr_set, args.private_dir, args.out_dir,
                              production_refs()["min_score_threshold"])
        if args.cost:
            fr_set.run_cost(args.private_dir, args.out_dir, args.cost, args.repeats,
                            args.n_offers, [int(t) for t in args.threads.split(",")])
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)

    from src.core.lexicons import init_lexicons

    init_lexicons()
    # No Vision LLM call (billing): pdfplumber/OCR only.
    patch("src.core.config.settings.anthropic_api_key", "").start()

    import torch
    from sentence_transformers import SentenceTransformer

    from src.core.model_registry import get_minilm
    from src.core.sector_registry import ALL_PROFILES
    from src.services.cv_transformer import CVTransformer
    from src.services.nlp_pipeline import NLPPipeline
    from src.services.sector_detector import SectorDetector
    from src.services.semantic_scorer import (
        SemanticScorer, _build_result, _extract_jd_keywords,
    )

    transformer, nlp = CVTransformer(), NLPPipeline()
    offer = (args.private_dir / "offre_aiko.txt").read_text(encoding="utf-8")

    def load(path: Path):
        return transformer.transform(str(path), allow_vision=False)

    v6 = load(args.private_dir / "cv_v6.pdf")
    v1_raw, v1_removed = make_variant_without_projects(v6)
    raw_cvs = {
        "V0": v6,
        "V1": v1_raw,
        "V2": make_variant_title(v6, V2_TITLE),
        "V3": load(CORPUS_DIR / V3_CORPUS_CV),
        "ORIG": load(args.private_dir / "cv_original.pdf"),
    }
    parsed = {k: nlp.parse_normalized(cv) for k, cv in raw_cvs.items()}
    corpus = {p.name: nlp.parse_normalized(load(p)) for p in sorted(CORPUS_DIR.glob("*.pdf"))}

    minilm = get_minilm()
    e5 = SentenceTransformer(E5_ID, device="cpu")
    configs = [
        EmbeddingConfig("A", minilm, chunked=False),
        EmbeddingConfig("B", minilm, chunked=True),
        EmbeddingConfig("C", e5, chunked=True, cv_prefix="query: ", jd_prefix="passage: "),
    ]
    detectors = {"minilm": SectorDetector(), "e5": SectorDetector(model=PrefixedEncoder(e5, "query: "))}
    det_key = {"A": "minilm", "B": "minilm", "C": "e5"}
    detections = {
        dk: {k: det.detect(cv) for k, cv in {**parsed, **corpus}.items()}
        for dk, det in detectors.items()
    }

    # Sanity: config A reproduces SemanticScorer exactly.
    prod = SemanticScorer().score(parsed["V0"], offer)

    # --- H3 keywords ------------------------------------------------------
    kw_rows, kw_summary = keyword_diagnostics(offer, {k: parsed[k].raw_text for k in ("V0", "V3")})
    diag_kws = kw_summary["diag_keywords"]

    # --- Variants × configs ----------------------------------------------
    rows: list[dict] = []
    jd_info: dict[str, Encoded] = {}
    for cfg in configs:
        jd_enc = cfg.encode(offer, "jd")
        jd_info[cfg.name] = jd_enc
        for vname, cv in parsed.items():
            enc, ms = cfg.timed_encode(cv.raw_text, "cv", args.repeats)
            sem, max_chunk = semantic_scores(enc, jd_enc)
            res = _build_result(cv, offer, sem)
            det = detections[det_key[cfg.name]][vname]
            rows.append({
                "config": cfg.name, "variant": vname, "model": cfg.model_id,
                "semantic": res.breakdown.semantic_similarity,
                "semantic_max_chunk": round(max_chunk * 100, 1) if max_chunk is not None else "",
                "keyword": res.breakdown.keyword_match,
                "keyword_diag_non_prod": round(keyword_score_diag(cv.raw_text, diag_kws) * 100, 1),
                "structure": res.breakdown.structure_completeness,
                "overall": res.overall_score,
                "detected_profile": det.profile_id, "detection_confidence": det.confidence,
                "cv_tokens_encoded": enc.tokens_encoded, "cv_tokens_total": enc.tokens_total,
                "cv_chars": len(cv.raw_text),
                "jd_tokens_encoded": jd_enc.tokens_encoded, "jd_tokens_total": jd_enc.tokens_total,
                "encode_ms_median": round(ms, 1),
            })
    a_v0 = next(r for r in rows if r["config"] == "A" and r["variant"] == "V0")
    import src.services.semantic_scorer as prod_module

    if hasattr(prod_module, "_chunk_texts"):
        # Lot 3+: production encodes offers by chunks, A stays the former
        # truncation path (run with --src-root <pre-lot-3 checkout> to check A).
        print(f"Production (lot 3, offres par morceaux) : sémantique V0 = "
              f"{prod.breakdown.semantic_similarity} · config A (troncature) = {a_v0['semantic']}")
    else:
        assert abs(a_v0["semantic"] - prod.breakdown.semantic_similarity) < 0.05, "A ≠ production"

    # --- Corpus: detection (A vs C) + null distribution of scores -----------
    corpus_rows: list[dict] = []
    for name, cv in corpus.items():
        for cfg_name, dk in (("A", "minilm"), ("C", "e5")):
            det = detections[dk][name]
            # best (profile, score) even when below threshold
            best_pid, best_score = (
                (det.profile_id, det.confidence) if det.profile_id != "non_detecte"
                else det.alternatives[0])
            title_scores = detectors[dk]._compute_title_scores(cv)
            ts = sorted(title_scores.values())
            corpus_rows.append({
                "cv": name, "config": cfg_name, "best_profile": best_pid,
                "best_sector": ALL_PROFILES[best_pid].sector, "best_score": best_score,
                "detected": det.profile_id != "non_detecte",
                "expected_sectors": " | ".join(sorted(CORPUS_LABELS[name][0])),
                "sector_ok": best_score >= SECTOR_THRESHOLD
                and ALL_PROFILES[best_pid].sector in CORPUS_LABELS[name][0],
                "title_sim_max": round(ts[-1], 3) if ts else "",
                "title_sim_median": round(statistics.median(ts), 3) if ts else "",
            })
    score_rows: list[dict] = []
    for cfg in configs:
        for name, cv in corpus.items():
            enc = cfg.encode(cv.raw_text, "cv")
            sem, _ = semantic_scores(enc, jd_info[cfg.name])
            res = _build_result(cv, offer, sem)
            score_rows.append({"config": cfg.name, "cv": name,
                               "semantic": res.breakdown.semantic_similarity,
                               "overall": res.overall_score,
                               "cv_tokens_total": enc.tokens_total})

    sweep = []
    for t in [round(0.20 + 0.025 * i, 3) for i in range(21)]:
        for cfg_name in ("A", "C"):
            sec, prof = detection_accuracy(corpus_rows, cfg_name, t)
            sweep.append({"config": cfg_name, "threshold": t,
                          "sector_acc": round(sec, 3), "profile_acc": round(prof, 3)})

    # --- RAM ---------------------------------------------------------------
    ram = {mid: measure_ram(mid) for mid in (MINILM_ID, E5_ID)}

    # --- Outputs -----------------------------------------------------------
    write_csv(args.out_dir / "scoring_variants.csv", rows)
    write_csv(args.out_dir / "jd_keywords.csv", kw_rows)
    write_csv(args.out_dir / "corpus_detection.csv", corpus_rows)
    write_csv(args.out_dir / "corpus_offer_scores.csv", score_rows)
    write_csv(args.out_dir / "threshold_sweep.csv", sweep)
    write_csv(args.out_dir / "models_ram.csv", list(ram.values()))
    v0_text = parsed["V0"].raw_text
    summary = {
        "torch_threads": torch.get_num_threads(),
        "devices": {c.name: str(c.model.device) for c in configs},
        "v1_removed_chars": v1_removed,
        "windows": {c.name: (c.window, c.stride) for c in configs if c.chunked},
        "section_token_offsets_v0": {
            c.name: section_token_offsets(v0_text, c) for c in configs if c.name in ("A", "C")},
        "jd_keywords_prod": _extract_jd_keywords(offer),
        "keywords": kw_summary,
        "fertility_tokens_per_word": {
            c.name: {"cv_v0": round(c.count_tokens(v0_text) / len(v0_text.split()), 2),
                     "offer": round(c.count_tokens(offer) / len(offer.split()), 2)}
            for c in configs if c.name in ("A", "C")},
        "detection_accuracy_at_0.30": {
            c: dict(zip(("sector", "profile"), detection_accuracy(corpus_rows, c, SECTOR_THRESHOLD)))
            for c in ("A", "C")},
        "detection_rate_at_0.30": {
            c: sum(r["detected"] for r in corpus_rows if r["config"] == c) / len(corpus)
            for c in ("A", "C")},
        "ram": ram,
    }
    refs = production_refs()
    summary["production_refs"] = refs
    for cfg in configs:
        sems = [r["semantic"] for r in score_rows if r["config"] == cfg.name]
        ovs = [r["overall"] for r in score_rows if r["config"] == cfg.name]
        v = {r["variant"]: r for r in rows if r["config"] == cfg.name}
        summary[f"corpus_vs_offer_{cfg.name}"] = {
            "semantic_mean": round(statistics.mean(sems), 1),
            "semantic_sd": round(statistics.pstdev(sems), 1),
            "semantic_max": max(sems), "overall_mean": round(statistics.mean(ovs), 1),
            "overall_max": max(ovs),
            "share_overall_ge_threshold": sum(o >= refs["min_score_threshold"] for o in ovs)
            / len(ovs),
            "v0_semantic_z": round((v["V0"]["semantic"] - statistics.mean(sems))
                                   / (statistics.pstdev(sems) or 1), 2),
            "margin_v0_v3_semantic": round(v["V0"]["semantic"] - v["V3"]["semantic"], 1),
            "delta_v1_v0_semantic": round(v["V1"]["semantic"] - v["V0"]["semantic"], 2),
            "delta_v2_v0_semantic": round(v["V2"]["semantic"] - v["V0"]["semantic"], 2),
        }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.no_mlflow:
        log_mlflow(args, configs, rows, summary)

    print_report(rows, summary, sweep)
    print(f"\nRésultats : {args.out_dir}")


def log_mlflow(args, configs, rows, summary) -> None:
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    import mlflow

    mlflow.set_tracking_uri(args.mlflow_uri or f"file:{args.out_dir / 'mlruns'}")
    mlflow.set_experiment(EXPERIMENT_NAME)
    ram_by_model = {m: r["load_plus_encode_delta_mb"] for m, r in summary["ram"].items()}
    for cfg in configs:
        with mlflow.start_run(run_name=f"config_{cfg.name}"):
            mlflow.log_params({
                "config": cfg.name, "model_id": cfg.model_id, "chunked": cfg.chunked,
                "window": cfg.window if cfg.chunked else cfg.max_seq,
                "stride": cfg.stride if cfg.chunked else 0,
                "cv_prefix": repr(cfg.cv_prefix), "jd_prefix": repr(cfg.jd_prefix),
                "torch_threads": summary["torch_threads"], "repeats": args.repeats,
                "device": summary["devices"][cfg.name],
                **summary["production_refs"],
            })
            metrics = {"ram_mb": ram_by_model[cfg.model_id]}
            for r in (r for r in rows if r["config"] == cfg.name):
                for k in ("semantic", "keyword", "structure", "overall", "detection_confidence",
                          "cv_tokens_encoded", "cv_tokens_total", "encode_ms_median"):
                    metrics[f"{k}_{r['variant']}"] = float(r[k])
            for k, val in summary[f"corpus_vs_offer_{cfg.name}"].items():
                metrics[f"corpus_{k}"] = float(val)
            det_cfg = "C" if cfg.name == "C" else "A"
            for k, val in summary["detection_accuracy_at_0.30"][det_cfg].items():
                metrics[f"detection_{k}_acc"] = float(val)
            mlflow.log_metrics(metrics)
    with mlflow.start_run(run_name="artifacts"):
        for p in sorted(args.out_dir.glob("*.csv")) + [args.out_dir / "summary.json"]:
            mlflow.log_artifact(str(p))


def print_report(rows, summary, sweep) -> None:
    hdr = ("config", "variant", "semantic", "semantic_max_chunk", "keyword",
           "keyword_diag_non_prod", "structure", "overall", "detected_profile",
           "detection_confidence", "cv_tokens_encoded", "cv_tokens_total", "encode_ms_median")
    print("\n" + " | ".join(hdr))
    for r in rows:
        print(" | ".join(str(r[h]) for h in hdr))
    print("\nOffre — tokens encodés / total :",
          {c: f"{r['jd_tokens_encoded']}/{r['jd_tokens_total']}"
           for c, r in {r["config"]: r for r in rows}.items()})
    print("\n40 mots-clés _extract_jd_keywords :", ", ".join(summary["jd_keywords_prod"]))
    print("\nSweep seuil secteur (accuracy secteur) :")
    for cfg in ("A", "C"):
        print(f"  {cfg}:", " ".join(f"{s['threshold']}→{s['sector_acc']}"
                                   for s in sweep if s["config"] == cfg))
    print(json.dumps({k: v for k, v in summary.items() if k != "jd_keywords_prod"},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
