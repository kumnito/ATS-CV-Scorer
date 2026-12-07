"""Regenerates the missing PDFs of tests/fixtures/sample_cvs/ (git-ignored).

The corpus is listed in tests/fixtures/corpus_labels.json. Missing files are
rebuilt from their generator, cheapest first:
  synth_fr_*      generate_fr_cvs.py (offline, deterministic)
  synth_* (5)     download_test_cvs.generate_synthetic_pdfs() (offline)
  hf_* (10)       download_test_cvs.download_huggingface_samples() (network:
                  HuggingFace dataset "ahmedheakl/resume-atlas")

Called by the benchmark scripts at start-up and by `make fixtures`, so a fresh
clone works without manual steps. The pytest suite does not need this corpus.

Usage :
    python tests/fixtures/ensure_corpus.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

FIXTURES = Path(__file__).resolve().parent
ROOT = FIXTURES.parent.parent
SAMPLE_DIR = FIXTURES / "sample_cvs"
LABELS_JSON = FIXTURES / "corpus_labels.json"


def expected_cvs(labels_path: Path = LABELS_JSON) -> list[str]:
    return sorted(json.loads(labels_path.read_text(encoding="utf-8"))["cvs"])


def missing_cvs(sample_dir: Path = SAMPLE_DIR) -> list[str]:
    return [n for n in expected_cvs() if not (sample_dir / n).exists()]


def ensure_sample_cvs(sample_dir: Path = SAMPLE_DIR, allow_network: bool = True) -> list[str]:
    """Generate missing corpus PDFs; return the names still missing afterwards."""
    missing = missing_cvs(sample_dir)
    if not missing:
        return []
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    sample_dir.mkdir(parents=True, exist_ok=True)
    print(f"Corpus incomplet ({len(missing)} PDF manquants) : régénération…")

    if any(n.startswith("synth_fr_") for n in missing):
        from tests.fixtures import generate_fr_cvs

        for cv in generate_fr_cvs.CVS:
            if cv.filename in missing:
                generate_fr_cvs.render(cv, sample_dir)

    others = [n for n in missing if not n.startswith("synth_fr_")]
    if others:
        from tests.fixtures import download_test_cvs

        download_test_cvs.OUTPUT_DIR = sample_dir
        if any(n.startswith("synth_") for n in others):
            download_test_cvs.generate_synthetic_pdfs()
        if allow_network and any(n.startswith("hf_") for n in others):
            try:
                download_test_cvs.download_huggingface_samples()
            except Exception as exc:  # network / dataset unavailable
                print(f"⚠️  Téléchargement HuggingFace impossible : {exc}")

    still = missing_cvs(sample_dir)
    if still:
        print(f"⚠️  Toujours manquants : {', '.join(still)}")
    return still


if __name__ == "__main__":
    sys.exit(1 if ensure_sample_cvs() else 0)
