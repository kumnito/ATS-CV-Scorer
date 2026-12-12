.PHONY: install install-dev run dev test lint format clean update-lexicons update-communes fonts fonts-check diagram install-ocr benchmark benchmark-sectoriel fixtures

VENV := .venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

$(VENV)/bin/activate:
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip

install: $(VENV)/bin/activate
	$(PIP) install -r requirements.txt

install-dev: install
	$(PIP) install -r requirements-dev.txt

run: install
	$(PYTHON) app.py

dev: install
	$(VENV)/bin/uvicorn src.api.server:app --reload --port 8000

test: install-dev
	$(VENV)/bin/pytest tests/ -v

lint: install-dev
	$(VENV)/bin/ruff check src/ tests/

format: install-dev
	$(VENV)/bin/ruff format src/ tests/

update-lexicons: install
	$(PYTHON) -m src.services.lexicon_builder --force

update-communes: install
	$(PYTHON) scripts/update_communes.py

# Polices en base64 dans assets/fonts/fonts.css (sources : assets/fonts/README.md)
fonts: install
	$(PYTHON) scripts/embed_fonts.py

fonts-check: install
	$(PYTHON) scripts/embed_fonts.py --check

# Schéma du README : docs/architecture.mmd -> docs/images/architecture.svg (Node.js, Chromium de Playwright)
diagram: install-dev
	$(PYTHON) scripts/build_diagram.py

install-ocr: install
	sudo apt-get install -y tesseract-ocr tesseract-ocr-fra poppler-utils
	$(PIP) install pytesseract pdf2image Pillow

# Rebuild the git-ignored benchmark corpus (tests/fixtures/sample_cvs/) if incomplete
fixtures: install-dev
	$(PYTHON) tests/fixtures/ensure_corpus.py

benchmark: fixtures
	$(PYTHON) tests/benchmark_ats.py
	$(PYTHON) tests/benchmark_sectoriel.py

benchmark-sectoriel: fixtures
	$(PYTHON) tests/benchmark_sectoriel.py

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .mypy_cache .ruff_cache
