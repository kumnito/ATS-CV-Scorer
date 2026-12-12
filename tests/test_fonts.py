"""Polices intégrées en base64 (src/ui/fonts.py, assets/fonts/fonts.css) et dépôt sans binaire.

Le compte Hugging Face gratuit refuse tout objet LFS (quota de stockage
dépassé, 2026-12-11) : les polices partent en texte, dans un CSS généré par
scripts/embed_fonts.py, et le dépôt ne suit aucun fichier binaire, hors des
PDF de test déclarés dans .gitignore.
"""

import base64
import hashlib
import re
import subprocess
from pathlib import Path

from src.ui.fonts import FONT_DIR, FONT_FILES, FONTS_CSS_PATH, LATIN_RANGE, font_face_css

ROOT = Path(__file__).resolve().parents[1]

_FACE_RE = re.compile(r"@font-face \{(.*?)\}", re.S)

# Images of the README (screenshot, architecture diagram), tracked on GitHub only: the Space refuses binary
# files (and LFS, storage quota), so deployments (hf-deploy) never include them,
# and the README links them by their raw.githubusercontent.com URL.
README_IMAGES = ("docs/images/accueil_grille_neon.png", "docs/images/architecture.svg")


def _faces() -> list[dict[str, str]]:
    faces = []
    for body in _FACE_RE.findall(FONTS_CSS_PATH.read_text(encoding="utf-8")):
        faces.append(dict(
            (k.strip(), v.strip()) for k, v in
            (line.split(":", 1) for line in body.strip().rstrip(";").split(";\n"))
        ))
    return faces


def test_generated_css_holds_every_declared_font_unchanged():
    faces = _faces()
    assert len(faces) == len(FONT_FILES)
    for (family, weight, name, sha256), face in zip(FONT_FILES, faces, strict=True):
        assert face["font-family"] == f"'{family}'", name
        assert face["font-weight"] == str(weight), name
        assert face["font-style"] == "normal"
        assert face["font-display"] == "swap"
        assert face["unicode-range"] == LATIN_RANGE
        match = re.fullmatch(r"url\(data:font/woff2;base64,([A-Za-z0-9+/=]+)\) format\('woff2'\)", face["src"])
        assert match, name
        data = base64.b64decode(match.group(1))
        assert data[:4] == b"wOF2", name
        # The source file, byte for byte (no subsetting, no conversion).
        assert hashlib.sha256(data).hexdigest() == sha256, name


def test_weights_are_those_the_interface_loads():
    # Measured on the full journey (ui_screenshots.py, document.fonts).
    assert {(f, w) for f, w, _n, _s in FONT_FILES} == {
        ("Orbitron", 500), ("Orbitron", 700), ("Orbitron", 900),
        ("Inter", 400), ("Inter", 500), ("Inter", 600),
    }


def test_generator_matches_the_committed_css():
    # Same function as scripts/embed_fonts.py, fed with the embedded bytes:
    # the committed CSS is exactly what the generator writes.
    embedded = {
        name: base64.b64decode(re.search(r"base64,([^)]+)\)", face["src"]).group(1))
        for (_f, _w, name, _s), face in zip(FONT_FILES, _faces(), strict=True)
    }
    assert font_face_css(read=embedded.__getitem__) == FONTS_CSS_PATH.read_text(encoding="utf-8")


def test_readme_documents_origin_checksums_and_command_with_licences():
    readme = (FONT_DIR / "README.md").read_text(encoding="utf-8")
    for _family, _weight, name, sha256 in FONT_FILES:
        assert name in readme and sha256 in readme
    assert "@fontsource/inter" in readme and "@fontsource/orbitron" in readme and "5.3.1" in readme
    assert "scripts/embed_fonts.py" in readme
    for licence in ("OFL-Orbitron.txt", "OFL-Inter.txt"):
        assert "SIL Open Font License" in (FONT_DIR / licence).read_text(encoding="utf-8")


def _tracked_files() -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
    ).stdout
    return [ROOT / name.decode() for name in out.split(b"\0") if name]


def _is_binary(data: bytes) -> bool:
    if b"\0" in data:
        return True
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return False


def test_no_binary_file_and_no_lfs_pointer_is_tracked():
    # Only exceptions: the test PDFs whitelisted in .gitignore (accepted by the
    # Space), and the README screenshots (GitHub only, never pushed to the Space).
    allowed = {
        ROOT / line[1:].strip()
        for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.startswith("!tests/fixtures/") and line.strip().endswith(".pdf")
    } | {ROOT / name for name in README_IMAGES}
    offenders = []
    for path in _tracked_files():
        if not path.is_file():  # deleted in the working tree, not yet committed
            continue
        data = path.read_bytes()
        if data.startswith(b"version https://git-lfs") or (_is_binary(data) and path not in allowed):
            offenders.append(path.relative_to(ROOT).as_posix())
    assert offenders == []
    assert not (ROOT / ".gitattributes").exists() or "filter=lfs" not in (ROOT / ".gitattributes").read_text()


def test_readme_images_are_small_and_linked_by_absolute_url():
    # Absolute URL: the same README is shown by the Space, which does not hold docs/images/.
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for name in README_IMAGES:
        path = ROOT / name
        assert path.stat().st_size < 200_000, name
        assert f"https://raw.githubusercontent.com/kumnito/ATS-CV-Scorer/main/{name}" in readme
        if name.endswith(".png"):
            assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_architecture_diagram_is_pure_svg_text_and_replaces_mermaid():
    # Shown as <img> on GitHub and huggingface.co: labels must be SVG <text>
    # (no foreignObject), size fixed, no external resource; huggingface.co
    # shows a ```mermaid block as raw code, so the README links the image.
    svg = (ROOT / "docs" / "images" / "architecture.svg").read_text(encoding="utf-8")
    assert "<foreignObject" not in svg and "<text" in svg
    assert re.search(r'<svg[^>]* width="\d+" height="\d+"', svg)
    assert set(re.findall(r'https?://[^"\')\s]+', svg)) <= {
        "http://www.w3.org/2000/svg", "http://www.w3.org/1999/xlink"
    }
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "```mermaid" not in readme and "docs/architecture.mmd" in readme
    assert (ROOT / "docs" / "architecture.mmd").read_text(encoding="utf-8").lstrip().startswith("%%")
