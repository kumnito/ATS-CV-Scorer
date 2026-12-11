"""Thème « Grille néon » (src/ui/neon_theme.py) : une seule apparence,
polices auto-hébergées, contrastes, animations arrêtées en mouvement réduit."""

import re

import pytest

from src.ui import neon_theme
from src.ui.neon_theme import (
    CONTRAST_PAIRS,
    FONT_DIR,
    FONT_FILES,
    build_css,
    build_theme,
    header_html,
    score_ring_html,
    step_label,
)


def _css() -> str:
    """Theme CSS without its comments."""
    return re.sub(r"/\*.*?\*/", "", build_css(), flags=re.S)


def _rgba(color: str) -> tuple[float, float, float, float]:
    color = color.strip()
    if color.startswith("#"):
        return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5)) + (1.0,)
    r, g, b, a = (float(v) for v in re.findall(r"[\d.]+", color))
    return r, g, b, a


def _composite(layers: list[str]) -> tuple[float, float, float]:
    r, g, b, _ = _rgba(layers[0])
    for layer in layers[1:]:
        lr, lg, lb, a = _rgba(layer)
        r, g, b = (lr * a + r * (1 - a), lg * a + g * (1 - a), lb * a + b * (1 - a))
    return r, g, b


def _luminance(rgb) -> float:
    def channel(c):
        c /= 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(fg: str, layers: list[str]) -> float:
    bg = _composite(layers)
    fg_rgb = _composite(layers + [fg])
    hi, lo = sorted((_luminance(fg_rgb), _luminance(bg)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.parametrize(("label", "fg", "layers"), CONTRAST_PAIRS, ids=[p[0] for p in CONTRAST_PAIRS])
def test_every_text_background_pair_reaches_4_5(label, fg, layers):
    assert _contrast(fg, layers) >= 4.5, label


def test_contrast_helper_matches_known_values():
    assert _contrast("#000000", ["#FFFFFF"]) == pytest.approx(21.0)
    assert _contrast("#777777", ["#FFFFFF"]) == pytest.approx(4.48, abs=0.01)


def test_light_and_dark_modes_share_every_value():
    theme = build_theme()
    dark_vars = [k for k in vars(theme) if k.endswith("_dark") and not k.startswith("_")]
    assert len(dark_vars) > 80
    different = [k for k in dark_vars if getattr(theme, k) != getattr(theme, k[: -len("_dark")])]
    assert different == []


def test_theme_loads_no_web_font():
    theme = build_theme()
    assert theme._stylesheets == []
    css = theme._get_theme_css()
    assert "googleapis" not in css and "@import" not in css


def test_css_has_no_dark_rule_and_no_third_party_url():
    css = _css()
    assert ".dark" not in css
    urls = re.findall(r"url\(['\"]?([^'\")]+)", css)
    assert urls and all(u.startswith(("/neon-assets/", "data:")) for u in urls), urls
    assert "googleapis" not in css and "gstatic" not in css


def test_every_font_face_points_to_a_file_with_its_licence():
    css = neon_theme.font_face_css()
    for family, weight, name, _ranges in FONT_FILES:
        assert (FONT_DIR / name).is_file(), name
        assert f"/neon-assets/fonts/{name}" in css
    assert {f[0] for f in FONT_FILES} == {"Orbitron", "Inter"}
    assert {(f[0], f[1]) for f in FONT_FILES} >= {("Orbitron", 700), ("Orbitron", 900), ("Inter", 400), ("Inter", 600)}
    for licence in ("OFL-Orbitron.txt", "OFL-Inter.txt"):
        assert "SIL Open Font License" in (FONT_DIR / licence).read_text(encoding="utf-8")


def test_reduced_motion_stops_every_animation():
    css = _css()
    block = css[css.index("@media (prefers-reduced-motion: reduce)"):]
    assert "animation: none !important" in block
    # The pipeline connectors are drawn by an animation: shown at once instead.
    assert "stroke-dashoffset: 0 !important" in block
    # Gradio only keeps the prefixed copy of a rule inside @media: no
    # .gradio-container, body or html selector there.
    for media in re.findall(r"^@media[^{]+\{(.*?)\n\}", css, re.S | re.M):
        assert ".gradio-container" not in media and "body" not in media


def test_animations_use_transform_or_opacity_only():
    css = _css()
    for name, body in re.findall(r"@keyframes ([\w-]+) \{(.*?)\}\s*\}", css + "}", re.S):
        props = set(re.findall(r"([a-z-]+)\s*:", body))
        assert props <= {"transform", "opacity"}, (name, props)


def test_header_has_the_only_h1_and_decorations_are_hidden_from_screen_readers():
    html = header_html()
    assert html.count("<h1>") == 1
    assert 'class="neon-floor" aria-hidden="true"' in html
    assert 'class="neon-horizon" aria-hidden="true"' in html


def test_step_label_is_numbered():
    assert step_label(1, "Déposer") == '<div class="step-label">01 · Déposer</div>'


def test_score_ring_draws_the_share_of_the_circle():
    html = score_ring_html(90, "Score pour ce métier", "Machine Learning Engineer · Solide")
    assert 'stroke-dasharray="260 289"' in html
    assert 'aria-label="Score 90 sur 100"' in html and ">90</text>" in html
    assert 'class="score-card"' in html
    assert 'class="score-card alert"' in score_ring_html(30, "Score", "À renforcer", alert=True)
    assert 'stroke-dasharray="289 289"' in score_ring_html(140, "Score", "")
