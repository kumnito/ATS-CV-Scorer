"""Thème « Grille néon » : jetons, thème Gradio, CSS et fragments HTML décoratifs.

Maquette de référence : docs/design/reference_grille_neon.html (validée le
2026-12-10). Une seule apparence : chaque variable du thème reçoit la même
valeur en mode clair et en mode sombre (`_dark`), et le CSS n'a aucune règle
`.dark` ; le navigateur ou `?__theme=dark` ne change rien.

Polices : Orbitron (titres, étiquettes, chiffres clés) et Inter (texte
courant), licence OFL, fichiers woff2 dans assets/fonts/, servis par
l'application (`self_hosted.SelfHostedAssets`) : aucun appel à Google Fonts.

Animations (CSS seul, propriétés `transform` / `opacity`, rendues par le
compositeur) : sol quadrillé sous l'en-tête et ligne d'horizon, traînées de
lumière sur la zone de dépôt, anneau en pointillés autour du score, pulsation
orange de la carte en alerte. Toutes s'arrêtent avec `prefers-reduced-motion`.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

import gradio as gr

from src.ui.self_hosted import ASSETS_DIR, ASSETS_URL

# ── Jetons ───────────────────────────────────────────────────────────────────
BG = "#05070D"
TEXT = "#D8F6FF"
HEADING = "#F2FDFF"
TEXT_SECONDARY = "#8FB3C2"   # petits libellés, notes
TEXT_SUBTITLE = "#A8CBD8"    # sous-titre de l'en-tête
TEXT_MUTED = "#B9D8E3"       # texte des panneaux secondaires
CYAN = "#3DF2FF"
CYAN_HOVER = "#B8FBFF"
ORANGE = "#FF9F43"
ORANGE_TEXT = "#FFB877"
PANEL = "rgba(5,12,22,0.88)"
PANEL_SOLID = "#050B15"      # PANEL posé sur BG (inputs, listes déroulantes)
BORDER = "rgba(61,242,255,0.55)"       # blocs principaux
BORDER_SOFT = "rgba(61,242,255,0.25)"  # blocs secondaires
GLOW = "0 0 22px rgba(61,242,255,0.18), inset 0 0 22px rgba(61,242,255,0.08)"

# Couples texte / fond vérifiés (≥ 4,5:1, tests/test_neon_theme.py) : le fond
# est une pile de couches, de la page au dessus, composées comme le navigateur.
_PAGE = [BG]
_ON_PANEL = [BG, PANEL]
CONTRAST_PAIRS: list[tuple[str, str, list[str]]] = [
    ("texte courant", TEXT, _PAGE),
    ("titres, accroche", HEADING, _PAGE),
    ("sous-titre de l'en-tête", TEXT_SUBTITLE, _PAGE),
    ("bandeau, onglets inactifs, notes", TEXT_SECONDARY, _PAGE),
    ("onglet actif, étiquette d'étape", CYAN, _PAGE),
    ("étiquette « Analyse de CV »", ORANGE, _PAGE),
    ("titre de panneau", HEADING, _ON_PANEL),
    ("texte de panneau secondaire", TEXT_MUTED, _ON_PANEL),
    ("petit libellé de carte", TEXT_SECONDARY, _ON_PANEL),
    ("lien, accent", CYAN, _ON_PANEL),
    ("zone de dépôt : titre", HEADING, [BG, PANEL, "rgba(61,242,255,0.05)"]),
    ("zone de dépôt : aide", TEXT_SECONDARY, [BG, PANEL, "rgba(61,242,255,0.05)"]),
    ("carte en alerte : chiffre", ORANGE, [BG, "rgba(20,10,2,0.9)"]),
    ("carte en alerte : libellés", ORANGE_TEXT, [BG, "rgba(20,10,2,0.9)"]),
    ("bouton principal", BG, [CYAN]),
    ("bouton secondaire", CYAN, [BG, PANEL, "rgba(61,242,255,0.10)"]),
    ("badge « Correspondance forte »", CYAN, [BG, PANEL, "rgba(61,242,255,0.10)"]),
    ("badge « Correspondance partielle »", ORANGE_TEXT, [BG, PANEL, "rgba(255,159,67,0.10)"]),
    ("pastille « Suivant » de l'onglet des offres", CYAN, [BG, "rgba(61,242,255,0.12)"]),
    ("badge « Correspondance faible »", TEXT_SECONDARY, [BG, PANEL]),
    ("phrase du bloc « Étape suivante »", HEADING, _ON_PANEL),
    ("mention de l'envoi à Claude au-dessus des offres (12 px)", TEXT_SECONDARY, _PAGE),
    ("étiquette d'intitulé", HEADING, ["#07111C", "rgba(61,242,255,0.10)"]),
    ("champ de saisie, texte indicatif", TEXT_SECONDARY, ["#07111C"]),
    ("puce de compétence", TEXT, [BG, PANEL, "rgba(61,242,255,0.06)"]),
    ("schéma : sous-titre d'étape", TEXT_SECONDARY, [PANEL_SOLID]),
    ("score dans l'anneau", HEADING, _ON_PANEL),
]

# ── Polices auto-hébergées ───────────────────────────────────────────────────
FONT_DIR = ASSETS_DIR / "fonts"
# Inter : sous-ensembles latin et latin étendu (plages Unicode de Fontsource) ;
# le navigateur ne télécharge un fichier que si la page utilise sa plage.
_LATIN = (
    "U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,"
    "U+0329,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD"
)
_LATIN_EXT = (
    "U+0100-02BA,U+02BD-02C5,U+02C7-02CC,U+02CE-02D7,U+02DD-02FF,U+0304,U+0308,U+0329,"
    "U+1D00-1DBF,U+1E00-1E9F,U+1EF2-1EFF,U+2020,U+20A0-20AB,U+20AD-20C0,U+2113,"
    "U+2C60-2C7F,U+A720-A7FF"
)
FONT_FILES: list[tuple[str, int, str, str]] = [
    ("Orbitron", w, f"orbitron-latin-{w}-normal.woff2", _LATIN) for w in (500, 700, 900)
] + [
    ("Inter", w, f"inter-{subset}-{w}-normal.woff2", ranges)
    for w in (400, 500, 600)
    for subset, ranges in (("latin", _LATIN), ("latin-ext", _LATIN_EXT))
]


def font_face_css() -> str:
    return "\n".join(
        "@font-face {"
        f" font-family: '{family}'; font-style: normal; font-weight: {weight};"
        f" font-display: swap; src: url('{ASSETS_URL}/fonts/{name}') format('woff2');"
        f" unicode-range: {ranges}; }}"
        for family, weight, name, ranges in FONT_FILES
    )


# ── Thème Gradio (composants natifs) ─────────────────────────────────────────
_NEUTRAL = gr.themes.Color(
    name="neon_neutral",
    c50="#ECFEFF", c100=TEXT, c200=TEXT_MUTED, c300=TEXT_SUBTITLE, c400=TEXT_SECONDARY,
    c500="#5F8796", c600="#3B5C69", c700="#1C3440", c800="#0E1E28", c900="#081220", c950=BG,
)
_CYAN = gr.themes.Color(
    name="neon_cyan",
    c50="#E6FEFF", c100="#C2FCFF", c200="#8FF8FF", c300="#5CF5FF", c400=CYAN,
    c500=CYAN, c600="#12B3C2", c700="#0E8A96", c800="#0B6670", c900="#08454C", c950="#052A2E",
)
_CHECK_DARK = (
    "url(\"data:image/svg+xml,%3csvg viewBox='0 0 16 16' fill='%2305070D' "
    "xmlns='http://www.w3.org/2000/svg'%3e%3cpath d='M12.207 4.793a1 1 0 010 1.414l-5 5a1 1 0 "
    "01-1.414 0l-2-2a1 1 0 011.414-1.414L6.5 9.086l4.293-4.293a1 1 0 011.414 0z'/%3e%3c/svg%3e\")"
)

# Variables qui ont une valeur `_dark` dans gr.themes.Base : même valeur pour
# les deux modes (apparence identique).
_BOTH_MODES: dict[str, str] = {
    "body_background_fill": BG,
    "body_text_color": TEXT,
    "body_text_color_subdued": TEXT_SECONDARY,
    "color_accent_soft": "rgba(61,242,255,0.12)",
    "background_fill_primary": PANEL_SOLID,
    "background_fill_secondary": BG,
    "border_color_accent": BORDER,
    "border_color_accent_subdued": BORDER_SOFT,
    "border_color_primary": BORDER_SOFT,
    "link_text_color": CYAN,
    "link_text_color_active": CYAN_HOVER,
    "link_text_color_hover": CYAN_HOVER,
    "link_text_color_visited": CYAN,
    "accordion_text_color": TEXT,
    "table_text_color": TEXT,
    "shadow_spread": "0px",
    "block_background_fill": PANEL_SOLID,
    "block_border_color": BORDER_SOFT,
    "block_border_width": "1px",
    "block_info_text_color": TEXT_SECONDARY,
    "block_label_background_fill": PANEL_SOLID,
    "block_label_border_color": BORDER_SOFT,
    "block_label_border_width": "1px",
    "block_label_text_color": TEXT_SECONDARY,
    "block_shadow": "none",
    "block_title_background_fill": "none",
    "block_title_border_color": "none",
    "block_title_border_width": "0px",
    "block_title_text_color": TEXT_MUTED,
    "panel_background_fill": PANEL_SOLID,
    "panel_border_color": BORDER_SOFT,
    "panel_border_width": "0px",
    "code_background_fill": "#0A1826",
    "checkbox_background_color": PANEL_SOLID,
    "checkbox_background_color_focus": PANEL_SOLID,
    "checkbox_background_color_hover": PANEL_SOLID,
    "checkbox_background_color_selected": CYAN,
    "checkbox_border_color": BORDER,
    "checkbox_border_color_focus": CYAN,
    "checkbox_border_color_hover": CYAN,
    "checkbox_border_color_selected": CYAN,
    "checkbox_border_width": "1px",
    "checkbox_label_background_fill": "transparent",
    "checkbox_label_background_fill_hover": "rgba(61,242,255,0.06)",
    "checkbox_label_background_fill_selected": "rgba(61,242,255,0.10)",
    "checkbox_label_border_color": BORDER_SOFT,
    "checkbox_label_border_color_hover": BORDER,
    "checkbox_label_border_width": "1px",
    "checkbox_label_text_color": TEXT,
    "checkbox_label_text_color_selected": HEADING,
    "error_background_fill": "rgba(255,159,67,0.08)",
    "error_border_color": ORANGE,
    "error_border_width": "1px",
    "error_text_color": ORANGE_TEXT,
    "error_icon_color": ORANGE,
    "input_background_fill": "#07111C",
    "input_background_fill_focus": "#0A1826",
    "input_background_fill_hover": "#07111C",
    "input_border_color": BORDER_SOFT,
    "input_border_color_focus": CYAN,
    "input_border_color_hover": BORDER,
    "input_border_width": "1px",
    "input_placeholder_color": TEXT_SECONDARY,
    "input_shadow": "none",
    "input_shadow_focus": "0 0 0 1px rgba(61,242,255,0.55), 0 0 12px rgba(61,242,255,0.25)",
    "loader_color": CYAN,
    "slider_color": CYAN,
    "stat_background_fill": "rgba(61,242,255,0.25)",
    "table_border_color": BORDER_SOFT,
    "table_even_background_fill": PANEL_SOLID,
    "table_odd_background_fill": "#081220",
    "table_row_focus": "rgba(61,242,255,0.10)",
    "button_border_width": "1px",
    "button_cancel_background_fill": "transparent",
    "button_cancel_background_fill_hover": "rgba(255,159,67,0.10)",
    "button_cancel_border_color": ORANGE,
    "button_cancel_border_color_hover": ORANGE,
    "button_cancel_text_color": ORANGE_TEXT,
    "button_cancel_text_color_hover": ORANGE_TEXT,
    "button_primary_background_fill": CYAN,
    "button_primary_background_fill_hover": "#7DF7FF",
    "button_primary_border_color": CYAN,
    "button_primary_border_color_hover": "#7DF7FF",
    "button_primary_text_color": BG,
    "button_primary_text_color_hover": BG,
    "button_secondary_background_fill": "transparent",
    "button_secondary_background_fill_hover": "rgba(61,242,255,0.10)",
    "button_secondary_border_color": BORDER,
    "button_secondary_border_color_hover": CYAN,
    "button_secondary_text_color": CYAN,
    "button_secondary_text_color_hover": CYAN_HOVER,
}

# Variables sans valeur `_dark`.
_SINGLE: dict[str, str] = {
    "color_accent": CYAN,
    "checkbox_check": _CHECK_DARK,
    "block_radius": "6px",
    "block_label_radius": "6px",
    "container_radius": "6px",
    "embed_radius": "6px",
    "input_radius": "4px",
    "checkbox_border_radius": "3px",
    "button_large_radius": "4px",
    "button_small_radius": "4px",
    "table_radius": "6px",
    "shadow_drop": "none",
    "shadow_drop_lg": "0 0 22px rgba(61,242,255,0.18)",
    "button_shadow": "none",
    "button_shadow_active": "none",
    "button_shadow_hover": "0 0 16px rgba(61,242,255,0.35)",
    "block_label_shadow": "none",
    "checkbox_shadow": "none",
    "checkbox_label_shadow": "none",
}


def build_theme() -> gr.themes.Base:
    theme = gr.themes.Base(
        primary_hue=_CYAN,
        secondary_hue=_CYAN,
        neutral_hue=_NEUTRAL,
        # Noms de police seuls (gr.themes.Font) : jamais GoogleFont, qui
        # chargerait la feuille depuis fonts.googleapis.com.
        font=[gr.themes.Font("Inter"), "system-ui", "sans-serif"],
        font_mono=[gr.themes.Font("ui-monospace"), "SFMono-Regular", "Menlo", "monospace"],
    )
    values = dict(_SINGLE)
    for name, value in _BOTH_MODES.items():
        values[name] = value
        values[f"{name}_dark"] = value
    return theme.set(**values)


CSS_PATH = Path(__file__).with_name("neon_theme.css")


def build_css() -> str:
    return font_face_css() + "\n" + CSS_PATH.read_text(encoding="utf-8")


# ── Fragments HTML ───────────────────────────────────────────────────────────

HEADER_TAGLINE = "Gratuit · sans inscription · vos données protégées"
HERO_KICKER = "Analyse de CV"
HERO_TITLE = "Vérifiez comment les logiciels de recrutement lisent votre CV."
HERO_SUBTITLE = "Puis trouvez les offres qui vous correspondent."


def header_html() -> str:
    """En-tête : logo, accroche (h1 unique), sol quadrillé animé et horizon."""
    return (
        '<div class="neon-hero">'
        '<div class="neon-floor" aria-hidden="true">'
        '<div class="neon-floor-plane"><div class="neon-floor-grid"></div></div>'
        "</div>"
        '<div class="neon-horizon" aria-hidden="true"></div>'
        '<div class="neon-hero-inner">'
        '<div class="neon-topbar">'
        '<div class="neon-logo">ATS CV Scorer</div>'
        f'<div class="neon-tagline">{HEADER_TAGLINE}</div>'
        "</div>"
        f'<div class="neon-kicker">{HERO_KICKER}</div>'
        f"<h1>{HERO_TITLE}</h1>"
        f'<p class="neon-subtitle">{HERO_SUBTITLE}</p>'
        "</div>"
        "</div>"
    )


def step_label(number: int, text: str) -> str:
    """Étiquette d'étape numérotée (« 01 · Déposer »), capitales par CSS."""
    return f'<div class="step-label">{number:02d} · {escape(text)}</div>'


_RING_R = 46
_RING_CIRCUMFERENCE = 289  # 2π × 46


def score_ring_html(score: int, label: str, sub: str, alert: bool = False) -> str:
    """Carte du score principal : anneau de progression, anneau en pointillés
    qui tourne, chiffre en Orbitron (maquette, « 02 · Résultat »)."""
    score = max(0, min(100, int(score)))
    dash = round(_RING_CIRCUMFERENCE * score / 100)
    tone = " alert" if alert else ""
    return (
        f'<div class="score-card{tone}">'
        '<div class="score-ring">'
        '<svg class="score-ring-dashes" width="120" height="120" viewBox="0 0 120 120" aria-hidden="true">'
        '<circle cx="60" cy="60" r="56" fill="none" stroke-width="1.5" stroke-dasharray="6 10"/></svg>'
        f'<svg class="score-ring-value" width="120" height="120" viewBox="0 0 120 120" role="img" '
        f'aria-label="Score {score} sur 100">'
        f'<circle class="track" cx="60" cy="60" r="{_RING_R}" fill="none" stroke-width="8"/>'
        f'<circle class="value" cx="60" cy="60" r="{_RING_R}" fill="none" stroke-width="8" '
        f'stroke-linecap="round" stroke-dasharray="{dash} {_RING_CIRCUMFERENCE}" '
        'transform="rotate(-90 60 60)"/>'
        f'<text x="60" y="69" text-anchor="middle">{score}</text></svg>'
        "</div>"
        "<div>"
        f'<div class="score-card-label">{escape(label)}</div>'
        f'<div class="score-card-sub">{escape(sub)}</div>'
        "</div>"
        "</div>"
    )


# Help text of the dropdowns without a value: Gradio 4.44's Dropdown has no
# `placeholder` parameter, so the attribute is set on its input (head script,
# like BRIDGE_JS: never gr.Blocks(js=...)). Colour: input_placeholder_color.
PLACEHOLDERS = {"sector-override": "Choisir un autre métier…"}

PLACEHOLDER_JS = (
    "(function () {"
    f"var P = {json.dumps(PLACEHOLDERS, ensure_ascii=False)};"
    "function apply() {"
    "for (var id in P) {"
    "var input = document.querySelector('#' + id + ' input');"
    "if (input && input.getAttribute('placeholder') !== P[id]) input.setAttribute('placeholder', P[id]);"
    "}}"
    "new MutationObserver(apply).observe(document.documentElement, {childList: true, subtree: true});"
    "})();"
)


def head_html(*scripts: str) -> str:
    """`head=` of gr.Blocks: each script in its own tag, then PLACEHOLDER_JS."""
    return "".join(f"<script>{js}</script>" for js in (*scripts, PLACEHOLDER_JS))
