"""Emoji detection: the interface shows none (Règles d'interface, CLAUDE.md).

Small line icons (src/ui/icons.py) stand in where a pictogram helps. Kept:
the typographic marks of the criteria and states, ✓ (U+2713) and ✕ (U+2715),
and plain arrows (→, ↗), which are not emoji.
"""

import re

ALLOWED = frozenset("✓✕")

# Pictographic blocks + the variation selector that turns a character into an
# emoji (U+FE0F). Without the third-party `regex` module (no \p{Extended_Pictographic}).
EMOJI_RE = re.compile(
    "["
    "\U0001F000-\U0001FAFF"  # mahjong … symbols and pictographs extended-A
    "☀-➿"          # miscellaneous symbols, dingbats
    "⬀-⯿"          # miscellaneous symbols and arrows (⭐, ⬆)
    "⌚⌛⌨⏏⏩-⏺"  # ⌚ ⌛ ⏩ ⏳ ⏸ …
    "〰〽㊗㊙"
    "️⃣"           # emoji presentation, keycap
    "]"
)


def find_emoji(text: str) -> list[str]:
    """Emoji found in `text` (in order), the allowed typographic marks excepted."""
    return [c for c in EMOJI_RE.findall(text or "") if c not in ALLOWED]


_RUN_RE = re.compile(f"(?:{EMOJI_RE.pattern}|\u200d)+[ \t]?")


def strip_emoji(text: str) -> str:
    """`text` without emoji, nor the space that followed each one
    (« ### ✅ 1. Points forts » → « ### 1. Points forts »)."""
    if not find_emoji(text):
        return text

    def _keep_allowed(m: re.Match) -> str:
        kept = "".join(c for c in m.group() if c in ALLOWED)
        return m.group() if kept and not find_emoji(m.group()) else (kept + " " if kept else "")

    return _RUN_RE.sub(_keep_allowed, text)
