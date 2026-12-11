"""Small inline line icons (SVG, stroke currentColor) of the "Grille néon" theme.

Only where a pictogram helps to read (place, salary, lock); never an emoji
(src/core/emoji.py). The file: the drop zone keeps Gradio's own SVG
pictogram. Decorative: aria-hidden, the text next to it carries the meaning.
Drawn for this project (no third-party icon set).
"""

_PATHS = {
    # Map pin.
    "pin": '<path d="M12 21s-6.5-5.6-6.5-10.5a6.5 6.5 0 0 1 13 0C18.5 15.4 12 21 12 21z"/>'
           '<circle cx="12" cy="10.5" r="2.3"/>',
    # Banknote: a salary, whatever the period.
    "salary": '<rect x="2.5" y="6" width="19" height="12" rx="2"/><circle cx="12" cy="12" r="2.6"/>'
              '<path d="M6 9.5v.01M18 14.5v.01"/>',
    # Padlock.
    "lock": '<rect x="5" y="10.5" width="14" height="10" rx="2"/><path d="M8 10.5V7.5a4 4 0 0 1 8 0v3"/>',
}

ICON_NAMES = frozenset(_PATHS)


def icon(name: str, tone: str = "cyan") -> str:
    """`<svg class="ico ico-cyan">` (14 px, theme cyan) or tone="inherit" (text colour)."""
    return (
        f'<svg class="ico ico-{tone}" width="14" height="14" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
        f'aria-hidden="true" focusable="false">{_PATHS[name]}</svg>'
    )
