"""Repair of characters pdfminer decodes wrongly in standard PDF fonts.

ReportLab (and other generators) write text in the 14 standard fonts without
embedding them. Two cases come out wrong in pdfplumber / pdfminer:

- a character missing from WinAnsiEncoding is drawn from the Symbol or
  ZapfDingbats font ("→" is Symbol 0xAE, "✓" ZapfDingbats 0x33), but pdfminer
  decodes those fonts with StandardEncoding: "→" reads "ﬁ" (expanded to "fi"),
  "⇒" reads "(cid:222)", "✓" reads "3";
- "•" in Helvetica is written at code 127, an unused WinAnsi code that the PDF
  specification maps to the bullet (annex D), and pdfminer reads "(cid:127)".

`repair_char` maps each such character back through the font's own built-in
encoding. Applied at extraction (cv_transformer), it fixes the CV lines, the
raw text used by the score and the "Avant" text of the AI feedback.

The tables below are Adobe's built-in Symbol and ZapfDingbats encodings, from
code 0x20 to 0xFF ("\0" = no glyph, private-use glyphs left out). Generated
once from reportlab.pdfbase.rl_codecs: ReportLab is a dev dependency only.
"""

from __future__ import annotations

import re

from pdfminer.encodingdb import name2unicode
from pdfminer.latin_enc import ENCODING

_FIRST_CODE = 0x20
_SYMBOL = (
    ' !∀#∃%&∋()∗+,−./0123456789:;<=>?'
    '≅ΑΒΧ∆ΕΦΓΗΙϑΚΛΜΝΟΠΘΡΣΤΥςΩΞΨΖ[∴]⊥_'
    '\x00αβχδεφγηιϕκλµνοπθρστυϖωξψζ{|}∼\x00'
    '\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'
    '€ϒ′≤⁄∞ƒ♣♦♥♠↔←↑→↓°±″≥×∝∂•÷≠≡≈…\x00\x00↵'
    'ℵℑℜ℘⊗⊕∅∩∪⊃⊇⊄⊂⊆∈∉∠∇\x00\x00\x00∏√⋅¬∧∨⇔⇐⇑⇒⇓'
    '◊〈\x00\x00\x00∑\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00〉∫⌠\x00⌡\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'
)
_ZAPF_DINGBATS = (
    ' ✁✂✃✄☎✆✇✈✉☛☞✌✍✎✏✐✑✒✓✔✕✖✗✘✙✚✛✜✝✞✟'
    '✠✡✢✣✤✥✦✧★✩✪✫✬✭✮✯✰✱✲✳✴✵✶✷✸✹✺✻✼✽✾✿'
    '❀❁❂❃❄❅❆❇❈❉❊❋●❍■❏❐❑❒▲▼◆❖◗❘❙❚❛❜❝❞\x00'
    '❨❩❪❫❬❭❮❯❰❱❲❳❴❵\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'
    '\x00❡❢❣❤❥❦❧♣♦♥♠①②③④⑤⑥⑦⑧⑨⑩❶❷❸❹❺❻❼❽❾❿'
    '➀➁➂➃➄➅➆➇➈➉➊➋➌➍➎➏➐➑➒➓➔→↔↕➘➙➚➛➜➝➞➟'
    '➠➡➢➣➤➥➦➧➨➩➪➫➬➭➮➯\x00➱➲➳➴➵➶➷➸➹➺➻➼➽➾\x00'
)
_BUILTIN = {"symbol": _SYMBOL, "zapfdingbats": _ZAPF_DINGBATS}

# Unicode character → StandardEncoding code: how pdfminer decoded a Symbol or
# ZapfDingbats byte ("ﬁ" ← 0xAE).
_STD_CODE: dict[str, int] = {}
for _name, _std, _mac, _win, _pdf in ENCODING:
    if _std is not None:
        _STD_CODE.setdefault(name2unicode(_name), _std)

# Unused WinAnsiEncoding codes: rendered as a bullet (PDF specification, annex D).
_WINANSI_BULLET_CODES = frozenset({127, 129, 141, 143, 144, 157})
_CID_RE = re.compile(r"^\(cid:(\d+)\)$")
CID_TOKEN_RE = re.compile(r"\(cid:\d+\)")


def _builtin_table(fontname: str) -> str | None:
    key = re.sub(r"[^a-z]", "", fontname.lower())
    if key.startswith("symbol"):
        return _BUILTIN["symbol"]
    if "dingbats" in key:
        return _BUILTIN["zapfdingbats"]
    return None


def repair_char(text: str, fontname: str) -> str:
    """The character pdfminer should have decoded, or *text* unchanged.

    Only non-embedded fonts are repaired (no "ABCDEF+" subset prefix): an
    embedded font has its own encoding, and its "(cid:N)" codes are glyph ids.
    """
    if not text or "+" in (fontname or ""):
        return text
    m = _CID_RE.match(text)
    code = int(m.group(1)) if m else _STD_CODE.get(text) if len(text) == 1 else None
    table = _builtin_table(fontname or "")
    if table is None:
        return "•" if m and code in _WINANSI_BULLET_CODES else text
    if code is None or not _FIRST_CODE <= code <= 0xFF:
        return text
    repaired = table[code - _FIRST_CODE]
    return text if repaired == "\0" else repaired
