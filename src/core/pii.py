"""Personal data scrubbing: pure functions, no I/O (audit RGPD 2026-12-08).

Shared by the job title cleaning (``clean_job_title``, applied where
``NormalizedCV.job_title`` is created) and the pseudonymisation of the CV lines
sent to Claude (``cv_evidence.pseudonymize_lines``).

Two kinds of input:
- real PDFs keep their case and punctuation: e-mails, URLs and phone numbers
  are matched by their shape, the name by ``header.name``;
- some corpus CVs (hf_*) are lower-cased and stripped of punctuation
  ("tony almeida devops engineer 1 333 555 7777 tonyhirationcom"): e-mails
  become glued words and the name is unknown. The title cleaning drops the
  leading words that are not job vocabulary; the pseudonymisation drops every
  header line but the title.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Optional

from src.core.geo import mentions_location
from src.core.text_norm import fold

NAME = "[NOM]"
EMAIL = "[E-MAIL]"
PHONE = "[TÉL]"
URL = "[URL]"
ADDRESS = "[ADRESSE]"
PLACEHOLDERS = (NAME, EMAIL, PHONE, URL, ADDRESS)

# A space after "@" happens in PDF extraction ("lina.voss@ example.com").
EMAIL_RE = re.compile(r"[\w.%+-]+@ ?[\w-]+(?:\.[\w-]+)+")

# Scheme or www., any case; bare domains only in lower case ("jdupont.fr",
# "linkedin.com/in/x"), so that employers like "Booking.com" and "ASP.NET"
# survive. Lower-case tech names that look like domains are kept.
_TLD = r"(?:com|fr|io|net|org|dev|me|eu|co|be|ch|ca|uk|de|ai|app|info|tech)"
URL_RE = re.compile(
    rf"(?:https?://|www\.)[^\s,;|·•)]+"
    rf"|(?<![\w.@-])[a-z0-9][a-z0-9-]*(?:\.[a-z0-9-]+)*\.{_TLD}\b(?:/[^\s,;|·•)]*)?"
)
_TECH_DOMAINS = frozenset({"socket.io", "node.io", "chart.io", "plotly.io"})

# Groups of digits joined by a single separator ("06 12 34 56 78",
# "06.00.00.00.00", "+33 (0)6 …", "1 333 555 0000"), then judged on the digit
# count (9 to 15). A date range ("Lyon 1 2020 - 2022") has a spaced dash, so
# it is never one candidate; glued dates ("012016052018") are kept.
_PHONE_CANDIDATE_RE = re.compile(r"(?<![\w/.,])\+?\(?\d+\)?\d*(?:[ .\-]\(?\d+\)?\d*){0,7}(?![\w/%])")
# Groups that are dates, kept: a year, or month + year glued by punctuation
# stripping ("062018", "012016052018").
_DATE_GROUP_RE = re.compile(r"(?:(?:0[1-9]|1[0-2])?(?:19|20)\d\d){1,2}")

_STREET_TYPES_FR = (
    r"rue|avenue|av\.|boulevard|bd|bld|chemin|all[ée]e|place|impasse|route|quai"
    r"|square|r[ée]sidence|lotissement|faubourg|sentier"
)
# Not "cours" ("3 cours de yoga"), "way", "court", "pl" ("12 stored procedures PL/SQL").
_STREET_TYPES_EN = r"street|st|road|rd|avenue|ave|lane|drive|boulevard|blvd"
_STREET_RE = re.compile(
    # "10 rue Jean Jaurès", "12/2 bis, avenue …": up to the next separator
    rf"\b\d{{1,5}}(?:\s?(?:bis|ter)|/\d+)?,?\s+(?:{_STREET_TYPES_FR})\b[^\n,|·•;]*"
    # "rue Jean Jaurès" without number
    r"|\brue\s+[^\n,|·•;\d]+"
    # "55 elm street", "9835 water street"
    rf"|\b\d{{1,5}}\s+(?:[a-z]+\s+){{1,3}}(?:{_STREET_TYPES_EN})\b\.?",
    re.IGNORECASE,
)
_PC = r"(?<![\d,.])\d{5}(?![\d,.%])"
_CITY = r"[A-ZÀ-Ý][\wà-öù-ÿ'-]*(?:[ \t-][A-ZÀ-Ý][\wà-öù-ÿ'-]*)*"
# "59170 Croix", "59170, CROIX", "Croix, 59170"
_POSTAL_RE = re.compile(rf"{_PC}[ \t,–—-]*{_CITY}|{_CITY}[ \t]*,[ \t]*{_PC}")
# US state + ZIP ("NY 10310", "ny 10310"); lower-case codes that are common
# French or English words are not matched ("de 10000 clients").
_US_STATES = (
    "AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH "
    "NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC"
).split()
_US_LOWER_AMBIGUOUS = {"de", "in", "me", "or", "ok", "hi", "la", "ma", "ne", "al", "id", "co", "pa", "oh", "va", "mo"}
_US_STATE_RE = re.compile(
    r"\b(?:"
    + "|".join(_US_STATES + [s.lower() for s in _US_STATES if s.lower() not in _US_LOWER_AMBIGUOUS])
    + r")\s+\d{5}(?:-\d{4})?\b"
)

# Lower-cased, punctuation-free e-mails and profiles ("tonyhirationcom",
# "linkedincomindianadawa"); "telecom" is too short to match. Lone "github" or
# "linkedin" are kept by scrub (skills: "github actions"), dropped from titles.
_GLUED_DOMAIN_RE = re.compile(
    r"\b\w*(?:gmail|hotmail|yahoo|outlook|icloud)\w*\b"
    r"|\b\w*(?:linkedin|github|twitter)(?:com|in)\w+\b"
    r"|\b[a-z]{7,}(?:com|net|org)\b"
)
_GLUED_CONTACT_RE = re.compile(_GLUED_DOMAIN_RE.pattern + r"|\b(?:linkedin|github|twitter)\b", re.IGNORECASE)

_ACCENTS = {
    "a": "aàâäá", "e": "eéèêë", "i": "iîïí", "o": "oôöó", "u": "uùûüú", "c": "cç", "y": "yÿ", "n": "nñ",
}


def _letter_class(ch: str) -> str:
    variants = _ACCENTS.get(fold(ch))
    if not variants:
        return re.escape(ch)
    return f"[{variants.upper() if ch.isupper() else variants}]"


def _token_pattern(token: str) -> str:
    return "".join(_letter_class(ch) for ch in token)


# ── Name ─────────────────────────────────────────────────────────────────────


def _vocab_key(word: str) -> str:
    return fold(word)[:6]


@lru_cache(maxsize=1)
def job_vocabulary() -> frozenset[str]:
    """Keys (folded, 6 first letters) of the words of job titles and skills.

    A word in this set is not taken for a person's name: header.name is
    sometimes a job ("Data Science", "DevOps") on the corpus CVs.
    """
    from src.core.lexicons import JOB_TITLE_KEYWORDS, SKILL_CATEGORIES
    from src.core.sector_registry import ALL_PROFILES

    texts: list[str] = list(JOB_TITLE_KEYWORDS)
    for p in ALL_PROFILES.values():
        texts += [p.job_title, p.sector, *p.aliases, *p.detection_keywords]
    for skills in SKILL_CATEGORIES.values():
        texts += skills
    texts += ["senior", "junior", "stagiaire", "intern", "alternant", "apprenti", "freelance", "confirmé"]
    keys = {_vocab_key(w) for t in texts for w in re.findall(r"[^\W\d_]+", t) if len(w) >= 3}
    return frozenset(keys)


def _name_tokens(name: Optional[str]) -> list[str]:
    """Tokens of header.name if it looks like a person's name, else []."""
    if not name:
        return []
    tokens = [t for t in re.split(r"[\s]+", name.strip()) if t]
    if not 2 <= len(tokens) <= 4:
        return []
    if not all(re.fullmatch(r"[^\W\d_][^\W\d_'-]*(?:['-][^\W\d_]+)*", t) for t in tokens):
        return []
    vocab = job_vocabulary()
    if any(_vocab_key(t) in vocab for t in tokens):
        return []
    return tokens


def name_pattern(name: Optional[str]) -> Optional[re.Pattern]:
    """Regex of the candidate's name, or None when header.name is not a name.

    The full name matches in any case; a single token matches only as written
    in the name, capitalised or in capitals ("Petit", "PETIT"), never in lower
    case, so that "Sarah PETIT" leaves "petit-déjeuner" alone.
    """
    tokens = _name_tokens(name)
    if not tokens:
        return None
    full = r"[\s,.-]+".join(_token_pattern(t) for t in tokens)
    singles: set[str] = set()
    for t in tokens:
        if len(t) < 3:
            continue
        for variant in (t, t[:1].upper() + t[1:].lower(), t.upper()):
            singles.add(_token_pattern(variant))
    alternatives = [f"(?i:{full})", *sorted(singles, key=len, reverse=True)]
    return re.compile(r"(?<![\w])(?:" + "|".join(alternatives) + r")(?![\w])")


# ── Scrubbing ────────────────────────────────────────────────────────────────


def _phone_sub(match: re.Match) -> str:
    text = match.group(0)
    digits = re.sub(r"\D", "", text)
    groups = re.findall(r"\d+", text)
    if not 9 <= len(digits) <= 15 or all(_DATE_GROUP_RE.fullmatch(g) for g in groups):
        return text
    if len(groups) == 1 and not text.startswith(("0", "+")):
        return text  # a bare long number (amount, id) unless it reads like a phone
    return PHONE


def _url_sub(match: re.Match) -> str:
    return match.group(0) if match.group(0).lower() in _TECH_DOMAINS else URL


def scrub(text: str, name_re: Optional[re.Pattern] = None) -> str:
    """Replace e-mails, URLs, phone numbers, addresses and the name by placeholders."""
    out = EMAIL_RE.sub(EMAIL, text)
    out = URL_RE.sub(_url_sub, out)
    out = _GLUED_DOMAIN_RE.sub(URL, out)
    out = _STREET_RE.sub(ADDRESS, out)
    out = _POSTAL_RE.sub(ADDRESS, out)
    out = _US_STATE_RE.sub(ADDRESS, out)
    out = _PHONE_CANDIDATE_RE.sub(_phone_sub, out)
    if name_re is not None:
        out = name_re.sub(NAME, out)
    return out


def has_content(text: str) -> bool:
    """True if the text keeps a word once placeholders are removed."""
    rest = text
    for p in PLACEHOLDERS:
        rest = rest.replace(p, " ")
    return bool(re.search(r"[^\W\d_]{2,}", rest))


# ── Title line ───────────────────────────────────────────────────────────────

TITLE_SEGMENT_SPLIT_RE = re.compile(r"(\s+[-–—]\s+|\s*[|·•]\s*)")
_CITY_COUNTRY_RE = re.compile(r"^[A-ZÀ-Ý][\wà-öù-ÿ' -]*,\s*[A-ZÀ-Ý][\wà-öù-ÿ' -]*$")
_COUNTRIES = frozenset({"france", "belgique", "suisse", "canada", "luxembourg", "usa", "us", "uk"})


def identity_free_segments(line: str, name_re: Optional[re.Pattern], location: Optional[str]) -> str:
    """The segments of a header line that hold no personal data.

    "Senior Backend Engineer - Lyon, France" → "Senior Backend Engineer";
    "AI Engineer — IA générative" is kept whole. A segment is dropped if it
    holds a placeholder once scrubbed, the candidate's city, reads
    "City, Country", or names a place by its department or postal code
    ("Croix (59)").
    """
    parts = TITLE_SEGMENT_SPLIT_RE.split(line.strip())
    loc = fold(location) if location else None
    kept: list[str] = []
    for i in range(0, len(parts), 2):
        seg = parts[i].strip()
        if not seg:
            continue
        scrubbed = scrub(seg, name_re)
        f = fold(seg)
        if (
            scrubbed != seg
            or (loc and re.search(rf"(?<!\w){re.escape(loc)}(?!\w)", f))
            or _CITY_COUNTRY_RE.match(seg)
            or mentions_location(seg)
            or f.strip(" ,.") in _COUNTRIES
        ):
            continue
        if kept:
            kept.append(parts[i - 1])
        kept.append(seg)
    return "".join(kept).strip()


# ── Job title ────────────────────────────────────────────────────────────────

_SEPARATORS = " \t-–—|·•,;:/()"


def clean_job_title(title: Optional[str], name: Optional[str] = None) -> Optional[str]:
    """Job title without name, digits, e-mail, URL, phone or address fragments.

    Applied where ``NormalizedCV.job_title`` is created: the title is sent to
    Claude (Haiku, feedback prompt), to the job boards (search query) and
    shown in the UI.
    """
    if not title:
        return None
    text = scrub(title)
    for p in PLACEHOLDERS:
        text = text.replace(p, " ")
    text = _GLUED_CONTACT_RE.sub(" ", text)
    text = re.sub(r"[^\s,;|·•]*\d[^\s,;|·•]*", " ", text)  # any token holding a digit
    name_re = name_pattern(name)
    if name_re is not None:
        text = name_re.sub(" ", text)
    text = _drop_leading_unknown_run(text)
    # Separators left dangling by the removals ("Data Analyst - - ", "· ·").
    text = re.sub(r"(?:\s*[-–—|·•,;:/]\s*){2,}", " - ", text)
    text = re.sub(r"\(\s*\)", " ", text)
    text = re.sub(r"\s+([,;])", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip(_SEPARATORS)
    return text if re.search(r"[^\W\d_]{2,}", text) else None


def _drop_leading_unknown_run(text: str) -> str:
    """Drop 2-3 leading words that are not job vocabulary, if a job word follows.

    Catches an unknown name glued to the title ("tony almeida devops engineer",
    "Jean Dupont Data Scientist"). A single unknown word is kept
    ("Conseillère de vente" whatever the vocabulary).
    """
    from spacy.lang.en.stop_words import STOP_WORDS as EN_STOP
    from spacy.lang.fr.stop_words import STOP_WORDS as FR_STOP

    words = list(re.finditer(r"[^\s]+", text))
    vocab = job_vocabulary()

    def known(w: str) -> bool:
        parts = [p for p in re.split(r"[-'’]", w.strip(_SEPARATORS)) if p]
        return any(_vocab_key(p) in vocab or fold(p) in FR_STOP or fold(p) in EN_STOP for p in parts)

    run = 0
    for m in words:
        w = m.group(0)
        if not re.fullmatch(r"[^\W\d_]+", w) or known(w):
            break
        run += 1
    if 2 <= run <= 3 and run < len(words) and known(words[run].group(0)):
        return text[words[run].start():]
    return text
