"""Offer data shown on the job cards: salary and contract, in French.

Adzuna gives its contract fields in English codes ("permanent", "contract",
"full_time"…); France Travail already gives French labels ("CDI", "CDD").
"""

# Adzuna codes (contract_type, contract_time), compared case-insensitively.
_CONTRACT_LABELS = {
    "permanent": "CDI",
    "contract": "CDD / mission",
    "full_time": "temps plein",
    "part_time": "temps partiel",
}


def _amount(value: float) -> str:
    # Narrow no-break space between thousands, as in French typography.
    return f"{int(round(value)):,}".replace(",", " ")


def salary_label(salary_min: float | None, salary_max: float | None) -> str | None:
    """« 35 000 – 45 000 €/an », « dès 15 000 €/an », « jusqu'à 40 000 €/an » ;
    None without any amount. Never « ? »."""
    lo = salary_min if salary_min and salary_min > 0 else None
    hi = salary_max if salary_max and salary_max > 0 else None
    if lo and hi:
        if round(lo) == round(hi):
            return f"{_amount(lo)} €/an"
        lo, hi = min(lo, hi), max(lo, hi)
        return f"{_amount(lo)} – {_amount(hi)} €/an"
    if lo:
        return f"dès {_amount(lo)} €/an"
    if hi:
        return f"jusqu'à {_amount(hi)} €/an"
    return None


def contract_label(contract: str | None) -> str | None:
    """French label of a contract type; any label not listed is kept as is."""
    if not contract or not contract.strip():
        return None
    key = contract.strip().lower().replace("-", "_").replace(" ", "_")
    return _CONTRACT_LABELS.get(key, contract.strip())
