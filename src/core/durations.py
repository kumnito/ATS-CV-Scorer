"""Durations in French, shared by the scorer and the interface (cv_overview)."""


def duration_label(years: float | None = None, months: int | None = None) -> str:
    """« 5 mois » under a year, then « 1 an », « 3 ans » (same wording as the UI).

    `months` (exact, when the dates are known) wins over `years`."""
    if months is None:
        months = round((years or 0) * 12)
    if months < 12:
        return f"{max(months, 1)} mois"
    n = round(months / 12)
    return f"{n} an{'s' if n > 1 else ''}"
