import pytest

from src.ui.job_card import contract_label, salary_label

NNBSP = " "  # narrow no-break space between thousands


@pytest.mark.parametrize(
    ("lo", "hi", "expected"),
    [
        (35000, 45000, f"35{NNBSP}000 – 45{NNBSP}000 €/an"),
        (15000, None, f"dès 15{NNBSP}000 €/an"),
        (None, 40000, f"jusqu'à 40{NNBSP}000 €/an"),
        (15000, 0, f"dès 15{NNBSP}000 €/an"),  # 0: no amount
        (0, 40000, f"jusqu'à 40{NNBSP}000 €/an"),
        (42000, 42000, f"42{NNBSP}000 €/an"),
        (45000, 35000, f"35{NNBSP}000 – 45{NNBSP}000 €/an"),  # inverted bounds
        (32499.6, None, f"dès 32{NNBSP}500 €/an"),
        (None, None, None),
        (0, 0, None),
    ],
)
def test_salary_label(lo, hi, expected):
    assert salary_label(lo, hi) == expected


@pytest.mark.parametrize(
    ("lo", "hi"),
    [(15000, None), (None, 40000), (35000, 45000), (0, 40000)],
)
def test_salary_label_never_shows_a_question_mark(lo, hi):
    assert "?" not in salary_label(lo, hi)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("permanent", "CDI"),
        ("contract", "CDD / mission"),
        ("full_time", "temps plein"),
        ("part_time", "temps partiel"),
        ("Full-Time", "temps plein"),
        ("PERMANENT", "CDI"),
        ("CDD", "CDD"),  # France Travail: already in French
        ("Intérim", "Intérim"),
        ("", None),
        ("  ", None),
        (None, None),
    ],
)
def test_contract_label(raw, expected):
    assert contract_label(raw) == expected


def test_adzuna_contract_time_is_kept_on_the_listing():
    from src.services.job_providers.adzuna import _to_job_listing

    job = _to_job_listing({
        "title": "Data Analyst", "company": {"display_name": "Exemple"}, "location": {"display_name": "Lille"},
        "description": "…", "redirect_url": "https://example.com/1",
        "contract_type": "permanent", "contract_time": "full_time", "salary_min": 30000,
    })
    assert (job.contract_type, job.contract_time) == ("permanent", "full_time")
