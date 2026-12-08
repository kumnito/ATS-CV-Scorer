"""Validated French locations (recette RGPD 2026-12-08). Fictitious names only."""

import pytest

from src.core.geo import ValidatedLocation, find_in_text, mentions_location, validate
from src.core.pii import identity_free_segments, name_pattern

NAME = "Lucien MARVALDI"
CROIX = ValidatedLocation(department="59", city="Croix", postal_code="59170", insee_code="59163")


def test_city_with_department_in_parentheses():
    text = "lucien@example.com · 06 00 00 00 00 · Croix (59) — métropole lilloise"
    assert find_in_text(text, person_name=NAME) == CROIX


@pytest.mark.parametrize(
    "text",
    ["59170 Croix", "10 rue Jean Jaurès, 59170 Croix", "Croix, 59170", "Jean Jaurès, 59170"],
)
def test_postal_code_and_city(text):
    # A street name next to the code: the commune comes from the official list.
    assert find_in_text(text, person_name=NAME) == CROIX


def test_city_alone_is_accepted_only_when_unique():
    assert validate("Lille").postal_code == "59000"
    assert validate("Croix") is None  # Nord and Territoire de Belfort: in doubt, none
    assert validate("Croix", department="59") == CROIX


@pytest.mark.parametrize("value", ["IA", "Marvaldi", "Docker", "Anglais", ""])
def test_values_that_are_not_communes_are_rejected(value):
    assert validate(value, person_name=NAME) is None


def test_value_matching_the_header_name_is_rejected_even_if_a_commune():
    assert validate("Lille", person_name="Paul LILLE") is None
    assert find_in_text("Lille, France", person_name="Paul LILLE") is None


def test_postal_code_survives_a_city_matching_the_name():
    # The code is a place, the name word is dropped: "59000" alone, no city.
    place = validate("Lille", "59000", person_name="Paul LILLE")
    assert place.postal_code == "59000" and place.city is None
    assert place.label == "59000"


def test_department_alone():
    place = validate(department="59")
    assert place == ValidatedLocation(department="59")
    assert place.label == "Nord"
    assert validate(department="20") is None  # Corsica is 2A / 2B
    assert validate(postal_code="00000") is None


def test_loose_two_digit_postal_code_is_read_as_a_department():
    # Vision-style header: location "Croix (59) — …", postal_code "59".
    assert validate("Croix (59) — métropole lilloise", "59").department == "59"


@pytest.mark.parametrize(
    "segment, expected",
    [("Croix (59)", True), ("(59)", True), ("59170", True), ("métropole lilloise", True),
     ("AI Engineer", False), ("IA générative", False)],
)
def test_mentions_location(segment, expected):
    assert mentions_location(segment) is expected


def test_title_line_sent_to_claude_keeps_no_place():
    line = "AI Engineer · Croix (59) — métropole lilloise"
    assert identity_free_segments(line, name_pattern(NAME), None) == "AI Engineer"
