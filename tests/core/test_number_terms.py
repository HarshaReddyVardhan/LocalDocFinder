import pytest

from localdoc_finder.domain.ranking.number_terms import joined_numbers, with_joined_numbers


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Phone: 940-843-3367", ["9408433367"]),
        ("Phone: (940) 843 3367", ["9408433367"]),
        ("Phone: +1 940.843.3367", ["19408433367", "9408433367"]),
        ("Mobile +91 94084 33367", ["919408433367", "9408433367"]),
        ("call +19408433367 now", ["19408433367", "9408433367"]),
        ("card 4111 1111 1111 1111", ["4111111111111111"]),
    ],
)
def test_separated_numbers_get_their_digits_only_form(text: str, expected: list[str]) -> None:
    assert joined_numbers(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "already one run 9408433367",  # the keyword index has it as one token
        "Rent: $1,450 and 3, 4, 5",  # commas are amounts and lists, not joiners
        "on 08/02/2024 at 10 30",  # too short to be an identifier
        "version v2-3-4567 build",  # glued to a word
        "1234 5678 9012 3456 7890 12",  # longer than any phone or card number
    ],
)
def test_ordinary_text_yields_nothing(text: str) -> None:
    assert joined_numbers(text) == []


def test_each_number_is_listed_once() -> None:
    assert joined_numbers("940-843-3367 or 940 843 3367") == ["9408433367"]


def test_the_numbers_go_on_a_last_line() -> None:
    assert with_joined_numbers("Phone 940-843-3367") == "Phone 940-843-3367\n9408433367"
    assert with_joined_numbers("no numbers") == "no numbers"
