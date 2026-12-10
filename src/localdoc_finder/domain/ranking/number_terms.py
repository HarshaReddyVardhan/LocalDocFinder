"""Digits-only forms of written numbers, so ``9408433367`` finds ``+1 (940) 843-3367``.

The keyword index splits ``940-843-3367`` into ``940``, ``843`` and ``3367``; a query typed as
one run of digits then matches nothing. Chunks get the joined digits added to their keyword text
and queries get the same treatment, so any spacing on either side meets in the middle. A number
with a country code also gets its last ten digits, the national form people usually type.
Pure: no I/O.
"""

import re

# Digit groups joined by spaces, dots, dashes or brackets, optionally led by "+". Commas are not
# joiners: "1,450" is an amount and "3, 4, 5" a list.
_GROUPED = re.compile(r"(?<![\w+])\+?\(?\d+\)?(?:[ \t.\-]{1,2}\(?\d+\)?)+(?!\w)")
_PLUS_RUN = re.compile(r"(?<![\w+])\+\d+(?!\w)")
_MIN_DIGITS = 7  # shorter runs are dates, amounts and page ranges, not identifiers
_MAX_DIGITS = 19  # the longest card number; phone numbers (E.164) stop at 15
_NATIONAL_DIGITS = 10
_WITH_COUNTRY_CODE = 13  # up to a 3-digit country code in front of a national number


def joined_numbers(text: str) -> list[str]:
    """The digits-only form of every separated or ``+``-led number in ``text``, in order, once.

    ``"call +1 940-843-3367"`` -> ``["19408433367", "9408433367"]``. A number already written as
    one plain run of digits needs no extra form and yields nothing.
    """
    found: dict[str, None] = {}
    for pattern in (_GROUPED, _PLUS_RUN):
        for match in pattern.finditer(text):
            digits = re.sub(r"\D", "", match.group())
            if not _MIN_DIGITS <= len(digits) <= _MAX_DIGITS:
                continue
            found[digits] = None
            if _NATIONAL_DIGITS < len(digits) <= _WITH_COUNTRY_CODE:
                found[digits[-_NATIONAL_DIGITS:]] = None
    return list(found)


def with_joined_numbers(text: str) -> str:
    """``text`` plus its joined numbers on a last line (unchanged when there are none)."""
    numbers = joined_numbers(text)
    return f"{text}\n{' '.join(numbers)}" if numbers else text
