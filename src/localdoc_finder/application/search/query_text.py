"""Query text cleanup, pure: keyword terms for BM25 and retrieval text for chat follow-ups.

The vector leg reads a whole natural question; the keyword leg only wants the words that carry
meaning, or "what is the global hotkey that opens the search window" matches every document
containing "what", "is" and "the".
"""

import re
from collections.abc import Sequence

from localdoc_finder.application.search.ranking import STOP_WORDS

_WORD = re.compile(r"\w+")
# Question words and filler on top of the ranking stop words; matched case-insensitively and only
# for plain words, so identifiers (``charge_card``), numbers and ``C#`` are never dropped.
# "default" stays a keyword: settings read ``Field(default=...)``, so it points at them.
_EXTRA_STOP_WORDS = frozenset({"does", "tell", "explain", "other"})
QUESTION_STOP_WORDS = STOP_WORDS | _EXTRA_STOP_WORDS

_FOLLOW_UP_CHARS = 40  # a message this short rarely stands alone
_FOLLOW_UP_CUE = re.compile(
    r"^\s*(and|also|what about|how about|then|so|but|it|that|this|they|those|these)\b",
    re.IGNORECASE,
)
RETRIEVAL_CHARS = 400  # cap on the text retrieved for (latest message plus earlier ones)


def keyword_terms(text: str) -> str:
    """The words of ``text`` for the keyword leg, question words dropped.

    Falls back to every word when nothing else is left ("what is this").
    """
    words = _WORD.findall(text)
    kept = [w for w in words if not w.isalpha() or w.lower() not in QUESTION_STOP_WORDS]
    return " ".join(kept or words)


_EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.\w+")


def is_identifier_query(text: str) -> bool:
    """Whether ``text`` looks up one exact thing: every word has a digit or is an email.

    "9408433367", "940-843-3367", "INV-2024-0042" and "a@b.com" are lookups; "invoice 2024" is
    not. For a lookup only an exact match counts: an embedding of a number just means "some
    number", so a near vector is no evidence.
    """
    words = text.split()
    return bool(words) and all(
        any(c.isdigit() for c in word) or _EMAIL.fullmatch(word) for word in words
    )


def is_follow_up(message: str) -> bool:
    """A short message, or one that opens with a cue like "and" or "what about"."""
    return len(message.strip()) <= _FOLLOW_UP_CHARS or bool(_FOLLOW_UP_CUE.match(message))


def retrieval_text(
    message: str, earlier_user_messages: Sequence[str], max_chars: int = RETRIEVAL_CHARS
) -> str:
    """What to retrieve for: ``message``, with the previous user message(s) in front of a follow-up.

    Messages are added newest first until ``max_chars``; the result reads oldest first. A
    standalone message is returned unchanged.
    """
    if not is_follow_up(message):
        return message
    parts = [message]
    used = len(message)
    for raw in reversed(earlier_user_messages):
        earlier = raw.strip()
        if not earlier or used + len(earlier) + 1 > max_chars:
            break
        parts.insert(0, earlier)
        used += len(earlier) + 1
    return " ".join(parts)
