import pytest

from localdoc_finder.application.search.query_text import (
    is_follow_up,
    is_identifier_query,
    keyword_terms,
    retrieval_text,
)


def test_question_words_are_dropped() -> None:
    question = "what is the global hotkey that opens the search window?"
    assert keyword_terms(question) == "global hotkey opens search window"


def test_identifiers_numbers_and_symbol_words_are_kept() -> None:
    assert keyword_terms("how does charge_card handle 404 in C#?") == "charge_card handle 404 C"
    assert keyword_terms("Where is ctrl+alt+space set") == "ctrl alt space set"
    assert keyword_terms("what is v2 of the api") == "v2 api"


def test_stop_words_match_in_any_case() -> None:
    assert keyword_terms("The Hotkey IS Ctrl") == "Hotkey Ctrl"


def test_all_stop_words_fall_back_to_the_original_words() -> None:
    assert keyword_terms("what is this") == "what is this"
    assert keyword_terms("") == ""


def test_short_or_cued_messages_are_follow_ups() -> None:
    assert is_follow_up("and on battery?")
    assert is_follow_up("what about the second one")
    assert (
        is_follow_up("How does the retry logic in the payment module back off after failures?")
        is False
    )
    assert is_follow_up("And how does the retry logic in the payment module back off?")


def test_a_follow_up_is_retrieved_with_the_earlier_questions() -> None:
    earlier = ["how is the hotkey set", "where do settings live"]
    text = retrieval_text("and on battery?", earlier)
    assert text == "how is the hotkey set where do settings live and on battery?"


def test_a_standalone_message_is_unchanged() -> None:
    message = "Explain how the indexer decides which files to skip during a scan"
    assert retrieval_text(message, ["something earlier"]) == message


def test_earlier_text_stops_at_the_character_cap() -> None:
    earlier = ["a" * 30, "b" * 30]
    text = retrieval_text("and why?", earlier, max_chars=50)
    assert text == "b" * 30 + " and why?"
    assert retrieval_text("and why?", earlier, max_chars=5) == "and why?"


def test_no_earlier_messages_means_the_message_alone() -> None:
    assert retrieval_text("and why?", []) == "and why?"


@pytest.mark.parametrize(
    "query", ["9408433367", "940-843-3367", "+1 (940) 843 3367", "INV-2024-0042", "me@site.com"]
)
def test_lookups_of_one_exact_thing_are_identifier_queries(query: str) -> None:
    assert is_identifier_query(query)


@pytest.mark.parametrize("query", ["", "invoice 2024", "insurance policy number", "phone of IBM"])
def test_queries_with_plain_words_are_not(query: str) -> None:
    assert not is_identifier_query(query)
