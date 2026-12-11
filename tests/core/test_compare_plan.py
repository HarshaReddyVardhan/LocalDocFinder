import os

import pytest

from localdoc_finder.domain.prompts.compare_plan import (
    CLOUD_CONTEXT_TOKENS,
    LOCAL_RESERVED_TOKENS,
    MIN_EXTRACT_TOKENS,
    MIN_LOCAL_BUDGET_TOKENS,
    PER_DOCUMENT_OVERHEAD_TOKENS,
    LabelInput,
    context_budget,
    extract_tokens_per_document,
    fits_in_one_request,
    label_sources,
    path_key,
    shrink_to_share,
    split_windows,
    words_for,
)
from localdoc_finder.domain.prompts.tokens import estimate_tokens


def files(*paths: str) -> list[LabelInput]:
    return [LabelInput(p) for p in paths]


class TestBudget:
    def test_local_budget_leaves_room_for_answer_and_instruction(self) -> None:
        budget = context_budget(True, 8192, "x" * 400)
        assert budget == 8192 - LOCAL_RESERVED_TOKENS - 100

    def test_cloud_budget_is_the_cloud_limit(self) -> None:
        assert context_budget(False, 8192, "") == CLOUD_CONTEXT_TOKENS

    def test_a_tiny_context_still_gets_a_workable_budget(self) -> None:
        assert context_budget(True, 1024, "") == MIN_LOCAL_BUDGET_TOKENS

    def test_the_boundary_is_inclusive(self) -> None:
        texts = ["a" * 400, "b" * 400]  # 100 tokens each
        used = 2 * (100 + PER_DOCUMENT_OVERHEAD_TOKENS)
        assert fits_in_one_request(texts, used)
        assert not fits_in_one_request(texts, used - 1)

    def test_notes_share_the_budget_but_never_shrink_below_the_floor(self) -> None:
        assert extract_tokens_per_document(2, 5000) == (5000 - 2 * 30) // 2
        assert extract_tokens_per_document(100, 5000) == MIN_EXTRACT_TOKENS

    def test_word_limit_is_below_the_token_limit(self) -> None:
        assert words_for(400) == 300
        assert words_for(0) == 1


class TestWindows:
    def test_short_text_is_one_window(self) -> None:
        assert split_windows("a short text", 100) == ["a short text"]

    def test_windows_respect_the_limit_and_lose_nothing(self) -> None:
        paragraphs = [f"paragraph {i} " + "word " * 60 for i in range(12)]
        windows = split_windows("\n\n".join(paragraphs), 200)
        assert len(windows) > 1
        assert all(estimate_tokens(w) <= 200 for w in windows)
        joined = "\n\n".join(windows)
        assert all(p in joined for p in paragraphs)

    def test_a_paragraph_longer_than_a_window_is_cut_inside(self) -> None:
        text = "x" * 4000
        windows = split_windows(text, 300)
        assert all(estimate_tokens(w) <= 300 for w in windows)
        assert "".join(windows) == text


class TestShrink:
    def test_notes_that_fit_are_left_alone(self) -> None:
        notes = {"a": "short", "b": "short"}
        assert shrink_to_share(notes, 1000) == (notes, False)

    def test_notes_that_do_not_fit_are_cut_evenly(self) -> None:
        notes = {"a": "x" * 4000, "b": "y" * 40}
        cut, was_cut = shrink_to_share(notes, 300)
        assert was_cut
        assert len(cut["a"]) < 4000
        assert cut["b"] == "y" * 40


class TestLabels:
    def test_files_are_named_after_themselves(self) -> None:
        assert label_sources(files(r"D:\a\offer_a.pdf", r"D:\a\offer_b.pdf")) == [
            "offer_a.pdf",
            "offer_b.pdf",
        ]

    def test_same_names_are_told_apart_by_folder(self) -> None:
        labels = label_sources(files(r"D:\jobs\acme\offer.pdf", r"D:\jobs\zeta\offer.pdf"))
        assert labels == ["offer.pdf (acme)", "offer.pdf (zeta)"]

    def test_still_identical_labels_are_numbered(self) -> None:
        labels = label_sources(files(r"D:\x\a\offer.pdf", r"E:\x\a\offer.pdf", r"F:\x\a\OFFER.pdf"))
        assert len({label.casefold() for label in labels}) == 3
        assert labels[1].endswith("(2)") and labels[2].endswith("(3)")

    def test_pasted_text_uses_its_label_or_a_numbered_default(self) -> None:
        labels = label_sources(
            [LabelInput(None, "My notes"), LabelInput(None), LabelInput(None, "  ")]
        )
        assert labels == ["My notes", "Text 2", "Text 3"]

    def test_the_first_unlabelled_text_is_text_1(self) -> None:
        assert label_sources([LabelInput(r"D:\a.txt"), LabelInput(None)]) == ["a.txt", "Text 1"]

    def test_brackets_and_newlines_are_removed_from_labels(self) -> None:
        assert label_sources([LabelInput(None, "[draft]\nv2")]) == ["(draft) v2"]

    def test_a_pasted_label_may_not_collide_with_a_file(self) -> None:
        labels = label_sources([LabelInput(r"D:\a.txt"), LabelInput(None, "a.txt")])
        assert labels == ["a.txt", "a.txt (2)"]


@pytest.mark.skipif(os.name != "nt", reason="Windows path rules")
def test_paths_compare_case_insensitively_on_windows() -> None:
    assert path_key(r"D:\Work\A.txt") == path_key("d:/work/./a.TXT")


def test_cloud_requests_are_sized_for_big_context_windows() -> None:
    from localdoc_finder.domain.prompts.compare_plan import CLOUD_PARALLEL_CALLS

    assert CLOUD_CONTEXT_TOKENS == 100_000
    assert CLOUD_PARALLEL_CALLS == 8
