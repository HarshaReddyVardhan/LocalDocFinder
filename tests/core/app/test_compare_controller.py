from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest

from localdoc_finder.application.skills.compare import (
    Citation,
    CompareError,
    CompareInput,
    CompareRun,
    CompareSource,
    SourceInfo,
)
from localdoc_finder.entrypoints.app.assistant import CompareReview, Delta, Event, PreparedCompare
from localdoc_finder.entrypoints.app.compare_controller import (
    PRIVATE_WARNING,
    STARTER_PROMPTS,
    CompareController,
    clean_path,
    format_size,
    link_labels,
    starter_selection,
)


class FakeBackend:
    def __init__(self) -> None:
        self.review = CompareReview("🖥 local (qwen)", False, ())
        self.prepared: list[CompareInput] = []
        self.sent: list[tuple[PreparedCompare, bool]] = []
        self.flags: dict[str, SourceInfo] = {}

    def compare_review(self, sources: list[CompareSource]) -> CompareReview:
        infos = tuple(self.flags.get(s.path or "", SourceInfo()) for s in sources)
        return CompareReview(self.review.route, self.review.cloud, infos)

    def prepare_compare(self, params: CompareInput) -> PreparedCompare:
        self.prepared.append(params)
        return PreparedCompare(cast(CompareRun, object()), None)

    def compare_events(self, prepared: PreparedCompare, remember: bool = False) -> Iterator[Event]:
        self.sent.append((prepared, remember))
        yield Delta("ok")


@pytest.fixture
def backend() -> FakeBackend:
    return FakeBackend()


@pytest.fixture
def controller(backend: FakeBackend) -> CompareController:
    return CompareController(backend)


def file(tmp_path: Path, name: str, text: str = "hello") -> str:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


class TestStarters:
    @pytest.mark.parametrize("index", range(len(STARTER_PROMPTS)))
    def test_every_starter_fills_the_box(self, controller: CompareController, index: int) -> None:
        label, text = STARTER_PROMPTS[index]
        assert label.strip() and text.strip()
        assert controller.use_starter(index) == text
        assert controller.instruction == text

    def test_labels_are_unique_so_chips_are_distinguishable(self) -> None:
        labels = [label for label, _ in STARTER_PROMPTS]
        assert len(set(labels)) == len(labels)

    def test_the_documented_starters_are_offered(self) -> None:
        labels = [label for label, _ in STARTER_PROMPTS]
        assert labels[:4] == [
            "What are the differences?",
            "Which is better for …? Explain why.",
            "Does the resume fit the job description? List gaps.",
            "Summarise what they agree on and where they conflict.",
        ]
        assert "Resume vs job description" in labels

    def test_resume_vs_job_description_asks_for_a_structured_answer(self) -> None:
        text = dict(STARTER_PROMPTS)["Resume vs job description"]
        for part in (
            "job description",
            "resume",
            "Met / Partly / Missing",
            "quote",
            "Strong / Fair / Weak",
            "3 most important gaps",
            "Cite documents by label",
        ):
            assert part in text

    def test_a_blank_in_a_starter_can_be_selected(self) -> None:
        text = dict(STARTER_PROMPTS)["Which is better for …? Explain why."]
        start, end = starter_selection(text) or (0, 0)
        assert text[start:end] == "…"
        assert starter_selection("no blank") is None


class TestAddingDocuments:
    def test_files_are_added_in_order_and_listed_with_type_and_size(
        self, controller: CompareController, tmp_path: Path
    ) -> None:
        a = file(tmp_path, "offer_a.pdf", "x" * 2048)
        b = file(tmp_path, "offer_b.txt")
        result = controller.add_paths([a, b])
        assert (result.added, result.already_there, result.problems) == (2, 0, [])
        rows = controller.rows()
        assert [r.label for r in rows] == ["offer_a.pdf", "offer_b.txt"]
        assert rows[0].detail == "PDF, 2 KB" and rows[1].detail == "TXT, 5 B"
        assert rows[0].path == a

    def test_the_same_file_in_another_case_is_added_once(
        self, controller: CompareController, tmp_path: Path
    ) -> None:
        a = file(tmp_path, "Offer.txt")
        result = controller.add_paths([a, a.upper().replace("OFFER.TXT", "offer.TXT"), a])
        assert result.added == 1 and result.already_there == 2

    def test_missing_files_and_folders_are_reported_not_added(
        self, controller: CompareController, tmp_path: Path
    ) -> None:
        result = controller.add_paths([str(tmp_path / "nope.txt"), str(tmp_path)])
        assert result.added == 0
        assert "does not exist" in result.problems[0]
        assert "not a file" in result.problems[1]
        assert controller.sources == []

    def test_a_path_typed_or_pasted_is_cleaned_and_checked(
        self, controller: CompareController, tmp_path: Path
    ) -> None:
        a = file(tmp_path, "a.txt")
        assert controller.add_path_text(f'  "{a}"  ') is None  # "Copy as path" adds quotes
        assert "already in the list" in (controller.add_path_text(a) or "")
        assert "does not exist" in (controller.add_path_text(str(tmp_path / "x.txt")) or "")
        assert controller.add_path_text("   ") is not None
        assert len(controller.sources) == 1

    def test_clean_path(self) -> None:
        assert clean_path(' "C:\\a b\\c.txt" ') == "C:\\a b\\c.txt"

    def test_pasted_text_needs_content_and_may_have_a_label(
        self, controller: CompareController
    ) -> None:
        assert controller.add_text("Email", "Please change the date") is None
        assert controller.add_text("", "second") is None
        assert "empty" in (controller.add_text("x", "   ") or "")
        assert [r.label for r in controller.rows()] == ["Email", "Text 2"]
        assert controller.rows()[0].detail == "pasted text, 22 characters"
        assert controller.rows()[0].path is None

    def test_there_is_no_limit_on_the_number_of_documents(
        self, controller: CompareController, tmp_path: Path
    ) -> None:
        controller.add_paths([file(tmp_path, f"d{i}.txt") for i in range(60)])
        assert len(controller.sources) == 60

    def test_remove_and_clear(self, controller: CompareController, tmp_path: Path) -> None:
        controller.add_paths([file(tmp_path, f"d{i}.txt") for i in range(4)])
        controller.remove([1, 3])
        assert [r.label for r in controller.rows()] == ["d0.txt", "d2.txt"]
        controller.clear()
        assert controller.rows() == []

    def test_same_names_in_different_folders_get_different_labels(
        self, controller: CompareController, tmp_path: Path
    ) -> None:
        (tmp_path / "x").mkdir()
        (tmp_path / "y").mkdir()
        controller.add_paths([file(tmp_path, "x/offer.pdf"), file(tmp_path, "y/offer.pdf")])
        assert [r.label for r in controller.rows()] == ["offer.pdf (x)", "offer.pdf (y)"]

    def test_format_size(self) -> None:
        assert format_size(0) == "0 B"
        assert format_size(2048) == "2 KB"
        assert format_size(3 * 1024 * 1024) == "3.0 MB"


class TestEnableState:
    def test_compare_needs_an_instruction_and_two_documents(
        self, controller: CompareController, tmp_path: Path
    ) -> None:
        assert not controller.can_compare
        controller.set_instruction("differences")
        assert not controller.can_compare
        controller.add_paths([file(tmp_path, "a.txt")])
        assert not controller.can_compare
        controller.add_text("t", "text")
        assert controller.can_compare
        controller.set_instruction("   ")
        assert not controller.can_compare

    def test_pasted_texts_count_as_documents(self, controller: CompareController) -> None:
        controller.set_instruction("x")
        controller.add_text("a", "one")
        controller.add_text("b", "two")
        assert controller.can_compare


class TestWarnings:
    def test_unreadable_files_are_flagged_whatever_the_route(
        self, controller: CompareController, backend: FakeBackend, tmp_path: Path
    ) -> None:
        a = file(tmp_path, "a.txt")
        backend.flags[a] = SourceInfo(problem="a.txt looks like a secret and is never loaded")
        controller.add_paths([a])
        controller.review()
        assert "secret" in controller.rows()[0].warning

    def test_private_files_are_flagged_only_for_a_cloud_route(
        self, controller: CompareController, backend: FakeBackend, tmp_path: Path
    ) -> None:
        a = file(tmp_path, "diary.txt")
        backend.flags[a] = SourceInfo(never_send=True)
        controller.add_paths([a])
        controller.review()
        assert controller.rows()[0].warning == ""  # local: fine
        backend.review = CompareReview("☁ OpenRouter / m", True, ())
        controller.review()
        assert controller.rows()[0].warning == PRIVATE_WARNING

    def test_the_footer_counts_documents_and_names_the_route(
        self, controller: CompareController, tmp_path: Path
    ) -> None:
        assert controller.footer() == "0 documents"
        controller.add_paths([file(tmp_path, "a.txt")])
        controller.review()
        assert controller.footer() == "1 document · 🖥 local (qwen)"

    def test_a_review_for_a_changed_list_is_not_misapplied(
        self, controller: CompareController, backend: FakeBackend, tmp_path: Path
    ) -> None:
        a, b = file(tmp_path, "a.txt"), file(tmp_path, "b.txt")
        controller.add_paths([a, b])
        backend.flags[b] = SourceInfo(problem="bad")
        controller.review()
        controller.remove([0])
        assert controller.rows()[0].warning == "bad"  # b keeps its own flag


class TestRunning:
    def test_prepare_sends_the_instruction_and_the_sources(
        self, controller: CompareController, backend: FakeBackend, tmp_path: Path
    ) -> None:
        controller.set_instruction("differences")
        controller.add_paths([file(tmp_path, "a.txt"), file(tmp_path, "b.txt")])
        prepared = controller.prepare()
        assert backend.prepared[0].instruction == "differences"
        assert len(backend.prepared[0].sources) == 2
        assert list(controller.events(prepared, remember=True)) == [Delta("ok")]
        assert backend.sent == [(prepared, True)]

    def test_prepare_refuses_in_plain_words(
        self, controller: CompareController, tmp_path: Path
    ) -> None:
        with pytest.raises(CompareError, match="what you want"):
            controller.prepare()
        controller.set_instruction("x")
        controller.add_paths([file(tmp_path, "a.txt")])
        with pytest.raises(CompareError, match="at least 2"):
            controller.prepare()


class TestCitationLinks:
    def test_cited_files_become_links_and_pasted_texts_stay_plain(self) -> None:
        cited = [Citation("offer_a.pdf", r"D:\a.pdf"), Citation("Email", None)]
        text = "A [offer_a.pdf] and B [Email]; again [offer_a.pdf]."
        linked = link_labels(text, cited)
        assert linked.count(r"[\[offer\_a.pdf\]](cite:0)") == 2
        assert "[Email]" in linked and "cite:1" not in linked

    def test_a_label_already_a_link_or_escaped_is_left_alone(self) -> None:
        cited = [Citation("a.pdf", r"D:\a.pdf")]
        assert link_labels("see [a.pdf](http://x)", cited) == "see [a.pdf](http://x)"
        assert link_labels(r"\[a.pdf]", cited) == r"\[a.pdf]"

    def test_labels_with_markdown_characters_are_safe(self) -> None:
        cited = [Citation("my *draft* (v2)", r"D:\d.txt")]
        assert link_labels("x [my *draft* (v2)] y", cited) == (
            r"x [\[my \*draft\* (v2)\]](cite:0) y"
        )

    def test_nothing_cited_changes_nothing(self) -> None:
        assert link_labels("plain [text]", []) == "plain [text]"
