from localdoc_finder.application.llm.citations import escape_markdown, link_citations, link_mark
from localdoc_finder.application.llm.rag import Source


def _source(n: int) -> Source:
    return Source(n, rf"D:\docs\{n}.md", "docs", "doc", "", 0, 0, 0, "text")


def test_only_citations_of_real_sources_become_links() -> None:
    text = r"Use backoff [1][2]. See [9], not \[1\] or [1](http://x)."
    linked = link_citations(text, [_source(1), _source(2)])
    assert r"[\[1\]](cite:1)[\[2\]](cite:2)" in linked
    assert "[9]" in linked and "cite:9" not in linked
    assert r"\[1\] or [1](http://x)" in linked  # escaped text and real links are left alone


def test_markdown_special_characters_are_escaped() -> None:
    assert escape_markdown("a_b*[c]") == r"a\_b\*\[c\]"


def test_a_mark_becomes_a_link_unless_escaped_or_already_linked() -> None:
    text = r"see [Resume] and \[Resume] and [Resume](x)"
    assert link_mark(text, "[Resume]", 3) == (
        r"see [\[Resume\]](cite:3) and \[Resume] and [Resume](x)"
    )
