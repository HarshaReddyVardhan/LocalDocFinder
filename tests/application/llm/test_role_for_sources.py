from localdoc_finder.application.llm.rag import Source, role_for_sources
from localdoc_finder.domain.models.catalog import ROLE_CHAT, ROLE_CODE_CHAT


def _source(n: int, kind: str) -> Source:
    return Source(n, rf"D:\p\{n}.x", "p", kind, "", 0, 0, 0, "text")


def test_mostly_code_context_gets_the_code_role_when_routing_is_on() -> None:
    sources = [_source(1, "code"), _source(2, "code"), _source(3, "doc")]
    assert role_for_sources(sources, code_routing=True) == ROLE_CODE_CHAT


def test_routing_off_always_gets_chat() -> None:
    sources = [_source(1, "code"), _source(2, "code")]
    assert role_for_sources(sources, code_routing=False) == ROLE_CHAT


def test_half_code_or_no_sources_is_chat() -> None:
    assert role_for_sources([_source(1, "code"), _source(2, "doc")], code_routing=True) == ROLE_CHAT
    assert role_for_sources([], code_routing=True) == ROLE_CHAT
