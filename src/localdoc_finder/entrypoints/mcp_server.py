"""MCP front-end: ``ldf mcp`` serves search and ask to Claude Code, Cursor and similar tools.

The caller is usually a cloud-hosted model, so everything returned counts as outbound:
- files under the never-send rules (secrets, ``.claude`` memory, ...) are left out of every result;
- government/financial IDs in returned text are masked;
- the local models answer (``allow_cloud=False``): this server never routes a request to a cloud
  provider and never grants cloud consent;
Nothing is loaded until the first tool call, and chat models are unloaded after each answer.
"""

import logging
import threading
from collections.abc import Callable, Collection, Iterator
from contextlib import ExitStack, contextmanager
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from localdoc_finder.application.features import FEATURES, enabled_features, is_enabled
from localdoc_finder.application.privacy.policy import PrivacyFilter
from localdoc_finder.application.settings import Settings
from localdoc_finder.application.skills.ask import AskSkill, gateway_of
from localdoc_finder.application.skills.base import SkillContext
from localdoc_finder.application.skills.never_send import privacy_of
from localdoc_finder.application.skills.search import SearchSkill
from localdoc_finder.domain.privacy.mask import mask_sensitive
from localdoc_finder.entrypoints import runtime
from localdoc_finder.infrastructure.store.sqlite import StateDb

logger = logging.getLogger(__name__)

SERVER_NAME = "localdoc-finder"
LOCK_OWNER = "mcp"
MAX_RESULTS = 25
MAX_QUESTION_CHARS = 2_000
_OVERFETCH = 2  # search extra rows so removing private files still leaves ``limit`` results

INSTRUCTIONS = (
    "Search the user's own computer: code, notes, documents, PDFs and images, indexed locally. "
    "Use `search` to find files and passages (filters: type:code ext:py proj:name after:2026-01). "
    "Use `ask` for a cited answer synthesised from many files. Results are read-only; "
    "private files are never included and ID numbers are masked."
)

Query = Annotated[str, Field(max_length=MAX_QUESTION_CHARS)]
Limit = Annotated[int, Field(ge=1, le=MAX_RESULTS)]


class SearchHit(BaseModel):
    path: str
    project: str
    kind: str
    location: str
    symbol: str
    start_line: int
    end_line: int
    relevance: int = Field(description="0-100: how well the file answers the query")
    weak: bool = Field(description="A less relevant match, listed after the strong ones")
    snippet: str


class SearchResponse(BaseModel):
    results: list[SearchHit]
    withheld: int = Field(description="Private files left out of the results")


class SourceRef(BaseModel):
    n: int
    path: str
    location: str


class AskResponse(BaseModel):
    answer: str
    not_found: bool
    sources: list[SourceRef] = Field(description="The sources the answer actually cites")
    withheld: int


def _clean(text: str) -> str:
    """Mask government/financial IDs; the same rule that guards every cloud request."""
    return mask_sensitive(text).text


class Service:
    """The tools over one ``SkillContext``; no MCP types, so it is unit-testable."""

    def __init__(self, ctx: SkillContext) -> None:
        self._ctx = ctx
        privacy = privacy_of(ctx)
        if privacy is None:
            raise RuntimeError("the privacy filter is required to serve MCP clients")
        self._privacy: PrivacyFilter = privacy

    # ------------------------------------------------------------------ search
    def search(
        self,
        query: str,
        limit: int,
        current_project: str | None = None,
        include_weak: bool = False,
    ) -> SearchResponse:
        """Results for an agent: weak matches are left out unless asked for, because an agent
        tends to read whatever it is given as an answer."""
        found = SearchSkill(self._ctx).search(query, limit * _OVERFETCH, current_project)
        if not include_weak:
            found = [r for r in found if not r.weak]
        allowed = [r for r in found if not self._privacy.is_never_send(r.path)]
        hits = [
            SearchHit(
                path=r.path,
                project=r.project,
                kind=r.kind,
                location=r.location,
                symbol=r.symbol,
                start_line=r.start_line,
                end_line=r.end_line,
                relevance=r.relevance,
                weak=r.weak,
                snippet=_clean(r.snippet),
            )
            for r in allowed[:limit]
        ]
        return SearchResponse(results=hits, withheld=len(found) - len(allowed))

    # ------------------------------------------------------------------ ask
    def ask(self, question: str, limit: int | None = None) -> AskResponse:
        gateway = gateway_of(self._ctx)
        gateway.begin_chat()  # takes the chat lock, so the indexer waits and the GPU is ours
        try:
            run = AskSkill(self._ctx).prepare(question, limit, outbound=True)
            for _ in run.deltas():
                pass
        finally:
            gateway.end_chat("mcp request finished")
        result = run.result
        return AskResponse(
            answer=_clean(result.answer),
            not_found=result.not_found,
            sources=[SourceRef(n=s.n, path=s.path, location=s.location) for s in result.cited],
            withheld=result.withheld,
        )


def build_server(
    service_factory: Callable[[], Service], features: Collection[str] = FEATURES
) -> MCPServer:
    """The MCP server; the service (and with it the index and models) is built on first use.

    ``ask`` is offered only when Chat is on; ``search`` always is.
    """
    lock = threading.Lock()  # tools run on worker threads; one request at a time owns the GPU
    cache: list[Service] = []

    @contextmanager
    def service() -> Iterator[Service]:
        with lock:
            if not cache:
                cache.append(service_factory())
            try:
                yield cache[0]
            except RuntimeError as exc:  # battery policy, missing model, chat lock held, ...
                raise ToolError(str(exc)) from exc

    server = MCPServer(SERVER_NAME, instructions=INSTRUCTIONS)
    read_only = ToolAnnotations(read_only_hint=True, open_world_hint=False)

    @server.tool(annotations=read_only)
    def search(
        query: Query,
        limit: Limit = 10,
        current_project: str | None = None,
        include_weak: bool = False,
    ) -> SearchResponse:
        """Hybrid semantic + keyword search over the user's files. Returns paths, line numbers,
        snippets and a 0-100 relevance. Weak matches are left out unless include_weak is true.
        Filters inside the query: type:code|doc|pdf|img|plan|memory ext:py proj:name
        in:D:\\path after:2026-01 before:2026-06."""
        with service() as svc:
            return svc.search(query, limit, current_project, include_weak)

    if is_enabled("ask", features):

        @server.tool(annotations=read_only)
        def ask(question: Query, limit: Limit | None = None) -> AskResponse:
            """Answer a question from the user's indexed files using a local model, with
            citations to real files and lines. Slower than `search` (loads a local chat model);
            answers "Not found" instead of guessing."""
            with service() as svc:
                return svc.ask(question, limit)

    return server


@contextmanager
def open_service(settings: Settings) -> Iterator[Service]:
    with ExitStack() as stack:
        state = stack.enter_context(StateDb(settings.storage.data_dir))
        ctx = runtime.build_skill_context(settings, state, owner=LOCK_OWNER, allow_cloud=False)
        yield Service(ctx)


def serve(settings: Settings) -> None:
    """Run over stdio until the client disconnects."""
    stack = ExitStack()

    def factory() -> Service:
        return stack.enter_context(open_service(settings))

    with stack:
        build_server(factory, enabled_features(settings)).run("stdio")
