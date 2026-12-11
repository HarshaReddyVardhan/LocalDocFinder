"""Chat with documents: a conversation pinned to chosen files and/or pasted text.

Pinned context goes first in every prompt (providers that cache a repeated prompt start then
charge less for follow-ups). A pasted job description or similar is a *scratch document*: it is
kept in the chat session row, never written to the search index. With nothing pinned, the chat
falls back to retrieving context from the index for each message and answers the way Ask does:
from numbered sources, with checked ``[n]`` citations, and "Not found" without calling the model
when nothing relevant was found.
"""

import logging
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

from pydantic import Field, model_validator

from localdoc_finder.application.documents import DocumentError, DocumentLoader, LoadedDocument
from localdoc_finder.application.llm.cloud_rerank import (
    RerankPlan,
    prepare_for_cloud,
    ranking_note,
    run_cloud_rerank,
)
from localdoc_finder.application.llm.gateway import (
    ChatBlockedError,
    ChatTarget,
    LlmGateway,
    NoChatModelError,
)
from localdoc_finder.application.llm.rag import (
    NOT_FOUND,
    SOURCE_COLUMNS,
    Source,
    build_messages,
    cited_sources,
    role_for_sources,
    sources_footer,
    sources_for,
    unpacked_sources,
)
from localdoc_finder.application.ports.providers import Message
from localdoc_finder.application.ports.store import CHUNKS, ChatMessage
from localdoc_finder.application.search.query_text import retrieval_text
from localdoc_finder.application.search.rerank import rerank_for
from localdoc_finder.application.search.retrieval import hybrid_candidates
from localdoc_finder.application.skills.ask import gateway_of
from localdoc_finder.application.skills.base import (
    UI_PANEL,
    Skill,
    SkillContext,
    SkillInput,
    register_skill,
)
from localdoc_finder.application.skills.never_send import is_never_send, privacy_of
from localdoc_finder.domain import hooks
from localdoc_finder.domain.models.catalog import ROLE_CHAT, ROLE_CODE_CHAT
from localdoc_finder.domain.prompts.prompt_safety import Fence, fence_for
from localdoc_finder.domain.prompts.tokens import estimate_tokens
from localdoc_finder.domain.ranking.relevance import keywords, reduce_to_relevant
from localdoc_finder.domain.stopwatch import Stopwatch, log_fields

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a careful assistant helping the user work with their own documents. Base your "
    "answers on the provided documents and the conversation; quote them when it helps. If "
    "something is not in the documents, say so instead of guessing. Refer to documents by "
    "file name, never the full path, and do not write your own Sources list: the app adds it."
)
_SESSION_TIME_FORMAT = "%Y-%m-%d %H:%M"
_RECENT_SESSIONS = 20
_TRUNCATED = "\n[... document truncated to fit the model's context ...]"
_MIN_DOC_TOKENS = 200
_EARLIER_QUESTIONS = 2  # earlier user messages that help retrieve for a follow-up


class ChatInput(SkillInput):
    message: str = Field(default="", description="What to ask or tell the assistant")
    session: int | None = Field(default=None, description="Continue this chat session id")
    pin: list[str] = Field(default_factory=list, description="Files to pin to a new session")
    scratch: str | None = Field(default=None, description="Pasted text kept only in the session")
    keep_loaded: bool = Field(default=False, description="Keep the model loaded for follow-ups")
    list_sessions: bool = Field(
        default=False, description="List recent chat sessions (continue one with --session ID)"
    )

    @model_validator(mode="after")
    def _needs_a_message(self) -> "ChatInput":
        if not self.list_sessions and not self.message.strip():
            raise ValueError("a message is required (or --list-sessions)")
        return self


@dataclass(frozen=True)
class SessionSummary:
    """A past conversation, for listing and reopening."""

    id: int
    title: str
    updated_at: float
    messages: int

    def line(self) -> str:
        when = datetime.fromtimestamp(self.updated_at).strftime(_SESSION_TIME_FORMAT)
        return f"{self.id:>5}  {when}  {self.messages:>3} msgs  {self.title}"


@dataclass
class ChatTurn:
    """One reply in progress; iterate ``deltas()``, then read ``reply``."""

    session_id: int
    reply: str = ""
    truncated: list[str] = field(default_factory=list)
    notice: str = ""  # the cloud failed and the local model answered
    ranked: int = 0  # passages the cloud model was asked to rate before answering
    used: int = 0  # passages the answer was written from
    sources: list[Source] = field(default_factory=list)  # retrieved for this turn (none if pinned)
    cited: list[Source] = field(default_factory=list)
    invalid_citations: set[int] = field(default_factory=set)
    not_found: bool = False

    def footer(self, *, compact: bool = False) -> str:
        """The sources a retrieved answer cited, as Ask lists them; ``""`` for pinned chats.

        ``compact`` (the app) groups them by file name instead of repeating full paths."""
        if not self.sources or self.not_found:
            return ""
        return sources_footer(self.cited, self.invalid_citations, self.sources, compact=compact)

    def notes(self) -> list[str]:
        """Parenthesised notes for after the reply."""
        found = [f"({self.notice})"] if self.notice else []
        if self.ranked:
            found.append(f"({ranking_note(self.ranked, self.used)})")
        if self.truncated:
            names = ", ".join(self.truncated)
            found.append(
                f"(too long to read in full, so only the most relevant parts were used: {names})"
            )
        return found


@dataclass
class PreparedTurn:
    """A chat turn ready to send: the exact messages and the route they were prepared for."""

    session_id: int
    user_text: str
    messages: list[Message]
    cut: list[str]
    target: ChatTarget | None
    role: str = ROLE_CHAT
    ranked: int = 0
    used: int = 0
    sources: list[Source] = field(default_factory=list)  # the numbered passages being sent
    retrieved: bool = False  # nothing pinned: the context was found in the index
    # A cloud rerank that waits for the user's yes: ``messages`` then hold every passage the
    # preview shows, and the send reranks first and narrows them (``ChatSkill.finish_rerank``).
    rerank: "_Rerank | None" = None
    timings: dict[str, int] = field(default_factory=dict)  # stage -> ms spent preparing the turn

    @property
    def pending_rerank(self) -> int:
        """Passages a send-time cloud rerank will still rate, so a UI can say so. 0: none."""
        return len(self.rerank.plan.passages) if self.rerank else 0

    @property
    def ranking_line(self) -> str:
        """For the consent preview: the cloud model ranks the shown passages first. Else ``""``."""
        return self.rerank.plan.preview_line() if self.rerank else ""


@dataclass(frozen=True)
class _TurnContext:
    docs: list[LoadedDocument]
    scratch: str
    sources: list[Source]
    ranked: int = 0
    rerank: RerankPlan | None = None  # waits for the user's consent; ``sources`` are a superset
    timings: dict[str, int] = field(default_factory=dict)  # stage -> ms spent finding the passages

    @property
    def retrieved(self) -> bool:
        """Nothing is pinned: the reply is written from passages found in the index."""
        return not self.docs and not self.scratch.strip()


@dataclass(frozen=True)
class _Rerank:
    plan: RerankPlan
    context: _TurnContext


def _renumbered(sources: list[Source]) -> list[Source]:
    """Sources numbered 1..n again after some were withheld, so citations stay contiguous."""
    return [replace(source, n=n) for n, source in enumerate(sources, 1)]


def _pinned_block(
    docs: list[LoadedDocument], scratch: str, budget_tokens: int, fence: Fence, query: str = ""
) -> tuple[str, list[str]]:
    """Pinned documents and scratch text sharing ``budget_tokens``; returns text and cut titles.

    A document over its share keeps the paragraphs most relevant to ``query`` (the message being
    answered), not just its start: the answer may well be on the last page.
    """
    wanted = keywords(query)
    items = [(d.path, d.text) for d in docs]
    if scratch.strip():
        items.append(("pasted text", scratch))
    if not items:
        return "", []
    weights = [max(estimate_tokens(text), 1) for _, text in items]
    total = sum(weights)
    blocks: list[str] = []
    cut: list[str] = []
    for (name, text), weight in zip(items, weights, strict=True):
        share = max(_MIN_DOC_TOKENS, budget_tokens * weight // total)
        body, was_cut = reduce_to_relevant(text, wanted, share)
        if was_cut:
            cut.append(name)
            body += _TRUNCATED
        blocks.append(f"=== {name} ===\n{fence.wrap(body)}")
    return "\n\n".join(blocks), cut


def trim_history(history: list[ChatMessage], budget_tokens: int) -> list[Message]:
    """Newest messages that fit ``budget_tokens``, oldest dropped first."""
    kept: list[Message] = []
    used = 0
    for item in reversed(history):
        cost = estimate_tokens(item.content)
        if used + cost > budget_tokens and kept:
            break
        used += cost
        role = "assistant" if item.role == "assistant" else "user"
        kept.append(Message(role, item.content))  # type: ignore[arg-type]
    return list(reversed(kept))


@register_skill("chat")
class ChatSkill(Skill):
    name = "chat"
    title = "Chat"
    description = (
        "Chat with your files: answers from the index with citations, or about pinned documents "
        "or pasted text; follow-ups keep the context."
    )
    Input = ChatInput
    roles = (ROLE_CHAT, ROLE_CODE_CHAT)
    ui_hint = UI_PANEL
    cli_positional = "message"

    def __init__(self, ctx: SkillContext) -> None:
        super().__init__(ctx)
        self._gateway: LlmGateway = gateway_of(ctx)
        loader = ctx.extras.get("documents")
        if not isinstance(loader, DocumentLoader):
            raise RuntimeError("no document loader configured for this context")
        self._loader = loader

    # ------------------------------------------------------------------ sessions
    def open_session(
        self, title: str, pin: list[str] | None = None, scratch: str | None = None
    ) -> int:
        """Create a chat session; loads the pinned files up front so errors surface now."""
        pinned = list(pin or [])
        for path in pinned:
            self._loader.load(path)  # raises DocumentError for secrets / unreadable files
        context = {"pinned": pinned, "scratch": scratch or ""}
        return self.ctx.state.create_session(title[:80] or "chat", context)

    def pin(self, session_id: int, paths: list[str]) -> list[str]:
        """Add files to a running conversation; returns the full pinned list.

        Each file is loaded first, so a secret or unreadable file is refused now, not mid-chat.
        """
        for path in paths:
            self._loader.load(path)  # raises DocumentError
        context = self.ctx.state.session_context(session_id)
        pinned = list(dict.fromkeys([*context.get("pinned", []), *paths]))
        self.ctx.state.set_session_context(session_id, {**context, "pinned": pinned})
        return pinned

    def _pinned(self, session_id: int) -> tuple[list[LoadedDocument], str]:
        context = self.ctx.state.session_context(session_id)
        docs: list[LoadedDocument] = []
        for path in context.get("pinned", []):
            try:
                docs.append(self._loader.load(path))
            except DocumentError:
                logger.warning("chat: pinned file unavailable: %s", path)
        return docs, str(context.get("scratch", ""))

    # ------------------------------------------------------------------ prompt
    def build_prompt(
        self, session_id: int, message: str, target: ChatTarget | None = None
    ) -> tuple[list[Message], list[str]]:
        """Messages for the model (pinned context first) and the titles that had to be cut.

        ``target`` is the route the reply will be sent to; the privacy rules are applied for that
        exact route. Without it the current route is looked up.
        """
        context = self._context(session_id, message)
        role = self.role_for(context)
        cloud = self._gateway.will_use_cloud(role) if target is None else not target.local
        messages, cut, _ = self._prompt(session_id, message, context, cloud)
        return messages, cut

    def _context(self, session_id: int, message: str) -> "_TurnContext":
        """What the reply is about: the pinned documents, else passages found for the message."""
        docs, scratch = self._pinned(session_id)
        pinned = bool(docs) or bool(scratch.strip())
        if pinned:
            return _TurnContext(docs, scratch, [])
        return self._retrieved_context(message, session_id)

    def role_for(self, context: "_TurnContext") -> str:
        """``code_chat`` when the conversation is mostly about code (and routing is on)."""
        if not self.ctx.settings.chat.code_routing:
            return ROLE_CHAT
        if context.docs:
            code_exts = self.ctx.settings.scope.code_exts
            code = sum(Path(d.path).suffix.lower() in code_exts for d in context.docs)
            return ROLE_CODE_CHAT if code * 2 > len(context.docs) else ROLE_CHAT
        return role_for_sources(context.sources, code_routing=True)

    def _prompt(
        self, session_id: int, message: str, context: "_TurnContext", cloud: bool
    ) -> tuple[list[Message], list[str], list[Source]]:
        """The messages, the pinned titles that were cut, and the numbered sources sent."""
        cfg = self.ctx.settings.chat
        docs, scratch, sources = context.docs, context.scratch, context.sources
        if cloud and privacy_of(self.ctx) is not None:
            private = [d.path for d in docs if is_never_send(self.ctx, d.path, d.doc_type or None)]
            if private:
                names = ", ".join(Path(p).name for p in private)
                raise ChatBlockedError(
                    f"{names} is private and cannot be sent to a cloud model; "
                    "switch to the local model or unpin it"
                )
            sources = _renumbered([s for s in sources if not is_never_send(self.ctx, s.path)])
        history = trim_history(self.ctx.state.messages(session_id), cfg.history_token_budget)
        if context.retrieved:  # Ask's prompt: numbered sources and the citation rules
            system_message, question = build_messages(message, sources)
            return [system_message, *history, question], [], sources
        fence = fence_for(*(d.text for d in docs), scratch)
        block, cut = _pinned_block(docs, scratch, cfg.context_token_budget, fence, message)
        system = f"{SYSTEM_PROMPT}\n\n{fence.rule}\n\nDocuments:\n\n{block}"
        return [Message("system", system), *history, Message("user", message)], cut, []

    def _retrieved_context(self, message: str, session_id: int) -> _TurnContext:
        ctx = self.ctx
        cfg = ctx.settings.chat
        earlier = [m.content for m in ctx.state.messages(session_id) if m.role == "user"]
        text = retrieval_text(message, earlier[-_EARLIER_QUESTIONS:])
        watch = Stopwatch()
        candidates = hybrid_candidates(
            ctx.store,
            ctx.embedder,
            ctx.power,
            ctx.settings.search,
            table=CHUNKS,
            text=text,
            columns=SOURCE_COLUMNS,
            limit=cfg.retrieve_chunks,
            force_cpu=True,
            min_similarity=ctx.similarity_floor,
        )
        watch.lap("retrieval")
        candidates = rerank_for(ctx, text, candidates)
        watch.lap("rerank")
        sources = sources_for(candidates, cfg)
        # Which model answers depends on what was found (code-heavy goes to ``code_chat``), so
        # ask the route of the role these passages would get before sending any of them out.
        role = role_for_sources(sources, code_routing=cfg.code_routing)
        if not self._gateway.will_use_cloud(role):
            return _TurnContext([], "", sources, timings=watch.stages)
        prepared = prepare_for_cloud(ctx, text, candidates)
        watch.lap("cloud_prepare")
        if prepared.plan is not None:  # waits for the user's yes: the preview shows every passage
            return _TurnContext(
                [],
                "",
                unpacked_sources(prepared.plan.passages),
                rerank=prepared.plan,
                timings=watch.stages,
            )
        return _TurnContext(
            [], "", sources_for(prepared.candidates, cfg), prepared.ranked, timings=watch.stages
        )

    # ------------------------------------------------------------------ turns
    def prepare_turn(self, params: ChatInput) -> "PreparedTurn":
        """Everything one turn will send, built once: the preview and the send share it."""
        session_id = params.session or self.open_session(params.message, params.pin, params.scratch)
        context = self._context(session_id, params.message)
        role = self.role_for(context)
        target = self._target(role)
        cloud = self._gateway.will_use_cloud(role) if target is None else not target.local
        messages, cut, sources = self._prompt(session_id, params.message, context, cloud)
        pending = _Rerank(context.rerank, context) if context.rerank else None
        return PreparedTurn(
            session_id,
            params.message,
            messages,
            cut,
            target,
            role,
            ranked=context.ranked,
            used=len(context.sources),
            sources=sources,
            retrieved=context.retrieved,
            rerank=pending,
            timings=dict(context.timings),
        )

    def turn(self, params: ChatInput) -> tuple[ChatTurn, Iterator[str]]:
        return self.start_turn(self.prepare_turn(params), params.keep_loaded)

    def start_turn(
        self, prepared: "PreparedTurn", keep_loaded: bool = False
    ) -> tuple[ChatTurn, Iterator[str]]:
        turn = ChatTurn(prepared.session_id, truncated=prepared.cut)
        keep = keep_loaded or self._gateway.session_active
        return turn, self._generate(turn, prepared, keep)

    def _target(self, role: str) -> ChatTarget | None:
        """The route decided once per turn; ``None`` lets the stream raise the usual error."""
        try:
            return self._gateway.target(role)
        except (ChatBlockedError, NoChatModelError):
            return None

    def finish_rerank(self, prepared: "PreparedTurn") -> None:
        """Rerank the previewed passages (the user has agreed by now); answer from the best.

        The reply is built from the very passages that were previewed, in the new order; the
        retrieval is not run again. Safe to call early (a UI does, to show a "ranking" step
        before the wait): the stream then finds nothing left to do.
        """
        pending = prepared.rerank
        if pending is None:
            return
        prepared.rerank = None
        outcome = run_cloud_rerank(self.ctx, pending.plan)
        sources = sources_for(outcome.candidates, self.ctx.settings.chat)
        context = replace(pending.context, sources=sources, rerank=None)
        prepared.messages, prepared.cut, prepared.sources = self._prompt(
            prepared.session_id, prepared.user_text, context, True
        )
        prepared.ranked, prepared.used = outcome.ranked, len(sources)

    def _generate(self, turn: ChatTurn, prepared: "PreparedTurn", keep: bool) -> Iterator[str]:
        watch = Stopwatch()
        self.finish_rerank(prepared)
        watch.lap("cloud_rerank")
        turn.truncated, turn.ranked, turn.used = prepared.cut, prepared.ranked, prepared.used
        turn.sources = prepared.sources
        if prepared.retrieved and not prepared.sources:  # as in Ask: no model call, no cost
            turn.reply, turn.not_found = NOT_FOUND, True
            self._keep(turn, prepared.user_text)
            yield NOT_FOUND
            return
        stream = self._gateway.stream(
            prepared.messages, prepared.role, session=keep, target=prepared.target
        )
        parts: list[str] = []
        try:
            for chunk in stream:
                if chunk.notice:
                    turn.notice = chunk.notice
                if chunk.text:
                    if not parts:
                        watch.lap("first_token")  # includes any model load or network wait
                    parts.append(chunk.text)
                    yield chunk.text
        finally:
            self._log_timings(prepared, watch, bool(parts))
            turn.reply = "".join(parts).strip()
            if turn.sources:
                turn.not_found = turn.reply.startswith(NOT_FOUND)
                turn.cited, turn.invalid_citations = cited_sources(turn.reply, turn.sources)
            if turn.reply:  # a cut-off reply is still kept so the conversation stays coherent
                self._keep(turn, prepared.user_text)

    @staticmethod
    def _log_timings(prepared: "PreparedTurn", watch: Stopwatch, answered: bool) -> None:
        """One line per turn: where the time went (preparing, then sending, then writing)."""
        watch.lap("writing" if answered else "no_reply")
        stages = {**prepared.timings, **watch.stages}
        total = sum(prepared.timings.values()) + watch.total_ms
        logger.info(
            "chat: turn timings",
            extra={
                **log_fields(stages, total),
                "local": prepared.target is None or prepared.target.local,
            },
        )

    def _keep(self, turn: ChatTurn, user_text: str) -> None:
        """Store the exchange in the session and tell the hooks."""
        state = self.ctx.state
        state.add_message(turn.session_id, "user", user_text)
        state.add_message(turn.session_id, "assistant", turn.reply)
        cited = tuple(dict.fromkeys(source.path for source in turn.cited))
        hooks.emit(hooks.Answered("chat", user_text, turn.reply, cited))

    def recent_sessions(self, limit: int = _RECENT_SESSIONS) -> list[SessionSummary]:
        """The newest conversations first, with how many messages each holds."""
        state = self.ctx.state
        return [
            SessionSummary(s.id, s.title, s.updated_at, len(state.messages(s.id)))
            for s in state.sessions(limit)
        ]

    def stream(self, params: SkillInput) -> Iterator[str]:
        assert isinstance(params, ChatInput)
        if params.list_sessions:
            yield self.render(self.recent_sessions())
            return
        turn, deltas = self.turn(params)
        yield from deltas
        yield turn.footer() + "\n\n" + " ".join([*turn.notes(), f"[session {turn.session_id}]"])

    def run(self, params: SkillInput) -> ChatTurn | list[SessionSummary]:
        assert isinstance(params, ChatInput)
        if params.list_sessions:
            return self.recent_sessions()
        turn, deltas = self.turn(params)
        for _ in deltas:
            pass
        return turn

    def render(self, output: object) -> str:
        if isinstance(output, list):
            lines = [s.line() for s in output if isinstance(s, SessionSummary)]
            return "\n".join(lines) if lines else "no chat sessions yet"
        assert isinstance(output, ChatTurn)
        return output.reply
