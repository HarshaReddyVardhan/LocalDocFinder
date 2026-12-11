"""Compare: answer the user's own instruction over any number of documents.

The user writes what they want ("Which offer is better for me?", "List the differences") and adds
files or pasted text. When every document fits the model's context, one request carries them all,
each fenced and labelled. Otherwise each document is first reduced to the notes that matter for
the instruction (one request per document or per part of a long one), and one final request
compares the notes. That is what makes "any number of files" work on a small local model.

The answer cites documents by label, like ``[offer_b.pdf]``. Files under the never-send rules are
refused for a cloud request, by name, never silently left out.
"""

import logging
import threading
from collections.abc import Generator, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from localdoc_finder.application.documents import DocumentError, DocumentLoader
from localdoc_finder.application.llm.gateway import ChatTarget, LlmGateway
from localdoc_finder.application.ports.providers import Message
from localdoc_finder.application.skills.ask import gateway_of
from localdoc_finder.application.skills.base import (
    UI_PANEL,
    Skill,
    SkillContext,
    SkillInput,
    register_skill,
)
from localdoc_finder.application.skills.never_send import is_never_send
from localdoc_finder.domain import hooks
from localdoc_finder.domain.errors import LdfError
from localdoc_finder.domain.models.catalog import ROLE_CHAT
from localdoc_finder.domain.prompts.compare_plan import (
    CLOUD_PARALLEL_CALLS,
    LOCAL_PARALLEL_CALLS,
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
from localdoc_finder.domain.prompts.prompt_safety import fence_for
from localdoc_finder.domain.prompts.tokens import estimate_tokens, fit_to_budget
from localdoc_finder.domain.stopwatch import Stopwatch, log_fields

logger = logging.getLogger(__name__)

MIN_SOURCES = 2
PLAN_SINGLE = "single"
PLAN_MAP_REDUCE = "map-reduce"
NO_NOTES = "(nothing in this document matters for the instruction)"
ANSWER_SYSTEM = (
    "You are a careful analyst working with the user's own documents. Do what the user's "
    "instruction asks, using only the documents below; if something is not in them, say so "
    "instead of guessing. Cite documents by writing their label in square brackets exactly as "
    "given, for example [offer_b.pdf], next to each claim you take from them."
)
NOTES_SYSTEM = (
    "You are a careful analyst. The documents below were too long to send whole, so each was "
    "first reduced to notes about the user's instruction. Do what the instruction asks, using "
    "only these notes; if something is not in them, say so instead of guessing. Cite documents "
    "by writing their label in square brackets exactly as given, for example [offer_b.pdf], "
    "next to each claim you take from them."
)
EXTRACT_SYSTEM = (
    "You prepare notes for a later comparison of several documents. Read the document below "
    "and write down only the facts, figures, dates, names, short quotes and positions that "
    "matter for the user's instruction. Do not compare and do not conclude. Keep exact numbers. "
    "Write at most {words} words."
)
CUT_NOTE = "\n[... notes shortened to fit the context ...]"


class CompareError(LdfError, RuntimeError):
    """The comparison cannot run; the message says why in plain words."""


class CompareSource(BaseModel):
    """One thing to compare: a file on disk, or text the user pasted (with a label)."""

    model_config = ConfigDict(frozen=True)

    path: str | None = None
    text: str | None = None
    label: str | None = None  # a name for pasted text; files are named after themselves

    @model_validator(mode="after")
    def _is_a_file_or_text(self) -> "CompareSource":
        if (self.path is None) == (self.text is None):
            raise ValueError("a source is either a file path or pasted text")
        if self.path is not None:
            target = Path(self.path)
            if not self.path.strip():
                raise ValueError("the file path is empty")
            if not target.exists():
                raise ValueError(f"{self.path} does not exist")
            if not target.is_file():
                raise ValueError(f"{self.path} is not a file")
        elif not (self.text or "").strip():
            raise ValueError("pasted text is empty")
        return self

    @property
    def key(self) -> str:
        """Identity for dropping duplicates: a path as Windows compares it; text is never one."""
        return path_key(self.path) if self.path is not None else f"text:{id(self)}"


class CompareInput(SkillInput):
    instruction: str = Field(description="What you want to know, in your own words")
    sources: list[CompareSource] = Field(description="Files or pasted texts to compare")

    @field_validator("instruction")
    @classmethod
    def _needs_an_instruction(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("write what you want to compare or find out")
        return value.strip()

    @field_validator("sources")
    @classmethod
    def _two_different_sources(cls, value: list[CompareSource]) -> list[CompareSource]:
        seen: set[str] = set()
        kept: list[CompareSource] = []
        for source in value:
            if source.key in seen:
                continue  # the same file added twice (case or separators differ) counts once
            seen.add(source.key)
            kept.append(source)
        if len(kept) < MIN_SOURCES:
            raise ValueError(f"add at least {MIN_SOURCES} different documents to compare")
        return kept


@dataclass(frozen=True)
class SourceInfo:
    """What is wrong with one source before sending anything (for a list row's warning)."""

    problem: str = ""  # it cannot be read; the reason
    never_send: bool = False  # it must not go to a cloud model


@dataclass(frozen=True)
class Citation:
    """A document the answer cited; ``path`` is ``None`` for pasted text (not openable)."""

    label: str
    path: str | None


@dataclass(frozen=True)
class Progress:
    """A step of the preparation, for a status line (never part of the answer)."""

    text: str


@dataclass
class CompareResult:
    answer: str = ""
    cited: list[Citation] = field(default_factory=list)
    plan: str = PLAN_SINGLE
    notice: str = ""  # the cloud failed and the local model answered
    cut: bool = False  # notes had to be shortened to fit


@dataclass(frozen=True)
class _Source:
    label: str
    text: str
    path: str | None


@dataclass(frozen=True)
class _MapJob:
    label: str
    messages: list[Message]


def _system_with(prompt: str, labelled: list[tuple[str, str]]) -> str:
    """``prompt``, the fence rule and the labelled texts, each wrapped in the same fence."""
    fence = fence_for(*(body for _, body in labelled))
    blocks = "\n\n".join(f"=== [{label}] ===\n{fence.wrap(body)}" for label, body in labelled)
    return f"{prompt}\n\n{fence.rule}\n\nDocuments:\n\n{blocks}"


class CompareRun:
    """One comparison in progress. ``preview_messages`` is exactly what a cloud request would
    carry; ``deltas()`` runs it, and ``result`` is complete afterwards."""

    def __init__(
        self,
        gateway: LlmGateway,
        target: ChatTarget,
        instruction: str,
        sources: list[_Source],
        budget_tokens: int,
        *,
        load_ms: int = 0,
    ) -> None:
        self._load_ms = load_ms  # time spent reading the documents, for the timing log
        self._gateway = gateway
        self._target = target
        self._instruction = instruction
        self._sources = sources
        self._budget = budget_tokens
        self.cloud = not target.local
        self.labels = [s.label for s in sources]
        self.plan = (
            PLAN_SINGLE
            if fits_in_one_request([s.text for s in sources], budget_tokens)
            else PLAN_MAP_REDUCE
        )
        self._stopped = threading.Event()
        self.result = CompareResult(plan=self.plan)
        self._map_jobs = self._build_map_jobs() if self.plan == PLAN_MAP_REDUCE else []
        self._answer_messages = self._single_messages() if self.plan == PLAN_SINGLE else []

    # ------------------------------------------------------------------ prompts
    def _single_messages(self) -> list[Message]:
        labelled = [(s.label, s.text) for s in self._sources]
        system = _system_with(ANSWER_SYSTEM, labelled)
        return [Message("system", system), Message("user", self._instruction)]

    def _build_map_jobs(self) -> list[_MapJob]:
        words = words_for(extract_tokens_per_document(len(self._sources), self._budget))
        prompt = EXTRACT_SYSTEM.format(words=words)
        jobs: list[_MapJob] = []
        for source in self._sources:
            windows = split_windows(source.text, self._budget)
            for number, window in enumerate(windows, 1):
                part = f" (part {number} of {len(windows)})" if len(windows) > 1 else ""
                system = _system_with(prompt, [(source.label + part, window)])
                question = f"Instruction the notes are for: {self._instruction}"
                jobs.append(
                    _MapJob(source.label, [Message("system", system), Message("user", question)])
                )
        return jobs

    def _notes_messages(self, notes: dict[str, str]) -> list[Message]:
        labelled = list(notes.items())
        system = _system_with(NOTES_SYSTEM, labelled)
        return [Message("system", system), Message("user", self._instruction)]

    @property
    def requests(self) -> int:
        """How many model requests this comparison makes."""
        return 1 if self.plan == PLAN_SINGLE else len(self._map_jobs) + 1

    def preview_messages(self) -> list[Message]:
        """What leaves for the cloud: the one request, or every extraction request in turn (the
        final request carries only the model's own notes, which are not known yet)."""
        if self.plan == PLAN_SINGLE:
            return list(self._answer_messages)
        return [message for job in self._map_jobs for message in job.messages]

    # ------------------------------------------------------------------ running
    @contextmanager
    def _model_session(self) -> Iterator[bool]:
        """A local map-reduce loads the model once for all its requests."""
        gateway = self._gateway
        if self.cloud or self.plan == PLAN_SINGLE:
            yield gateway.session_active
            return
        began = not gateway.session_active
        if began:
            gateway.begin_chat()
        try:
            yield True
        finally:
            if began:
                gateway.end_chat("compare finished")

    def _ask(self, messages: list[Message], keep: bool) -> Iterator[str]:
        watch = Stopwatch()
        stream = self._gateway.stream(messages, ROLE_CHAT, session=keep, target=self._target)
        first = True
        try:
            for chunk in stream:
                if self._stopped.is_set():  # Stop was pressed while this request was running
                    return
                if chunk.notice:
                    self.result.notice = chunk.notice
                if chunk.text:
                    if first:
                        watch.lap("first_token")
                        first = False
                    yield chunk.text
        finally:
            if isinstance(stream, Generator):
                stream.close()  # leaving early must end the model's stream, not leave it running
            logger.info(
                "compare: request done",
                extra={**log_fields(watch.stages, watch.total_ms), "local": not self.cloud},
            )

    def stop(self) -> None:
        """End the comparison as soon as the request in flight yields; safe from any thread."""
        self._stopped.set()

    def _extract(self, job: _MapJob, keep: bool) -> str:
        return "".join(self._ask(job.messages, keep)).strip()

    def _extract_all(self, keep: bool) -> Generator[Progress, None, dict[str, str]]:
        """Notes per document label; progress is reported as each request finishes."""
        notes: dict[str, list[str]] = {s.label: [] for s in self._sources}
        outputs: dict[int, str] = {}
        workers = LOCAL_PARALLEL_CALLS if not self.cloud else CLOUD_PARALLEL_CALLS
        total = len(self._map_jobs)
        pool = ThreadPoolExecutor(max_workers=workers)
        completed = False
        try:
            pending: dict[Future[str], int] = {}
            queue = list(enumerate(self._map_jobs))
            while queue or pending:
                while queue and len(pending) < workers:
                    index, job = queue.pop(0)
                    pending[pool.submit(self._extract, job, keep)] = index
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    index = pending.pop(future)
                    outputs[index] = future.result()
                    yield Progress(
                        f"reading {len(outputs)} of {total}: {self._map_jobs[index].label}"
                    )
            completed = True
        finally:
            if not completed:  # closed early or failed: end the requests still running
                self._stopped.set()
            pool.shutdown(wait=True, cancel_futures=True)
        for index, job in enumerate(self._map_jobs):
            notes[job.label].append(outputs[index] or NO_NOTES)
        return {label: "\n".join(parts) for label, parts in notes.items()}

    def _shortened(self, notes: dict[str, str]) -> dict[str, str]:
        cap = extract_tokens_per_document(len(notes), self._budget)
        capped = {label: fit_to_budget(note, cap)[0] for label, note in notes.items()}
        fitted, cut = shrink_to_share(capped, self._budget)
        self.result.cut = cut or any(len(capped[k]) < len(notes[k]) for k in notes)
        return fitted

    def deltas(self) -> Iterator[str | Progress]:
        """Progress steps while documents are read, then the answer as it is written."""
        result = self.result
        watch = Stopwatch()
        with self._model_session() as keep:
            watch.lap("model_load")  # a local map-reduce loads the model once; cloud: ~0
            if self.plan == PLAN_SINGLE:
                messages = self._answer_messages
            else:
                notes = yield from self._extract_all(keep)
                watch.lap("extract")
                if self._stopped.is_set():
                    return
                yield Progress("comparing the notes")
                messages = self._notes_messages(self._shortened(notes))
            parts: list[str] = []
            for text in self._ask(messages, keep):
                parts.append(text)
                yield text
        watch.lap("answer")
        logger.info(
            "compare: finished",
            extra={
                **log_fields(
                    {"load": self._load_ms, **watch.stages}, self._load_ms + watch.total_ms
                ),
                "requests": self.requests,
                "local": not self.cloud,
            },
        )
        result.answer = "".join(parts).strip()
        result.cited = self._citations(result.answer)
        if self._stopped.is_set():  # a cut-off answer is shown, but is not an answer to announce
            return
        hooks.emit(
            hooks.Answered(
                "compare",
                self._instruction,
                result.answer,
                tuple(c.path for c in result.cited if c.path),
            )
        )

    def _citations(self, answer: str) -> list[Citation]:
        by_label = {s.label: s.path for s in self._sources}
        return [Citation(label, by_label[label]) for label in self.labels if f"[{label}]" in answer]

    def notes(self) -> list[str]:
        """What the reader should know about how the answer was made."""
        result = self.result
        lines: list[str] = []
        if result.notice:
            lines.append(f"({result.notice})")
        if self.plan == PLAN_MAP_REDUCE:
            noun = "document was" if len(self._sources) == 1 else "documents were"
            lines.append(f"({len(self._sources)} {noun} too long to send whole: compared by notes)")
        if result.cut:
            lines.append("(some notes were shortened to fit the model's context)")
        return lines

    def footer(self) -> str:
        """Text after the answer: the notes, and the documents the answer cited."""
        result = self.result
        lines = self.notes()
        if result.cited:
            cited = [f"- [{c.label}]" + (f" {c.path}" if c.path else "") for c in result.cited]
            lines.append("Sources:\n" + "\n".join(cited))
        else:
            lines.append("(The answer cited no documents; treat it with caution.)")
        return "\n\n" + "\n".join(lines)


@register_skill("compare")
class CompareSkill(Skill):
    name = "compare"
    title = "Compare"
    description = "Compare any number of documents or pasted texts by your own instruction."
    Input = CompareInput
    roles = (ROLE_CHAT,)
    ui_hint = UI_PANEL
    cli_custom = True  # ``ldf compare -p "..." FILE... --text LABEL=TEXT`` is hand-written

    def __init__(self, ctx: SkillContext) -> None:
        super().__init__(ctx)
        self._gateway: LlmGateway = gateway_of(ctx)
        loader = ctx.extras.get("documents")
        if not isinstance(loader, DocumentLoader):
            raise RuntimeError("no document loader configured for this context")
        self._loader = loader

    def inspect(self, source: CompareSource) -> SourceInfo:
        """Whether ``source`` can be read, and whether it may go to a cloud model. Reads nothing."""
        if source.path is None:
            return SourceInfo()
        problem = self._loader.refusal(source.path) or ""
        never_send = is_never_send(self.ctx, source.path)
        return SourceInfo(problem, never_send)

    def _load(self, sources: list[CompareSource], labels: list[str]) -> list[_Source]:
        loaded: list[_Source] = []
        problems: list[str] = []
        for source, label in zip(sources, labels, strict=True):
            if source.path is None:
                loaded.append(_Source(label, source.text or "", None))
                continue
            try:
                document = self._loader.load(source.path)
            except DocumentError as exc:
                problems.append(str(exc))
                continue
            if not document.text.strip():
                problems.append(f"{Path(source.path).name} has no readable text")
                continue
            loaded.append(_Source(label, document.text, document.path))
        if problems:
            raise CompareError("cannot compare: " + "; ".join(problems))
        return loaded

    def _refuse_private(self, sources: list[CompareSource]) -> None:
        private = [
            Path(s.path).name
            for s in sources
            if s.path is not None and is_never_send(self.ctx, s.path)
        ]
        if private:
            names = ", ".join(private)
            verb = "is private and cannot" if len(private) == 1 else "are private and cannot"
            raise CompareError(
                f"{names} {verb} be sent to a cloud model; switch to the local model "
                "or remove them from the comparison"
            )

    def prepare(self, params: CompareInput) -> CompareRun:
        """Load every document and decide how it will be sent; nothing is generated yet.

        Raises ``CompareError`` for a file that cannot be read or that a cloud request may not
        carry, and the gateway's usual errors when no model can answer.
        """
        target = self._gateway.target(ROLE_CHAT)  # decided once: the privacy check is for it
        if not target.local:
            self._refuse_private(params.sources)
        labels = label_sources(
            [LabelInput(s.path, s.label) for s in params.sources],
        )
        watch = Stopwatch()
        sources = self._load(params.sources, labels)
        load_ms = watch.lap("load")
        budget = context_budget(target.local, self.ctx.settings.chat.num_ctx, params.instruction)
        logger.info(
            "compare: prepared",
            extra={
                "documents": len(sources),
                "tokens": sum(estimate_tokens(s.text) for s in sources),
                "budget": budget,
                "local": target.local,
                "load_ms": load_ms,
            },
        )
        return CompareRun(
            self._gateway, target, params.instruction, sources, budget, load_ms=load_ms
        )

    def stream(self, params: SkillInput) -> Iterator[str]:
        assert isinstance(params, CompareInput)
        run = self.prepare(params)
        for piece in run.deltas():
            if isinstance(piece, str):
                yield piece
        yield run.footer()

    def run(self, params: SkillInput) -> CompareResult:
        assert isinstance(params, CompareInput)
        run = self.prepare(params)
        for _ in run.deltas():
            pass
        return run.result

    def render(self, output: object) -> str:
        assert isinstance(output, CompareResult)
        return output.answer
