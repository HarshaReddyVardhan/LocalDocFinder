"""Command line front-end: ``ldf <skill> ...``, ``ldf index``, ``ldf models``, ``ldf setup``, ...

Skill commands are generated from the skill registry, so a new skill appears here without
editing this file.
"""

import argparse
import logging
import sys
import types
import typing
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from pydantic.fields import FieldInfo

from localdoc_finder.application.doctor import format_checks, run_doctor
from localdoc_finder.application.evaluation.spec import EvalSpec, EvaluationError, load_spec
from localdoc_finder.application.evaluation.sweep import format_sweep
from localdoc_finder.application.features import enabled_features, is_enabled
from localdoc_finder.application.health import collect_health, format_health
from localdoc_finder.application.llm.cloud import CloudContext
from localdoc_finder.application.llm.gateway import LlmGateway
from localdoc_finder.application.models.manager import ModelChangeError, ModelManager
from localdoc_finder.application.models.registry import ModelRegistry
from localdoc_finder.application.models.report import format_report
from localdoc_finder.application.ports.providers import ProviderError
from localdoc_finder.application.ports.store import StateStore
from localdoc_finder.application.power import PowerGate
from localdoc_finder.application.search.rerank import Reranker
from localdoc_finder.application.settings import DATA_DIR_NAME, Settings, SettingsError
from localdoc_finder.application.setup.flow import SetupError
from localdoc_finder.application.setup.ollama_install import OllamaState
from localdoc_finder.application.setup.plan import SetupPlanError
from localdoc_finder.application.skills.base import Skill, load_skills
from localdoc_finder.domain.models.catalog import ROLE_CHAT
from localdoc_finder.domain.models.residency import MemoryPlan, PlacementChoice
from localdoc_finder.entrypoints import (
    cli_cloud,
    cli_compare,
    cli_setup,
    mcp_server,
    runtime,
    watcher,
    worker,
)
from localdoc_finder.entrypoints.cli_cloud import CloudCommandError
from localdoc_finder.entrypoints.cli_common import (
    EXIT_ERROR,
    EXIT_OK,
    EXIT_USAGE,
    Command,
    Console,
    add_command,
    args_and_settings,
    err,
    out,
    settings_only,
)
from localdoc_finder.entrypoints.evaluation import (
    Evaluator,
    format_answers,
    format_calibration,
    format_results,
)
from localdoc_finder.infrastructure.extractors.ocr import WindowsOcr
from localdoc_finder.infrastructure.logging_setup import configure_logging
from localdoc_finder.infrastructure.providers.ollama import OllamaProvider
from localdoc_finder.infrastructure.providers.ollama_service import ensure_ollama_running
from localdoc_finder.infrastructure.secrets import KeyStoreError
from localdoc_finder.infrastructure.settings_io import FileSettingsWriter, load_settings
from localdoc_finder.infrastructure.store.sqlite import StateDb
from localdoc_finder.infrastructure.windows.autostart import Autostart, AutostartError
from localdoc_finder.infrastructure.windows.hardware import probe_hardware, probe_load

logger = logging.getLogger("cli")

DOCS_LIMIT = 50


def _unwrap(annotation: object) -> object:
    """``int | None`` -> ``int``."""
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        return args[0] if len(args) == 1 else annotation
    return annotation


def add_input_arguments(
    parser: argparse.ArgumentParser, fields: dict[str, FieldInfo], positional: str | None
) -> None:
    """Turn a skill's pydantic input model into argparse arguments."""
    for name, info in fields.items():
        help_text = info.description or ""
        if name == positional:  # optional when the field has a default (e.g. chat --list-...)
            parser.add_argument(name, nargs="+" if info.is_required() else "*", help=help_text)
            continue
        flag = "--" + name.replace("_", "-")
        kind = _unwrap(info.annotation)
        if kind is bool:
            parser.add_argument(
                flag, dest=name, action=argparse.BooleanOptionalAction, default=None, help=help_text
            )
        elif typing.get_origin(kind) is list:
            parser.add_argument(flag, dest=name, nargs="*", default=None, help=help_text)
        elif kind in (int, float, str):
            parser.add_argument(
                flag,
                dest=name,
                type=kind,
                default=None,
                required=info.is_required(),
                help=help_text,
            )
        else:
            raise ValueError(f"unsupported input field type for --{name}: {kind!r}")


def collect_input(
    args: argparse.Namespace, fields: dict[str, FieldInfo], positional: str | None
) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for name in fields:
        value = getattr(args, name, None)
        if value is None or (name == positional and not value):
            continue
        values[name] = " ".join(value) if name == positional else value
    return values


def run_skill(skill_cls: type[Skill], args: argparse.Namespace, settings: Settings) -> int:
    if not is_enabled(skill_cls.name, enabled_features(settings)):
        err(
            f"ldf {skill_cls.name} is not enabled. Turn it on in Settings > Features, "
            f"or run `ldf setup --features {skill_cls.name}` to also download its model."
        )
        return EXIT_USAGE
    fields = dict(skill_cls.Input.model_fields)
    try:
        params = skill_cls.Input(**collect_input(args, fields, skill_cls.cli_positional))
    except ValidationError as exc:
        problem = exc.errors(include_input=False)[0]
        err(f"ldf {skill_cls.name}: {problem['msg'].removeprefix('Value error, ')}")
        return EXIT_USAGE
    with StateDb(settings.storage.data_dir) as state:
        ctx = runtime.build_skill_context(settings, state)
        if getattr(args, "cloud_ok", False):
            cloud = ctx.extras.get("cloud")
            if isinstance(cloud, CloudContext):
                cloud.consent.grant()  # the flag is the consent: this one command, nothing else
        skill = skill_cls(ctx)
        stream = skill.stream(params)
        if stream is not None:
            for delta in stream:
                sys.stdout.write(delta)
            sys.stdout.write("\n")
            return EXIT_OK
        out(skill.render(skill.run(params)))
    return EXIT_OK


def build_manager(settings: Settings, state: StateStore) -> ModelManager:
    provider = runtime.build_provider(settings)
    registry = runtime.build_model_registry(settings, state, provider)
    return ModelManager(
        registry,
        provider,
        state,
        settings.settings_path(),
        indexed_files=state.manifest_count,
        settings_writer=FileSettingsWriter(),
        cloud_providers=settings.cloud.providers.keys,
    )


def cmd_models(settings: Settings, args: argparse.Namespace) -> int:
    with StateDb(settings.storage.data_dir) as state:
        manager = build_manager(settings, state)
        if args.pull:
            manager.pull(
                args.pull, lambda p: err(f"{p.status} {p.fraction:.0%}" if p.total else p.status)
            )
            out(f"pulled {args.pull}")
        for assignment in args.set or []:
            role, _, model = assignment.partition("=")
            manager.set_override(role, model or None)
            out(f"{role} -> {model or 'automatic'}")
        if args.provider and not args.embedder:
            raise ModelChangeError("--provider needs --embedder MODEL")
        if args.embedder:
            notice = manager.change_embedder(
                args.embedder, confirmed=args.yes, provider=args.provider
            )
            out(notice.message if notice else "already the embedder")
        manager.registry.refresh()
        for role in manager.drop_unsuitable_overrides():
            out(f"{role} -> automatic (the saved model cannot serve it)")
        out(format_report(manager.registry.report()))
        out(format_memory_plan(memory_plan_for(settings, manager.registry)))
    return EXIT_OK


def memory_plan_for(settings: Settings, registry: ModelRegistry) -> MemoryPlan:
    """The plan as the app would make it: chat counts as cloud only when routed there always."""
    cloud = settings.cloud
    chat_local = not (cloud.active and cloud.policy(ROLE_CHAT) == "cloud")
    return registry.memory_plan(
        chat_local=chat_local, choice=PlacementChoice(settings.models.placement)
    )


def format_memory_plan(plan: MemoryPlan) -> str:
    lines = ["", f"memory: {plan.summary()}"]
    lines += [f"  - {tip}" for tip in plan.advice()]
    return "\n".join(lines)


def cmd_eval(settings: Settings, args: argparse.Namespace) -> int:
    """Compare embedding models on your own queries (recall, precision, speed)."""
    if args.sweep and (args.ask or args.judge or args.calibrate):
        raise EvaluationError("--sweep tunes retrieval only; drop --ask, --judge and --calibrate")
    spec_path = Path(args.spec)
    spec = load_spec(spec_path)
    models = tuple(args.models) if args.models else spec.models
    if not models:
        raise EvaluationError("name at least one model with --models or in the spec")
    if args.corpus:
        spec = EvalSpec(tuple(Path(c) for c in args.corpus), spec.models, spec.queries)
    # The corpus was picked on purpose: index every kind of file in it, whatever the user's
    # file-type preset. Secret and blocked-folder rules still apply.
    settings = settings.model_copy(
        update={"scope": settings.scope.model_copy(update={"file_types": "everything"})}
    )

    def factory(model: str) -> OllamaProvider:
        return OllamaProvider(
            settings.embedding.model_copy(update={"model": model}), host=settings.ollama_host
        )

    if args.judge and not args.ask:
        raise EvaluationError("--judge needs --ask")

    def gateway_factory(state: StateStore, power: PowerGate) -> LlmGateway:
        provider = runtime.build_provider(settings)  # local only: no cloud router is attached
        registry = runtime.build_model_registry(settings, state, provider)
        # Temperature 0: answers must repeat run to run, or a change is lost in sampling noise.
        return LlmGateway(
            settings.chat.model_copy(update={"temperature": 0.0}),
            registry,
            provider,
            state,
            power,
            owner="eval",
            refresh_seconds=settings.models.refresh_seconds,
        )

    def reranker_factory(state: StateStore) -> Reranker | None:
        registry = runtime.build_model_registry(settings, state, runtime.build_provider(settings))
        return runtime.build_reranker(settings, registry)

    evaluator = Evaluator(
        settings,
        runtime.build_scope(settings),
        factory,
        settings.storage.data_dir / "eval",
        exclude=[spec_path],
        ocr=WindowsOcr(settings.images.ocr_max_dimension),
        gateway_factory=gateway_factory if args.ask else None,
        reranker_factory=reranker_factory if args.ask else None,
        judge=args.judge,
    )
    if args.sweep:
        for model in models:
            err(f"sweeping {model} ...")
            out(model)
            out(format_sweep(evaluator.sweep(model, spec, reuse=args.reuse)))
        return EXIT_OK
    results = []
    for model in models:
        err(f"evaluating {model} ...")
        results.append(evaluator.evaluate(model, spec, reuse=args.reuse))
    out(format_results(results))
    if args.ask:
        out("")
        out(format_answers(results))
    if args.calibrate:
        out("")
        out(format_calibration(results))
    return EXIT_OK if all(not r.error for r in results) else EXIT_ERROR


def cmd_mcp(settings: Settings) -> int:
    """stdout belongs to the MCP protocol, so logs go to stderr and the log file only."""
    configure_logging("mcp", runtime.log_dir(settings), "INFO")
    mcp_server.serve(settings)
    return EXIT_OK


def cmd_autostart(args: argparse.Namespace) -> int:
    enabled = args.state == "on"
    Autostart().apply(enabled)
    out("startup tasks registered" if enabled else "startup tasks removed")
    return EXIT_OK


def cmd_health(settings: Settings) -> int:
    provider = runtime.build_provider(settings)
    with StateDb(settings.storage.data_dir) as state:
        registry = runtime.build_model_registry(settings, state, provider)
        registry.refresh()
        store = runtime.open_read_only_store(settings, state)
        budget = settings.cloud.monthly_budget_usd
        snapshot = collect_health(
            state,
            store,
            registry,
            provider.loaded_models,
            hardware=probe_hardware(),
            load=probe_load(),
            budget_usd=budget,
        )
        out(format_health(snapshot))
    return EXIT_OK


def cmd_doctor(settings: Settings) -> int:
    provider = runtime.build_provider(settings)
    with StateDb(settings.storage.data_dir) as state:
        registry = runtime.build_model_registry(settings, state, provider)
        checks = run_doctor(
            settings,
            registry,
            probe_hardware(),
            WindowsOcr(settings.images.ocr_max_dimension),
            state=state,
        )
    out(format_checks(checks))
    return EXIT_OK if all(c.ok for c in checks) else EXIT_ERROR


def _skill_command(skill_cls: type[Skill]) -> Command:
    return Command(
        skill_cls.name, lambda args, settings, _console: run_skill(skill_cls, args, settings)
    )


def _run_worker(argv: Sequence[str]) -> int:
    """``ldf index``: the worker has its own options, so it gets the rest of the line as is."""
    return worker.main(list(argv))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ldf", description="Local search + chat-with-documents.")
    # argparse formats help with %, so the literal percent signs are doubled.
    parser.add_argument(
        "--data-dir", help=f"data directory (default %%LOCALAPPDATA%%\\{DATA_DIR_NAME})"
    )
    parser.add_argument(
        "--cloud-ok",
        action="store_true",
        help="allow this command to send (masked) text to the configured cloud provider",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for skill_cls in load_skills():
        if skill_cls.cli_custom:  # its command is added by hand below
            continue
        command = add_command(sub, _skill_command(skill_cls), description=skill_cls.description)
        add_input_arguments(command, dict(skill_cls.Input.model_fields), skill_cls.cli_positional)
    # Reached only through ``ldf --data-dir X index``: with ``index`` first, ``main`` hands over.
    add_command(
        sub,
        Command("index", lambda _args, _settings, _console: _run_worker([])),
        description="run the indexing worker now (ldf index --help for options)",
    )
    models = add_command(
        sub,
        Command("models", args_and_settings(cmd_models)),
        description="installed models, role choices and recommendations",
    )
    models.add_argument(
        "--pull", metavar="MODEL", help="download a model (e.g. the recommended one)"
    )
    models.add_argument(
        "--set", action="append", metavar="ROLE=MODEL", help="pin a role (empty clears)"
    )
    models.add_argument("--embedder", metavar="MODEL", help="switch the embedder (re-index needed)")
    models.add_argument(
        "--provider",
        metavar="NAME",
        help="with --embedder: run the model at this cloud provider (see: ldf cloud models "
        "NAME --embeddings); leave it out for a local Ollama model",
    )
    models.add_argument("--yes", action="store_true", help="confirm the re-index for --embedder")
    add_command(
        sub,
        Command("health", settings_only(cmd_health)),
        description="queue, VRAM, loaded models and cloud spend",
    )
    evaluate = add_command(
        sub,
        Command("eval", args_and_settings(cmd_eval)),
        description="compare embedding models (and, with --ask, answers) on your own queries",
    )
    evaluate.add_argument("--spec", default="eval/queries.yaml", help="queries file")
    evaluate.add_argument("--models", nargs="+", help="models to compare (default: the spec's)")
    evaluate.add_argument("--corpus", nargs="+", help="directories to index instead of the spec's")
    evaluate.add_argument("--reuse", action="store_true", help="reuse indexes from a previous run")
    evaluate.add_argument(
        "--calibrate",
        action="store_true",
        help="print cosine-similarity percentiles of true hits vs. negatives",
    )
    evaluate.add_argument(
        "--ask",
        action="store_true",
        help="also score generated answers: sources, facts, citations, 'Not found', latency",
    )
    evaluate.add_argument(
        "--judge",
        action="store_true",
        help="with --ask: score faithfulness with the local chat model (slow)",
    )
    evaluate.add_argument(
        "--sweep",
        action="store_true",
        help="retrieval only: compare ranking-weight combinations (not with --ask)",
    )
    cli_compare.register(sub)
    cli_cloud.register(sub)
    cli_setup.register(sub)
    autostart = add_command(
        sub,
        Command("autostart", lambda args, _s, _c: cmd_autostart(args), needs_model_server=False),
        description="start the watcher and tray app with Windows",
    )
    autostart.add_argument("state", choices=("on", "off"))
    add_command(
        sub,
        Command("mcp", settings_only(cmd_mcp)),
        description="serve search and ask to MCP clients over stdio",
    )
    add_command(
        sub,
        Command("doctor", settings_only(cmd_doctor), needs_model_server=False),
        description="check the environment and explain any problem",
    )
    add_command(
        sub,
        Command("status", settings_only(_status), needs_model_server=False),
        description="index and queue state",
    )
    docs = add_command(
        sub,
        Command("docs", args_and_settings(cmd_docs), needs_model_server=False),
        description="list the files that are indexed (searchable)",
    )
    docs.add_argument("contains", nargs="?", default="", help="only paths containing this text")
    docs.add_argument("--failed", action="store_true", help="only files that could not be indexed")
    docs.add_argument("--limit", type=int, default=DOCS_LIMIT, help="how many to show")
    return parser


# Order matters: subclasses (ModelChangeError, ProviderError) before their base RuntimeError.
_ERRORS: tuple[tuple[type[Exception], int, str], ...] = (
    (SettingsError, EXIT_USAGE, "settings error: {}"),
    (ProviderError, EXIT_ERROR, "model provider error: {}"),
    (ModelChangeError, EXIT_USAGE, "{}"),
    (CloudCommandError, EXIT_USAGE, "{}"),
    (EvaluationError, EXIT_USAGE, "{}"),
    (AutostartError, EXIT_ERROR, "{}"),
    (SetupPlanError, EXIT_USAGE, "{}"),
    (SetupError, EXIT_ERROR, "{}"),
    (KeyStoreError, EXIT_ERROR, "{}"),
    (RuntimeError, EXIT_ERROR, "{}"),  # skill-level errors, e.g. search disabled on battery
)


def _report(exc: Exception) -> int:
    for kind, code, template in _ERRORS:
        if isinstance(exc, kind):
            err(template.format(exc))
            return code
    raise exc


def main(argv: Sequence[str] | None = None) -> int:
    tokens = list(sys.argv[1:] if argv is None else argv)
    if tokens and tokens[0] == "index":  # hand the worker its options untouched
        return _run_worker(tokens[1:])
    args = build_parser().parse_args(argv)
    try:
        settings = load_settings()
        if args.data_dir:
            storage = settings.storage.model_copy(update={"data_dir": Path(args.data_dir)})
            # A different data folder carries its own settings file.
            settings = settings.model_copy(update={"storage": storage, "settings_file": None})
        configure_logging("cli", None, "WARNING")
        return _dispatch(args, settings)
    except tuple(kind for kind, _, _ in _ERRORS) as exc:
        return _report(exc)


def cmd_docs(settings: Settings, args: argparse.Namespace) -> int:
    """Which files are in the index: newest first, with a count of the rest."""
    with StateDb(settings.storage.data_dir) as state:
        files = state.manifest_list(args.contains, failed_only=args.failed, limit=args.limit)
        total, queued = state.manifest_count(), state.queue_size()
    for entry in files:
        stamp = datetime.fromtimestamp(entry.indexed_at).strftime("%Y-%m-%d %H:%M")
        mark = "FAILED " if entry.failed else ""
        out(f"{stamp}  {entry.size // 1024:>8} KB  {mark}{entry.path}")
    out("")
    out(f"shown: {len(files)}; indexed in total: {total}; waiting in the queue: {queued}")
    return EXIT_OK


def _status(settings: Settings) -> int:
    out(watcher.status(settings))
    return EXIT_OK


def _ensure_model_server(command: Command, settings: Settings) -> None:
    """Start Ollama when a command needs models and it is installed but stopped."""
    if not command.needs_model_server:
        return
    if ensure_ollama_running(settings.ollama_host) is not OllamaState.RUNNING:
        err("warning: Ollama is not running and could not be started; model calls will fail.")


def _dispatch(args: argparse.Namespace, settings: Settings) -> int:
    command: Command = args.ldf_command
    _ensure_model_server(command, settings)
    return command.run(args, settings, Console())


if __name__ == "__main__":
    sys.exit(main())
