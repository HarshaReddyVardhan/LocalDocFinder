"""``ldf compare``: your own instruction over any number of files and pasted texts.

    ldf compare -p "Which offer is better for me?" offer_a.pdf offer_b.pdf
    ldf compare -p "List the differences" v1.docx --text "Email=Please change the date"

Hand-written (not generated from the skill's input model) because files, labelled texts and the
instruction do not fit the one-positional shape of the generated commands.
"""

import argparse

from pydantic import ValidationError

from localdoc_finder.application.llm.cloud import CloudContext
from localdoc_finder.application.llm.gateway import ChatBlockedError, NoChatModelError
from localdoc_finder.application.ports.providers import ProviderError
from localdoc_finder.application.settings import Settings
from localdoc_finder.application.skills.compare import (
    CompareError,
    CompareInput,
    CompareSkill,
    CompareSource,
    Progress,
)
from localdoc_finder.entrypoints import runtime
from localdoc_finder.entrypoints.cli_common import (
    EXIT_ERROR,
    EXIT_OK,
    EXIT_USAGE,
    Command,
    Console,
    Printer,
    add_command,
)
from localdoc_finder.infrastructure.store.sqlite import StateDb

TEXT_SEPARATOR = "="
_ERROR_PREFIX = "Value error, "


def register(sub: "argparse._SubParsersAction[argparse.ArgumentParser]") -> tuple[Command, ...]:
    """Add the ``compare`` parser; the command is found again through ``args.ldf_command``."""
    compare = Command("compare", _run)
    command = add_command(
        sub, compare, description="compare any number of files or texts by your own instruction"
    )
    command.add_argument(
        "-p",
        "--prompt",
        dest="instruction",
        required=True,
        metavar="INSTRUCTION",
        help="what you want, e.g. 'Which offer is better for me?'",
    )
    command.add_argument("files", nargs="*", metavar="FILE", help="documents to compare")
    command.add_argument(
        "--text",
        action="append",
        default=[],
        metavar="LABEL=TEXT",
        help="pasted text to compare, with a name for citations (repeat for more)",
    )
    command.add_argument(
        "--cloud-ok",
        action="store_true",
        default=argparse.SUPPRESS,  # keep the value given before the command name
        help="allow this command to send (masked) text to the configured cloud provider",
    )
    return (compare,)


def sources_from(args: argparse.Namespace) -> list[CompareSource]:
    """Files first, then the labelled texts, in the order given."""
    sources = [CompareSource(path=path) for path in args.files]
    for item in args.text:
        label, separator, text = item.partition(TEXT_SEPARATOR)
        if not separator:
            raise ValueError(f"--text needs LABEL{TEXT_SEPARATOR}TEXT, got {item[:40]!r}")
        sources.append(CompareSource(text=text, label=label.strip() or None))
    return sources


def _usage_problems(exc: ValidationError) -> list[str]:
    return [e["msg"].removeprefix(_ERROR_PREFIX) for e in exc.errors(include_input=False)]


def _run(args: argparse.Namespace, settings: Settings, console: Console) -> int:
    return run_compare(args, settings, console.emit, console.err)


def run_compare(
    args: argparse.Namespace,
    settings: Settings,
    emit: Printer,
    err: Printer,
) -> int:
    """Stream the answer through ``emit`` and the steps and problems through ``err``."""
    try:
        params = CompareInput(instruction=args.instruction, sources=sources_from(args))
    except ValidationError as exc:
        for problem in _usage_problems(exc):
            err(f"ldf compare: {problem}")
        return EXIT_USAGE
    except ValueError as exc:
        err(f"ldf compare: {str(exc).removeprefix(_ERROR_PREFIX)}")
        return EXIT_USAGE
    with StateDb(settings.storage.data_dir) as state:
        ctx = runtime.build_skill_context(settings, state)
        if getattr(args, "cloud_ok", False):
            cloud = ctx.extras.get("cloud")
            if isinstance(cloud, CloudContext):
                cloud.consent.grant()  # the flag is the consent: this one command, nothing else
        try:
            run = CompareSkill(ctx).prepare(params)
            for piece in run.deltas():
                if isinstance(piece, Progress):
                    err(piece.text)
                else:
                    emit(piece)
        except (CompareError, ChatBlockedError, NoChatModelError, ProviderError) as exc:
            err(f"ldf compare: {exc}")
            return EXIT_ERROR
        emit(run.footer() + "\n")
    return EXIT_OK
