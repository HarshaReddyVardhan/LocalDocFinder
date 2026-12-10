"""What every ``ldf`` command module shares: exit codes, writers and the command shape.

Each command module (``cli``, ``cli_cloud``, ``cli_compare``, ``cli_setup``) exposes
``register(sub) -> tuple[Command, ...]``. ``register`` adds the parsers and returns the commands
it added, and the parser carries its command in ``args.ldf_command``. ``cli.main`` dispatches
through that, so a new command is one registration with no table to keep in step.
"""

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass

from localdoc_finder.application.settings import Settings

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2

Printer = Callable[[str], None]


def out(text: str = "") -> None:
    """The CLI's only stdout writer (library code never prints)."""
    sys.stdout.write(text + "\n")


def emit(text: str) -> None:
    """Streamed answer text: written as it arrives, with no line break added."""
    sys.stdout.write(text)
    sys.stdout.flush()


def err(text: str) -> None:
    sys.stderr.write(text + "\n")


@dataclass(frozen=True)
class Console:
    """The three writers a command may use, injectable so a test can capture them."""

    out: Printer = out
    emit: Printer = emit
    err: Printer = err


Handler = Callable[[argparse.Namespace, Settings, Console], int]


@dataclass(frozen=True)
class Command:
    """One ``ldf`` sub-command: its name, its handler and what it needs from the machine."""

    name: str
    run: Handler
    # Declared here, next to the command, so a new command cannot be left off a hand-kept list.
    needs_model_server: bool = True


def add_command(
    sub: "argparse._SubParsersAction[argparse.ArgumentParser]",
    command: Command,
    *,
    description: str,
) -> argparse.ArgumentParser:
    """Add the command's parser and tie the command to it, so ``main`` can find its handler."""
    parser = sub.add_parser(command.name, help=description)
    parser.set_defaults(ldf_command=command)
    return parser


def settings_only(run: Callable[[Settings], int]) -> Handler:
    """Adapt a handler that needs nothing but the settings."""
    return lambda _args, settings, _console: run(settings)


def args_and_settings(run: Callable[[Settings, argparse.Namespace], int]) -> Handler:
    """Adapt a ``(settings, args)`` handler."""
    return lambda args, settings, _console: run(settings, args)
