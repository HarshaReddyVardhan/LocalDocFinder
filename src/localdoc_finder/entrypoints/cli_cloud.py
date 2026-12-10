"""``ldf keys`` and ``ldf cloud``: configure cloud providers without editing files by hand.

Settings go to ``settings.toml``; API keys go to Windows Credential Manager and are never
echoed, logged or written anywhere else.
"""

import argparse
import getpass
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from localdoc_finder.application.health import month_start
from localdoc_finder.application.ports.providers import ProviderError
from localdoc_finder.application.settings import Settings
from localdoc_finder.domain.cloud_presets import PRESETS
from localdoc_finder.domain.errors import LdfError
from localdoc_finder.domain.models.catalog import ROLES
from localdoc_finder.entrypoints.cli_common import EXIT_OK, Command, Console, Printer, add_command
from localdoc_finder.infrastructure.secrets import KeyringStore, KeyStore
from localdoc_finder.infrastructure.settings_io import set_setting
from localdoc_finder.infrastructure.store.sqlite import StateDb

if TYPE_CHECKING:
    from localdoc_finder.infrastructure.providers.openai_compat import OpenAICompatibleProvider

POLICIES = ("local", "cloud", "auto")
ProviderFactory = Callable[[str, Settings, str], "OpenAICompatibleProvider"]


class CloudCommandError(LdfError, RuntimeError):
    """Bad arguments to a cloud command."""


def register(sub: "argparse._SubParsersAction[argparse.ArgumentParser]") -> tuple[Command, ...]:
    """Add the ``keys`` and ``cloud`` parsers; neither needs the model server (no model calls)."""
    keys_command = Command("keys", _run_keys, needs_model_server=False)
    cloud_command = Command("cloud", _run_cloud, needs_model_server=False)
    keys = add_command(
        sub, keys_command, description="store API keys in Windows Credential Manager"
    )
    keys_sub = keys.add_subparsers(dest="keys_command", required=True)
    set_cmd = keys_sub.add_parser("set", help="store a key (prompted; never shown)")
    set_cmd.add_argument("provider")
    set_cmd.add_argument("--stdin", action="store_true", help="read the key from standard input")
    keys_sub.add_parser("status", help="which providers have a stored key")
    delete = keys_sub.add_parser("delete", help="remove a stored key")
    delete.add_argument("provider")

    cloud = add_command(sub, cloud_command, description="configure cloud providers and routing")
    cloud_sub = cloud.add_subparsers(dest="cloud_command", required=True)
    add = cloud_sub.add_parser("add", help="add or update an OpenAI-compatible provider")
    add.add_argument("name")
    add.add_argument("--preset", choices=sorted(PRESETS), help="fills in the base URL and quirks")
    add.add_argument("--base-url", help="e.g. https://openrouter.ai/api/v1 (default: the preset's)")
    add.add_argument("--label", help="display name")
    add.add_argument("--model", action="append", metavar="ROLE=MODEL", help="model for a role")
    add.add_argument("--use", action="store_true", help="make it the active provider")
    route = cloud_sub.add_parser("route", help="set the routing policy for roles")
    route.add_argument("assignment", nargs="+", metavar="ROLE=local|cloud|auto")
    budget = cloud_sub.add_parser("budget", help="monthly spend limit in USD (or 'off')")
    budget.add_argument("amount")
    cloud_sub.add_parser("status", help="providers, routing, budget and spend this month")
    models = cloud_sub.add_parser("models", help="list the chat models a provider offers")
    models.add_argument("name")
    models.add_argument(
        "--embeddings",
        action="store_true",
        help="list the embedding models instead (for: ldf models --embedder MODEL --provider NAME)",
    )
    return keys_command, cloud_command


# The parser builder under its old name: other tests build the cloud parsers on their own.
add_cloud_parsers = register


def _run_keys(args: argparse.Namespace, settings: Settings, console: Console) -> int:
    return run_keys(args, settings, KeyringStore(), console.out)


def _run_cloud(args: argparse.Namespace, settings: Settings, console: Console) -> int:
    return run_cloud(args, settings, KeyringStore(), console.out)


def _split(assignment: str) -> tuple[str, str]:
    key, separator, value = assignment.partition("=")
    if not separator or not key or not value:
        raise CloudCommandError(f"expected ROLE=VALUE, got {assignment!r}")
    return key, value


def run_keys(
    args: argparse.Namespace,
    settings: Settings,
    store: KeyStore,
    out: Printer,
    *,
    read_secret: Callable[[str], str] = getpass.getpass,
    read_stdin: Callable[[], str] = lambda: input(),  # noqa: PLW0108
) -> int:
    command: str = args.keys_command
    if command == "set":
        key = read_stdin() if args.stdin else read_secret(f"API key for {args.provider}: ")
        store.set(args.provider, key)
        out(f"stored the key for {args.provider}")
    elif command == "delete":
        store.delete(args.provider)
        out(f"removed the key for {args.provider}")
    else:
        names = sorted(settings.cloud.providers)
        if not names:
            out("no cloud providers configured (see: ldf cloud add)")
        for name in names:
            marker = "key stored" if store.get(name) else "NO KEY"
            active = " (active)" if settings.cloud.active == name else ""
            out(f"{name}{active}: {marker}")
    return EXIT_OK


def run_cloud(
    args: argparse.Namespace,
    settings: Settings,
    store: KeyStore,
    out: Printer,
    *,
    make_provider: ProviderFactory | None = None,
) -> int:
    path = settings.settings_path()
    command: str = args.cloud_command
    if command == "add":
        _add(args, path, out)
    elif command == "models":
        _models(
            args.name,
            settings,
            store,
            out,
            make_provider or _default_provider,
            embeddings=args.embeddings,
        )
    elif command == "route":
        _route(args.assignment, path, out)
    elif command == "budget":
        _budget(args.amount, path, out)
    else:
        _status(settings, store, out)
    return EXIT_OK


def _add(args: argparse.Namespace, path: Path, out: Printer) -> None:
    preset = PRESETS[args.preset or "custom"]
    base_url = args.base_url or preset.base_url
    if not base_url:
        raise CloudCommandError("give --base-url, or --preset to use a service's own address")
    base = ["cloud", "providers", args.name]
    set_setting(path, [*base, "base_url"], base_url)
    if args.preset:
        set_setting(path, [*base, "preset"], args.preset)
    label = args.label or (preset.label if args.preset else "")
    if label:
        set_setting(path, [*base, "label"], label)
    for assignment in args.model or []:
        role, model = _split(assignment)
        if role not in ROLES:
            raise CloudCommandError(f"unknown role {role!r}")
        set_setting(path, [*base, "models", role], model)
    if args.use:
        set_setting(path, ["cloud", "active"], args.name)
    out(f"saved provider {args.name}; store its key with: ldf keys set {args.name}")


def _default_provider(name: str, settings: Settings, key: str) -> "OpenAICompatibleProvider":
    from localdoc_finder.infrastructure.providers.openai_compat import OpenAICompatibleProvider

    return OpenAICompatibleProvider(name, settings.cloud.providers[name], key)


def _models(
    name: str,
    settings: Settings,
    store: KeyStore,
    out: Printer,
    make_provider: ProviderFactory,
    *,
    embeddings: bool = False,
) -> None:
    if name not in settings.cloud.providers:
        raise CloudCommandError(f"no provider named {name!r} (see: ldf cloud status)")
    key = store.get(name)
    if not key:
        raise CloudCommandError(f"no key stored for {name}; run: ldf keys set {name}")
    provider = make_provider(name, settings, key)
    try:
        models = provider.list_embedding_models() if embeddings else provider.list_models()
    except ProviderError as exc:
        raise CloudCommandError(str(exc)) from exc
    if embeddings and not models:
        out(f"{name} does not offer embedding models")
    for info in models:
        price = provider.price(info.name)
        context = f"  {info.context_length // 1000}k ctx" if info.context_length else ""
        cost = f"  ${price[0]:g} / ${price[1]:g} per 1M" if price else ""
        out(f"{info.name}{context}{cost}")
    out(f"{len(models)} models")


def _route(assignments: list[str], path: Path, out: Printer) -> None:
    for assignment in assignments:
        role, policy = _split(assignment)
        if role not in ROLES:
            raise CloudCommandError(f"unknown role {role!r}")
        if policy not in POLICIES:
            raise CloudCommandError(f"policy must be one of {', '.join(POLICIES)}")
        set_setting(path, ["cloud", "routing", role], policy)
        out(f"{role} -> {policy}")


def _budget(amount: str, path: Path, out: Printer) -> None:
    if amount.lower() == "off":
        set_setting(path, ["cloud", "monthly_budget_usd"], None)
        out("monthly budget removed")
        return
    try:
        value = float(amount.lstrip("$"))
    except ValueError as exc:
        raise CloudCommandError(f"budget must be a number or 'off', got {amount!r}") from exc
    set_setting(path, ["cloud", "monthly_budget_usd"], value)
    out(f"monthly budget set to ${value:.2f}")


def _status(settings: Settings, store: KeyStore, out: Printer) -> None:
    cloud = settings.cloud
    out(f"active provider : {cloud.active or '(none: everything stays local)'}")
    for name, provider in sorted(cloud.providers.items()):
        key = "key stored" if store.get(name) else "NO KEY"
        models = ", ".join(f"{r}={m}" for r, m in provider.models.items()) or "no models set"
        out(f"  {name}: {provider.base_url} [{key}] {models}")
    routing = ", ".join(f"{r}={p}" for r, p in sorted(cloud.routing.items())) or "all local"
    out(f"routing         : {routing}")
    with StateDb(settings.storage.data_dir) as state:
        spent = state.spend_since(month_start(_now()))
    budget = f" of ${cloud.monthly_budget_usd:.2f}" if cloud.monthly_budget_usd else ""
    out(f"spend this month: ${spent:.4f}{budget}")


def _now() -> float:
    import time

    return time.time()
