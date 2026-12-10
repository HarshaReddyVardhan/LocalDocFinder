from pathlib import Path

import pytest
from tests.core.conftest import Env

from localdoc_finder.application.ports.providers import ProviderError
from localdoc_finder.application.ports.store import CHUNKS, DOCUMENTS, INDEXING_PAUSED_KEY
from localdoc_finder.entrypoints import worker
from localdoc_finder.entrypoints.worker import WorkerOptions, WorkerParts, run_worker
from localdoc_finder.infrastructure.store.sqlite import StateDb

RESUME = (
    "Jane Doe\nSummary\nBackend engineer\nWork Experience\nBuilt payment systems in Python\n"
    "Education\nBSc Computer Science\nSkills\nPython SQL\nProjects\nSearch engine\n"
)


class FakeGate:
    """Allows ``allowed`` checks, then refuses with ``reason``."""

    def __init__(self, allowed: int | None = None, reason: str = "unplugged") -> None:
        self.allowed = allowed
        self.reason = reason
        self.calls: list[tuple[bool, bool]] = []

    def worker_may_continue(
        self, allow_battery: bool = False, respect_activity: bool = True
    ) -> tuple[bool, str]:
        self.calls.append((allow_battery, respect_activity))
        if self.allowed is not None and len(self.calls) > self.allowed:
            return False, self.reason
        return True, ""


class PausingGate(FakeGate):
    """The user presses Pause after ``pause_at`` checks."""

    def __init__(self, state: StateDb, pause_at: int) -> None:
        super().__init__()
        self._state = state
        self._pause_at = pause_at

    def worker_may_continue(
        self, allow_battery: bool = False, respect_activity: bool = True
    ) -> tuple[bool, str]:
        if len(self.calls) + 1 == self._pause_at:
            self._state.set_meta(INDEXING_PAUSED_KEY, "1")
        return super().worker_may_continue(allow_battery, respect_activity)


class Unloader:
    def __init__(self) -> None:
        self.count = 0

    def __call__(self) -> None:
        self.count += 1


def make_parts(
    env: Env, gate: FakeGate | None = None, unload: Unloader | None = None
) -> WorkerParts:
    return WorkerParts(
        settings=env.settings,
        state=env.state,
        store=env.store,
        embedder=env.embedder,
        extractors=env.extractors,
        projects=env.projects,
        scope=env.scope,
        classifier=env.classifier,
        gate=gate or FakeGate(),
        unload=unload or Unloader(),
    )


def write(env: Env, rel: str, content: str) -> str:
    path = env.root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return str(path)


def test_drains_the_queue_and_unloads_the_model(env: Env) -> None:
    for i in range(3):
        env.state.enqueue(write(env, f"f{i}.txt", f"file {i} content\n" * 20), delay=0)
    unload = Unloader()
    assert run_worker(make_parts(env, unload=unload), WorkerOptions()) == 0
    assert env.state.queue_size() == 0
    assert env.state.manifest_count() == 3
    assert env.store.count(CHUNKS) >= 3
    assert unload.count == 1


def test_debounced_items_wait_unless_now(env: Env) -> None:
    env.state.enqueue(write(env, "a.txt", "alpha text\n" * 20), delay=3600)
    run_worker(make_parts(env), WorkerOptions())
    assert env.state.queue_size() == 1
    run_worker(make_parts(env), WorkerOptions(now=True))
    assert env.state.queue_size() == 0


def test_does_not_start_on_battery(env: Env) -> None:
    env.state.enqueue(write(env, "a.txt", "alpha text\n" * 20), delay=0)
    unload = Unloader()
    gate = FakeGate(allowed=0)
    assert run_worker(make_parts(env, gate, unload), WorkerOptions()) == 0
    assert env.state.queue_size() == 1
    assert env.store.count(CHUNKS) == 0
    assert gate.calls == [(False, False)]
    assert unload.count == 0


def test_a_paused_worker_does_not_start(env: Env) -> None:
    env.state.enqueue(write(env, "a.txt", "alpha text " * 20), delay=0)
    env.state.set_meta(INDEXING_PAUSED_KEY, "1")
    unload = Unloader()
    assert run_worker(make_parts(env, FakeGate(), unload), WorkerOptions(now=True)) == 0
    assert env.state.queue_size() == 1
    assert env.store.count(CHUNKS) == 0


def test_pausing_mid_run_keeps_what_is_done_and_the_rest_queued(env: Env) -> None:
    env.settings = env.settings.model_copy(
        update={"chunking": env.settings.chunking.model_copy(update={"worker_batch_files": 1})}
    )
    for i in range(4):
        env.state.enqueue(write(env, f"f{i}.txt", f"file {i} content " * 20), delay=0)
    gate = PausingGate(env.state, pause_at=5)
    run_worker(make_parts(env, gate, Unloader()), WorkerOptions())
    done = env.state.manifest_count()
    assert 0 < done < 4
    assert env.state.queue_size() == 4 - done  # nothing lost: the rest waits for Start


def test_unplugging_mid_run_commits_progress_and_keeps_the_queue(env: Env) -> None:
    env.settings = env.settings.model_copy(
        update={"chunking": env.settings.chunking.model_copy(update={"worker_batch_files": 1})}
    )
    for i in range(4):
        env.state.enqueue(write(env, f"f{i}.txt", f"file {i} content\n" * 20), delay=0)
    unload = Unloader()
    # initial check + a few stop_checks pass, then power is lost
    gate = FakeGate(allowed=6)
    run_worker(make_parts(env, gate, unload), WorkerOptions())
    done = env.state.manifest_count()
    assert 0 < done < 4
    assert env.state.queue_size() == 4 - done
    assert unload.count == 1


def test_no_maintenance_after_stopping_for_battery(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[str] = []
    monkeypatch.setattr(env.store, "maintain", lambda: ran.append("maintain"))
    monkeypatch.setattr(worker.Indexer, "assign_version_groups", lambda _self: ran.append("groups"))
    for i in range(3):
        env.state.enqueue(write(env, f"g{i}.txt", f"file {i} content " * 40), delay=0)
    run_worker(make_parts(env, FakeGate(allowed=3)), WorkerOptions())
    assert env.state.queue_size() > 0  # it did stop early
    assert ran == []


def test_maintenance_runs_after_a_complete_pass(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[str] = []
    monkeypatch.setattr(env.store, "maintain", lambda: ran.append("maintain"))
    env.state.enqueue(write(env, "h.txt", "content " * 40), delay=0)
    run_worker(make_parts(env), WorkerOptions(now=True))
    assert ran == ["maintain"]


def test_allow_battery_and_activity_flags_reach_the_gate(env: Env) -> None:
    gate = FakeGate()
    run_worker(make_parts(env, gate), WorkerOptions(allow_battery=True, now=True))
    assert gate.calls[0] == (True, False)
    assert all(call == (True, False) for call in gate.calls)
    gate = FakeGate()
    run_worker(make_parts(env, gate), WorkerOptions())
    assert gate.calls[1:] and all(call == (False, True) for call in gate.calls[1:])


def test_path_option_scans_and_indexes_without_a_queue(env: Env) -> None:
    write(env, "one/a.txt", "alpha text\n" * 20)
    write(env, "two/b.txt", "bravo text\n" * 20)
    run_worker(make_parts(env), WorkerOptions(now=True, paths=(str(env.root / "one"),)))
    assert env.state.manifest_count() == 1
    assert env.state.get_meta(worker.LAST_RECONCILE_KEY) is None  # partial scans do not count


def test_reconcile_option_records_the_time(env: Env) -> None:
    write(env, "a.txt", "alpha text\n" * 20)
    run_worker(make_parts(env), WorkerOptions(now=True, reconcile=True))
    assert env.state.manifest_count() == 1
    assert env.state.get_meta(worker.LAST_RECONCILE_KEY) is not None


def test_interrupted_reconcile_is_not_recorded(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    import localdoc_finder.application.indexing.reconcile as reconcile_module

    monkeypatch.setattr(reconcile_module, "_CHECK_EVERY_FILES", 1)
    write(env, "a.txt", "alpha text\n" * 20)
    gate = FakeGate(allowed=1)  # passes the start check, then stops during the scan
    run_worker(make_parts(env, gate), WorkerOptions(reconcile=True))
    assert env.state.get_meta(worker.LAST_RECONCILE_KEY) is None


def test_provider_failure_returns_2_and_backs_off(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write(env, "a.txt", "alpha text\n" * 20)
    env.state.enqueue(path, delay=0)

    def boom(*_a: object, **_k: object) -> None:
        raise ProviderError("ollama down")

    monkeypatch.setattr(env.embedder, "embed", boom)
    unload = Unloader()
    assert run_worker(make_parts(env, unload=unload), WorkerOptions()) == worker.EXIT_PROVIDER
    assert env.state.claim(10) == []  # backed off for ten minutes
    assert env.state.queue_size() == 1
    assert unload.count == 1


def test_a_provider_outage_does_not_use_up_the_files_attempts(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write(env, "a.txt", "alpha text " * 20)
    env.state.enqueue(path, delay=0)

    def boom(*_a: object, **_k: object) -> None:
        raise ProviderError("ollama down")

    monkeypatch.setattr(env.embedder, "embed", boom)
    for _ in range(5):  # Ollama is down for five runs in a row
        run_worker(make_parts(env), WorkerOptions(now=True))
    assert env.state.manifest_get(path) is None  # not given up on: it was never the file's fault
    assert env.state.queue_size() == 1
    monkeypatch.undo()
    run_worker(make_parts(env), WorkerOptions(now=True))
    assert env.state.queue_size() == 0  # indexed once the server is back


def test_a_poisonous_batch_is_marked_failed_instead_of_looping(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write(env, "a.txt", "alpha text " * 20)
    env.state.enqueue(path, delay=0)

    def poison(*_a: object, **_k: object) -> None:
        raise RuntimeError("corrupt row")

    parts = make_parts(env)
    monkeypatch.setattr(worker.Indexer, "process", poison)
    assert run_worker(parts, WorkerOptions(now=True)) == 0  # the run ends cleanly
    assert env.state.claim(10, ignore_debounce=False) == []  # backed off, not re-extracted now


def test_limit_stops_after_n_files(env: Env) -> None:
    env.settings = env.settings.model_copy(
        update={"chunking": env.settings.chunking.model_copy(update={"worker_batch_files": 1})}
    )
    for i in range(4):
        env.state.enqueue(write(env, f"f{i}.txt", f"file {i} content\n" * 20), delay=0)
    run_worker(make_parts(env), WorkerOptions(limit=2))
    assert env.state.manifest_count() == 2


def test_version_groups_are_assigned_after_indexing(env: Env) -> None:
    for name in ("Resume_v1.txt", "Resume_final.txt"):
        env.state.enqueue(write(env, name, RESUME * 4), delay=0)
    run_worker(make_parts(env), WorkerOptions())
    groups = {r["version_group"] for r in env.store.scan(DOCUMENTS, ["version_group"])}
    assert len(groups) == 1
    assert "" not in groups


def test_empty_queue_is_a_clean_run(env: Env) -> None:
    unload = Unloader()
    assert run_worker(make_parts(env, unload=unload), WorkerOptions()) == 0
    assert unload.count == 1


class TestCli:
    def test_parse_args(self) -> None:
        args = worker.parse_args(
            [
                "--now",
                "--path",
                "a",
                "--path",
                "b",
                "--reconcile",
                "--allow-battery",
                "--limit",
                "3",
            ]
        )
        assert args.now
        assert args.path == ["a", "b"]
        assert args.limit == 3

    def test_main_runs_the_worker_with_overrides(
        self, env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: dict[str, object] = {}

        def fake_build(settings: object, _state: object, _gate: object) -> WorkerParts:
            seen["settings"] = settings
            return make_parts(env)

        monkeypatch.setattr(worker, "build_parts", fake_build)
        monkeypatch.setattr(worker, "build_gate", lambda _s, _st: FakeGate())
        monkeypatch.setattr(worker, "load_settings", lambda: env.settings)
        monkeypatch.setattr(worker, "configure_logging", lambda *_a, **_k: None)
        data_dir = tmp_path / "other-data"
        code = worker.main(["--now", "--model", "bge-m3", "--reindex", "--data-dir", str(data_dir)])
        assert code == 0
        settings = seen["settings"]
        assert settings.embedding.model == "bge-m3"  # type: ignore[attr-defined]
        assert settings.storage.data_dir == data_dir  # type: ignore[attr-defined]

    def test_second_worker_exits_quietly(self, env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
        from localdoc_finder.infrastructure.windows.process import single_instance

        monkeypatch.setattr(worker, "load_settings", lambda: env.settings)
        monkeypatch.setattr(worker, "configure_logging", lambda *_a, **_k: None)

        def must_not_build(*_args: object) -> WorkerParts:
            raise AssertionError("second worker must not start")

        monkeypatch.setattr(worker, "build_parts", must_not_build)
        with single_instance("worker", env.data_dir):
            assert worker.main([]) == 0

    def test_main_checks_the_gate_before_touching_the_model_server(
        self, env: Env, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def must_not_build(*_args: object) -> WorkerParts:
            raise AssertionError("the model server was used while on battery")

        monkeypatch.setattr(worker, "load_settings", lambda: env.settings)
        monkeypatch.setattr(worker, "configure_logging", lambda *_a, **_k: None)
        monkeypatch.setattr(worker, "build_gate", lambda _s, _st: FakeGate(allowed=0))
        monkeypatch.setattr(worker, "build_parts", must_not_build)
        assert worker.main([]) == 0

    def test_main_reports_an_unreachable_model_server(
        self, env: Env, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def down(*_args: object) -> WorkerParts:
            raise ProviderError("ollama unavailable")

        monkeypatch.setattr(worker, "load_settings", lambda: env.settings)
        monkeypatch.setattr(worker, "configure_logging", lambda *_a, **_k: None)
        monkeypatch.setattr(worker, "build_gate", lambda _s, _st: FakeGate())
        monkeypatch.setattr(worker, "build_parts", down)
        assert worker.main([]) == worker.EXIT_PROVIDER

    def test_a_half_built_worker_unloads_the_embedder(
        self, env: Env, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        unloaded: list[int] = []

        class Provider:
            def unload_embedder(self) -> None:
                unloaded.append(1)

        def boom(*_args: object) -> None:
            raise ProviderError("embed failed")

        monkeypatch.setattr(worker.runtime, "build_scope", lambda _s: env.scope)
        monkeypatch.setattr(worker.runtime, "build_provider", lambda _s: Provider())
        monkeypatch.setattr(worker.runtime, "open_store", lambda *_a: env.store)
        monkeypatch.setattr(worker.runtime, "build_extractors", lambda *_a: env.extractors)
        monkeypatch.setattr(worker.runtime, "build_projects", lambda *_a: env.projects)
        monkeypatch.setattr(worker.runtime, "load_prototypes", boom)
        with pytest.raises(ProviderError):
            worker.build_parts(env.settings, env.state, FakeGate())
        assert unloaded == [1]


def test_a_stop_request_ends_the_run_and_still_unloads(env: Env) -> None:
    from localdoc_finder.infrastructure.windows.process import clear_stop_request, request_stop

    env.state.enqueue(write(env, "s.txt", "stop me " * 40), delay=0)
    unload = Unloader()
    request_stop(env.settings.storage.data_dir)
    try:
        run_worker(make_parts(env, unload=unload), WorkerOptions(now=True))
    finally:
        clear_stop_request(env.settings.storage.data_dir)
    assert env.state.queue_size() == 1
    assert unload.count == 1


class TestModelOverride:
    def test_changing_the_model_from_the_command_line_needs_reindex(
        self, env: Env, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(worker, "load_settings", lambda: env.settings)
        monkeypatch.setattr(worker, "configure_logging", lambda *_a, **_k: None)
        monkeypatch.setattr(worker, "build_parts", lambda *_a: pytest.fail("must not start"))
        assert worker.main(["--model", "some-other-model"]) == worker.EXIT_USAGE

    def test_reindex_records_the_approval_for_that_model(
        self, env: Env, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from localdoc_finder.application.ports.store import EMBEDDER_APPROVED_KEY

        seen: list[str | None] = []

        def fake_build(settings: object, state: object, _gate: object) -> WorkerParts:
            seen.append(state.get_meta(EMBEDDER_APPROVED_KEY))  # type: ignore[attr-defined]
            return make_parts(env)

        monkeypatch.setattr(worker, "load_settings", lambda: env.settings)
        monkeypatch.setattr(worker, "configure_logging", lambda *_a, **_k: None)
        monkeypatch.setattr(worker, "build_gate", lambda _s, _st: FakeGate())
        monkeypatch.setattr(worker, "build_parts", fake_build)
        assert worker.main(["--model", "bge-m3", "--reindex"]) == 0
        assert seen == ["bge-m3"]

    def test_the_same_model_needs_no_flag(self, env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(worker, "load_settings", lambda: env.settings)
        monkeypatch.setattr(worker, "configure_logging", lambda *_a, **_k: None)
        monkeypatch.setattr(worker, "build_gate", lambda _s, _st: FakeGate())
        monkeypatch.setattr(worker, "build_parts", lambda *_a: make_parts(env))
        assert worker.main(["--model", env.settings.embedding.model]) == 0

    @pytest.mark.parametrize("newer_app", [False, True])
    def test_a_mismatched_index_ends_the_run_without_touching_it(
        self, env: Env, monkeypatch: pytest.MonkeyPatch, newer_app: bool
    ) -> None:
        from localdoc_finder.application.ports.store import IndexSchemaError, ModelMismatchError

        def mismatch(*_args: object) -> WorkerParts:
            if newer_app:
                raise IndexSchemaError("the index has schema version 9")
            raise ModelMismatchError("the index was built with another model")

        monkeypatch.setattr(worker, "load_settings", lambda: env.settings)
        monkeypatch.setattr(worker, "configure_logging", lambda *_a, **_k: None)
        monkeypatch.setattr(worker, "build_gate", lambda _s, _st: FakeGate())
        monkeypatch.setattr(worker, "build_parts", mismatch)
        assert worker.main([]) == worker.EXIT_MISMATCH
