# Architecture rewrite: parity inventory and target design

Status: Phases 1-3 are complete on branch `rewrite/enterprise-v2` (cut from `main` at `422a192`, v0.6.0 plus one fix). The layout in section 2 is implemented, with these differences: the ports live in `application/ports/` (`store.py`, `providers.py`, `settings.py`) rather than one `ports.py`; the settings schema is `application/settings.py` (with `application/settings_schema.py` for the Advanced tab) rather than a `settings/` package; the composition roots are `runtime.py`, `wiring.py` and `setup_wiring.py` in `entrypoints/`; and the tests are not yet mirrored to the new tree (most are still under `tests/core/`, with `tests/domain/` and `tests/application/` started).

## 0. Recommendation first

The codebase already follows most of what the rewrite asks for: a Qt-free `core/`, registries for extension, protocols at the provider boundary, pydantic-validated settings, `mypy --strict`, 115 test files with an 80% coverage floor. A literal ground-up rewrite of ~29k lines would throw away that tested behaviour and gain little.

So the rewrite is a **restructure in place, module by module**, with the existing test suite as the parity oracle:

1. Make the layering explicit (domain / application / infrastructure / entrypoints) and enforce it with an import contract in CI.
2. Break up the god objects (`SearchWindow`, `LlmGateway`, `ModelRegistry`, `Settings`, `CloudChatProvider`, `evaluation.py`).
3. Remove the duplication listed in section 5.
4. Introduce one error hierarchy and turn on the blind-except lint.
5. Fix the suspected bugs in section 6, each with a regression test first.

A module is "rewritten" when it sits in its target layer, its tests pass unchanged (or with import-path changes only), and the import contract holds. Behaviour changes are allowed only for the bugs in section 6, each documented in its commit.

## 1. Parity inventory

### 1.1 Entrypoints

| Entrypoint | Where | Notes |
| --- | --- | --- |
| `python -m localdoc_finder <app\|watcher\|worker\|setup\|selftest>` | `__main__.py:15-21` | Default `app`. Frozen build runs Velopack hooks first (`__main__.py:48-49`). |
| `LocalDocFinder.exe` (windowed), `ldf.exe` (console) | `packaging/localdoc_finder.spec:104-120` | Same dispatcher. |
| `ldf` console script | `pyproject.toml:41-42` | `cli:main`. Exit codes 0 ok, 1 error, 2 usage. Globals `--data-dir`, `--cloud-ok`. |
| `ldf search/ask/chat` | generated from the skill registry (`cli.py:345-407`) | `ask` only when `features.ask`. Skill input fields become `--kebab-case` flags. |
| `ldf compare -p ... FILE... [--text LABEL=TEXT]` | `cli_compare.py` | Hand-written (`cli_custom=True`). |
| `ldf index`, `models`, `health`, `status`, `doctor`, `docs`, `eval`, `setup`, `keys`, `cloud add/route/budget/status/models`, `autostart on\|off`, `mcp` | `cli.py`, `cli_cloud.py`, `cli_setup.py` | `index` passes through to `worker.main`. |
| MCP tools `search(query, limit=10, current_project, include_weak)`, `ask(question, limit)` | `mcp_server.py:170-192` | Read-only annotated; `ask` only when enabled; always `allow_cloud=False`; offline embedder (keyword only). |

### 1.2 Process model and IPC

- **App**: tray, global hotkey, popup, Settings, setup wizard on first run, update scheduler (30 s delay, hourly poll, daily check). Single instance.
- **Watcher**: windowless, always on, 10 s tick, watchdog events plus tree walk, reconcile every 6 h, failure backoff 600 s, launches the worker. Single instance.
- **Worker**: drains the queue, yields to user input, `--now --path --reconcile --reindex --limit`. Single instance.
- **IPC** has no sockets: shared SQLite `state.sqlite` (queue, manifest, meta, leases incl. `CHAT_LOCK`), `msvcrt` lock files, a `stop.request` file honoured when under 60 s old, the LanceDB folder, Ollama over HTTP.
- **Autostart**: Task Scheduler tasks "LocalDocFinder Watcher" and "LocalDocFinder Search" (at logon, limited, allowed on battery); legacy VectorEmbed tasks removed.
- **Updates**: Velopack. Hooks: after install register tasks; before update stop other instances (graceful, then terminate, then kill); after update re-register and start watcher; before uninstall unregister and stop. `ensure_data_folder` refuses to wipe unless `state.db` exists.

### 1.3 Configuration

- Precedence env > `settings.toml` > defaults. Env prefix `LDF_`, nested with `__`. `.env` read only from the data folder. Unknown TOML keys are an error. `schema_version = 7` with forward migrations.
- Data folder `%LOCALAPPDATA%\LocalDocFinderData`; override with `--data-dir` or `LDF_STORAGE__DATA_DIR`. Legacy VectorEmbed folders migrated.
- Sections and defaults are inventoried in `core/settings.py` (scope, power, idle, embedding, chunking, images, doctypes, models, features, chat, privacy, cloud, search, app, updates, storage). The rewrite keeps every field name, default and env name; `settings.toml` files written by 0.6.0 must load unchanged.
- API keys: Windows Credential Manager via `keyring`, service `LocalDocFinder` (old `VectorEmbed` migrated on read). Key text scrubbed from errors.
- Settings writes: file lock (10 s), atomic replace.

### 1.4 Storage

- **LanceDB** `<data>/lance`, schema version 3, stepwise resumable migrations, refuses newer. Tables `chunks` (vector, text, path, project, kind, source, ext, symbol, lines, page, `chunk_hash` BTree, `model_id`, mtime, `content_chars`, name, `search_text` FTS stemmed) and `documents` (`doc_vector`, path BTree, project, doc_type, title ≤120, full_text ≤20000, version_group, modified_at, model_id, FTS unstemmed). IVF_PQ index from 100k rows, rebuilt at 2x growth. Old versions cleaned after 1 h.
- **SQLite** `state.sqlite`, WAL, `BEGIN IMMEDIATE`, `user_version = 3`. Tables manifest, queue, meta, chat_sessions/chat_messages (400 per session), locks, models, model_capabilities, usage, search_history (50).
- Parity rule: a data folder from 0.6.0 opens without rebuild. Any schema change is a new migration step, never a reset.

### 1.5 Behaviour that must not change

Indexing:
- Battery gate: start needs AC stable for `ac_settle_seconds`; every batch re-checks AC. Idle gate: CPU quiet, no input, no fullscreen, no chat, GPU util, free VRAM.
- Validity order in `ScopePolicy.is_valid_file`: secret/noise first, then kind, protection, path rules, blocked root, `.gitignore`, symlink, zero bytes, cloud placeholder, size cap. Reparse points pruned. System paths never indexed, not overridable.
- Change detection: `(mtime_ns, size)` fast skip, else xxh3-128 hash; same hash only refreshes the manifest. Chunk vectors keyed by content hash (no path), so duplicates embed once.
- Secret tokens stripped from chunk text before embedding.
- Per-file soft failure: `ExtractError` is terminal; `PermissionError` retries; other errors count an attempt. Queue backoff 300 s, give up after 3 attempts, `FAILED_HASH` until the file changes.
- Reconcile: deletes first; orphan deletes only on full scan.
- Rebuild wipes index, manifest and queue; settings, chats and pins survive. Embedder change needs approval (`ModelMismatchError`).
- Never-send files get a zero vector (keyword-only).
- OCR: Windows OCR, 30 s timeout, 4000 px; scanned PDF pages at 200 DPI up to `max_scanned_pages`; repeated header/footer lines removed; pHash cache avoids repeat OCR.
- Doc types: rule score plus prototype bonus, threshold 0.4; versions grouped by 5-word shingles, Jaccard 0.9.

Query and LLM:
- Hybrid fusion `0.7 x scaled vector + 0.3 x bm25/top`; file score `best + 0.15 x second + 0.5 x name share + 1.0 exact name`, `x1.15` current project. Number terms add digit-only forms. Weak results shown last, never dropped. Similarity floors per embedder profile.
- Rerank blend `(1-b) x fused + b x verdict`; any failure keeps retrieval order. Local rerank never goes to the cloud.
- VRAM: models share the GPU only within 85% of VRAM; local chat only when embedder + chat + 3 GB fit; unknown size means not fit; CPU budget 50% RAM. Placements `BOTH_LOADED / EMBED_ON_CPU / SWAP / CLOUD_CHAT`. VRAM returns to 0 after work.
- One chat session at a time (`CHAT_LOCK`, one-shot lease 180 s); session start frees the embedder; unload on unplug, fullscreen, idle.
- Cloud-first roles when a provider is active and no routing chosen; explicit "local" wins; `runs_locally=False` forces cloud with no local fallback, blocked with "set up a cloud provider" when none.
- Consent: per request or per session; `ConsentRequiredError` never falls back to local. Budget reserved worst-case before the call; unknown price blocks when a budget is set.
- Every cloud chat call masks government/financial IDs (always) and optionally personal data; placeholders restored on the reply. Never-send files are refused in ask, chat, compare and cloud rerank.
- Routed cloud failures fall back to local with a notice, except consent and invalid-JSON errors.
- Prompt-injection fence: per-process random token, regenerated on collision, applied to every source block.
- Citations `[n]` validated; invalid ones reported in the footer.
- Search blocked on battery when configured; Ask embeds the query on CPU.
- Compare: one request when it fits, else map-reduce; 4 parallel extracts on cloud, 1 local.

## 2. Target architecture

Package name, CLI name, env prefix, data folder and pack ID stay as they are. Layers are subpackages of `localdoc_finder`:

```text
src/localdoc_finder/
  domain/          pure rules, no I/O, no third-party SDKs
    errors.py        LdfError hierarchy (section 3)
    scope/           validity rules, glob matching, protection, file kinds
    privacy/         detectors, masking, never-send policy
    ranking/         fusion, file scoring, relevance cuts, query terms, number terms
    models/          catalog types, fit, residency, placement decisions
    prompts/         rag packing, citations, fences, compare planning, token budget
    doctypes/        rule classifiers, version grouping
  application/     use cases; depend on domain + ports only
    ports.py         Protocols: ChatProvider, EmbedProvider, VectorStore, StateStore,
                     KeyStore, PowerProbe, ActivityProbe, Clock, Ocr, ContentSource
    indexing/        Indexer, reconcile, indexing control, queue policy
    skills/          search, ask, chat, compare (registered)
    llm/             routing (cloud router, consent, budget), session lease, fallback
    setup/           resumable SetupFlow, starter picks
    settings/        pydantic models + migrations (no file I/O)
  infrastructure/  adapters implementing ports
    store/           lance, sqlite
    providers/       ollama, openai-compatible, cloud embed, presets (data)
    extractors/      one module per format (registered)
    windows/         power, idle, hardware/NVML, OCR, keyring, autostart, process,
                     single-instance locks, foreground window title
    settings_io.py   TOML read/write, file lock, data-folder resolution, legacy migration
    updates.py       Velopack
  entrypoints/     composition roots; thin
    cli/  mcp.py  worker.py  watcher.py  lifecycle.py
    app/             PySide6 views + view-models
  __main__.py      dispatcher
```

Dependency rule (one way): `entrypoints -> infrastructure -> application -> domain`. `application` sees infrastructure only through `ports.py`. Enforced with `import-linter` contracts in `pyproject.toml`, run by pre-commit and CI. PySide6 may be imported only under `entrypoints/app`.

Composition: one `wiring` module per entrypoint builds the object graph (today `core/runtime.py` and `core/wiring.py`). No module-level singletons; the hook bus becomes an injected `HookBus`.

### 2.1 Data flow (unchanged in behaviour)

```mermaid
flowchart LR
    FS[(Files)] --> W[watcher] --> Q[(StateStore queue)] --> K[worker]
    K --> IDX[application.indexing.Indexer]
    IDX --> EX[infrastructure.extractors]
    IDX --> EMB[EmbedProvider port]
    IDX --> VS[(VectorStore port: Lance)]
    VS --> SK[application.skills]
    SK --> LLM[application.llm router]
    LLM --> P[ChatProvider port: Ollama / cloud]
    SK --> UI[app / cli / mcp]
```

## 3. Cross-cutting standards

- **Errors**: `domain/errors.py` defines `LdfError` with subclasses `ConfigError`, `ScopeError`, `ExtractError`, `StoreError` (`ModelMismatchError`, `IndexRebuildingError`, `IndexSchemaError`), `ProviderError` (`ProviderUnavailableError`, `InvalidJsonError`), `CloudError` (`ConsentRequiredError`, `BudgetExceededError`, `NeverSendError`). Existing error types are re-parented, not renamed, so callers and tests keep working.
- **Lint**: add ruff `BLE` (blind except). Each remaining `except Exception` sits at a worker/UI/hook boundary, logs, and carries a `# noqa: BLE001` with a one-line reason.
- **Config**: settings models stay pydantic; file and folder I/O move out of `settings.py` (today `_default_settings_path` renames folders as a side effect of a getter).
- **Logging**: unchanged rules (`getLogger(__name__)`, `extra=`, no content or secrets). Add a log-redaction test over the privacy fixtures.
- **Timeouts/cancellation**: every network call has a timeout from settings; cancellable work takes a cancel token; thread pools are owned and shut down by their creator.
- **Tests**: tests mirror the new tree. Moves update imports only. Coverage floor stays 80%, ~100% for privacy, scope, power and residency.

## 4. Rewrite order (Phase 3)

Each step is one or more commits, each green on `ruff format`, `ruff check`, `mypy`, `pytest`, `lint-imports`.

1. Foundation: `domain/errors.py`, `import-linter` config (contract starts lenient and tightens per step), ruff `BLE`, empty layer packages.
2. Domain moves: scope + protection + file kinds (one path normaliser), privacy, ranking + query terms (one term normaliser), residency/fit (one memory rule source), prompts (rag, fences, compare plan, tokens, relevance), doctypes.
3. Ports: extract `application/ports.py` from `providers/base.py` and the store classes.
4. Infrastructure moves: store, providers, extractors (lazy optional imports), Windows adapters, settings I/O.
5. Application: split `LlmGateway` into router, session lease and fallback; split `ModelRegistry` into catalog, probe and resolver; one privacy-and-cloud-rerank pipeline shared by ask and chat; indexing service; skills.
6. Entrypoints: CLI subcommands registered like skills (one exit-code module, no hand-kept command sets); worker, watcher, MCP, lifecycle.
7. App: split `SearchWindow` (1582 lines) into mode views + jobs module + view-models; move pure logic (citation linking, project guess, price formatting, budget validation, update cadence) into `application`/`domain`; split `setup_wizard.py` per page.
8. Evaluation: split `evaluation.py` into spec, metrics, runner and judge.
9. Remove `core/` once empty; update README, DEVELOPER_GUIDE and CLAUDE.md layout notes; link this spec from DEVELOPER_GUIDE.

Opus handles steps 5 and 7 design and any step that fails twice; Sonnet implements; Haiku does moves, import rewrites and fixtures.

## 5. Duplication and smells to remove

- Path normalisation four ways (`reconcile.py:87,138`, `scope.py:66`, `scope_roots.py:80`, `protection.py:18`); "users" profile constant twice.
- Title truncation twice (`indexer.py:56`, `documents.py:106`); non-outline text join three times; doc type classified twice per file.
- Term normalisation in `ranking.py`, `query_text.py` and `retrieval.fts_terms`; plural constant twice.
- "Embed on CPU" rule three places; code-heavy role choice twice; never-send check four places; ask/chat cloud-rerank pipeline twice.
- Two Ollama unload paths; `stream` / `chat_json` fallback duplicated.
- Memory rules in `residency`, `registry.memory_budget_mb`, `fit.budget_mb`.
- Two migration frameworks with separate version stores (keep both stores; share one stepwise runner).
- CLI: exit codes declared twice, parser wiring per `cli_*` file, `index` handled twice, `_NO_MODEL_SERVER` kept by hand.
- `core/selftest.py:54` imports PySide6 inside `core/` (lazy, but breaks the rule): move to entrypoints.
- `privacy/policy.py` imports `providers.base`: privacy must not depend on providers.
- Extractor/doctype registries import every optional dependency eagerly at construction.
- App modules over 400 lines: `window.py`, `setup_wizard.py`, `main.py`, `models_panel.py`, `compare_panel.py`, `theme.py`, `cloud_tab.py`, `assistant.py`, `settings_tabs.py`, `settings_controller.py`. Missing direct tests: `hotkey`, `whats_new`, `mode_bar`, `refine_bar`, `cloud_switcher`, `cloud_routing_box`, `cloud_model_picker`, `controller`, `settings_controller`.

## 6. Suspected bugs: verdicts

1. **Locked files give up**: confirmed and fixed. A sharing violation (WinError 32/33) now defers without spending an attempt; access denied still gives up after three tries. Regression tests in `tests/core/test_indexer.py`.
2. **Residency rules can disagree**: not a bug. `local_chat_fits` (3 GB rule) decides whether chat may run locally at all; the 85% plan decides whether the embedder and chat model share the GPU once it does. They answer different questions and never contradict each other in effect.
3. **Cloud rerank keeps billing after timeout**: not fixable client-side and already accounted. The worst-case cost is reserved before the call, and dropping the connection would not stop the provider generating (or billing). The code comment says so; behaviour kept.
4. **Getter with side effects**: kept. The folder rename and legacy migration are idempotent and now live in `infrastructure/settings_io.py`, outside the settings schema, so the schema module has no I/O.
5. **`ollama` marker unused**: fixed. `tests/core/providers/test_ollama_live.py` embeds with the real server and checks the embedder unloads; it skips without a server or model.

## 7. Risks

- **Parity drift in ranking**: small changes to fusion or term handling shift results silently. Guard with `ldf eval` on `tests/fixtures/eval_corpus` before and after each ranking step; metrics must not drop.
- **Data compatibility**: a 0.6.0 data folder must open unchanged. Add a fixture data folder built by 0.6.0 and an upgrade test.
- **Frozen build**: moving modules breaks PyInstaller hidden imports and registry discovery. Run `scripts/build.ps1` smoke test after steps 4, 6 and 7.
- **Concurrent work on `main`**: the branch will drift. Rebase before each phase; keep moves and logic changes in separate commits so rebases stay mechanical.
- **Scale of churn**: ~29k lines of source, ~130 test files. Moves must be mechanical and reviewable; no logic change rides along with a move.
