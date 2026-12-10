<div align="center">

<img src="docs/assets/logo.png" alt="LocalDoc Finder logo" width="112" height="112">

# LocalDoc Finder

**Find anything on your PC by what it says, not what it's called.**

Private, on-device search for your documents, scans, images and code, with optional answers and chat about your files. Nothing leaves your computer.

<a href="https://github.com/HarshaReddyVardhan/LocalDocFinder/releases/latest"><img src="https://img.shields.io/badge/Download%20for%20Windows-2563EB?style=for-the-badge&logo=windows&logoColor=white" alt="Download for Windows" height="44"></a>

[![Latest release](https://img.shields.io/github/v/release/HarshaReddyVardhan/LocalDocFinder?label=release&color=2563EB)](https://github.com/HarshaReddyVardhan/LocalDocFinder/releases/latest)
[![CI](https://github.com/HarshaReddyVardhan/LocalDocFinder/actions/workflows/ci.yml/badge.svg)](https://github.com/HarshaReddyVardhan/LocalDocFinder/actions/workflows/ci.yml)
![Platform](https://img.shields.io/badge/platform-Windows%2010%20%7C%2011-0078D4)
![Runs offline](https://img.shields.io/badge/runs-100%25%20on%20device-16A34A)

[Features](#features) · [What it reads](#what-it-reads) · [Requirements](#requirements) · [Install](#install) · [Using it](#using-it) · [Privacy](#privacy-and-security) · [For developers](#for-developers)

</div>

---

## Why LocalDoc Finder

Windows search matches file names. LocalDoc Finder understands content. Ask for *"the lease clause about late rent"* or *"where we retry failed payments"* and it finds the right page of a scanned PDF, the paragraph in a Word file, or the function in your code, even when none of those words is in the file name.

Everything runs on your own PC with open models through [Ollama](https://ollama.com). There is no account, no subscription and no telemetry.

## Features

- **Search by meaning.** Press **Ctrl+Alt+Space** anywhere and type. Results appear instantly, with the matching snippet, page or function.
- **Reads what other tools skip.** Scanned PDFs, photos of documents, screenshots and pictures inside Word, PowerPoint and RTF files are read with the OCR built into Windows.
- **You choose what is indexed.** The whole PC or chosen folders, and which kinds of file: documents, notes, images and scans, code, or data.
- **Chat (optional).** Ask anything and get answers with citations to your own files, then follow up. Drop files in to talk about just those. When nothing relevant is found it says so without calling the model at all. Switch it on when you want it.
- **Compare any number of documents.** Say what you want ("Which offer is better for me?", "List the differences", "Does this resume fit this job description?") and add files or pasted text. The answer cites each document and links to it.
- **Gentle on your PC.** Indexing waits until the PC is idle and plugged in, never runs on battery, and unloads models as soon as it is done.
- **Works on any modern PC.** An NVIDIA GPU is used automatically when present; without one, setup picks models sized for your CPU and memory.
- **Keeps itself up to date.** Updates download in the background and apply on the next restart.
- **Works with AI coding tools.** A built-in MCP server lets Claude Code, Cursor and similar tools search your files locally.

## What it reads

| Kind | Formats | Notes |
| --- | --- | --- |
| Documents | PDF, Word (`.docx`), PowerPoint (`.pptx`), RTF | Text, tables, speaker notes, and the text inside pictures and scanned pages |
| Text and notes | `.txt`, Markdown, LaTeX | Split by heading so results point to the right section |
| Images and scans | JPG, PNG, TIFF (multi-page), WebP, BMP, SVG | Text in the image is read with Windows OCR |
| Source code | Python, JavaScript/TypeScript, C#, Java, Go, Rust, C/C++ and 20+ more | Indexed per function and class |
| Data and config | JSON, YAML, XML, CSV, SQL, INI, TOML | Large data dumps are skipped |

Pick any combination during setup or later in **Settings → General → File types**. Documents, and text and notes, are on by default.

Some things are never indexed, whatever you choose: Windows and program folders, other users' profiles, build and cache folders, and files that look like passwords or keys.

## Requirements

| | Minimum | Recommended |
| --- | --- | --- |
| Operating system | Windows 10 or 11, 64-bit | Windows 11 |
| Memory | 4 GB RAM (search only) | 8 GB RAM or more (search plus Chat) |
| Graphics | Not required | Any NVIDIA GPU with 4 GB+ of video memory, for faster answers |
| Disk space | About 5 GB for Ollama and a search model | 10 GB+ if you add a larger chat model |

You don't need to install Python or anything else. The installer brings everything it needs, and setup offers to install Ollama for you.

## Install

1. **[Download the latest installer](https://github.com/HarshaReddyVardhan/LocalDocFinder/releases/latest)** (`LocalDocFinder-win-Setup.exe`) and run it.
   It installs for your Windows account only and needs no administrator rights.
2. The setup wizard checks your PC, installs Ollama if it is missing (you are asked first), downloads models that suit your hardware, and asks which folders and kinds of file to index.
3. Press **Ctrl+Alt+Space** and start searching. The first index builds in the background while your PC is idle.

The command line is the recommended way to install. A script-downloaded file carries no "downloaded from the internet" mark, so Windows does not show a SmartScreen prompt, and the script checks the file's SHA-256 against the one GitHub publishes:

```powershell
irm https://raw.githubusercontent.com/HarshaReddyVardhan/LocalDocFinder/main/scripts/install.ps1 | iex
```

Alternative, if the command above fails (for example, the script is blocked on your PC):

```powershell
$ProgressPreference = "SilentlyContinue"; [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; $f = "$env:TEMP\LocalDocFinder-Setup.exe"; Invoke-WebRequest -Uri ((irm "https://api.github.com/repos/HarshaReddyVardhan/LocalDocFinder/releases/latest").assets | Where-Object { $_.name -like "*.exe" } | Select-Object -ExpandProperty browser_download_url -First 1) -OutFile $f -UseBasicParsing; Unblock-File $f; Start-Process $f
```

The installer is not code-signed yet, so:

- **First run takes about a minute.** Windows Defender scans the freshly unpacked app (it is a few hundred files) before it starts.
- **SmartScreen** may warn if you downloaded Setup.exe in a browser. Choose **More info → Run anyway**, or use the command above.
- **Smart App Control** blocks unsigned apps and offers no override. If it is on, installing is not possible until the app is signed; this is a known limit.
- **Antivirus false positive?** Unsigned apps built with PyInstaller are sometimes flagged by mistake. Report it at [Microsoft's submission page](https://www.microsoft.com/en-us/wdsi/filesubmission) (choose "Software developer") so the detection is withdrawn.

## Using it

| Key | Action |
| --- | --- |
| **Ctrl+Alt+Space** | Open the search popup from anywhere |
| **Enter** | Open the selected file |
| **Ctrl+Enter** | Show it in File Explorer |
| **Shift+Enter** | Open it in VS Code at the matching line |
| **Tab** | Switch between Search, Chat and Compare |
| **?** | Start a search with `?` to ask it in Chat instead |
| **Esc** | Hide the popup |

Narrow a search with filters: `type:pdf`, `type:img`, `type:code`, `ext:docx`, `in:D:\Contracts`, `after:2026-01`, `before:2026-06`.

Everything else, including folders, file types, models, the hotkey, features, updates and privacy, is in **Settings**: click the gear in the popup, or right-click the tray icon.

**Memory.** Settings → Models → **Memory** says whether the search model (embedder) and the chat model fit in your GPU's memory together (or in RAM without a GPU). When they fit, both stay loaded and answers start right away. When they don't, they swap, and each answer waits a few seconds for a model to load. The page then suggests a smaller chat model, a cloud model for chat, or embedding searches on the CPU. You can choose **Automatic**, **Keep both loaded**, **Embed searches on the CPU** or **Swap models**. The first answer that has to swap also says so; untick **Tell me when the models have to swap** to stop that. `ldf models` prints the same plan.

## Compare

Open the **Compare** tab, write what you want to know, and add the documents. There is no limit on how many.

- **Add documents** with **Add files…**, by dragging files from File Explorer onto the list, with **Add path…** (type or paste a path), or with **Paste text…** (give the text a name, such as "Email from Sam"). Each row shows its type and size, and a warning with the reason when it cannot be read.
- **Start from a prompt.** The chips under the box fill it in for you: the differences, which one is better for something, whether a resume fits a job description, what the documents agree on, or a requirement-by-requirement resume check. **Resume vs job description** takes the place of the old Match tab: add the job description and the resumes, and each resume is checked against the requirements one by one.
- **Press Compare** (or **Ctrl+Enter**). The answer cites each document by name, like `[offer_b.pdf]`; click a citation to open that file. Pasted text is cited too, but has no file to open. **Stop** ends the answer at any point.
- **Long documents are fine.** When everything fits the model's context it is sent in one request. When it does not, each document is first reduced to the notes that matter for your question, and the answer compares those notes; the answer says when it did that.
- **Privacy is the same as in Chat.** With a cloud model you see exactly what will be sent, with IDs masked, before anything leaves. A file under your never-send rules is refused for the cloud by name, never dropped quietly: switch to the local model with the **Model** menu, or remove the file. Secret files are never read at all.

From a terminal:

```powershell
ldf compare -p "Which offer is better for me?" offer_a.pdf offer_b.pdf
ldf compare -p "List the differences" v1.docx v2.docx --text "Email=Please move the deadline"
ldf compare -p "Does this resume fit the job?" resume.pdf job.pdf --cloud-ok   # allow the cloud for this one command
```

## Cloud models (optional)

Everything works with local models. If you also want a hosted model for harder questions, add one in **Settings → Cloud & Privacy**:

1. Press **+ Add provider…**, pick the service (OpenRouter, OpenAI, Google Gemini, Anthropic, Groq, Mistral, DeepSeek, or any OpenAI-compatible address under *Custom*) and paste your API key. **Get a key ↗** opens the service's key page. **Test & save** checks the key by listing the models, and saves nothing if it fails.
2. Under **Models**, pick the model for **Chat**. The list is searchable (OpenRouter has hundreds of models), shows context size and price per million tokens when the service publishes one, and a ★ keeps favourites at the top. **Refresh list** reloads it.
3. If you set a monthly spend limit and a model has no published price, enter its input and output price there so the limit can be enforced. Without a price the limit blocks the call.

Keys go to Windows Credential Manager. With several providers, the **Active** radio chooses which one is used.

**When the cloud is used.** Nothing leaves your PC unless you agree. With no provider set up, local models do all the work. Once a provider is active, Chat answers through it by default, because cloud models give better and faster answers; every request first shows exactly what would be sent (with IDs masked). Search and indexing always stay on your PC. In Settings you can change that for Chat:

| Setting | Meaning |
| --- | --- |
| Only when I press Answer better | Local models do the work; the cloud only when you ask for it. |
| When the local model can't | Local first; the cloud when no local model fits or the PC is on battery. |
| Always use the cloud | The default once a provider is active. Every request goes to the cloud. |

Routed requests show the same "what will be sent" dialog. Tick **Don't ask again until LocalDoc Finder restarts** to skip it for the rest of the session; **Forget "don't ask again"** in Settings takes that back, and restarting the app does too.

**If the cloud fails** (rate limit, outage, rejected key, unknown model or a used-up budget) a routed request is answered by the local model instead, with a note saying so. You can turn this off in Settings. A request you made with **Answer better** shows the error instead.

The **Model ▾** button next to **Answer better ☁** chooses where Chat goes: **Local model (this PC)**, or one of your providers' models (favourites included). Picking a cloud model sends Chat to it (the same as **Always use the cloud**); picking the local model brings it back. **Manage…** opens the Cloud tab. If a model is chosen but Chat still runs locally, the Cloud tab says so and offers **Use it for Chat**.

**Local or cloud: which is better?** Keep the embedder (the search model) local and send chat to the cloud if you want better answers. The embedder reads every file you index, so running it in the cloud would send all your documents out and cost far more. It is also small. Chat is the large model, and cloud chat models answer better. With cloud chat, only the embedder uses your GPU, so nothing has to swap.

The same setup from the command line:

```powershell
ldf cloud add or --preset openrouter --use   # --preset fills in the address; also: openai, gemini, anthropic, groq, mistral, deepseek
ldf keys set or                              # prompts for the key; it is never shown
ldf cloud models or                          # the chat models the service offers, with prices when known
ldf cloud add or --model chat=vendor/model   # choose the model for a role
ldf cloud route chat=auto                    # when Chat uses the cloud
ldf cloud budget 10                          # monthly limit in USD, or "off"
ldf cloud status
```

**Cloud search model (optional).** If your PC is too slow to embed, the search model can also run at OpenAI, Google Gemini, Mistral or OpenRouter (or any OpenAI-compatible service that serves `/embeddings`). This is the one choice that sends your documents out, so it is never the default. Every chunk of text and every query is sent with ID numbers masked (and names, emails and phones too when **Remove personal details** is on); secrets and files under your never-send rules are not sent at all, and stay searchable by keyword only. Cloud embeddings are billed per token and count toward the monthly budget; when the budget is spent, search falls back to keywords and indexing waits. Switching rebuilds the whole index. The Model Context Protocol server never sends anything, so it searches a cloud-built index by keyword only.

```powershell
ldf cloud models or --embeddings                          # the embedding models a service offers
ldf models --embedder text-embedding-3-small --provider openai --yes   # switch search to the cloud (rebuilds the index)
ldf models --embedder qwen3-embedding:0.6b --yes                       # and back to a local Ollama model
```

## Privacy and security

- **Local by default.** Files, the search index and every model stay on your PC.
- **Cloud is opt-in.** If you connect a cloud model for answers, passwords, keys and other secrets are never sent, and government and financial ID numbers are masked first. Each request is shown to you before it is sent, unless you chose "don't ask again" for the session.
- **API keys** are stored in Windows Credential Manager, never in files or logs.
- **Your data is yours.** The index lives in `%LOCALAPPDATA%\LocalDocFinderData`. Uninstalling keeps it, and **Settings → About → Delete my data** removes it.

## Updating

LocalDoc Finder checks for updates at start and once a day, downloads only what changed, and offers **Restart to update** from the tray and the search popup. **Settings → Updates → Check now** says within seconds whether there is a new version, then shows the download's progress.

After the download, preparing the update can take a minute or more, because Windows Defender scans every file of the rebuilt package. If it is slow on your PC, you can add `%LOCALAPPDATA%\LocalDocFinder` (the app's install folder, not your documents) to Defender's exclusions under **Windows Security → Virus & threat protection → Manage settings → Exclusions**. Only do this if you trust the app's source.

## Uninstalling

Open Windows **Settings → Apps → Installed apps** and uninstall LocalDoc Finder. Some things are left on purpose:

| Left behind | How to remove it |
| --- | --- |
| Your index, settings and chat history in `%LOCALAPPDATA%\LocalDocFinderData` | **Settings → About → Delete my data** (before uninstalling) |
| Ollama and its models (other apps may use them) | Uninstall Ollama from Installed apps, then delete `%USERPROFILE%\.ollama\models` |

If an install or uninstall was interrupted and left a broken copy, run [`scripts/cleanup.ps1`](scripts/cleanup.ps1). It stops the app, removes its startup tasks and the app folder, and keeps your data unless you add `-RemoveData`:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\cleanup.ps1
```

## For developers

LocalDoc Finder is written in Python (PySide6, LanceDB, Ollama) with a strict, fully tested engine.

Set up, run and test from a Windows PowerShell prompt (needs [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/download)):

```powershell
git clone https://github.com/HarshaReddyVardhan/LocalDocFinder.git
cd LocalDocFinder
uv sync                                          # creates .venv with the pinned dependencies
ollama pull qwen3-embedding:0.6b                 # the search model
.venv\Scripts\ldf doctor                         # checks that everything is ready
.venv\Scripts\python -m localdoc_finder app --show   # run the desktop app from source
.venv\Scripts\python -m pytest                   # tests (offline, coverage floor 80%)
.venv\Scripts\ruff check . ; .venv\Scripts\mypy ; .venv\Scripts\lint-imports   # lint, types, layer rules
```

### Architecture

The code in `src/localdoc_finder/` has four layers, and each may import only from the ones before it: `domain` (pure rules such as scope, privacy masking, ranking and model fit), `application` (indexing, search, chat, setup and the ports they use), `infrastructure` (adapters for SQLite, LanceDB, Ollama, cloud providers, file extractors and Windows APIs) and `entrypoints` (the `ldf` command, the MCP server, the background worker and watcher, and the PySide6 app). The rule is checked by `lint-imports` in CI.

- **[Contributing guide](CONTRIBUTING.md)**: set up the project, the workflow and how to submit changes.
- **[Developer guide](docs/DEVELOPER_GUIDE.md)**: project layout, running from source, configuration, testing, building the installer and releasing.
- **[Architecture notes](docs/ARCHITECTURE_REWRITE.md)**: the layering design and what it replaced.

## License

No open-source license has been granted yet; all rights are reserved by the author. Use of the app is covered by the terms shown during setup.
