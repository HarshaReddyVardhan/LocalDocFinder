"""``OllamaSystem`` for Windows: real network, disk, process and signature calls."""

import json
import logging
import os
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from localdoc_finder.application.setup.ollama_install import (
    OllamaSetupError,
    ProgressCallback,
    Signature,
)

logger = logging.getLogger(__name__)

_MB = 1024 * 1024
_PING_TIMEOUT_SECONDS = 2.0
# A dropped download keeps its ``.part`` file and resumes (HTTP Range); three more tries.
_DOWNLOAD_RETRY_BACKOFF_SECONDS = (2.0, 5.0, 10.0)
_PARTIAL_CONTENT = 206
_RANGE_NOT_SATISFIABLE = 416
_TIMEOUT_SECONDS = 60.0  # per read, so a big download is fine as long as bytes keep arriving
_SIGNATURE_TIMEOUT_SECONDS = 60
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_CREATE_NO_WINDOW = 0x08000000
_BELOW_NORMAL_PRIORITY_CLASS = (
    0x00004000  # our worker is below normal too; the server must not outrank it
)
_SIGNATURE_PATH_ENV = "LDF_SIGNATURE_PATH"
_INSTALLER_TIMEOUT_SECONDS = 15 * 60
_INSTALLER_TIMED_OUT = -1
# The path travels in the environment: with ``-Command`` extra argv entries are pasted into the
# script text, so ``$args[0]`` is empty and quoting a path with spaces is fragile.
_SIGNATURE_SCRIPT = (
    f"$s = Get-AuthenticodeSignature -LiteralPath $env:{_SIGNATURE_PATH_ENV}; "
    "[pscustomobject]@{valid = ($s.Status -eq 'Valid'); "
    "status = [string]$s.Status; message = $s.StatusMessage; "
    "signer = if ($s.SignerCertificate) "
    "{ $s.SignerCertificate.GetNameInfo('SimpleName', $false) } else { $null }} "
    "| ConvertTo-Json -Compress"
)


def _windows_powershell_env(path: Path) -> dict[str, str]:
    """Our environment for ``powershell.exe``, minus ``PSModulePath``, plus the path to check.

    Started from PowerShell 7, ``PSModulePath`` lists PowerShell 7's modules; Windows PowerShell
    then cannot load ``Microsoft.PowerShell.Security`` and the signature check always fails.
    Without the variable it rebuilds its own default.
    """
    env = {key: value for key, value in os.environ.items() if key.upper() != "PSMODULEPATH"}
    env[_SIGNATURE_PATH_ENV] = str(path)
    return env


class WindowsOllamaSystem:
    def __init__(
        self,
        host: str = "http://127.0.0.1:11434",
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._sleep = sleep
        self._host = host.rstrip("/")
        self._client = client or httpx.Client(
            follow_redirects=True, timeout=httpx.Timeout(_TIMEOUT_SECONDS)
        )

    def ping(self) -> bool:
        try:
            response = self._client.get(self._host + "/api/version", timeout=_PING_TIMEOUT_SECONDS)
        except httpx.HTTPError:
            return False
        return response.status_code == httpx.codes.OK

    def find_executable(self) -> Path | None:
        on_path = shutil.which("ollama")
        if on_path:
            return Path(on_path)
        local = os.environ.get("LOCALAPPDATA")
        if local:
            candidate = Path(local) / "Programs" / "Ollama" / "ollama.exe"
            if candidate.is_file():
                return candidate
        return None

    def download(self, url: str, destination: Path, progress: ProgressCallback) -> None:
        """Fetch ``url`` to ``destination``. A network drop keeps the ``.part`` file and resumes
        it with a Range request (a full restart when the server ignores Range); after the retries
        it raises ``OllamaSetupError`` and leaves the partial for the next attempt."""
        partial = destination.with_name(destination.name + ".part")
        retries_left = list(_DOWNLOAD_RETRY_BACKOFF_SECONDS)
        while True:
            try:
                self._download_once(url, partial, progress)
                break
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if (
                    status == _RANGE_NOT_SATISFIABLE and partial.exists()
                ):  # the partial is not a prefix of the file
                    partial.unlink(missing_ok=True)
                    continue
                if status < httpx.codes.INTERNAL_SERVER_ERROR:  # not a network problem
                    partial.unlink(missing_ok=True)
                    raise OllamaSetupError(
                        f"The Ollama download was refused (HTTP {status})."
                    ) from exc
                failure: httpx.HTTPError = exc
            except httpx.TransportError as exc:
                failure = exc
            except httpx.HTTPError as exc:  # redirects, bad URL: retrying cannot help
                partial.unlink(missing_ok=True)
                raise OllamaSetupError(f"The Ollama download failed: {exc}") from exc
            if not retries_left:
                raise OllamaSetupError(
                    "The Ollama download was interrupted by a network problem. Check the "
                    "connection and try again; what was downloaded is kept."
                ) from failure
            logger.warning("ollama: installer download dropped, resuming: %s", failure)
            self._sleep(retries_left.pop(0))
        partial.replace(destination)

    def _download_once(self, url: str, partial: Path, progress: ProgressCallback) -> None:
        resume_from = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": f"bytes={resume_from}-"} if resume_from else {}
        with self._client.stream("GET", url, headers=headers) as response:
            if response.status_code == _RANGE_NOT_SATISFIABLE:
                raise httpx.HTTPStatusError(
                    "range not satisfiable", request=response.request, response=response
                )
            response.raise_for_status()
            resumed = resume_from > 0 and response.status_code == _PARTIAL_CONTENT
            done = resume_from if resumed else 0  # a plain 200 resends the whole file
            length = response.headers.get("content-length")
            total = done + int(length) if length else None
            with partial.open("ab" if resumed else "wb") as out:
                for chunk in response.iter_bytes():  # unbuffered: a drop loses nothing received
                    out.write(chunk)
                    done += len(chunk)
                    progress(done, total)

    def signature(self, path: Path) -> Signature:
        powershell = shutil.which("powershell") or "powershell"
        try:
            result = self._run_signature_script(powershell, path)
        except subprocess.TimeoutExpired:
            logger.warning("ollama: signature check timed out")
            return Signature(valid=False, signer=None)
        return self._parse_signature(result.stdout)

    @staticmethod
    def _run_signature_script(powershell: str, path: Path) -> "subprocess.CompletedProcess[str]":
        return subprocess.run(  # noqa: S603  # fixed argv, the path travels in the environment
            [
                powershell,
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                _SIGNATURE_SCRIPT,
            ],
            env=_windows_powershell_env(path),
            capture_output=True,
            text=True,
            timeout=_SIGNATURE_TIMEOUT_SECONDS,
            creationflags=_CREATE_NO_WINDOW,
            check=False,
        )

    @staticmethod
    def _parse_signature(stdout: str) -> Signature:
        try:
            data = json.loads(stdout)
        except json.JSONDecodeError:
            data = None
        if not isinstance(data, dict):
            logger.warning("ollama: could not read the installer signature")
            return Signature(valid=False, signer=None)
        valid = bool(data.get("valid"))
        if not valid:  # say why, or a refused installer is a mystery
            logger.warning(
                "ollama: signature not valid: %s (%s)", data.get("status"), data.get("message")
            )
        return Signature(valid=valid, signer=data.get("signer"))

    def run_installer(self, path: Path, args: tuple[str, ...]) -> int:
        try:
            return subprocess.run(  # noqa: S603
                [str(path), *args], check=False, timeout=_INSTALLER_TIMEOUT_SECONDS
            ).returncode
        except subprocess.TimeoutExpired:
            logger.warning("ollama: installer timed out")
            return _INSTALLER_TIMED_OUT

    def spawn_server(self, executable: Path) -> None:
        # Not DETACHED_PROCESS: it overrides CREATE_NO_WINDOW and leaves the server with no console,
        # so every model runner it starts (llama-server.exe) would flash its own console window.
        # With a hidden console the runners inherit it. A new process group keeps Ollama running
        # after this process exits.
        subprocess.Popen(  # noqa: S603  # outlives this process on purpose
            [str(executable), "serve"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=_CREATE_NO_WINDOW
            | _CREATE_NEW_PROCESS_GROUP
            | _BELOW_NORMAL_PRIORITY_CLASS,
        )

    def models_dir(self) -> Path:
        configured = os.environ.get("OLLAMA_MODELS")
        return Path(configured) if configured else Path.home() / ".ollama" / "models"

    def free_disk_mb(self, path: Path) -> int:
        probe = path
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        return shutil.disk_usage(probe).free // _MB
