"""Real Windows activity probes (psutil, user32, NVML) behind ``core.idle.ActivityProbe``."""

import ctypes
import logging
from ctypes import wintypes
from typing import Any

import psutil

from localdoc_finder.infrastructure.windows.hardware import probe_gpu

logger = logging.getLogger(__name__)

_NEVER = 1e9
_MB = 1024 * 1024
_TICK_MASK = 0xFFFFFFFF  # LASTINPUTINFO.dwTime is a 32-bit tick count that wraps every ~49 days
# SHQueryUserNotificationState values that mean "do not disturb": a full-screen or Direct3D
# program, or a presentation (this is what Focus Assist reports for those cases).
_BUSY_NOTIFICATION_STATES = frozenset({2, 3, 4})
_SHELL_CLASSES = ("Progman", "WorkerW", "Shell_TrayWnd")
_MONITOR_DEFAULTTONEAREST = 2


def elapsed_ticks(now: int, last: int) -> int:
    """Milliseconds between two 32-bit tick counts, correct across the wrap-around."""
    return (now - last) & _TICK_MASK


class _LastInputInfo(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]


class _MonitorInfo(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


class SystemActivity:
    """Real Windows probes (psutil, user32, NVML)."""

    def __init__(self) -> None:
        psutil.cpu_percent(None)  # prime the counter
        self._nvml: tuple[Any, Any] | None = None
        self._nvml_failed = False

    def cpu_percent(self) -> float:
        return float(psutil.cpu_percent(None))

    def seconds_since_input(self) -> float:
        info = _LastInputInfo()
        info.cbSize = ctypes.sizeof(_LastInputInfo)
        if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):  # type: ignore[attr-defined,unused-ignore]
            return _NEVER
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined,unused-ignore]
        kernel32.GetTickCount64.restype = ctypes.c_uint64
        now = int(kernel32.GetTickCount64()) & _TICK_MASK
        return elapsed_ticks(now, int(info.dwTime)) / 1000.0

    def fullscreen_app_active(self) -> bool:
        """True for a full-screen window, a Direct3D game or a presentation."""
        return self._notification_state_busy() or self._foreground_covers_monitor()

    @staticmethod
    def _notification_state_busy() -> bool:
        try:
            state = ctypes.c_int(0)
            result = ctypes.windll.shell32.SHQueryUserNotificationState(  # type: ignore[attr-defined,unused-ignore]
                ctypes.byref(state)
            )
        except Exception:  # an old Windows without the API: fall back on the window check
            logger.debug("idle: notification state unavailable", exc_info=True)
            return False
        return result == 0 and state.value in _BUSY_NOTIFICATION_STATES

    @staticmethod
    def _foreground_covers_monitor() -> bool:
        try:
            user32 = ctypes.windll.user32  # type: ignore[attr-defined,unused-ignore]
            hwnd = user32.GetForegroundWindow()
            if not hwnd:
                return False
            class_name = ctypes.create_unicode_buffer(64)
            user32.GetClassNameW(hwnd, class_name, 64)
            if class_name.value in _SHELL_CLASSES:
                return False
            rect = wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(rect))
            monitor = _MonitorInfo()
            monitor.cbSize = ctypes.sizeof(_MonitorInfo)
            handle = user32.MonitorFromWindow(hwnd, _MONITOR_DEFAULTTONEAREST)
            user32.GetMonitorInfoW(handle, ctypes.byref(monitor))
            m = monitor.rcMonitor
            return bool(
                rect.left <= m.left
                and rect.top <= m.top
                and rect.right >= m.right
                and rect.bottom >= m.bottom
            )
        except Exception:  # a failing probe must never block indexing forever
            logger.debug("idle: fullscreen probe failed", exc_info=True)
            return False

    def _nvml_handle(self) -> tuple[Any, Any] | None:
        """The first GPU's NVML handle, initialised once (init/shutdown per tick is wasteful)."""
        if self._nvml_failed:
            return None
        if self._nvml is None:
            try:
                import pynvml

                pynvml.nvmlInit()
                self._nvml = (pynvml, pynvml.nvmlDeviceGetHandleByIndex(0))
            except Exception:  # no NVIDIA GPU or driver
                logger.debug("idle: gpu probe unavailable", exc_info=True)
                self._nvml_failed = True
                return None
        return self._nvml

    def gpu_utilization(self) -> int | None:
        nvml = self._nvml_handle()
        if nvml is None:
            return None
        module, handle = nvml
        try:
            return int(module.nvmlDeviceGetUtilizationRates(handle).gpu)
        except Exception:  # the driver went away mid-run
            logger.debug("idle: gpu utilisation read failed", exc_info=True)
            return None

    def gpu_free_vram_mb(self) -> int | None:
        nvml = self._nvml_handle()
        if nvml is None:
            return None
        module, handle = nvml
        try:
            return int(module.nvmlDeviceGetMemoryInfo(handle).free) // _MB
        except Exception:
            logger.debug("idle: gpu memory read failed", exc_info=True)
            return None


def gpu_present() -> bool:
    return probe_gpu() is not None
